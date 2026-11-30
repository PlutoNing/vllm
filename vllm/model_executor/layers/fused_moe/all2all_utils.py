# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import Any

import torch

from vllm.config import get_current_vllm_config
from vllm.distributed import (
    GroupCoordinator,
    get_ep_group,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    BatchedPrepareAndFinalize,
    make_moe_prepare_and_finalize_naive_dp_ep,
    make_moe_prepare_and_finalize_no_dp_ep,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_nvlink_one_sided import (  # noqa: E501
    FlashInferNVLinkOneSidedPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_nvlink_two_sided import (  # noqa: E501
    FlashInferNVLinkTwoSidedPrepareAndFinalize,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import (
    has_deep_ep,
    has_deep_ep_v2,
    has_mori,
    has_nixl_ep,
)


@dataclass(frozen=True)
class FlashInferOneSidedDispatchLayout:
    x_bytes_per_token: int
    x_sf_bytes_per_token: int


def flashinfer_one_sided_dispatch_layout(
    hidden_dim: int, quant_config: FusedMoEQuantConfig
) -> FlashInferOneSidedDispatchLayout:
    """Return the one-sided activation payload layout."""
    if quant_config.quant_dtype is None:
        return FlashInferOneSidedDispatchLayout(hidden_dim * 2, 0)
    if quant_config.quant_dtype == "nvfp4":
        scale_elems = hidden_dim // 16
        return FlashInferOneSidedDispatchLayout(hidden_dim // 2, scale_elems)
    if quant_config.quant_dtype == "mxfp8":
        align = quant_config.mx_alignment
        padded_k = (
            ((hidden_dim + align - 1) // align) * align if align > 0 else hidden_dim
        )
        scale_elems = padded_k // 32
        return FlashInferOneSidedDispatchLayout(hidden_dim, scale_elems)
    if (
        quant_config.use_fp8_w8a8
        and quant_config.quant_dtype == current_platform.fp8_dtype()
        and quant_config.block_shape == [128, 128]
    ):
        if hidden_dim % 128 != 0:
            raise NotImplementedError(
                "flashinfer_nvlink_one_sided DeepSeek Blockwise FP8 dispatch "
                f"requires hidden_dim divisible by 128; got {hidden_dim}"
            )
        scale_elems = hidden_dim // 128
        scale_bytes = scale_elems * torch.float32.itemsize
        return FlashInferOneSidedDispatchLayout(hidden_dim, scale_bytes)
    raise NotImplementedError(
        "flashinfer_nvlink_one_sided dispatch supports nvfp4, mxfp8, "
        "DeepSeek Blockwise FP8 (E4M3 with FP32 1x128 scales), and bf16 "
        "(quant_dtype=None) today; got "
        f"quant_dtype={quant_config.quant_dtype!r}, "
        f"use_fp8_w8a8={quant_config.use_fp8_w8a8!r}, "
        f"block_shape={quant_config.block_shape!r}"
    )


logger = init_logger(__name__)

if current_platform.is_cuda_alike():
    if has_deep_ep():
        from .prepare_finalize.deepep_ht import DeepEPHTPrepareAndFinalize
        from .prepare_finalize.deepep_ll import (
            DEEPEP_QUANT_BLOCK_SHAPE,
            DeepEPLLPrepareAndFinalize,
        )
    if has_deep_ep_v2():
        from .prepare_finalize.deepep_v2 import DeepEPV2PrepareAndFinalize
    if has_mori():
        from .prepare_finalize.mori import MoriPrepareAndFinalize
    if has_nixl_ep():
        from .prepare_finalize.nixl_ep import (
            NIXL_EP_QUANT_BLOCK_SHAPE,
            NixlEPPrepareAndFinalize,
        )


""" 
逻辑上已经形成了这样的对象关系：
standby_ep_group
    # GroupCoordinator 对象
    │
    └── device_communicator
          # CudaCommunicator 对象
          │
          └── all2all_manager
                # NixlEPAll2AllManager 对象
函数就是沿着这个对象关系向下查找。
"""
def get_ep_all2all_manager(
    ep_group: GroupCoordinator | None = None,
) -> Any:
    # 获取专家并行组（默认全局 _EP，也可传入弹性扩容的 standby_ep_group）内部挂载的 All2AllManagerBase 实例。
    # 供 MoE 层构建 PrepareAndFinalize 组件、Worker 异步容错轮询以及弹性扩缩容执行器统一获取当前活跃的 All2All 管理器。
    # 没有指定通信组，就获取当前线上 EP 组
    if ep_group is None:
        ep_group = get_ep_group()
    # 取出该组对应的设备通信器
    device_communicator = ep_group.device_communicator
    assert device_communicator is not None
    # 取出 MoE 专用通信管理器
    all2all_manager = device_communicator.all2all_manager
    assert all2all_manager is not None
    return all2all_manager


def maybe_roundup_layer_hidden_size(
    hidden_size: int,
    act_dtype: torch.dtype,
    moe_parallel_config: FusedMoEParallelConfig,
) -> int:
    """
    Given layer hidden size and MoE configurations, round up hidden_size
    if necessary.

    Args:
        hidden_size: Layer hidden-size
        act_dtype: Data type of the layer activations.
        moe_parallel_config: Fused MoE parallelization strategy configuration.

    Return:
        Rounded up hidden_size if rounding up is required based on the configs
        and all2all backend.
        Original hidden size otherwise.
    """
    if moe_parallel_config.use_deepep_ht_kernels:
        hidden_size = DeepEPHTPrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size, act_dtype
        )

    if moe_parallel_config.use_deepep_ll_kernels:
        hidden_size = DeepEPLLPrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size
        )

    if moe_parallel_config.use_deepep_v2_kernels:
        hidden_size = DeepEPV2PrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size, act_dtype
        )

    if moe_parallel_config.use_nixl_ep_kernels:
        hidden_size = NixlEPPrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size
        )

    return hidden_size


""" 
“工厂函数”，作用是：根据当前 MoE 的并行配置，创建负责跨 GPU 分发和回收数据的通信组件。
MoE 计算大致分三步：
Prepare / Dispatch：根据路由结果，把每个 Token 发到对应 Expert 所在的 GPU。
Expert 计算：各 GPU 上的 Expert 处理收到的 Token。
Finalize / Combine：把计算结果发回原 GPU，并按原 Token 顺序合并。
这个函数会根据配置选择不同实现：

没有启用专用 All-to-All 通信内核
如果不允许新接口，直接返回 None。
否则可能使用普通、兼容性更好的 Naive/AG-RS 实现。
启用了专用通信内核
根据硬件和配置，选择 DeepEP、MoRI、FlashInfer、NixlEP 等高性能实现。
从 all2all_manager 获取可跨层复用的底层通信资源。
最终返回对应的 FusedMoEPrepareAndFinalize 对象。
一句话概括：
它是 MoE 层的“跨卡物流方案选择器”，决定 Token 怎么发送到其他 GPU 的 Expert，以及计算完成后怎么收回来。
====================================================================================
一般在模型加载/初始化每个 MoE 层时调用一次，不是每生成一个 Token 都调用。

调用关系大致是：


Transformer Block
  └─ MoE/MLP 层初始化
      └─ 选择专家计算后端
          └─ maybe_make_prepare_finalize()
              └─ 创建 PrepareAndFinalize
它主要是“选择并组装执行方案”：

选择 DeepEP、FlashInfer、MoRI 或普通 AG/RS 等通信实现
获取或初始化通信 buffer/handle
创建 PrepareAndFinalize 对象
交给 FusedMoEKernel 保存
它不会在此时真正发送 Token。真正的通信发生在每次 MoE 层前向计算中：


Router 计算 Top-K Expert
        ↓
prepare：把 Token 分发到 Expert 所在 GPU
        ↓
专家 GEMM 计算
        ↓
finalize：把结果收回并按原 Token 合并
不过它也不只是保存配置：get_handle() 可能会初始化、注册或复用底层通信缓冲区，但不会执行本轮 Token 的 All-to-All。

"""
def maybe_make_prepare_finalize(
    moe: FusedMoEConfig,
    quant_config: FusedMoEQuantConfig | None,
    routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    allow_new_interface: bool = False,
    use_monolithic: bool = False,
    all2all_manager: Any | None = None,
) -> FusedMoEPrepareAndFinalize | None:
    # 为单个 FusedMoE 层构造匹配的跨卡分发与合并算子组件（PrepareAndFinalize），是模型算子层对接 All2AllManagerBase 的核心工厂函数。
    # 根据 MoE 并行配置分流：
    #   - 若未启用专用 All2All 核函数（或显式选了 ag_rs），且存在多卡 DP，回退到基于 AgRsAll2AllManager.dispatch/combine 的 Naive 实现；
    #   - 若启用了专用硬件核函数（DeepEP HT/LL/v2、MoRI、FlashInfer NVLink、NixlEP），调用 all2all_manager.get_handle(all_to_all_args)
    #     取出跨层缓存共享的底层 C++/RDMA 通信缓冲区句柄，注入对应的 PrepareAndFinalize 实例中供前向计算直接驱动硬件收发。
    if not moe.moe_parallel_config.use_all2all_kernels:
        if not allow_new_interface:
            return None

        # Opt-in XPU batched path: reorganize tokens into E x T x K locally
        # (no all-to-all) so BatchedTritonExperts (moe_mmk TD) can run.
        if current_platform.is_xpu() and moe.moe_backend == "batched_triton":
            return BatchedPrepareAndFinalize(
                max_num_tokens=moe.max_num_tokens,
                num_local_experts=moe.num_local_experts,
                num_dispatchers=1,
                rank=moe.moe_parallel_config.ep_rank,
            )

        # For DP/TP case, fall back to naive P/F.
        if moe.moe_parallel_config.dp_size > 1:
            logger.info_once(
                "Detected DP deployment with no --enable-expert-parallel. "
                "Falling back to AllGather+ReduceScatter dispatch/combine."
            )
            if all2all_manager is None:
                all2all_manager = get_ep_all2all_manager()
            return make_moe_prepare_and_finalize_naive_dp_ep(
                is_sequence_parallel=moe.moe_parallel_config.is_sequence_parallel,
                num_dispatchers=all2all_manager.world_size,
                use_monolithic=use_monolithic,
            )
        else:
            return make_moe_prepare_and_finalize_no_dp_ep(use_monolithic)

    if all2all_manager is None:
        all2all_manager = get_ep_all2all_manager()

    prepare_finalize: FusedMoEPrepareAndFinalize | None = None

    # 各硬件后端分支：将本层的最大 token 数、hidden_dim、专家数等拼成字典传入 all2all_manager.get_handle()，
    # 同构 MoE 层在 Manager 内部命中 Cache 弱值字典复用同一份通信缓冲区，异构层则按各自形状分配独立缓冲区（或如 FlashInfer One-Sided 原地向上扩容）。
    if moe.use_deepep_ht_kernels:
        assert moe.dp_size == all2all_manager.dp_world_size

        all_to_all_args: dict[str, Any] = dict()
        handle = all2all_manager.get_handle(all_to_all_args)
        prepare_finalize = DeepEPHTPrepareAndFinalize(
            handle,
            num_dispatchers=all2all_manager.world_size,
            dp_size=all2all_manager.dp_world_size,
            rank_expert_offset=all2all_manager.rank * moe.num_local_experts,
        )

    elif moe.use_deepep_ll_kernels:
        assert quant_config is not None
        global_to_physical = physical_to_global = local_expert_global_ids = None
        if routing_tables is not None:
            (
                global_to_physical,
                physical_to_global,
                local_expert_global_ids,
            ) = routing_tables
        all_to_all_args = dict(
            max_num_tokens_per_dp_rank=moe.max_num_tokens,
            token_hidden_size=moe.hidden_dim,
            num_ep_ranks=all2all_manager.world_size,
            num_global_experts=moe.num_experts,
            num_local_experts=moe.num_experts // all2all_manager.world_size,
        )
        handle = all2all_manager.get_handle(all_to_all_args)

        # Note: We may want to use FP8 dispatch just to reduce
        # data movement.
        use_fp8_dispatch = (
            quant_config.quant_dtype == current_platform.fp8_dtype()
            and quant_config.block_shape == DEEPEP_QUANT_BLOCK_SHAPE
        )

        prepare_finalize = DeepEPLLPrepareAndFinalize(
            handle,
            max_tokens_per_rank=moe.max_num_tokens,
            num_dispatchers=all2all_manager.world_size,
            use_fp8_dispatch=use_fp8_dispatch,
            global_to_physical=global_to_physical,
            physical_to_global=physical_to_global,
            local_expert_global_ids=local_expert_global_ids,
        )
    elif moe.use_deepep_v2_kernels:
        assert moe.dp_size == all2all_manager.dp_world_size

        use_fp8_dispatch = (
            quant_config is not None
            and quant_config.quant_dtype == current_platform.fp8_dtype()
            and quant_config.is_block_quantized
        )
        all_to_all_args = dict(
            num_max_tokens_per_rank=moe.max_num_tokens,
            hidden=moe.hidden_dim,
            num_topk=moe.experts_per_token,
            num_experts=moe.num_experts,
            use_fp8_dispatch=use_fp8_dispatch,
        )
        handle = all2all_manager.get_handle(all_to_all_args)
        vllm_config = get_current_vllm_config()
        use_cudagraph = not vllm_config.model_config.enforce_eager

        prepare_finalize = DeepEPV2PrepareAndFinalize(
            buffer=handle,
            num_dispatchers=all2all_manager.world_size,
            dp_size=all2all_manager.dp_world_size,
            rank_expert_offset=all2all_manager.rank * moe.num_local_experts,
            num_experts=moe.num_experts,
            num_topk=moe.experts_per_token,
            use_fp8_dispatch=use_fp8_dispatch,
            use_cudagraph=use_cudagraph,
        )

    elif moe.use_mori_kernels:
        assert quant_config is not None

        # Note: We may want to use FP8 dispatch just to reduce
        # data movement.
        use_fp8_dispatch = (
            quant_config.is_per_act_token or quant_config.is_block_quantized
        )
        if use_fp8_dispatch:
            # For PTPC (per token per channel) quant, scale dim is 1
            # For 1x128 quant, scale dim is hidden_dim // 128
            quant_dtype = quant_config.quant_dtype
            scale_dim = 1 if quant_config.is_per_act_token else moe.hidden_dim // 128
        else:
            # Unquantized dispatch (e.g. AITER with defer_input_quant):
            # dispatch raw BF16/FP16 data, no scales needed.
            quant_dtype = moe.in_dtype
            scale_dim = 0
        all_to_all_args = dict(
            rank=all2all_manager.rank,
            num_ep_ranks=all2all_manager.world_size,
            quant_dtype=quant_dtype,
            token_hidden_size=moe.hidden_dim,
            scale_dim=scale_dim,
            scale_type_size=0 if scale_dim == 0 else torch.float32.itemsize,
            max_num_tokens_per_dp_rank=moe.max_num_tokens,
            input_dtype=moe.in_dtype,
            num_local_experts=moe.num_experts // all2all_manager.world_size,
            num_experts_per_token=moe.experts_per_token,
        )
        handle = all2all_manager.get_handle(all_to_all_args)

        prepare_finalize = MoriPrepareAndFinalize(
            handle,
            max_tokens_per_rank=moe.max_num_tokens,
            num_dispatchers=all2all_manager.world_size,
            use_fp8_dispatch=use_fp8_dispatch,
        )

    elif moe.use_fi_nvl_two_sided_kernels:
        assert quant_config is not None
        prepare_finalize = FlashInferNVLinkTwoSidedPrepareAndFinalize(
            num_dispatchers=all2all_manager.world_size,
        )

    elif moe.use_fi_nvl_one_sided_kernels:
        assert quant_config is not None
        max_num_tokens = (
            get_current_vllm_config().scheduler_config.max_num_batched_tokens
        )
        dispatch_layout = flashinfer_one_sided_dispatch_layout(
            moe.hidden_dim, quant_config
        )
        prepare_finalize = FlashInferNVLinkOneSidedPrepareAndFinalize(
            max_num_tokens=max_num_tokens,
            top_k=moe.experts_per_token,
            num_experts=moe.num_experts,
            hidden_size=moe.hidden_dim,
            num_dispatchers=all2all_manager.world_size,
            x_bytes_per_token=dispatch_layout.x_bytes_per_token,
            x_sf_bytes_per_token=dispatch_layout.x_sf_bytes_per_token,
        )

    elif moe.use_ag_rs_all2all_kernels and allow_new_interface:
        prepare_finalize = make_moe_prepare_and_finalize_naive_dp_ep(
            use_monolithic=use_monolithic,
            is_sequence_parallel=moe.moe_parallel_config.is_sequence_parallel,
            num_dispatchers=all2all_manager.world_size,
        )

    elif moe.use_nixl_ep_kernels:
        assert quant_config is not None
        global_to_physical = physical_to_global = local_expert_global_ids = None
        if routing_tables is not None:
            (
                global_to_physical,
                physical_to_global,
                local_expert_global_ids,
            ) = routing_tables
        all_to_all_args = dict(
            max_num_tokens_per_dp_rank=moe.max_num_tokens,
            token_hidden_size=moe.hidden_dim,
            num_local_experts=moe.num_local_experts,
        )
        handle = all2all_manager.get_handle(all_to_all_args)

        # Note: We may want to use FP8 dispatch just to reduce
        # data movement.
        use_fp8_dispatch = (
            quant_config.quant_dtype == current_platform.fp8_dtype()
            and quant_config.block_shape == NIXL_EP_QUANT_BLOCK_SHAPE
        )

        prepare_finalize = NixlEPPrepareAndFinalize(
            handle,
            max_tokens_per_rank=moe.max_num_tokens,
            num_dispatchers=all2all_manager.max_num_ep_ranks,
            expert_capacity=(moe.num_local_experts * all2all_manager.max_num_ep_ranks),
            use_fp8_dispatch=use_fp8_dispatch,
            global_to_physical=global_to_physical,
            physical_to_global=physical_to_global,
            local_expert_global_ids=local_expert_global_ids,
        )

    return prepare_finalize
