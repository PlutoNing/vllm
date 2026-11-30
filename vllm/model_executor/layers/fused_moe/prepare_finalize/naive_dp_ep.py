# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.distributed import get_ep_group
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
from vllm.utils.flashinfer import nvfp4_block_scale_interleave


""" 
MoE 前向计算中的通用通信实现。和前面的工厂函数不同：这里的 prepare() / finalize() 会在推理时真正执行量化和跨卡通信。
所处层次

Transformer Block
└─ MoE FFN / MLP
   └─ MoERunner / RoutedExperts
      └─ FusedMoEKernel
         ├─ PrepareAndFinalize   ← 本代码
         └─ FusedExperts        ← Expert GEMM 计算
            ↓
         EP Group
            ↓
         AgRsAll2AllManager
            ↓
         NCCL（NVIDIA）/ RCCL（ROCm）
它不是独立神经网络层，没有模型权重，而是 FusedMoEKernel 内部的“通信策略对象”。

"""
""" 
每个 FusedMoE 层创建计算内核时初始化一次：maybe_make_prepare_finalize()
  → make_moe_prepare_and_finalize_naive_dp_ep()
      → Modular 或 Monolithic 实例
选择依据：use_monolithic=True   # Monolithic
use_monolithic=False  # Modular
通常在以下情况使用这个 Naive 实现：
配置了 allgather_reducescatter
没有使用 DeepEP、FlashInfer、MoRI 等专用 All-to-All 后端
专用后端不可用时回退
构造函数本身只保存：
是否使用 Sequence Parallel
通信参与者数量
LoRA 上下文
此时不会发送 Token。

推理时什么时候调用
每次进入一个 Transformer Block 的 MoE FFN 都会调用：
MoE Router
    ↓
prepare()                 ← 真正执行 dispatch
    ↓
本地 Expert GEMM
    ↓
finalize()                ← 真正执行 combine
    ↓
MoE 层输出
==================================================================
Prefill 阶段每批调用，Decode 阶段通常每生成一步都会经过模型中的每个 MoE 层。

Modular 的输入输出
假设：
M：当前卡 Token 数
H：hidden size
K：Top-K 数量
M_all：所有 EP 卡 Token 总数
==================================================================
prepare() 输入
a1             [M, H]    当前卡 hidden states
topk_weights   [M, K]    路由权重
topk_ids       [M, K]    Expert 编号
quant_config             量化配置

prepare() 做什么
必要时把路由权重乘到输入上，仅支持 topk=1
对输入激活进行 FP8/NVFP4 等量化
准备动态量化 scale
如果使用 LoRA，携带每个 Token 的 LoRA ID

调用：get_ep_group().dispatch(...)
底层通常执行变长 all_gatherv，让每张卡获得所有需要处理的 Token 和路由信息。

返回：
a1q               [M_all, H]    分发后的量化输入
a1q_scale                       分发后的量化 scale
None                            无 ExpertTokensMetadata
topk_ids           [M_all, K]
topk_weights       [M_all, K]
之后，每张卡只计算自己持有的本地 Experts。

===================================================================
finalize() 输入
fused_expert_output [M_all, K, H]
topk_weights         [M_all, K]
topk_ids             [M_all, K]
output                [M, H]

它先执行：Top-K Expert 输出 × 路由权重
→ 对 Top-K 维度求和
→ 得到 [M_all, H]
然后调用：
get_ep_group().combine(...)
底层通常执行 reduce_scatterv：

汇总各卡 Expert 对同一 Token 的贡献
把结果切回 Token 原来所在的卡
最终写入 output [M, H]
======================================================================
Monolithic 的输入输出
prepare() 输入
a1              [M, H]
router_logits   [M, 全局 Expert 数]
它量化并跨卡收集：


a1q             [M_all, H]
a1q_scale
router_logits   [M_all, E]
随后整体式 Expert 内核内部完成：


Top-K 路由 + Expert GEMM + 路由权重合并
所以它的 finalize() 不再处理 Top-K，只调用 combine() 把结果归还原卡。

直观例子
两张卡：


GPU0：100 个 Token，持有 Expert 0~3
GPU1： 80 个 Token，持有 Expert 4~7
prepare() 后，两张卡都获得 180 个 Token 的输入和路由信息：


GPU0 计算其中发给 Expert 0~3 的部分
GPU1 计算其中发给 Expert 4~7 的部分
finalize() 后：


GPU0 收回原来的 100 个 Token 结果
GPU1 收回原来的  80 个 Token 结果
因此它叫 “Naive”：实现通用、兼容性好，但会复制较多 Token，通信量通常高于 DeepEP/MoRI 等定向 All-to-All 实现。NVIDIA 通常走 NCCL，ROCm 通常走 RCCL；如果选择 DeepEP 或 MoRI，就会改用其他 PrepareAndFinalize 子类。
"""
def _quantize_and_setup_dispatch(
    a1: torch.Tensor,
    quant_config: FusedMoEQuantConfig,
    defer_input_quant: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor] | None, torch.Tensor | None]:
    # Defer input quantization to the MoE kernel.
    if defer_input_quant:
        a1q = a1
        a1q_scale = None
    else:
        input_sf = (
            quant_config.a1_gscale
            if quant_config.use_nvfp4_w4a4
            else quant_config.a1_scale
        )

        # NOTE: swizzling pads the scales to multiple of 128
        # which makes the scales tensor different shape than
        # the hidden states, breaking the A2A kernel. So, we
        # delay the swizzling until after the A2A.
        a1q, a1q_scale = moe_kernel_quantize_input(
            a1,
            input_sf,
            quant_dtype=quant_config.quant_dtype,
            per_act_token_quant=quant_config.per_act_token_quant,
            block_shape=quant_config.block_shape,
            is_scale_swizzled=False,
            mx_alignment=quant_config.mx_alignment,
        )

    # Skip gathering scales if we have static quantization
    # (the scale is a scalar, replicated on all ranks) or
    # if quantization is deferred.
    skip_gather_scales = a1q_scale is None or a1q_scale.ndim == 0
    scales = None if skip_gather_scales else [a1q_scale]

    return a1q, scales, a1q_scale


def _unwrap_scale_and_prepare_for_moe(
    scales: list[torch.Tensor] | None,
    quant_config: FusedMoEQuantConfig,
) -> torch.Tensor:
    assert scales is not None and len(scales) == 1
    a1q_scale = scales[0]
    # Apply swizzling after a2a if the MoE kernel needs it.
    if quant_config.quant_dtype == "nvfp4" and quant_config.is_scale_swizzled:
        assert a1q_scale is not None
        if a1q_scale.element_size() == 1:
            a1q_scale = a1q_scale.view(torch.uint8)
        a1q_scale = nvfp4_block_scale_interleave(a1q_scale)

    return a1q_scale


""" 
MoEPrepareAndFinalizeNaiveDPEPModular
普通模块化 MoE：


Router 已经在外面算完 Top-K
→ prepare(topk_ids, topk_weights)
→ Expert 计算
→ finalize()
输入的是已经计算好的：

topk_ids：每个 Token 选择了哪些 Expert
topk_weights：各 Expert 对应的路由权重
"""
class MoEPrepareAndFinalizeNaiveDPEPModular(mk.FusedMoEPrepareAndFinalizeModular):
    """
    Naive Prepare/Finalize for Dp/Ep case for Modular Kernels.

    Uses Torch AR/RS or AR for dispatch/combine operations, applied
    to the topk weights and ids.
    """

    def __init__(
        self,
        is_sequence_parallel: bool = False,
        num_dispatchers: int = 1,
    ) -> None:
        super().__init__()
        self.is_sequence_parallel = is_sequence_parallel
        self._num_dispatchers = num_dispatchers
        # Set by FusedMoEWithLoRA.set_mapping() when LoRA is active. When
        # present, prepare() dispatches the per-token LoRA mapping alongside
        # hidden_states and writes the gathered result back to the context so
        # experts can use the per-rank-local mapping.
        self._lora_context = None

    def set_lora_context(self, ctx) -> None:
        self._lora_context = ctx

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def max_num_tokens_per_rank(self) -> int | None:
        return None

    def topk_indices_dtype(self) -> torch.dtype | None:
        return None

    def num_dispatchers(self) -> int:
        return self._num_dispatchers

    def output_is_reduced(self) -> bool:
        return False

    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> mk.PrepareResultType:
        """Quantize and Dispatch Topk Weights and Topk Ids."""

        if apply_router_weight_on_input:
            topk = topk_ids.size(1)
            assert topk == 1, (
                "apply_router_weight_on_input is only implemented for topk=1"
            )
            a1 = a1 * topk_weights.to(a1.dtype)

        a1q, scales, a1q_scale_orig = _quantize_and_setup_dispatch(
            a1, quant_config, defer_input_quant
        )

        # When LoRA is active, dispatch the per-token LoRA id along with
        # hidden_states so every rank receives the correct mapping for the
        # tokens it ends up processing. The punica_wrapper stores indices as
        # int64 but the moe_lora_align_block_size kernel expects int32, so
        # pull the pre-cast view from token_mapping_meta.
        lora_ctx = self._lora_context
        local_token_lora_mapping = None
        if lora_ctx is not None:
            local_token_lora_mapping = (
                lora_ctx.punica_wrapper.token_mapping_meta.token_lora_mapping[
                    : a1.shape[0]
                ]
            )

        extra_tensors: list[torch.Tensor] | None = None
        if scales is not None:
            extra_tensors = list(scales)
        if local_token_lora_mapping is not None:
            if extra_tensors is None:
                extra_tensors = []
            extra_tensors.append(local_token_lora_mapping)

        # 通过 EP 组协调器调用 device_communicator.dispatch -> AgRsAll2AllManager.dispatch：
        # 将当前卡量化后的激活 a1q、门控权重 topk_weights、专家索引 topk_ids 以及附加的动态量化 
        # scale / LoRA 映射列表一并做变长 all_gatherv。
        res = get_ep_group().dispatch(
            a1q,
            topk_weights,
            topk_ids,
            is_sequence_parallel=self.is_sequence_parallel,
            extra_tensors=extra_tensors,
        )

        if extra_tensors is None:
            assert len(res) == 3
            a1q, topk_weights, topk_ids = res
            a1q_scale = a1q_scale_orig
        else:
            assert len(res) == 4
            a1q, topk_weights, topk_ids, gathered_extras = res
            gathered_extras = list(gathered_extras)
            if local_token_lora_mapping is not None:
                dispatched_lora_mapping = gathered_extras.pop()
                assert lora_ctx is not None
                lora_ctx.local_token_lora_mapping = dispatched_lora_mapping
            if scales is not None:
                a1q_scale = _unwrap_scale_and_prepare_for_moe(
                    gathered_extras, quant_config
                )
            else:
                a1q_scale = a1q_scale_orig

        return a1q, a1q_scale, None, topk_ids, topk_weights

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        if isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate):
            weight_and_reduce_impl = TopKWeightAndReduceContiguous()

        out = weight_and_reduce_impl.apply(
            output=None,
            fused_expert_output=fused_expert_output,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )

        # 本地专家计算并按路由权重加权规约后，调用 get_ep_group().combine -> AgRsAll2AllManager.combine 
        # 执行变长 reduce_scatterv，
        # 将各卡对同一 token 的专家贡献跨卡相加并切回当前卡对应的行区间，拷贝写入最终输出张量 output。
        output.copy_(
            get_ep_group().combine(out, is_sequence_parallel=self.is_sequence_parallel)
        )


""" 
MoEPrepareAndFinalizeNaiveDPEPMonolithic
整体式 MoE：


prepare(router_logits)
→ 单个融合内核内部计算 Top-K + Expert
→ finalize()
输入的是完整 router_logits，Top-K 在 Expert 融合内核内部计算。
"""
class MoEPrepareAndFinalizeNaiveDPEPMonolithic(mk.FusedMoEPrepareAndFinalizeMonolithic):
    """
    Naive Prepare/Finalize for Dp/Ep case for Modular Kernels.

    Uses Torch AR/RS or AR for dispatch/combine operations, applied
    to the router logits (the MoE kernel runs the router internally).
    """

    def __init__(
        self,
        is_sequence_parallel: bool = False,
        num_dispatchers: int = 1,
    ) -> None:
        super().__init__()
        self.is_sequence_parallel = is_sequence_parallel
        self._num_dispatchers = num_dispatchers

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def max_num_tokens_per_rank(self) -> int | None:
        return None

    def topk_indices_dtype(self) -> torch.dtype | None:
        return None

    def num_dispatchers(self) -> int:
        return self._num_dispatchers

    def output_is_reduced(self) -> bool:
        return False

    def prepare(
        self,
        a1: torch.Tensor,
        router_logits: torch.Tensor,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> mk.PrepareMonolithicResultType:
        """Quantize and Dispatch Router Logits."""

        a1q, scales, a1q_scale_orig = _quantize_and_setup_dispatch(
            a1, quant_config, defer_input_quant
        )

        # 整体式（Monolithic）MoE 算子在核函数内部自行计算 Top-K 门控，因此这里调用 dispatch_router_logits 
        # -> AgRsAll2AllManager.dispatch_router_logits，
        # 直接跨卡收集未经过 Top-K 筛选的原始 router_logits、量化激活 a1q 及可选缩放因子 scales。
        res = get_ep_group().dispatch_router_logits(
            a1q,
            router_logits,
            is_sequence_parallel=self.is_sequence_parallel,
            extra_tensors=scales,
        )

        if scales is None:
            assert len(res) == 2
            a1q, router_logits = res
            a1q_scale = a1q_scale_orig
        else:
            assert len(res) == 3
            a1q, router_logits, scales = res
            a1q_scale = _unwrap_scale_and_prepare_for_moe(scales, quant_config)

        return a1q, a1q_scale, router_logits

    def finalize(
        self,
        fused_expert_output: torch.Tensor,
    ) -> torch.Tensor:
        out = get_ep_group().combine(
            fused_expert_output, is_sequence_parallel=self.is_sequence_parallel
        )
        return out


def make_moe_prepare_and_finalize_naive_dp_ep(
    use_monolithic: bool,
    is_sequence_parallel: bool = False,
    num_dispatchers: int = 1,
) -> MoEPrepareAndFinalizeNaiveDPEPModular | MoEPrepareAndFinalizeNaiveDPEPMonolithic:
    return (
        MoEPrepareAndFinalizeNaiveDPEPMonolithic(
            is_sequence_parallel=is_sequence_parallel,
            num_dispatchers=num_dispatchers,
        )
        if use_monolithic
        else MoEPrepareAndFinalizeNaiveDPEPModular(
            is_sequence_parallel=is_sequence_parallel,
            num_dispatchers=num_dispatchers,
        )
    )
