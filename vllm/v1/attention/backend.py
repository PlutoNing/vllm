# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Protocol, TypeVar

import numpy as np
import torch

from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic64Sym,
    kFp8Dynamic128Sym,
    kFp8StaticTensorSym,
    kNvfp4Dynamic,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.cache import CacheDType
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheLayout,
        KVCacheSpec,
        KVQuantMode,
    )

from vllm.v1.kv_cache_interface import KVCacheLayout, get_kv_quant_mode

""" Attention 后端都是“通用”的吗？——分三层看

接口层是通用的：所有后端都遵守 vllm/v1/attention/backend.py 的统一协议，对 EngineCore 的调度器和分页块分配器
屏蔽硬件差异。
硬件层不通用（除 Triton 外）：大多数极致性能后端强绑定特定硬件甚至特定代际（如 FLASH_ATTN_MLA 仅限 SM90，AMX_MLA 
仅限支持 AMX 的 x86 CPU）。唯一跨 NVIDIA CUDA 与 AMD ROCm 较通用的是纯 OpenAI Triton 编写的 TRITON_ATTN 和 
TRITON_MLA，它们常作为高优先后端不支持某特性时的通用高性能兜底（Fallback）。
特性支持矩阵不通用（支持自动顺位降级 & 同模型多后端）：每个后端通过 AttentionBackend.validate_configuration() 
声明自己支持的 head_size、dtype、kv_cache_dtype、block_size、sliding_window、sink 等。如果第一优先级后端不
支持当前模型的某个超参，选择器会自动顺位降级到下一个合法后端；甚至在**混合模型（Hybrid Model）**中，全注意力层、
滑动窗口层、Mamba 层在同一次推理里可以各自绑定不同的后端。 """

""" 核心抽象概念与接口在哪？（vllm/v1/attention/backend.py）
所有后端的统一接口定义在 vllm/v1/attention/backend.py，每个后端由职责正交的 “四件套” 组成：

AttentionBackend（静态描述符与工厂类） 不实例化。负责声明支持的 dtype / head_size / kernel_block_size / 物理
内存布局 supported_kv_cache_layouts()，提供准入校验 validate_configuration()，并通过 get_impl_cls() 和 
get_builder_cls() 返回下面两个核心类。
AttentionImpl / MLAAttentionImpl（算子执行层，每层 1 个实例 layer.impl）
标准注意力继承 AttentionImpl：大多数 V1 后端设 forward_includes_kv_cache_update = False，将写缓存
（do_kv_cache_update）与算注意力（forward）拆成两步，方便编译期融合 RoPE + KV Cache Update。
DeepSeek 类模型继承 MLAAttentionImpl：拆分为 forward_mha()（Prefill 阶段将潜在向量上投影还原为多头 MHA）和 
forward_mqa()（Decode 阶段利用矩阵吸收 Weight Absorption 直接在压缩的潜在 KV Cache 上做单头 MQA，极大降低
显存带宽）。
CommonAttentionMetadata 与 AttentionMetadata（步级元数据包）
V1 核心机制（Unified Ragged Batch）：vLLM V1 默认开启 Chunked Prefill，不再把 Prefill 和 Decode 硬拆成两次
迭代，而是将当前步所有请求的新 token 拼成一维变长张量 [num_actual_tokens, ...]，用 CommonAttentionMetadata 
中的前缀和 query_start_loc（即 cu_seqlens_q）、总上下文长度 seq_lens、物理块表 block_table_tensor 和写槽位 
slot_mapping 描述边界。
AttentionMetadataBuilder（元数据构建器，每个 AttentionGroup 1 个常驻实例） 负责在每个推理 Step 前将 
CommonAttentionMetadata 加工成后端专属的 AttentionMetadata，并声明两个影响全局引擎行为的关键属性：
_cudagraph_support（AttentionCGSupport）：决定该后端能否把 Attention 算子一起录进 Full CUDA Graph（如 FA3、
TRITON_ATTN 为 ALWAYS），还是只能在 Attention 处断图走 Piecewise CUDA Graph。
reorder_batch_threshold：引出后端的两大执行流派——
Unified 流派（reorder_batch_threshold = None）：如 FLASH_ATTN (FA2/FA3)、TRITON_ATTN、CPU_ATTN、
ROCM_AITER_UNIFIED_ATTN，单个统一内核直接算完乱序混合的 Prefill + Decode。
Split-Batch 流派（reorder_batch_threshold = 1 等）：如 FLASHINFER、ROCM_AITER_FA、所有 MLA 后端。要求 
Runner 先调用 backends/utils.py:reorder_batch_to_split_decodes_and_prefills() 把输入请求原地重排成 
[Decode | Short Extend | Long Extend | Pure Prefill]，从而在 forward() 中零拷贝切片分别调用专属 Decode 
Kernel 与 Prefill Kernel。
 """
# ============================================================================
# 【架构总览：vLLM V1 Attention 后端核心抽象接口 (backend.py)】
#
# 本文件定义了 vLLM V1 引擎中所有 Attention 后端必须遵守的“四件套”统一协议：
#   1. AttentionBackend        : 后端“静态描述符 & 工厂类”（声明支持哪些 dtype/head_size/
#                                block_size/特性，负责校验配置并返回 Impl 和 Builder 类）。
#   2. AttentionMetadata       : 单次推理 Step 构建出的后端专属元数据包（供算子消费）。
#      (配套 CommonAttentionMetadata: ModelRunner 每步生成的全模型共享基础元数据)
#   3. AttentionMetadataBuilder: 元数据构建器（在 Worker 初始化时每个 AttentionGroup 实例化
#                                一个；每步推理在 CPU/GPU 侧把 CommonAttentionMetadata 加工成
#                                后端专属的 AttentionMetadata，如切分 prefill/decode、plan 等）。
#   4. AttentionImplBase       : 真正的算子执行层基类，派生出两条主干：
#      - AttentionImpl         : 标准 MHA/GQA/MQA 注意力实现（核心接口: forward + do_kv_cache_update）
#      - MLAAttentionImpl      : DeepSeek MLA 多头潜在注意力实现（核心接口: forward_mha 处理
#                                Prefill + forward_mqa 处理权重吸收后的 Decode）
#
# 上下游调用层次：
#   - 模型构造期: Attention.__init__ -> selector.get_attn_backend() -> Platform.get_attn_backend_cls()
#                 -> Backend.validate_configuration() -> Backend.get_impl_cls()() 实例化 Impl
#   - 引擎启动期: EngineCore._initialize_kv_caches -> 收集 KVCacheSpec & 决议 KVCacheLayout
#                 -> GPUModelRunner.initialize_kv_cache -> Backend.get_builder_cls()() 实例化 Builder
#   - 每步推理期: ModelRunner._prepare_inputs -> Builder.build(CommonAttentionMetadata) -> 存入 ForwardContext
#                 -> 模型前向调用自定义算子 unified_kv_cache_update & unified_attention_with_output
#                 -> 从 ForwardContext 取出 Metadata -> 调用 Impl.do_kv_cache_update() & Impl.forward()
# ============================================================================


class AttentionType(str, Enum):
    """
    注意力计算类型枚举（继承 str 以兼容 torch.compile 图捕获）。
    决定 KV Cache 是否需要分配、因果掩码如何应用以及 Q/K/V 来源：
    - DECODER         : 自回归解码器自注意力（LLM 最主流路径，使用分页 Paged KV Cache）。
    - ENCODER         : Encoder-Decoder 模型中的 Encoder 自注意力（无自回归 KV Cache）。
    - ENCODER_ONLY    : 纯编码器模型（如 BERT/ViT/Embedding）的双向注意力（仅 Prefill，无持久化 KV Cache）。
    - ENCODER_DECODER : Cross-Attention 交叉注意力（Q 来自 Decoder，K/V 来自 Encoder 缓存）。
    """

    DECODER = "decoder"
    """Decoder attention between previous layer Q/K/V."""
    ENCODER = "encoder"
    """Encoder attention between previous layer Q/K/V for encoder-decoder."""
    ENCODER_ONLY = "encoder_only"
    """Encoder attention between previous layer Q/K/V."""
    ENCODER_DECODER = "encoder_decoder"
    """Attention between dec. Q and enc. K/V for encoder-decoder."""


class MultipleOf:
    base: int

    def __init__(self, base: int):
        self.base = base


""" AttentionBackend（静态描述符与工厂类） 不实例化。负责声明支持的 dtype / head_size / 
kernel_block_size / 物理内存布局 supported_kv_cache_layouts()，提供准入校验 
validate_configuration()，并通过 get_impl_cls() 和 get_builder_cls() 返回下面两个核心类。
AttentionImpl / MLAAttentionImpl（算子执行层，每层 1 个实例 layer.impl）
CommonAttentionMetadata 与 AttentionMetadata（步级元数据包）

"""
class AttentionBackend(ABC):
    """Attention 后端的抽象基类（静态描述符 + 类工厂，本身不被实例化）。

    核心职责：
    1. 【能力声明】：声明支持的激活 dtype (`supported_dtypes`)、KV Cache 量化类型
       (`supported_kv_cache_dtypes`)、head_size、物理块大小 (`get_supported_kernel_block_sizes`)、
       内存布局偏好 (`supported_kv_cache_layouts`) 以及高级特性（MLA/Sink/滑动窗口/DCP/PCP 等）。
    2. 【准入校验】：`validate_configuration()` 在平台动态选后端时被逐一调用，不满足则返回
       原因列表，供 `CudaPlatform` / `RocmPlatform` 自动顺位降级（Fallback）到下一个候选后端。
    3. 【组件工厂】：通过 `get_impl_cls()` 和 `get_builder_cls()` 绑定对应的算子实现类与元数据构建器类。
    """

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list["CacheDType"]] = [
        "auto",
        "float16",
        "bfloat16",
    ]

    # 标记 impl.forward() 内部是否已经顺带完成了 KV Cache 写入：
    # - True : forward() 内部自己写 KV Cache（例如部分 MLA / Mamba / 融合路径）。
    # - False: 绝大多数 V1 标准后端（FlashAttn / FlashInfer / Triton / ROCm / CPU_ATTN）设为 False，
    #          此时上层 Attention.forward() 会先单独调用 `unified_kv_cache_update` (-> impl.do_kv_cache_update)，
    #          再调用 `unified_attention_with_output` (-> impl.forward)，便于图优化pass融合 RoPE+Cache 写入。
    # Does attention's forward() include kv cache update?
    forward_includes_kv_cache_update: bool = True

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        return [MultipleOf(1)]

    @staticmethod
    @abstractmethod
    def get_name() -> str:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_impl_cls() -> type["AttentionImplBase"]:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_builder_cls():  # -> Type["AttentionMetadataBuilder"]:
        raise NotImplementedError

    @classmethod
    def full_cls_name(cls) -> tuple[str, str]:
        return (cls.__module__, cls.__qualname__)

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return []

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        supported_head_sizes = cls.get_supported_head_sizes()
        return (not supported_head_sizes) or head_size in supported_head_sizes

    @classmethod
    def supports_dtype(cls, dtype: torch.dtype) -> bool:
        return dtype in cls.supported_dtypes

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: "CacheDType | None") -> bool:
        if kv_cache_dtype is None:
            return True
        return (not cls.supported_kv_cache_dtypes) or (
            kv_cache_dtype in cls.supported_kv_cache_dtypes
        )

    @classmethod
    def supports_block_size(cls, block_size: int | None) -> bool:
        if block_size is None:
            return True

        supported_kernel_block_sizes = cls.get_supported_kernel_block_sizes()
        if not supported_kernel_block_sizes:
            return True

        for supported_size in supported_kernel_block_sizes:
            if isinstance(supported_size, MultipleOf):
                supported_size = supported_size.base
            # With hybrid_blocks feature, the framework-level block size
            # only needs to be a multiple of the kernel's requirement,
            # even if the kernel requires a fixed block_size.
            if block_size % supported_size == 0:
                return True
        return False

    @classmethod
    def customize_spec(cls, spec: "AttentionSpec") -> "AttentionSpec":
        """Adjust the layer's KV cache spec for this backend's kernels. Used when the
        kernels want KV packed in a specific way.

        NOTE: temporary compatibility API. Today the Attention layer builds the spec
        from the model config and the backend only gets to adjust it post-hoc; the end
        state is for the backend to build and return the spec directly, at which point
        this hook goes away.

        (see: https://github.com/vllm-project/vllm/issues/42449)
        """
        return spec

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        supported_sizes = cls.get_supported_kernel_block_sizes()
        if not supported_sizes:
            return default_block_size

        if cls.supports_block_size(default_block_size):
            return default_block_size

        return min(s.base if isinstance(s, MultipleOf) else s for s in supported_sizes)

    @classmethod
    def is_mla(cls) -> bool:
        return False

    @classmethod
    def supports_sink(cls) -> bool:
        return False

    @classmethod
    def supports_alibi_sqrt(cls) -> bool:
        return False

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return False

    @classmethod
    def is_sparse(cls) -> bool:
        return False

    @classmethod
    def supports_per_head_quant_scales(cls) -> bool:
        return False

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return False

    @classmethod
    def supports_rswa(cls) -> bool:
        return False

    @classmethod
    def supports_non_causal(cls) -> bool:
        """Check if backend supports non-causal (bidirectional) attention
        for decoder models.

        Unlike ENCODER_ONLY attention type which implies a different
        execution model, this refers to non-causal attention within the
        standard paged-KV-cache decoder path.
        """
        return False

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return False

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return True

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        """Whether this backend can run a batch whose device query_start_loc disagrees
        with the CPU one; backends that plan off the CPU query lengths must opt out.

        Currently only verification requests are affected: adaptive verification trims
        their drafts on device. On the CPU the draft budget is evenly distributed across
        requests, so the total draft budget, the decode/prefill split point and the CPU
        prefill query lengths all stay correct.

        SSM backends opt out: their recurrent-state planning is built from the CPU
        per-request boundaries, which the trimmed batch no longer matches.
        """
        return not cls.is_ssm()

    @classmethod
    def supports_pcp(cls) -> bool:
        try:
            return cls.get_impl_cls().supports_pcp
        except NotImplementedError:
            return False

    @classmethod
    def supports_dcp(cls) -> bool:
        try:
            return cls.get_impl_cls().supports_dcp
        except NotImplementedError:
            return False

    @classmethod
    def supports_non_causal_dcp(cls) -> bool:
        builder_cls = cls.get_builder_cls()
        return bool(getattr(builder_cls, "supports_non_causal_multi_token_dcp", False))

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        """Check if backend supports a given attention type.

        By default, only supports decoder attention.
        Backends should override this to support other attention types.
        """
        return attn_type == AttentionType.DECODER

    @classmethod
    def supports_compute_capability(cls, capability: "DeviceCapability") -> bool:
        return True

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: "CacheDType | None",
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: "DeviceCapability",
    ) -> str | None:
        return None

    @classmethod
    def validate_configuration(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: "CacheDType | None",
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        use_per_head_quant_scales: bool,
        device_capability: "DeviceCapability",
        attn_type: str,
        has_sliding_window: bool = False,
        use_non_causal: bool = False,
        use_batch_invariant: bool = False,
        use_kv_connector: bool = False,
        use_pcp: bool = False,
        use_adaptive_verification: bool = False,
        use_dcp: bool = False,
        use_rswa: bool = False,
    ) -> list[str]:
        invalid_reasons = []
        if not cls.supports_head_size(head_size):
            invalid_reasons.append("head_size not supported")
        if not cls.supports_dtype(dtype):
            invalid_reasons.append("dtype not supported")
        if not cls.supports_kv_cache_dtype(kv_cache_dtype):
            invalid_reasons.append("kv_cache_dtype not supported")
        if not cls.supports_block_size(block_size):
            invalid_reasons.append("block_size not supported")
        if use_mm_prefix and not cls.supports_mm_prefix():
            invalid_reasons.append(
                "partial multimodal token full attention not supported"
            )
        if use_mla != cls.is_mla():
            if use_mla:
                invalid_reasons.append("MLA not supported")
            else:
                invalid_reasons.append("non-MLA not supported")
        if has_sink and not cls.supports_sink():
            invalid_reasons.append("attention sinks not supported")
        if use_sparse != cls.is_sparse():
            if use_sparse:
                invalid_reasons.append("sparse not supported")
            else:
                invalid_reasons.append("non-sparse not supported")
        if use_per_head_quant_scales and not cls.supports_per_head_quant_scales():
            invalid_reasons.append("per-head quant scales not supported")
        if not cls.supports_compute_capability(device_capability):
            invalid_reasons.append("compute capability not supported")
        if not cls.supports_attn_type(attn_type):
            invalid_reasons.append(f"attention type {attn_type} not supported")
        if has_sliding_window and not cls.supports_sliding_window():
            invalid_reasons.append("sliding window not supported")
        if use_rswa and not cls.supports_rswa():
            invalid_reasons.append("R-SWA not supported")
        if use_non_causal and not cls.supports_non_causal():
            invalid_reasons.append("non-causal attention not supported")
        if use_mla and use_non_causal and use_dcp and not cls.supports_non_causal_dcp():
            invalid_reasons.append("non-causal MLA attention with DCP not supported")
        if use_batch_invariant and not cls.supports_batch_invariance():
            invalid_reasons.append("batch invariance not supported")
        if use_kv_connector and not cls.supports_kv_connector():
            invalid_reasons.append("KV connector not supported")
        if use_pcp and not cls.supports_pcp():
            invalid_reasons.append("PCP not supported")
        if use_dcp and not cls.supports_dcp():
            invalid_reasons.append("DCP not supported")
        if (
            use_adaptive_verification
            and not cls.supports_device_cpu_query_lens_mismatch()
        ):
            invalid_reasons.append(
                "device-cpu query lens mismatch not supported, "
                "this is needed for adaptive verification"
            )
        combination_reason = cls.supports_combination(
            head_size,
            dtype,
            kv_cache_dtype,
            block_size,
            use_mla,
            has_sink,
            use_sparse,
            use_mm_prefix,
            device_capability,
        )
        if combination_reason is not None:
            invalid_reasons.append(combination_reason)
        return invalid_reasons

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...] | None:
        """Layouts this backend's kernels can consume, most preferred first, or
        None when the kernels consume any layout and express no preference."""
        return None

    @classmethod
    def is_ssm(cls) -> bool:
        return False


class AttentionMetadata:
    pass


T = TypeVar("T", bound=AttentionMetadata)


""" V1 核心机制（Unified Ragged Batch）：vLLM V1 默认开启 Chunked Prefill，不再把 
Prefill 和 Decode 硬拆成两次迭代，而是将当前步所有请求的新 token 拼成一维变长张量 
[num_actual_tokens, ...]，用 CommonAttentionMetadata 中的前缀和 query_start_loc
（即 cu_seqlens_q）、总上下文长度 seq_lens、物理块表 block_table_tensor 和写槽位 
slot_mapping 描述边界。 """
@dataclass
class CommonAttentionMetadata:
    """
    【全模型共享的 Batch 级基础注意力元数据】
    每个推理 Step 开始时，由 Worker 的 ModelRunner（如 `GPUModelRunner._prepare_inputs` 或
    `vllm/v1/worker/gpu/attn_utils.py:build_attn_metadata`）根据 Scheduler 下发的调度结果构造。
    随后传递给各个 `AttentionGroup` 的 `AttentionMetadataBuilder.build()`，加工成各后端专属的 Metadata。

    核心张量语义说明（理解 vLLM V1 Continuous Batching / Chunked Prefill 的关键）：
    - V1 引擎不再在调度层强行把 Prefill step 和 Decode step 分成两次独立前向，而是将所有请求本次被调度的
      新 token 拍平拼接成一维 `[num_actual_tokens, ...]`（即 Ragged / Varlen Tensor）：
      * `query_start_loc` / `query_start_loc_cpu`: shape `(batch_size + 1,)`，前缀和数组（即 FlashAttn 中的 `cu_seqlens_q`）。
        第 `i` 个请求在本次 step 中的新 query token 区间为 `[query_start_loc[i], query_start_loc[i+1])`，
        长度 `query_len = query_start_loc[i+1] - query_start_loc[i]`（纯 Decode 请求 `query_len == 1`）。
      * `seq_lens`: shape `(batch_size,)`，第 `i` 个请求包含本次新 token 在内的**总有效上下文长度**
        （历史已缓存 context_len + 本次新 query_len）。
      * `block_table_tensor`: shape `(batch_size, max_blocks_per_req)`，每个请求对应的逻辑块 -> 物理块 ID 映射表。
      * `slot_mapping`: shape `(num_actual_tokens,)`，本次每个新 token 应当写入物理 KV Cache 的一维槽位下标
        （`physical_block_id * block_size + block_offset`，Padding token 为 `-1`）。
    - 许多字段同时维护 GPU Tensor 和 CPU Tensor 副本，是为了避免在 MetadataBuilder.build() 期间触发
      昂贵的 GPU->CPU 同步拷贝（`cudaStreamSynchronize`）。
    """

    query_start_loc: torch.Tensor
    query_start_loc_cpu: torch.Tensor
    """(batch_size + 1,), the start location of each request in query Tensor"""

    seq_lens: torch.Tensor
    """(batch_size,), the number of computed tokens for each request"""

    num_reqs: int
    """Number of requests"""
    # TODO(lucas): rename to num_tokens since it may be padded and this is misleading
    num_actual_tokens: int
    """Total number of tokens in batch"""
    max_query_len: int
    """Longest query in batch"""
    max_seq_len: int
    """Longest context length (may be an upper bound)"""

    block_table_tensor: torch.Tensor
    slot_mapping: torch.Tensor

    causal: bool | torch.Tensor = True

    # Needed by FastPrefillAttentionBuilder
    logits_indices_padded: torch.Tensor | None = None
    num_logits_indices: int | None = None
    max_logits_per_req: int | None = None

    # Needed by CrossAttentionBuilder
    encoder_seq_lens: torch.Tensor | None = None
    encoder_seq_lens_cpu: np.ndarray | None = None

    dcp_local_seq_lens: torch.Tensor | None = None
    """Sequence lengths of the local rank in decode context parallelism world"""

    dcp_local_seq_lens_cpu_upper_bound: torch.Tensor | None = None
    """(batch_size,) CPU upper bound on dcp_local_seq_lens. Under PCP+DCP it
    holds, on every row, the largest shard any DCP rank has of the row's
    whole request, identical on every PCP rank, so the sparse backends pad
    their KV gather to it."""

    positions: torch.Tensor | None = None
    """(num_actual_tokens,) token positions.  Optional; set when the caller
    has positions available so that builders can pre-compute position-dependent
    sparse metadata for DeepSeek V4 C128A layers."""

    is_prefilling: torch.Tensor | None = None
    """(batch_size,) bool tensor: True if request is still in prefill phase
    (num_computed_tokens < num_prompt_tokens). Used by some backends to
    distinguish actual decodes from short extends."""

    seq_lens_cpu_upper_bound: torch.Tensor | None = None
    """(batch_size,) CPU upper bound on seq_lens. Precise for prefill rows
    and for all rows outside async spec decode; optimistic for async-spec
    decode rows (assumes every draft was accepted). Not safe for kernels
    that need exact per-row context lengths on decode rows."""

    req_idx: np.ndarray | None = None
    """(batch_size,) index of each row's request in the runner's request
    table. Rows of one request are adjacent, so equal neighbours are PCP
    chunks sharing one KV context."""

    mm_req_doc_ranges: dict[int, list[tuple[int, int]]] | None = None
    """PrefixLM bidirectional ranges for multimodal tokens. Maps
    request index to list of (start, end) token position ranges
    where bidirectional attention should apply. None for text-only
    batches or non-PrefixLM models. A request's ranges must not overlap."""

    rswa_prefix_lens: torch.Tensor | None = None
    """(batch_size,) per-request prefix length (prompt/image token count) for
    Reference Sliding Window Attention (R-SWA). Tokens with logical index below
    this stay globally visible; later (generated) tokens additionally see a
    fixed sliding window. None disables R-SWA. The attention backend copies this
    into its own persistent buffer and reads ``rswa_window`` from model config."""

    replayssm_decode_base_cpu: torch.Tensor | None = None
    """(batch_size,) CPU ring origin for Mamba2 ReplaySSM decode: num_computed
    at the current decode run's last full-state write. write_pos counts from
    here, so a preemption-resumed request re-anchors past the prompt boundary."""

    _num_computed_tokens_cache: torch.Tensor | None = None
    _token_to_req_indices_cache: torch.Tensor | None = None

    def batch_size(self) -> int:
        return self.seq_lens.shape[0]

    def naive_query_lens(self) -> torch.Tensor:
        """Naive because it assumes that query ends where the next query starts."""
        return self.query_start_loc[1:] - self.query_start_loc[:-1]

    def replace(self, **kwargs) -> "CommonAttentionMetadata":
        return replace(self, **kwargs)

    def compute_num_computed_tokens(self) -> torch.Tensor:
        """Compute num_computed_tokens on device (seq_lens - query_lens)."""
        if self._num_computed_tokens_cache is None:
            query_lens = self.query_start_loc[1:] - self.query_start_loc[:-1]
            self._num_computed_tokens_cache = self.seq_lens - query_lens
        return self._num_computed_tokens_cache

    def token_to_req_indices(self, buffer: torch.Tensor) -> torch.Tensor:
        """Build or reuse the per-token request index mapping."""
        num_tokens = self.num_actual_tokens
        if self._token_to_req_indices_cache is not None:
            assert self._token_to_req_indices_cache.device == buffer.device
            assert self._token_to_req_indices_cache.dtype == torch.int32
            assert self._token_to_req_indices_cache.shape[0] >= num_tokens
            return self._token_to_req_indices_cache[:num_tokens]

        # Built from the device query_start_loc: adaptive verification decides the
        # per-request draft split on device, so the CPU copy carries the right total
        # but not the right per-request boundaries. Padding requests have a query
        # length of zero and are skipped by the device boundary search.
        num_mapped_tokens = int(self.query_start_loc_cpu[-1])
        from vllm.v1.attention.ops.metadata import _token_request_mapping_kernel

        num_output_tokens = max(num_mapped_tokens, num_tokens)
        assert buffer.shape[0] >= num_output_tokens
        _token_request_mapping_kernel[((num_output_tokens + 255) // 256,)](
            self.query_start_loc,
            buffer,
            self.query_start_loc.shape[0] - 1,
            num_mapped_tokens,
            num_output_tokens,
            num_warps=4,
        )
        self._token_to_req_indices_cache = buffer[:num_output_tokens]
        return self._token_to_req_indices_cache[:num_tokens]

    # TODO(lucas): remove once we have FULL-CG spec-decode support
    def unpadded(
        self, num_actual_tokens: int, num_actual_reqs: int
    ) -> "CommonAttentionMetadata":
        maybe_slice_reqs = lambda x: x[:num_actual_reqs] if x is not None else None
        return CommonAttentionMetadata(
            query_start_loc=self.query_start_loc[: num_actual_reqs + 1],
            query_start_loc_cpu=self.query_start_loc_cpu[: num_actual_reqs + 1],
            seq_lens=self.seq_lens[:num_actual_reqs],
            num_reqs=num_actual_reqs,
            num_actual_tokens=num_actual_tokens,
            max_query_len=self.max_query_len,
            max_seq_len=self.max_seq_len,
            block_table_tensor=self.block_table_tensor[:num_actual_reqs],
            slot_mapping=self.slot_mapping[:num_actual_tokens],
            causal=self.causal[:num_actual_reqs]
            if isinstance(self.causal, torch.Tensor)
            else self.causal,
            logits_indices_padded=self.logits_indices_padded,
            num_logits_indices=self.num_logits_indices,
            max_logits_per_req=self.max_logits_per_req,
            encoder_seq_lens=maybe_slice_reqs(self.encoder_seq_lens),
            encoder_seq_lens_cpu=maybe_slice_reqs(self.encoder_seq_lens_cpu),
            dcp_local_seq_lens=maybe_slice_reqs(self.dcp_local_seq_lens),
            dcp_local_seq_lens_cpu_upper_bound=maybe_slice_reqs(
                self.dcp_local_seq_lens_cpu_upper_bound
            ),
            seq_lens_cpu_upper_bound=maybe_slice_reqs(self.seq_lens_cpu_upper_bound),
            is_prefilling=maybe_slice_reqs(self.is_prefilling),
            req_idx=maybe_slice_reqs(self.req_idx),
            rswa_prefix_lens=maybe_slice_reqs(self.rswa_prefix_lens),
            replayssm_decode_base_cpu=maybe_slice_reqs(self.replayssm_decode_base_cpu),
        )


M = TypeVar("M")


class AttentionCGSupport(Enum):
    """注意力后端对 CUDA Graph（静态图捕获与重放）的支持等级枚举。
    Worker 初始化时会对模型中所有 AttentionGroup 取最小值（木桶效应），以此决定整机 CUDA Graph 策略：
    - ALWAYS (3)                     : 支持任意混合 Prefill+Decode Batch 的整图捕获（如 FA3、Triton Unified、ROCm Unified）。
    - UNIFORM_BATCH (2)              : 支持所有请求 query_len 相等的 Batch 整图捕获（如普通 Decode query_len=1，或投机采样验证 query_len=1+K）。
    - UNIFORM_SINGLE_TOKEN_DECODE (1): 仅支持纯单 token Decode (query_len==1) 的 Attention 整图捕获（混合 Batch 需退回 Piecewise 分段图）。
    - NEVER (0)                      : Attention 算子本身不能进 CUDA Graph，只能用 Piecewise CUDA Graph（图在 Attention 自定义算子处断开，前后算子捕图，Attention 走 Eager）。
    """

    ALWAYS = 3
    """Cudagraph always supported; supports mixed-prefill-decode"""
    UNIFORM_BATCH = 2
    """Cudagraph supported for batches the only contain query lengths that are
    the same, this can be used for spec-decode
        i.e. "decodes" are 1 + num_speculative_tokens"""
    UNIFORM_SINGLE_TOKEN_DECODE = 1
    """Cudagraph supported for batches the only contain query_len==1 decodes"""
    NEVER = 0
    """NO cudagraph support"""


""" AttentionMetadataBuilder（元数据构建器，每个 AttentionGroup 1 个常驻实例） 负责在每个
推理 Step 前将 CommonAttentionMetadata 加工成后端专属的 AttentionMetadata，并声明两个
影响全局引擎行为的关键属性：
_cudagraph_support（AttentionCGSupport）：决定该后端能否把 Attention 算子一起录进 Full 
CUDA Graph（如 FA3、TRITON_ATTN 为 ALWAYS），还是只能在 Attention 处断图走 Piecewise CUDA Graph。
reorder_batch_threshold：引出后端的两大执行流派——
Unified 流派（reorder_batch_threshold = None）：如 FLASH_ATTN (FA2/FA3)、TRITON_ATTN、
CPU_ATTN、ROCM_AITER_UNIFIED_ATTN，单个统一内核直接算完乱序混合的 Prefill + Decode。
Split-Batch 流派（reorder_batch_threshold = 1 等）：如 FLASHINFER、ROCM_AITER_FA、所有 
MLA 后端。要求 Runner 先调用 backends/utils.py:reorder_batch_to_split_decodes_and_prefills() 
把输入请求原地重排成 [Decode | Short Extend | Long Extend | Pure Prefill]，从而在 forward() 
中零拷贝切片分别调用专属 Decode Kernel 与 Prefill Kernel。 """
class AttentionMetadataBuilder(ABC, Generic[M]):
    """【后端专属注意力元数据构建器基类】
    生命周期：在 Worker 初始化阶段（`AttentionGroup.create_metadata_builders`）实例化并常驻内存，
    因此可以在 `__init__` 中预分配持久化的 GPU/Pinned-CPU 缓冲区（供 CUDA Graph 捕获/重放复用地址）。
    每步执行：在每个 Step 前向之前调用 `build(common_prefix_len, common_attn_metadata)` 生成 `M`。

    关键类属性 `reorder_batch_threshold`：
    - 若为 `None`（例如 `TritonAttentionMetadataBuilder`、`CPUAttentionMetadataBuilder`）：后端使用 Unified Kernel，
      不需要对混合 Batch 重排，任意顺序的 Prefill/Decode 请求可一次性算完。
    - 若为整数（例如 `1`，常见于 FlashInfer、MLA、ROCm AITER FA）：要求 ModelRunner 在调用 `build()` 之前，
      把 `query_len <= threshold` 的 Decode 请求全部交换到 Batch 最前面，形成 `[Decode | Extend | Prefill]` 连续分区，
      从而让 `impl.forward()` 可以零拷贝切片分别调用专属 Decode Kernel 和 Prefill Kernel！
    """
    # Does this backend/builder support CUDA Graphs for attention (default: no).
    # Do not access directly. Call get_cudagraph_support() instead.
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.NEVER
    # Does this backend/builder reorder the batch?
    # If not, set this to None. Otherwise set it to the query
    # length that will be pulled into the front of the batch.
    reorder_batch_threshold: int | None = None
    # Does this backend/builder support updating the block table in existing
    # metadata
    supports_update_block_table: bool = False
    # Whether the builder constructor requires the block-table width.
    requires_block_table_width: ClassVar[bool] = False
    # Whether all step-dependent draft decode metadata can be updated in place,
    # allowing one metadata build to be reused across autoregressive draft steps.
    supports_draft_decode_metadata_update: bool = False

    @abstractmethod
    def __init__(
        self,
        kv_cache_spec: "KVCacheSpec",
        layer_names: list[str],
        vllm_config: "VllmConfig",
        device: torch.device,
    ):
        self.kv_cache_spec = kv_cache_spec
        self.layer_names = layer_names
        self.vllm_config = vllm_config
        self.device = device
        self.kernel_block_size: int | None = None

    def set_kernel_block_size(self, kernel_block_size: int) -> None:
        self.kernel_block_size = kernel_block_size

    @classmethod
    def get_cudagraph_support(
        cls: type["AttentionMetadataBuilder"],
        vllm_config: "VllmConfig",
        kv_cache_spec: "KVCacheSpec",
    ) -> AttentionCGSupport:
        """Get the cudagraph support level of this builder class."""
        return cls._cudagraph_support

    def _init_reorder_batch_threshold(
        self,
        reorder_batch_threshold: int | None = 1,
        supports_spec_as_decode: bool = False,
        supports_dcp_with_varlen: bool = False,
    ) -> None:
        self.reorder_batch_threshold = reorder_batch_threshold
        if self.reorder_batch_threshold is not None and supports_spec_as_decode:
            # If the backend supports spec-as-decode kernels, then we can set
            # the reorder_batch_threshold based on the number of speculative
            # tokens from the config.
            speculative_config = self.vllm_config.speculative_config
            if (
                speculative_config is not None
                and speculative_config.num_speculative_tokens is not None
            ):
                max_num_queries_for_spec = (
                    1
                    + (2 if speculative_config.parallel_drafting else 1)
                    * speculative_config.num_speculative_tokens
                )
                self.reorder_batch_threshold = max(
                    self.reorder_batch_threshold,
                    max_num_queries_for_spec,
                )

        if (
            self.vllm_config.parallel_config.decode_context_parallel_size > 1
            and not supports_dcp_with_varlen
        ):
            self.reorder_batch_threshold = 1

    @abstractmethod
    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> M:
        """
        Central method that builds attention metadata.
        Some builders (MLA) require reorder_batch to be called prior to build.

        Args:
            common_prefix_len: The length of the common prefix of the batch.
            common_attn_metadata: The common attention metadata.
            fast_build: The meta-data will prioritize speed of building over
                then speed at execution. Can be used for spec-decode where the
                result of a build call may only be used for few layers/iters.
        """
        raise NotImplementedError

    def update_block_table(
        self,
        metadata: M,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> M:
        """
        Update the block table for the attention metadata.
        Faster when theres multiple kv-cache groups that create virtually the
        same metadata but just with different block tables.

        Only needs to be implemented if supports_update_block_table is True.
        """
        raise NotImplementedError

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> M:
        """
        Build attention metadata for CUDA graph capture. Uses build by default.
        Subclasses that override this method should call self.build or
        super().build_for_cudagraph_capture.
        """
        return self.build(
            common_prefix_len=0, common_attn_metadata=common_attn_metadata
        )

    def build_for_drafting(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        draft_index: int,
    ) -> M:
        """
        Build attention metadata for draft model. Uses build by default.

        Args:
            common_attn_metadata: The common attention metadata.
            draft_index: The index of the current draft operation.
                When speculating a chain of tokens, this index refers to the
                draft attempt for the i-th token.
                For tree-based attention, this index instead refers to the
                draft attempt for the i-th level in the tree of tokens.
        """
        return self.build(
            common_prefix_len=0,
            common_attn_metadata=common_attn_metadata,
            fast_build=True,
        )

    def update_draft_decode_metadata(self, metadata: M) -> None:
        """Update step-dependent draft decode metadata in place.

        The fused draft loop may call this method during full CUDA graph
        capture. CUDA graph replay does not run this Python method, so
        implementations must emit capture-safe operations and keep replayed
        tensor state in persistent storage.
        """
        raise NotImplementedError

    def use_cascade_attention(
        self,
        common_prefix_len: int,
        query_lens: np.ndarray,
        num_query_heads: int,
        num_kv_heads: int,
        use_alibi: bool,
        use_sliding_window: bool,
        use_local_attention: bool,
        num_sms: int,
        dcp_world_size: int,
    ) -> bool:
        return False


class AttentionLayer(Protocol):
    _q_scale: torch.Tensor
    _k_scale: torch.Tensor
    _k_scale_cpu: torch.Tensor
    _v_scale: torch.Tensor
    _v_scale_cpu: torch.Tensor
    _q_scale_float: float
    _k_scale_float: float
    _v_scale_float: float
    _prob_scale: torch.Tensor

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor: ...


class AttentionImplBase(ABC, Generic[T]):
    """Base class for attention implementations.

    Contains common attributes and initialization logic shared by both
    standard AttentionImpl and MLAAttentionImpl. Does not define a forward
    method - subclasses define their own forward interfaces.
    """

    # Whether this impl uses a sparse (top-k) attention path. Used by MLA to
    # route between the dense-MHA prefill and sparse-MQA paths.
    is_sparse: ClassVar[bool] = False

    # Whether this impl provides a dense-MHA prefill path (forward_mha). Sparse
    # impls without one run the top-k MQA path for all requests.
    supports_dense_mha_prefill: ClassVar[bool] = True

    # Required attributes that all impls should have
    num_heads: int
    head_size: int
    scale: float

    # Whether the attention impl can return the softmax lse for decode.
    # Some features like decode context parallelism require the softmax lse.
    can_return_lse_for_decode: bool = False

    # Base of the logarithm used by this backend when returning softmax lse.
    # True  => natural log (lse = ln(sum(exp(qk))))
    #          -- e.g. Triton MLA, FlashAttention, FlashMLA, Cutlass MLA
    # False => base 2      (lse = log2(sum(exp(qk))))
    #          -- e.g. FlashInfer trtllm-gen MLA
    # The DCP combine kernel (cp_lse_ag_out_rs / dcp_a2a_lse_reduce in
    # vllm/v1/attention/ops/dcp.py) branches on this via its IS_BASE_E
    # constexpr; getting it wrong silently corrupts the cross-shard
    # softmax denominator.
    lse_base_on_e: bool = True

    # Whether the attention impl supports Prefill Context Parallelism.
    supports_pcp: bool = False
    # Whether the attention impl supports Decode Context Parallelism.
    supports_dcp: bool = False
    # Whether the attention impl(or ops) supports MTP
    # when cp_kv_cache_interleave_size > 1
    supports_mtp_with_cp_non_trivial_interleave_size: bool = False

    # some attention backends might not always want to return lse
    # even if they can return lse (for efficiency reasons)
    need_to_return_lse_for_decode: bool = False

    # Whether this attention implementation supports pre-quantized query input.
    # When True, the attention layer will quantize queries before passing them
    # to this backend, allowing torch.compile to fuse the quantization with
    # previous operations. This is typically supported when using FP8 KV cache
    # with compatible attention kernels (e.g., TRT-LLM).
    # Subclasses should set this in __init__.
    # TODO add support to more backends:
    # https://github.com/vllm-project/vllm/issues/25584
    supports_quant_query_input: bool = False

    dcp_world_size: int
    dcp_rank: int

    pcp_world_size: int
    pcp_rank: int

    total_cp_world_size: int
    total_cp_rank: int

    def __new__(cls, *args, **kwargs):
        # use __new__ so that all subclasses will call this
        self = super().__new__(cls)
        try:
            from vllm.distributed.parallel_state import get_dcp_group

            self.dcp_world_size = get_dcp_group().world_size
            self.dcp_rank = get_dcp_group().rank_in_group
        except AssertionError:
            # DCP might not be initialized in testing
            self.dcp_world_size = 1
            self.dcp_rank = 0
        try:
            from vllm.distributed.parallel_state import get_pcp_group

            self.pcp_world_size = get_pcp_group().world_size
            self.pcp_rank = get_pcp_group().rank_in_group
        except AssertionError:
            self.pcp_world_size = 1
            self.pcp_rank = 0
        self.total_cp_world_size = self.dcp_world_size
        self.total_cp_rank = self.dcp_rank

        self.need_to_return_lse_for_decode = (
            self.dcp_world_size > 1 and self.can_return_lse_for_decode
        )
        return self

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        pass

    def get_impl_variants(self) -> tuple["AttentionImplBase", ...]:
        return (self,)

    def prepare_for_batch(self, attn_metadata: T | None) -> None:
        """Prepare implementation-specific state for the current batch."""


""" 标准注意力继承 AttentionImpl：大多数 V1 后端设 forward_includes_kv_cache_update = False，
将写缓存（do_kv_cache_update）与算注意力（forward）拆成两步，方便编译期融合 RoPE + KV Cache Update。 """
class AttentionImpl(AttentionImplBase[T], Generic[T]):
    """【标准注意力（MHA / GQA / MQA）算子执行实现基类】
    每个模型的 `Attention` 层在 `__init__` 时会通过 `backend.get_impl_cls()(...)` 持有一个本类子类的实例 `self.impl`。

    核心执行契约：
    1. `do_kv_cache_update(...)`: 当 `Backend.forward_includes_kv_cache_update == False` 时，由自定义算子
       `torch.ops.vllm.unified_kv_cache_update` 调用，将当前步新算出的 K/V 按 `slot_mapping` 写入分页 `kv_cache`。
    2. `forward(...)`: 由自定义算子 `torch.ops.vllm.unified_attention_with_output` 调用，结合当前步 Q 和分页 `kv_cache`
       以及 `attn_metadata`，完成注意力核心计算并将结果原地写入预分配的 `output` 张量。
    3. 融合算子钩子（`fused_output_quant_supported` / `fused_rope_kvcache_supported` 等）：供 `vllm/compilation`
       中的 Inductor 图优化 Pass 查询是否可以把 RoPE + Cache 写入或 Attention 输出量化融合进单个算子。
    """

    kv_cache_dtype: str

    @property
    def kv_quant_mode(self) -> "KVQuantMode":
        """Return the KV cache quantization mode for this layer."""
        return get_kv_quant_mode(self.kv_cache_dtype)

    @abstractmethod
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: T,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def fused_output_quant_supported(self, quant_key: "QuantKey") -> bool:
        """
        Does this attention implementation support fused output quantization.
        This is used by the AttnFusionPass to only fuse output quantization
        onto implementations that support it.

        Args:
            quant_key: QuantKey object that describes the quantization op

        Returns:
            is fusion supported for this type of quantization
        """
        return False

    def fused_qk_norm_rope_kvcache_supported(self):
        """
        Does this attention implementation support fused QKNorm+RoPE+KVCache fusion.
        This is used by the QkNormRopeKvCachePattern to only fuse the QKNorm ops
        with the RoPE ops and the KV cache update for implementations that support it.
        """
        return False

    def fused_rope_kvcache_supported(self):
        """
        Does this attention implementation support RoPE+KVCache fusion.
        This is used by the RopeKVCacheFusionPass to only fuse the RoPE ops
        with the KV cache update for implementations that support it.
        """
        return False

    def do_qk_norm_rope_kvcache_update(
        self,
        layer: AttentionLayer,
        qkv: torch.Tensor,
        q_out: torch.Tensor,
        k_out: torch.Tensor,
        positions: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        rms_norm_eps: float,
        cos_sin_cache: torch.Tensor,
        is_neox: bool,
        kv_cache: torch.Tensor,
        layer_slot_mapping: torch.Tensor,
    ):
        """
        If `fused_qk_norm_rope_kvcache_supported` returns True, this method
        will be called by the fused custom op. Applies QK-norm + RoPE and
        writes K/V to the KV cache. Results are written to the pre-allocated
        q_out and k_out tensors; V is split from QKV at the graph level.
        """
        raise NotImplementedError

    def do_rope_and_kv_cache_update(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        is_neox: bool,
        kv_cache: torch.Tensor,
        layer_slot_mapping: torch.Tensor,
    ):
        """
        If `fused_rope_kvcache_supported` returns True, this method will be called
        by torch.ops.vllm.fused_rope_and_unified_kv_cache_update
        to perform the inplace RoPE and KV cache update.
        """
        raise NotImplementedError


""" DeepSeek 类模型继承 MLAAttentionImpl：拆分为 forward_mha()（Prefill 阶段将潜在向量
上投影还原为多头 MHA）和 forward_mqa()（Decode 阶段利用矩阵吸收 Weight Absorption 直接在
压缩的潜在 KV Cache 上做单头 MQA，极大降低显存带宽）。 """
class MLAAttentionImpl(AttentionImplBase[T], Generic[T]):
    """【MLA (Multi-head Latent Attention，如 DeepSeek-V2/V3/R1) 算子执行实现基类】
    为什么 MLA 要单独拆出一个 Impl 基类，提供 `forward_mha` 和 `forward_mqa` 两个方法？
    因为 MLA 在数学上虽然属于同一种模型架构，但在推理工程上 Prefill 和 Decode 采取了截然不同的等价变换：
    - `forward_mha(...)`（用于 Prefill 计算密集阶段）：将低秩潜在向量 `kv_c_normed` 通过 `kv_b_proj` 上投影还原出
      多头 K/V，转化为标准的多头注意力（MHA，通常复用 FlashAttn / FlashInfer / TRT-LLM Ragged 等 Prefill 后端）。
    - `forward_mqa(...)`（用于 Decode 访存受限阶段）：采用【矩阵吸收 (Weight Absorption)】技巧，把 `W_UK` 吸收到 Q 侧、
      `W_UV` 吸收到 Attention 输出侧，直接对 KV Cache 中压缩存储的单头潜在向量 `(kv_c, k_pe)`（维度如 512+64=576）
      做多查询注意力（MQA，即 1 个共享 Latent KV Head 对应所有 Q Heads），大幅节省显存占用与 HBM 带宽！
    """

    hisparse_cache: "HiSparseCacheHandle | None" = None
    supports_pcp: bool = True

    @abstractmethod
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        # MLA Specific Arguments
        q_lora_rank: int | None,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        qk_head_dim: int,
        v_head_dim: int,
        kv_b_proj: "ColumnParallelLinear",
        indexer: object | None = None,
        q_pad_num_heads: int | None = None,
    ) -> None:
        raise NotImplementedError

    def forward_mha(
        self,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: T,
        k_scale: torch.Tensor,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
    ) -> None:
        """MHA-style prefill forward pass."""
        raise NotImplementedError

    @abstractmethod
    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: T,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """MQA-style decode forward pass."""
        raise NotImplementedError

    def fused_output_quant_supported(self, quant_key: "QuantKey"):
        """
        Does this attention implementation support fused output quantization.
        Since MLA quantization is done manually in forward_impl (common code),
        all MLA backends support it by default.
        """
        return quant_key in (
            kFp8StaticTensorSym,
            kNvfp4Dynamic,
            kFp8Dynamic128Sym,
            kFp8Dynamic64Sym,
        )

    def do_kv_cache_update(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
    ) -> None:
        if kv_cache.numel() == 0:
            return
        from vllm import _custom_ops as ops

        ops.concat_and_cache_mla(
            kv_c_normed,
            k_pe.squeeze(1),
            kv_cache,
            slot_mapping.flatten(),
            kv_cache_dtype=kv_cache_dtype,
            scale=k_scale,
        )


def subclass_attention_backend(
    name_prefix: str,
    attention_backend_cls: type[AttentionBackend],
    builder_cls: type[AttentionMetadataBuilder[M]],
) -> type[AttentionBackend]:
    """
    Return a new subclass where `get_builder_cls` returns `builder_cls`.
    """
    name: str = name_prefix + attention_backend_cls.__name__  # type: ignore

    return type(
        name, (attention_backend_cls,), {"get_builder_cls": lambda: builder_cls}
    )


def subclass_attention_backend_with_overrides(
    name_prefix: str,
    attention_backend_cls: type[AttentionBackend],
    overrides: dict[str, Any],
) -> type[AttentionBackend]:
    name: str = name_prefix + attention_backend_cls.__name__  # type: ignore
    return type(name, (attention_backend_cls,), overrides)
