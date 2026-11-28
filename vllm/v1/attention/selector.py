# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache
from typing import TYPE_CHECKING, NamedTuple, cast, get_args

import torch

import vllm.envs as envs
from vllm.config.cache import CacheDType
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.attention.backend import AttentionBackend, AttentionType
from vllm.v1.attention.backends.registry import (
    MambaAttentionBackendEnum,
)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheSpecKind

# ============================================================================
# 【架构枢纽：Attention 后端动态选择器 (selector.py)】
#
# 调用层次：
#   模型各注意力层初始化 (如 `Attention.__init__` / `MLAAttention.__init__`)
#     └── `get_attn_backend(...)`
#           ├── 1. 从全局 `VllmConfig` 提取模型与运行时约束，打包为可哈希的 `AttentionSelectorConfig`
#           ├── 2. 检查用户是否通过 `--attention-config.backend` 或 `backend_per_kind` 显式指定了后端
#           └── 3. `_cached_get_attn_backend(...)` (@cache 缓存相同特征层的选择结果)
#                 └── `current_platform.get_attn_backend_cls(...)`
#                       ├── NVIDIA GPU -> `CudaPlatformBase.get_attn_backend_cls` (vllm/platforms/cuda.py)
#                       ├── AMD GPU    -> `RocmPlatform.get_attn_backend_cls`     (vllm/platforms/rocm.py)
#                       └── CPU        -> `CpuPlatform.get_attn_backend_cls`      (vllm/platforms/cpu.py)
#                 └── `resolve_obj_by_qualname(...)` 懒加载并返回选中的 `AttentionBackend` 子类
#
# 核心思想：
#   训练决定模型的“注意力数学机制”（如标准 GQA、滑动窗口、MLA、Sparse 等，体现在入参特征中）；
#   推理时 `selector.py` 结合【模型机制特征 + 运行时并行/量化配置 + 当前计算硬件平台】动态挑选出
#   最匹配的底层算子后端类！同一个混合模型的不同层（例如全注意力层 vs 滑动窗口层）甚至可选出不同后端。
# ============================================================================


class AttentionSelectorConfig(NamedTuple):
    """封装影响 Attention 后端合法性与优先级的所有维度特征（NamedTuple 天然可哈希，支持 @cache）。
    该配置会被展开传给候选后端的 `AttentionBackend.validate_configuration(**config._asdict())` 做准入校验。
    """
    head_size: int
    dtype: torch.dtype
    kv_cache_dtype: CacheDType | None
    block_size: int | None
    use_mla: bool = False  # 是否为 DeepSeek 式多头潜在注意力 (MLA)
    has_sink: bool = False  # 是否包含 Attention Sink (如 StreamingLLM / GPT-OSS)
    use_sparse: bool = False  # 是否使用稀疏注意力 (Top-K Indexer 等)
    use_mm_prefix: bool = False  # 多模态 PrefixLM 是否需要在图像 token 区间开启双向注意力
    use_per_head_quant_scales: bool = False
    attn_type: str = AttentionType.DECODER
    has_sliding_window: bool = False  # 是否启用滑动窗口注意力 (SWA)
    use_non_causal: bool = False
    use_batch_invariant: bool = False
    use_kv_connector: bool = False  # 是否启用跨实例 PD 分离 / KV 传输连接器
    use_pcp: bool = False  # Prefill Context Parallelism
    use_adaptive_verification: bool = False
    use_dcp: bool = False  # Decode Context Parallelism
    use_rswa: bool = False  # Reference Sliding Window Attention

    def __repr__(self):
        return (
            f"AttentionSelectorConfig(head_size={self.head_size}, "
            f"dtype={self.dtype}, "
            f"kv_cache_dtype={self.kv_cache_dtype}, "
            f"block_size={self.block_size}, "
            f"use_mla={self.use_mla}, "
            f"has_sink={self.has_sink}, "
            f"use_sparse={self.use_sparse}, "
            f"use_mm_prefix={self.use_mm_prefix}, "
            f"use_per_head_quant_scales={self.use_per_head_quant_scales}, "
            f"attn_type={self.attn_type}, "
            f"has_sliding_window={self.has_sliding_window}, "
            f"use_non_causal={self.use_non_causal}, "
            f"use_batch_invariant={self.use_batch_invariant}, "
            f"use_kv_connector={self.use_kv_connector}, "
            f"use_adaptive_verification={self.use_adaptive_verification}, "
            f"use_pcp={self.use_pcp}, "
            f"use_dcp={self.use_dcp}, "
            f"use_rswa={self.use_rswa})"
        )


def get_attn_spec_kind(
    use_mla: bool,
    has_sliding_window: bool,
    attn_type: str,
) -> "KVCacheSpecKind":
    """Derive the KV-cache group kind a layer belongs to from its signals.

    Mirrors ``get_kv_cache_spec_kind`` (which derives the kind from the
    produced ``KVCacheSpec``) so users can target groups by kind when
    setting ``AttentionConfig.backend_per_kind``.

    ``SINK_FULL_ATTENTION`` is intentionally not derived here: it is produced
    only by the ``StaticSinkAttention`` layer, whereas a plain ``Attention``
    layer with attention sinks (e.g. gpt-oss) still yields a
    ``FullAttentionSpec``/``SlidingWindowSpec``. Sinks therefore do not change
    the kind.

    Args:
        use_mla: Whether the layer uses multi-head latent attention.
        has_sliding_window: Whether the layer applies a sliding window.
        attn_type: The layer's ``AttentionType``.

    Returns:
        The ``KVCacheSpecKind`` the layer maps to.
    """
    from vllm.v1.kv_cache_interface import KVCacheSpecKind

    if attn_type == AttentionType.ENCODER_ONLY:
        return KVCacheSpecKind.ENCODER_ONLY_ATTENTION
    if attn_type == AttentionType.ENCODER_DECODER:
        return KVCacheSpecKind.CROSS_ATTENTION
    if use_mla:
        if has_sliding_window:
            return KVCacheSpecKind.SLIDING_WINDOW_MLA
        return KVCacheSpecKind.MLA_ATTENTION
    if has_sliding_window:
        return KVCacheSpecKind.SLIDING_WINDOW
    return KVCacheSpecKind.FULL_ATTENTION


""" flowchart TD
    subgraph P1["阶段 1：Worker 模型加载期（逐层动态选后端）"]
        A1["Worker.load_model()"] --> A2["Attention.__init__() / MLAAttention.__init__()<br/>(vllm/model_executor/layers/attention/attention.py)"]
        A2 --> A3["get_attn_backend()<br/>(vllm/v1/attention/selector.py)"]
        A3 --> A4["current_platform.get_attn_backend_cls()<br/>cuda.py / rocm.py / cpu.py 按优先级 + validate_configuration() 选定 Backend"]
        A4 --> A5["self.impl = attn_backend.get_impl_cls()(...)<br/>注册 static_forward_context[layer_name] = self"]
    end

    subgraph P2["阶段 2：EngineCore 启动握手期（KV 布局决议与 Builder 初始化）"]
        B1["EngineCore._initialize_kv_caches()<br/>(vllm/v1/engine/core.py)"] --> B2["1. get_kv_cache_specs() + backend.customize_spec()"]
        B2 --> B3["2. resolve_kv_cache_layout()<br/>(backends/utils.py 求所有后端支持布局交集)"]
        B3 --> B4["3. determine_available_memory() 显存压测 + 计算物理块数"]
        B4 --> B5["4. model_executor.initialize_from_config()"]
        B5 --> B6["GPUModelRunner / CPUModelRunner.initialize_kv_cache()<br/>聚合 AttentionGroup -> 决议 CUDAGraph 等级 -> 实例化 MetadataBuilder -> 分配并绑定 layer.kv_cache"]
    end

    subgraph P3["阶段 3：每个推理 Step 执行期（构建 Metadata + 自定义算子穿透）"]
        C1["ModelRunner.execute_model() -> _prepare_inputs()"] --> C2["(可选) reorder_batch_to_split_decodes_and_prefills()<br/>构造全模型共享 CommonAttentionMetadata"]
        C2 --> C3["每个 AttentionGroup 调用 1 次 builder.build()<br/>生成后端专属 attn_metadata[layer_name]"]
        C3 --> C4["with set_forward_context(attn_metadata=..., slot_mapping=...):<br/>执行 self.model(...)"]
        C4 --> C5["Attention.forward() 调用不透明 Custom Op 绕过 torch.compile 图追踪"]
        C5 --> C6["torch.ops.vllm.unified_kv_cache_update<br/>-> layer.impl.do_kv_cache_update() 写入分页物理块"]
        C6 --> C7["torch.ops.vllm.unified_attention_with_output<br/>-> layer.impl.forward() 调用底层 C++/CUDA/HIP/Triton 核函数"]
    end

    P1 --> P2 --> P3
 """
def get_attn_backend(
    head_size: int,
    dtype: torch.dtype,
    kv_cache_dtype: str | None,
    use_mla: bool = False,
    has_sink: bool = False,
    use_sparse: bool = False,
    use_mm_prefix: bool = False,
    use_per_head_quant_scales: bool = False,
    attn_type: str | None = None,
    num_heads: int | None = None,
    has_sliding_window: bool = False,
) -> type[AttentionBackend]:
    """【Attention 后端选择总入口】
    由模型中的每个注意力层（如 `Attention.__init__`、`MLAAttention.__init__`）在模型加载期间调用。
    根据当前层的超参 + 全局 `VllmConfig` + 当前硬件平台 (`current_platform`)，选出并懒加载对应的 `AttentionBackend` 类。
    """

    if kv_cache_dtype is not None:
        valid_cache_dtypes = get_args(CacheDType)
        assert kv_cache_dtype in valid_cache_dtypes, (
            f"Invalid kv_cache_dtype: {kv_cache_dtype}. "
            f"Valid values are: {valid_cache_dtypes}"
        )

    from vllm.config import get_current_vllm_config

    vllm_config = get_current_vllm_config()

    cache_config = vllm_config.cache_config
    block_size: int | None
    if cache_config is not None and cache_config.user_specified_block_size:
        block_size = cache_config.block_size
    else:
        block_size = None

    kv_transfer_config = vllm_config.kv_transfer_config
    use_kv_connector = (
        kv_transfer_config is not None and kv_transfer_config.is_kv_transfer_instance
    )

    speculative_config = vllm_config.speculative_config
    use_adaptive_verification = (
        speculative_config is not None
        and speculative_config.enable_adaptive_verification
    )
    if use_adaptive_verification:
        from vllm.compilation.backends import model_tag

        # The drafter always runs full-length blocks; only the verifier sees
        # the trimmed, device-decided query lengths.
        use_adaptive_verification = model_tag != "dspark_head"

    attn_type = attn_type or AttentionType.DECODER
    attn_selector_config = AttentionSelectorConfig(
        head_size=head_size,
        dtype=dtype,
        kv_cache_dtype=cast(CacheDType | None, kv_cache_dtype),
        block_size=block_size,
        use_mla=use_mla,
        has_sink=has_sink,
        use_sparse=use_sparse,
        use_mm_prefix=use_mm_prefix,
        use_per_head_quant_scales=use_per_head_quant_scales,
        attn_type=attn_type,
        has_sliding_window=has_sliding_window,
        use_non_causal=vllm_config.attention_config.use_non_causal,
        use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
        use_kv_connector=use_kv_connector,
        use_pcp=vllm_config.parallel_config.prefill_context_parallel_size > 1,
        use_adaptive_verification=use_adaptive_verification,
        use_dcp=vllm_config.parallel_config.decode_context_parallel_size > 1,
        use_rswa=(
            vllm_config.model_config is not None
            and vllm_config.model_config.rswa_window is not None
        ),
    )

    # A per-KV-group override (keyed by KVCacheSpecKind) takes precedence over
    # the global backend; kinds not present in the map fall back to it.
    attention_config = vllm_config.attention_config
    backend = attention_config.backend
    if attention_config.backend_per_kind:
        kind = get_attn_spec_kind(
            use_mla=use_mla,
            has_sliding_window=has_sliding_window,
            attn_type=attn_type,
        )
        backend = attention_config.backend_per_kind.get(kind.value, backend)

    # The KV cache layout is resolved across all of the model's backends at once
    # in get_kv_cache_spec(); a single selection cannot see its peers.
    return _cached_get_attn_backend(
        backend=backend,
        attn_selector_config=attn_selector_config,
        num_heads=num_heads,
    )


@cache
def _cached_get_attn_backend(
    backend,
    attn_selector_config: AttentionSelectorConfig,
    num_heads: int | None = None,
) -> type[AttentionBackend]:
    from vllm.platforms import current_platform

    attention_cls = current_platform.get_attn_backend_cls(
        backend,
        attn_selector_config=attn_selector_config,
        num_heads=num_heads,
    )
    if not attention_cls:
        raise ValueError(
            f"Invalid attention backend for {current_platform.device_name}"
        )
    backend = resolve_obj_by_qualname(attention_cls)
    return backend


def get_mamba_attn_backend(
    mamba_type: MambaAttentionBackendEnum,
) -> type[AttentionBackend]:
    """Select which mamba attention backend to use and lazily import it."""
    return _cached_get_mamba_attn_backend(mamba_type)


@cache
def _cached_get_mamba_attn_backend(
    mamba_type: MambaAttentionBackendEnum,
) -> type[AttentionBackend]:
    assert mamba_type and isinstance(mamba_type, MambaAttentionBackendEnum)

    mamba_attn_backend = mamba_type.get_class()
    if envs.VLLM_BATCH_INVARIANT and not mamba_attn_backend.supports_batch_invariance():
        raise RuntimeError(
            "VLLM batch_invariant mode is not supported for "
            f"{mamba_attn_backend.get_name()}."
        )
    return mamba_attn_backend
