# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from dataclasses import field
from functools import cache
from typing import Any, ClassVar, Literal

from pydantic import Field, field_validator, model_validator

from vllm.config.utils import config
from vllm.logger import init_logger
from vllm.utils.torch_utils import (
    is_quantized_kv_cache,
    kv_cache_uses_per_token_head_scales,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

logger = init_logger(__name__)

_LAYOUT_COMPAT_ALIASES = {
    "NHD": "LBNHC",
    "HND": "LBHNC",
}


@cache
def _layout_from_name(layout_name: str) -> KVCacheLayout:
    layout_name = _LAYOUT_COMPAT_ALIASES.get(layout_name, layout_name)
    try:
        return KVCacheLayout[layout_name]
    except KeyError:
        raise ValueError(
            f"Unknown KV cache layout {layout_name!r}. "
            f"Valid layouts: {[m.name for m in KVCacheLayout]}"
        ) from None


CacheDType = Literal[
    "auto",
    "float16",
    "bfloat16",
    "fp8",
    "fp8_e4m3",
    "fp8_e5m2",
    "fp8_inc",
    "fp8_ds_mla",
    "nvfp4_ds_mla",
    "turboquant_k8v4",
    "turboquant_4bit_nc",
    "turboquant_k3v4_nc",
    "turboquant_3bit_nc",
    "int4_per_token_head",
    "int8_per_token_head",
    "fp8_per_token_head",
    "nvfp4",
    "nvfp4_4over6",
]


MambaDType = Literal["auto", "float32", "float16", "bfloat16"]
MambaCacheMode = Literal["all", "align", "none"]
PrefixCachingHashAlgo = Literal["sha256", "sha256_cbor", "xxhash", "xxhash_cbor"]
KVOffloadingBackend = Literal["native", "lmcache"]


@config
class CacheConfig:
    """Configuration for the KV cache."""
    # =========================================================================
    # CacheConfig 核心职责概述（对比 V0 与 V1 演进）：
    # 负责管理 vLLM V1 中 PagedAttention KV Cache 以及混合模型（Mamba / 滑动窗口）
    # 状态缓存的：物理块粒度、显存分配预算、物理布局、量化精度、Prefix Caching（前缀缓存）
    # 以及 KV Cache CPU Offloading。
    #
    # 与 V0 (0.6.x) 的关键区别：
    # 1. 移除了旧版基于 swap_space 的整序列换出机制，改为默认开启零开销 BlockPool
    #    Prefix Caching，抢占时默认采用重计算（Recompute），或通过 kv_offloading_size
    #    走统一的异步 KV Connector 卸载到 CPU。
    # 2. 原生支持 Attention + Sliding Window + Mamba 混合架构（统一页字节对齐 + 分组管理），
    #    并支持比物理块更细粒度的前缀哈希匹配（prefix_match_unit）。
    #
    # 【v0.6 旧类名 -> v0.30 核心实现类速查映射】：
    # - 旧 `BlockSpaceManagerV1/V2` -> `KVCacheManager` (`vllm/v1/core/kv_cache_manager.py`)
    #                                 + `KVCacheCoordinator` (`vllm/v1/core/kv_cache_coordinator.py`)
    #                                 + `SingleTypeKVCacheManager` (`vllm/v1/core/single_type_kv_cache_manager.py`)
    #                                 + `BlockPool` / `FreeKVCacheBlockQueue` (`vllm/v1/core/block_pool.py`)
    # - 旧 `CacheEngine` (显存分配) -> `EngineCore._initialize_kv_caches` (`vllm/v1/engine/core.py`)
    #                                 -> `GPUWorker.initialize_from_config` (`vllm/v1/worker/gpu_worker.py`)
    #                                 -> `GPUModelRunner.initialize_kv_cache` (`vllm/v1/worker/gpu/model_runner.py`)
    #                                 -> `allocate_kv_cache` & `create_kv_cache_views` (`vllm/v1/worker/utils.py`)
    # - 旧 `CacheEngine.swap_in/out`-> 抢占默认零拷贝释放 + 惰性前缀复用 (`Scheduler._preempt_request`)；
    #                                 二级缓存卸载与 PD 分离统一走 `KVConnectorBase_V1` / `OffloadingConnector`
    #                                 (`vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py`)
    # =========================================================================

    # 默认物理缓存块大小（每个 Block 包含 16 个连续 Token）
    DEFAULT_BLOCK_SIZE: ClassVar[int] = 16

    # [block_size] 单个连续物理 KV Cache 块（Block）包含的 Token 数量。
    # - 传入 None 表示使用默认值（构造后由 _apply_block_size_default 设为 16，或由特定
    #   硬件平台/Attention 后端按算子对齐要求自动设定，构造完成后保证是正整数）。
    # - 它是 PagedAttention 显存分配、释放和页表（block_table）寻址的最小物理单位：
    #   过小会增加页表元数据开销并降低访存连续性；过大则会加剧序列末尾块内部碎片浪费。
    block_size: int = Field(default=None, gt=0)  # type: ignore[assignment]
    """Size of a contiguous cache block in number of tokens.
    Accepts None (meaning "use default"). After construction, always int."""
    # [user_specified_block_size] 内部自动派生的布尔标记（无需用户传入）：
    # 记录用户是否显式指定了 --block-size。若为 False，引擎在混合模型页对齐或特定后端
    # （如 MLA / FlashAttention / CPU）初始化时可自动调整 block_size；若为 True 且不兼容则报错。
    user_specified_block_size: bool = field(default=False, init=False)
    """Whether block_size was explicitly provided. Derived automatically."""
    # [user_specified_mamba_block_size] 内部自动派生的布尔标记（无需用户传入）：
    # 记录用户是否显式指定了 --mamba-block-size，用于区分用户强制指定与系统自动推导。
    user_specified_mamba_block_size: bool = field(default=False, init=False)
    """Whether mamba_block_size was explicitly provided. Derived automatically."""
    # [kv_cache_layout] 解析后的物理 KV Cache 张量维度布局名称（对应 KVCacheLayout 枚举，
    # 如 NHD->LBNHC、HND->LBHNC，描述 Layer/Block/NumHeads/HeadDim 等维度的内存排列顺序）。
    # 初始为 None，由 EngineCore 在显存压测（Profiling）前统一调用 resolve_kv_cache_layout
    # 根据所选 Attention 后端解析一次，再同步给所有 Worker 进程，保证多卡多进程布局严格一致。
    kv_cache_layout: str | None = field(default=None, init=False)
    """Resolved physical KV cache layout name (a ``KVCacheLayout`` member).

    ``None`` means the layout has not been resolved yet. The engine core
    resolves it once (``resolve_kv_cache_layout``) before memory profiling, and
    every worker process adopts the resolved name — via the
    ``set_kv_cache_layout`` RPC, or ``KVCacheConfig.kv_cache_layout`` for
    workers spawned after resolution — before the KV cache is allocated. Once
    set the value is final and read with ``get_resolved_kv_cache_layout``,
    which raises on ``None``. Tests and standalone tools may pre-set a value,
    which resolution then honors as-is."""
    # [prefix_match_unit] Prefix Caching（前缀缓存）哈希匹配的最小 Token 边界粒度（即 hash_block_size）。
    # - 每隔 prefix_match_unit 个 Token 计算一次前缀块哈希。
    # - 在 Attention+Mamba 混合模型中，物理 block_size 可能因页大小对齐被迫拉大（如 1024），
    #   此时可将 prefix_match_unit 设得更细（如 32，须整除所有 KV 缓存组的 block_size），
    #   从而在大物理块内部实现细粒度前缀命中。注意：它只控制哈希匹配粒度，不改变物理存储粒度。
    prefix_match_unit: int | None = Field(default=None, gt=0)
    """The finest token boundary (in tokens) a prefix-cache hit can land on.

    Prefix-cache keys are computed every `prefix_match_unit` tokens. It can
    be set finer than the physical KV cache block sizes (e.g. 32 vs a
    1024-token hybrid-model block) as long as every KV cache group's
    `block_size` is divisible by it, enabling cache hits at boundaries
    inside a physical block. It controls matching granularity only, not how
    often states are stored.

    This equals to the `hash_block_size` used throughout the KV cache code.
    """
    # [gpu_memory_utilization] 当前 vLLM 实例允许使用的单卡总显存比例上限，取值 (0, 1]，默认 0.92。
    # 引擎启动时会跑一次假数据前向（Memory Profiling），测出模型权重+峰值激活占用后，
    # 按 `GPU总显存 * gpu_memory_utilization - 非KV显存占用` 计算出可用于分配 KV Cache 的空间。
    # 注意这是按单个 vLLM 实例独立计算的上限（例如同卡部署两个实例，可各设为 0.45）。
    gpu_memory_utilization: float = Field(default=0.92, gt=0, le=1)
    """The fraction of GPU memory to be used for the model executor, which can
    range from 0 to 1. For example, a value of 0.5 would imply 50% GPU memory
    utilization. If unspecified, will use the default value of 0.92. This is a
    per-instance limit, and only applies to the current vLLM instance. It does
    not matter if you have another vLLM instance running on the same GPU. For
    example, if you have two vLLM instances running on the same GPU, you can
    set the GPU memory utilization to 0.5 for each instance."""
    # [cache_dtype] KV Cache 的存储数据类型。
    # - "auto"（默认）：跟随模型本身的权重/激活精度（如 FP16 或 BF16）。
    # - 支持低比特量化类型（如 "fp8"/"fp8_e4m3"/"fp8_e5m2"、DeepSeek MLA 专用的 "fp8_ds_mla"、
    #   逐 Token-Head 动态缩放的 "int8_per_token_head"/"int4_per_token_head"、"nvfp4" 等），
    #   可成倍压缩 KV 显存占用（提高并发与上下文长度），并减轻 Decode 阶段的显存带宽瓶颈。
    cache_dtype: CacheDType = "auto"
    """Data type for kv cache storage. If "auto", will use model data type.
    CUDA 11.8+ supports fp8 (=fp8_e4m3) and fp8_e5m2. ROCm (AMD GPU) supports
    fp8 (=fp8_e4m3). Intel Gaudi (HPU) supports fp8 (using fp8_inc).
    Some models (namely DeepSeekV3.2) default to fp8, set to bfloat16 to use
    bfloat16 instead, this is an invalid option for models that do not default
    to fp8.
    "nvfp4_4over6" uses the NVFP4 layout and selects between max/6 and max/4
    scales per 16 values by minimizing squared reconstruction error.
    """
    # [is_attention_free] 模型是否为纯无 Attention 架构（例如纯 Mamba / SSM 模型）。
    # 主要由 ModelConfig 检测模型结构后同步复制到这里，用于跳过标准 Attention KV 分配逻辑。
    is_attention_free: bool = False
    """Whether the model is attention-free. This is primarily set in
    `ModelConfig` and that value should be manually duplicated here."""
    # [num_gpu_blocks_override] 手动强制覆盖 GPU 物理块总数。
    # 若非 None，将忽略显存 Profiling 算出的 num_gpu_blocks 直接采用该值，主要用于测试抢占逻辑。
    num_gpu_blocks_override: int | None = None
    """Number of GPU blocks to use. This overrides the profiled `num_gpu_blocks`
    if specified. Does nothing if `None`. Used for testing preemption."""
    # [sliding_window] 滑动窗口注意力（Sliding Window Attention）的窗口长度（Token 数）。
    # 由 ModelConfig 同步而来；启用后单层仅需保留最近窗口内的 KV 块，滑出窗口的历史旧块可回收复用。
    sliding_window: int | None = None
    """Sliding window size for the KV cache. This is primarily set in
    `ModelConfig` and that value should be manually duplicated here."""
    # [enable_prefix_caching] 是否启用自动前缀缓存（Automatic Prefix Caching, APC），V1 默认开启（True）。
    # 开启后通过哈希表（BlockPool）索引已算好的完整 KV 块，多请求共享 System Prompt 或多轮对话前缀时
    # 可直接命中复用物理块，跳过重复的 Prefill 计算，显著降低 TTFT。
    enable_prefix_caching: bool = True
    """Whether to enable prefix caching."""
    # [prefix_caching_hash_algo] Prefix Caching 计算前缀块哈希时使用的序列化与哈希算法：
    # - "sha256"（默认）：Pickle 序列化 + SHA-256 密码学哈希，安全性最高，多租户防碰撞串数据；
    # - "sha256_cbor"：规范化 CBOR 序列化 + SHA-256，支持跨进程/跨语言（如外部路由）可复现确定性哈希；
    # - "xxhash"：Pickle + 128 位 xxHash，CPU 哈希计算更快但非密码学安全；
    # - "xxhash_cbor"：规范化 CBOR + xxHash，兼顾高速与跨语言可复现性。
    prefix_caching_hash_algo: PrefixCachingHashAlgo = "sha256"
    """Set the hash algorithm for prefix caching:

    - "sha256" uses Pickle for object serialization before hashing. This is the current
      default, as SHA256 is the most secure choice to avoid potential hash collisions.
    - "sha256_cbor" provides a reproducible, cross-language compatible hash. It
      serializes objects using canonical CBOR and hashes them with SHA-256.
    - "xxhash" uses Pickle serialization with xxHash (128-bit) for faster,
      non-cryptographic hashing. Requires the optional ``xxhash`` package.
      IMPORTANT: Use of a hashing algorithm that is not considered  cryptographically
      secure theoretically increases the risk of hash collisions, which can cause
      undefined behavior or even leak private information in multi-tenant environments.
      Even if collisions are still very unlikely, it is important to consider your
      security risk tolerance against the performance benefits before turning this on.
    - "xxhash_cbor" combines canonical CBOR serialization with xxHash for
      reproducible hashing. Requires the optional ``xxhash`` package."""
    # [prefix_cache_retention_interval] 针对滑动窗口和 Mamba 缓存组的前缀缓存检查点保留间隔（Token 数）。
    # 因为 Mamba 递推状态无法任意位置截断回退，只能从保留了快照的检查点恢复：
    # - 0（默认）：仅保留关键语义边界检查点（最新回放边界、共享前缀分叉点）；
    # - 正整数（须为调度器块大小的倍数）：按该 Token 间隔额外保留周期性检查点；
    # - None：在每个块边界密集保留所有检查点。
    prefix_cache_retention_interval: int | None = Field(default=0, ge=0)
    """Token interval between retained sliding-window and Mamba prefix-cache
    checkpoints. ``0`` retains only semantic checkpoints, including the latest
    replay boundary and shared-prefix junctions. Positive values additionally
    retain periodic checkpoints at the specified interval, which must be a
    multiple of the scheduler block size. ``None`` retains checkpoints densely.
    Applies only to sliding-window and Mamba cache groups."""
    # [kv_cache_dtype_skip_layers] 开启 KV Cache 量化时，指定跳过量化（保持原始高精度）的层列表。
    # 支持填层索引（如 '0', '2'）或注意力类型名（如 'sliding_window'），用于修复敏感层的量化掉点。
    kv_cache_dtype_skip_layers: list[str] = field(default_factory=list)
    """Layer patterns to skip KV cache quantization. Accepts layer indices
    (e.g., '0', '2', '4') or attention type names (e.g., 'sliding_window')."""
    # [mamba_page_size_padded] 混合模型（Mamba + Attention）中 Mamba 单页字节数的对齐填充覆盖值。
    # V1 统一物理块池要求不同缓存组共享相同的物理页字节大小，借此将 Mamba 页与 Attention 页精确对齐。
    mamba_page_size_padded: int | None = None
    """ Optional override for mamba page size; used by hybrid mamba/attention
    models to ensure exact alignment with attention page size."""
    # [skip_page_size_padded] 配置了 kv_cache_dtype_skip_layers 时，未量化的跳过层单块字节数与
    # 量化的主层不同，块对齐阶段用该字段将跳过层的页大小向上填充对齐到主层页大小。
    skip_page_size_padded: int | None = None
    """Optional override for the page size of layers skipped from KV cache
    quantization (``--kv-cache-dtype-skip-layers``); set during block-size
    alignment so unquantized skip layers pad up to the quantized primary's
    page."""
    # [mamba_block_size] Mamba 状态缓存的连续 Token 块大小。
    # 仅在开启 Prefix Caching 时允许手动指定，且必须是 8 的整数倍（对齐 causal_conv1d 算子要求）。
    mamba_block_size: int | None = Field(default=None, gt=0)
    """Size of a contiguous cache block in number of tokens for mamba cache.
    Can be set only when prefix caching is enabled.
    Value must be a multiple of 8 to align with causal_conv1d kernel."""
    # [mamba_cache_dtype] Mamba 状态缓存（同时作用于卷积状态 conv_state 与状态空间 ssm_state）
    # 的存储数据类型；"auto" 时根据模型配置自动推导（float32 / float16 / bfloat16）。
    mamba_cache_dtype: MambaDType = "auto"
    """The data type to use for the Mamba cache (both the conv as well as the
    ssm state). If set to 'auto', the data type will be inferred from the model
    config."""
    # [mamba_ssm_cache_dtype] 单独覆盖 Mamba 中体量更大的 ssm_state 缓存精度（conv_state 仍受
    # mamba_cache_dtype 控制）；"auto" 表示跟随 mamba_cache_dtype。
    mamba_ssm_cache_dtype: MambaDType = "auto"
    """The data type to use for the Mamba cache (ssm state only, conv state will
    still be controlled by mamba_cache_dtype). If set to 'auto', the data type
    for the ssm state will be determined by mamba_cache_dtype."""
    # [mamba_cache_mode] Mamba 层的状态快照缓存策略：
    # - "none"：不保存前缀快照（关闭 Prefix Caching 时使用）；
    # - "align"：仅在每个调度步末尾且恰好位于 i * block_size 块边界时保存状态（开启 Prefix
    #   Caching 时的默认策略，避免中间步无谓的状态写回开销）；
    # - "all"（已废弃）：在所有 i * block_size 边界都保存状态。
    mamba_cache_mode: MambaCacheMode = "none"
    """The cache strategy for Mamba layers:

    - "none": set when prefix caching is disabled.
    - "all": cache the mamba state of all tokens at position i * block_size.
    - "align": only cache the mamba state of the last token of each scheduler step and
      when the token is at position i * block_size. This is the default when prefix
      caching is enabled.
    """
    # [enable_mamba_fine_grained_prefix_cache] 在 Mamba "align" 模式 + EAGLE 投机解码 +
    # prefix_match_unit < mamba_block_size 场景下，除了在 Prompt 尾部打点外，还在观察到投机分支
    # 恢复的共享前缀分叉点（Junction）额外保存检查点，提高细粒度前缀复用率。
    enable_mamba_fine_grained_prefix_cache: bool = False
    """Also register a Mamba "align" checkpoint at the shared-prefix junction --
    where an EAGLE/MTP sibling was observed to resume -- instead of only at the
    prompt tail. Off by default; only takes effect with `mamba_cache_mode`
    "align", EAGLE on the Mamba group, and a prefix match unit smaller than the
    Mamba block size."""
    # [replayssm_buffer_len] Mamba2 ReplaySSM 算子维护的近期 SSM 输入逻辑缓冲长度 B（默认 16）。
    replayssm_buffer_len: int = Field(default=16, gt=0)
    """ReplaySSM logical history length B for Mamba2. Triton uses B physical
    rows and FlashInfer uses B+1. Kimi-K3 speculative decode does not use B.
    Default 16."""
    # [use_replayssm] 是否在常规（非投机）Decode 阶段启用 Mamba2 ReplaySSM 优化算子：
    # 每步仅缓存轻量级的近期 SSM 输入、跳过昂贵的完整 SSM 大状态写回，只在缓冲满/Flush 时写回检查点。
    use_replayssm: bool = False
    """Use the ReplaySSM Mamba2 decode kernel: cache recent SSM inputs and skip
    the per-step full-state store, writing the checkpoint back only on flush.
    Requires mamba_cache_mode 'none' or 'align' (prefix caching) and the Triton
    or FlashInfer mamba backend; standard (non-speculative) decode only. In align
    mode flushes are most efficient when mamba_block_size is a multiple of
    replayssm_buffer_len, but this is not required."""
    # [use_kda_recoverssm] 内部派生标记：Kimi-K3 KDA 线性注意力是否启用 RecoverSSM 投机解码恢复。
    use_kda_recoverssm: bool = field(default=False, init=False)
    """Whether Kimi-K3 KDA uses RecoverSSM speculative decode."""

    # Will be set after profiling.
    # [num_gpu_blocks] 显存 Profiling 完成后由引擎回填：实际在设备端（GPU，或 CPU 后端主存）分配的物理块总数。
    num_gpu_blocks: int | None = field(default=None, init=False)
    """The number of blocks to allocate for GPU memory."""
    # [num_cpu_blocks] 显存 Profiling 完成后回填：在主机 CPU 内存分配的块总数。
    num_cpu_blocks: int | None = field(default=None, init=False)
    """The number of blocks to allocate for CPU memory."""

    # Set after KV cache initialization.
    # [kv_cache_size_tokens] KV Cache 初始化后回填：单个 DP 引擎可容纳的总 Token 容量
    # （按多 KV Cache Group 精确折算，避免混合模型直接用 num_gpu_blocks * block_size 算错）。
    kv_cache_size_tokens: int | None = field(default=None, init=False)
    """Per-DP-engine KV cache capacity in tokens (group-aware). Uses
    group-aware capacity since num_gpu_blocks * block_size can be wrong
    for hybrid models where requests occupy multiple KV cache groups."""
    # [kv_cache_max_concurrency] KV Cache 初始化后回填：当所有请求都跑满 max_model_len 长度时，
    # 单个 DP 引擎的 KV Cache 理论上最多能同时承载的并发请求数（用于启动日志打印与容量参考）。
    kv_cache_max_concurrency: float | None = field(default=None, init=False)
    """Per-DP-engine maximum concurrency at max_model_len tokens."""

    # [kv_sharing_fast_prefill] 针对跨层共享 KV Cache 的架构（如 YOCO、Gemma3n），允许复用了前层 KV
    # 的后继层在 Prefill 阶段跳过冗余 Token 计算，并为其重写专用的 Attention Metadata。
    kv_sharing_fast_prefill: bool = False
    """In some KV sharing setups, e.g. YOCO (https://arxiv.org/abs/2405.05254),
    some layers can skip tokens corresponding to prefill. This flag enables
    attention metadata for eligible layers to be overridden with metadata
    necessary for implementing this optimization in some models (e.g. Gemma3n)
    """

    # [kv_cache_memory_bytes] 按字节数精确指定每张 GPU 分配给 KV Cache 的显存容量。
    # 默认为 None（自动根据 gpu_memory_utilization 测算推导）；一旦显式设置，将忽略 gpu_memory_utilization。
    kv_cache_memory_bytes: int | None = None
    """Size of KV Cache per GPU in bytes. By default, this is set to None
    and vllm can automatically infer the kv cache size based on
    gpu_memory_utilization. However, users may want to manually specify
    the kv cache memory size. kv_cache_memory_bytes allows more fine-grain
    control of how much memory gets used when compared with using
    gpu_memory_utilization. Note that kv_cache_memory_bytes
    (when not-None) ignores gpu_memory_utilization"""

    # [kv_offloading_size] KV Cache CPU Offloading 缓冲区总大小（单位 GiB；TP > 1 时为所有 TP Rank 之和）。
    # 默认为 None（关闭 KV 卸载）；设置后会把 GPU 换出/历史前缀 KV 块异步卸载到主机 CPU 内存中做二级缓存。
    kv_offloading_size: float | None = None
    """Size of the KV cache offloading buffer in GiB. When TP > 1, this is
    the total buffer size summed across all TP ranks. By default, this is set
    to None, which means no KV offloading is enabled. When set, vLLM will
    enable KV cache offloading to CPU using the kv_offloading_backend."""

    # [kv_offloading_backend] KV Cache 卸载所使用的后端引擎：
    # "native"（vLLM 原生 CPU Offloading 连接器）或 "lmcache"（外部 LMCache），仅在设置了 kv_offloading_size 时激活。
    kv_offloading_backend: KVOffloadingBackend = "native"
    """The backend to use for KV cache offloading. Supported backends include
    'native' (vLLM native CPU offloading), 'lmcache'.
    KV offloading is only activated when kv_offloading_size is set."""

    def compute_hash(self) -> str:
        """
        WARNING: Whenever a new field is added to this config,
        ensure that it is included in the factors list if
        it affects the computation graph.

        Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.
        """
        ignored_factors = {
            # Runtime/derived knobs that don't affect compiled graph shape
            "gpu_memory_utilization",
            "kv_cache_memory_bytes",
            "is_attention_free",
            "num_gpu_blocks_override",
            "enable_prefix_caching",
            "prefix_caching_hash_algo",
            "prefix_cache_retention_interval",
            # Prefix-caching implementation detail (doesn't affect compiled graph).
            "prefix_match_unit",
            "enable_mamba_fine_grained_prefix_cache",
            "mamba_page_size_padded",
            "skip_page_size_padded",
            "user_specified_block_size",
            "user_specified_mamba_block_size",
            "_block_size_resolved",
            # Post-init/derived counters
            "num_gpu_blocks",
            "num_cpu_blocks",
            "kv_cache_size_tokens",
            "kv_cache_max_concurrency",
            # WIP feature toggle not impacting compiled graph shape
            "kv_sharing_fast_prefill",
        }

        from vllm.config.utils import get_hash_factors, hash_factors

        factors = get_hash_factors(self, ignored_factors)
        return hash_factors(factors)

    def metrics_info(self):
        # convert cache_config to dict(key: str, value: str) for prometheus
        # metrics info
        return {key: str(value) for key, value in self.__dict__.items()}

    # [_block_size_resolved] 内部防重入守卫标记：防止 CacheConfig 嵌套进 VllmConfig 时被 Pydantic
    # 二次触发 _apply_block_size_default 校验器，从而避免将默认填充的 block_size 误判为用户显式指定。
    _block_size_resolved: bool = field(default=False, init=False)
    """Guard against pydantic re-running _apply_block_size_default."""

    @field_validator("block_size", mode="wrap")
    @classmethod
    def _skip_none_validation(cls, value: Any, handler: Callable) -> Any:
        if value is None:
            return value
        return handler(value)

    @model_validator(mode="after")
    def _apply_block_size_default(self) -> "CacheConfig":
        # Pydantic re-runs validators when CacheConfig is nested inside
        # another pydantic model (e.g. VllmConfig). Guard against that.
        if self._block_size_resolved:
            return self
        self._block_size_resolved = True
        if self.block_size is None:
            self.block_size = self.DEFAULT_BLOCK_SIZE
        else:
            self.user_specified_block_size = True
        if self.mamba_block_size is not None:
            self.user_specified_mamba_block_size = True
        return self

    @field_validator("mamba_cache_mode", mode="after")
    @classmethod
    def _validate_mamba_cache_mode(cls, mode: MambaCacheMode) -> MambaCacheMode:
        if mode == "all":
            logger.warning_once(
                "Mamba cache mode 'all' is deprecated and will be removed in an "
                "upcoming release. If this is a problem, please open an issue "
                "at https://github.com/vllm-project/vllm/issues."
            )
        return mode

    @field_validator("cache_dtype", mode="after")
    @classmethod
    def _validate_cache_dtype(cls, cache_dtype: CacheDType) -> CacheDType:
        if kv_cache_uses_per_token_head_scales(cache_dtype):
            logger.info(
                "Using %s data type to store kv cache. It reduces the GPU "
                "memory footprint and boosts the performance. "
                "Dynamic per-token-head scales will be computed at runtime.",
                str(cache_dtype),
            )
        elif is_quantized_kv_cache(cache_dtype):
            logger.info(
                "Using %s data type to store kv cache. It reduces the GPU "
                "memory footprint and boosts the performance. "
                "Meanwhile, it may cause accuracy drop without a proper "
                "scaling factor",
                str(cache_dtype),
            )
        return cache_dtype

    def get_resolved_kv_cache_layout(self) -> KVCacheLayout:
        if self.kv_cache_layout is None:
            raise ValueError(
                "KV cache layout has not been resolved yet; it is resolved once "
                "by the engine core (resolve_kv_cache_layout) unless explicitly "
                "set by the user."
            )
        return _layout_from_name(self.kv_cache_layout)
