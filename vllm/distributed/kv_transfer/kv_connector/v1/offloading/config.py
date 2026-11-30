# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Translate vLLM KV cache metadata for native offloading backends."""

# 将上层 VllmConfig / KVCacheConfig 翻译为底层 vllm.v1.kv_offload 子系统独立的 OffloadingConfig 边界转换模块。
# 核心负责核定四件跨多卡并行的关键拓扑契约：
#   1. 块与卸载单元换算（blocks_per_chunk）：校验每个卸载块是单卡 GPU 块大小的整数倍，且与哈希粒度 tokens_per_hash 整除对齐；
#   2. 单物理块字节账本（worker_kv_bytes_per_block）：准确推算单 Worker 上 1 个 GPU 物理块横跨所有被选缓存组的总字节数；
#   3. 单机 MLA 共享内存全复制去重模式（replicated_layout）：单节点多进程 TP 下 MLA 各卡 KV 完全相同，允许仅由 rank 0 向共享 /dev/shm 写入一份副本；
#   4. 跨并行度可移植认证（is_parallelism_agnostic & canonical_layout）：判定生成的卸载数据能否被不同 TP 度（例如 TP=4 写入、TP=8 读取）的外部实例安全加载。

from typing import TYPE_CHECKING

from vllm.utils.math_utils import round_up
from vllm.v1.core.kv_cache_utils import (
    resolve_dcp_kv_block_size,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    FullAttentionSpec,
    KVCacheGroupRole,
    KVCacheSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    iter_layer_specs,
)
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec


def get_offloading_group_ids(kv_cache_config: "KVCacheConfig") -> tuple[int, ...]:
    # 筛选参与本卸载连接器的 KV Cache Group 下标列表：常规模式下全选所有组；开启 HiSparse 主机稀疏缓存时仅卸载索引器组 HISPARSE_INDEXER。
    if kv_cache_config.hisparse_host_num_blocks is None:
        return tuple(range(len(kv_cache_config.kv_cache_groups)))
    return tuple(
        group_id
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
        if group.role is KVCacheGroupRole.HISPARSE_INDEXER
    )


def _group_kv_bytes_per_block(group: "KVCacheGroupSpec") -> int:
    """Return the physical bytes occupied by one block of a cache group.

    Worker configs may retain ``UniformTypeKVCacheSpecs`` while scheduler
    configs flatten that wrapper to one representative per-layer spec.  Keep
    the result invariant across those two representations.
    """
    # 计算单个缓存组内 1 个逻辑块在当前 Worker 上占据的总物理字节数（兼容未展平的 UniformTypeKVCacheSpecs 与已展平的单层代表 Spec）。
    spec = group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return spec.page_size_bytes
    return spec.page_size_bytes * len(group.layer_names)


def build_offloading_config(
    vllm_config: "VllmConfig",
    kv_cache_config: "KVCacheConfig",
) -> OffloadingConfig:
    """Translate vLLM configuration into the native offloading boundary."""
    # 由 OffloadingConnector.__init__ 在 Scheduler 与 Worker 双端共同调用的配置构建入口。
    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    extra_config = kv_transfer_config.kv_connector_extra_config
    assert kv_transfer_config.engine_id is not None
    engine_id = kv_transfer_config.engine_id

    # 步骤 1：解析各选中缓存组在考虑 Decode Context Parallel (DCP) 序列切分放大后的每块有效 token 数，并校验可被哈希块粒度整除。
    parallel_config = vllm_config.parallel_config
    selected_groups = tuple(
        (group_id, kv_cache_config.kv_cache_groups[group_id])
        for group_id in get_offloading_group_ids(kv_cache_config)
    )
    if not selected_groups:
        raise ValueError("KV offloading found no eligible cache groups.")
    groups = tuple(
        OffloadingGroupConfig(
            group_id=group_id,
            tokens_per_block=resolve_dcp_kv_block_size(
                group.kv_cache_spec,
                parallel_config.decode_context_parallel_size,
            ),
            layer_names=tuple(group.layer_names),
        )
        for group_id, group in selected_groups
    )

    _, tokens_per_hash = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
    for group in groups:
        assert group.tokens_per_block % tokens_per_hash == 0, (
            f"tokens_per_block={group.tokens_per_block} not divisible by "
            f"tokens_per_hash={tokens_per_hash}. "
            f"Hybrid models (e.g. Mamba+Attention) need "
            f"--enable-prefix-caching to align block sizes."
        )

    # 步骤 2：解析每个卸载单元（Chunk）包含多少个连续 GPU 物理块（支持直接传 blocks_per_chunk，或传 token 数的 block_size 自动整除换算）。
    blocks_per_chunk = 1
    blocks_per_chunk_config = extra_config.get("blocks_per_chunk")
    tokens_per_chunk = extra_config.get("block_size")

    if blocks_per_chunk_config is not None and tokens_per_chunk is not None:
        raise ValueError(
            "Specify only one of 'block_size' or 'blocks_per_chunk' "
            "in kv_connector_extra_config."
        )

    if blocks_per_chunk_config is not None:
        blocks_per_chunk = int(blocks_per_chunk_config)

        if blocks_per_chunk <= 0:
            raise ValueError("'blocks_per_chunk' must be greater than 0.")

    elif tokens_per_chunk is not None:
        tokens_per_chunk_int = int(tokens_per_chunk)

        unique_tokens_per_block = {group.tokens_per_block for group in groups}

        assert len(unique_tokens_per_block) == 1, (
            "If 'block_size' is specified in kv_connector_extra_config, "
            "there must be at least one KV cache group, "
            "and all groups must have the same block size."
        )

        tokens_per_block = unique_tokens_per_block.pop()
        if tokens_per_chunk_int % tokens_per_block == 0:
            blocks_per_chunk = tokens_per_chunk_int // tokens_per_block
        else:
            raise ValueError(
                f"'block_size'={tokens_per_chunk_int} in kv_connector_extra_config "
                f"must be a multiple of the GPU KV cache block size "
                f"({tokens_per_block} tokens). Use "
                f"{round_up(tokens_per_chunk_int, tokens_per_block)} instead, or set "
                f"'blocks_per_chunk' to express the chunk size in blocks."
            )

    # 步骤 3：计算单 Worker 上单个物理块的总字节数（全组均被选中时直接用底层统一分配大小整除总块数，部分组选中时按组累加）。
    worker_kv_bytes_per_block = 0
    all_groups_selected = len(selected_groups) == len(kv_cache_config.kv_cache_groups)
    if (
        all_groups_selected
        and kv_cache_config.num_blocks > 0
        and kv_cache_config.kv_cache_tensors
    ):
        # Every KVCacheTensor describes placement within the same backing allocation,
        # so its size is the total, not a per-tensor share.
        total_gpu_kv_bytes = kv_cache_config.kv_cache_tensors[0].size
        worker_kv_bytes_per_block = total_gpu_kv_bytes // kv_cache_config.num_blocks
    elif kv_cache_config.num_blocks > 0:
        worker_kv_bytes_per_block = sum(
            _group_kv_bytes_per_block(group) for _, group in selected_groups
        )

    # 步骤 4：判定是否满足单机多进程纯 TP 下的 DeepSeek MLA 共享复制布局（replicated_layout）：
    # MLA 在无 CP 时每张 TP 卡上的压缩潜在 KV 逐字节完全一致；开启此标志后全组共享同一块 /dev/shm 内存区，仅由 rank 0 负责写入，其余卡零拷贝共享读取，节省 (TP-1)/TP 主机内存与写带宽。
    single_group_spec = (
        kv_cache_config.kv_cache_groups[0].kv_cache_spec
        if len(kv_cache_config.kv_cache_groups) == 1
        else None
    )
    replicated_layout = (
        vllm_config.model_config.use_mla
        # Exact type: fail closed on wrappers and sliding-window variants.
        and type(single_group_spec) is MLAAttentionSpec
        # Page accounting: one MLA page per layer, no packed/mixed rows.
        and worker_kv_bytes_per_block > 0
        and worker_kv_bytes_per_block
        == single_group_spec.page_size_bytes
        * len(kv_cache_config.kv_cache_groups[0].layer_names)
        # Safe MVP boundary: TP-only, no other parallel axes.
        and parallel_config.tensor_parallel_size > 1
        and parallel_config.pipeline_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and parallel_config.world_size == parallel_config.tensor_parallel_size
        # Shared /dev/shm mmap layout is single-node mp only.
        and parallel_config.distributed_executor_backend == "mp"
        and parallel_config.nnodes_within_dp == 1
    )

    canonical_layout = bool(extra_config.get("canonical_layout", False))

    # 步骤 5：判定卸载出去的缓存页是否天然与并行切分无关（is_parallelism_agnostic，决定二级远端存储键名是否需要带上并行拓扑隔离前缀）：
    #   - 未开启 canonical_layout 时：仅当单一非 MLA 全注意力组按头精确无冗余切分（num_kv_heads * tp_size == total_kv_heads）且无 CP 时才成立；
    #   - 开启 canonical_layout 时：各卡在搬运时会自动通过 CopyRun 将头分片重排拼回完整的全头规范页，因此放宽至所有可由 canonical_mapping 认证的 MLA / GQA 复制配置。
    # Only a single non-MLA full-attention group with genuinely head-sharded
    # pages is parallelism-invariant: replicated latent or GQA heads,
    # per-token-head scales, CP token sharding, and the V2 model runner's
    # layout are all excluded.
    is_parallelism_agnostic = (
        not vllm_config.use_v2_model_runner
        and single_group_spec is not None
        and isinstance(single_group_spec, FullAttentionSpec)
        and not isinstance(single_group_spec, MLAAttentionSpec)
        and single_group_spec.num_kv_heads * parallel_config.tensor_parallel_size
        == vllm_config.model_config.get_total_num_kv_heads()
        and not single_group_spec.kv_quant_mode.is_per_token_head
        and parallel_config.decode_context_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
    )
    # Canonical pages are topology-free, so the gate widens to every config
    # whose mappings derive portable, group by group; certification happens
    # per layer at registration and create_worker fails closed on this flag.
    if canonical_layout and not is_parallelism_agnostic:
        tp_size = parallel_config.tensor_parallel_size
        total_kv_heads = vllm_config.model_config.get_total_num_kv_heads()

        def spec_certifiable(spec: KVCacheSpec) -> bool:
            """Conservative static mirror of _layer_mapping's per-layer checks."""
            if not isinstance(spec, AttentionSpec):
                return False
            if spec.kv_quant_mode.is_per_token_head:
                return False
            if type(spec) is MLAAttentionSpec:
                return (
                    spec.tokens_per_state == 1
                    and spec.real_page_size_bytes % spec.block_size == 0
                )
            if isinstance(spec, (SlidingWindowMLASpec, MLAAttentionSpec)):
                return False
            if not isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
                return False
            return (
                total_kv_heads % tp_size == 0 or tp_size % total_kv_heads == 0
            ) and spec.num_kv_heads == max(1, total_kv_heads // tp_size)

        # UniformTypeKVCacheSpecs groups (e.g. MLA plus its DSA indexer) hold
        # one spec per layer; certify per layer, as the mapping derivation does.
        layer_specs = [
            spec
            for group in kv_cache_config.kv_cache_groups
            for spec in iter_layer_specs(group.kv_cache_spec)
        ]
        is_parallelism_agnostic = (
            len(layer_specs) > 0
            and all(spec_certifiable(spec) for spec in layer_specs)
            and parallel_config.decode_context_parallel_size == 1
            and parallel_config.prefill_context_parallel_size == 1
            and parallel_config.world_size == tp_size
        )

    kv_events_config = vllm_config.kv_events_config
    cache_dtype = (
        vllm_config.model_config.dtype
        if vllm_config.cache_config.cache_dtype == "auto"
        else vllm_config.cache_config.cache_dtype
    )

    return OffloadingConfig(
        groups=groups,
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        enable_kv_cache_events=(
            kv_events_config is not None and kv_events_config.enable_kv_cache_events
        ),
        extra_config=extra_config,
        engine_id=engine_id,
        model=OffloadingModelConfig(
            name=vllm_config.model_config.model,
            dtype=str(cache_dtype).removeprefix("torch."),
        ),
        cache=OffloadingCacheConfig(
            tokens_per_hash=tokens_per_hash,
            blocks_per_chunk=blocks_per_chunk,
        ),
        parallel=OffloadingParallelConfig(
            rank=parallel_config.rank,
            world_size=parallel_config.world_size,
            tp_size=parallel_config.tensor_parallel_size,
            pp_size=parallel_config.pipeline_parallel_size,
            pcp_size=parallel_config.prefill_context_parallel_size,
            dcp_size=parallel_config.decode_context_parallel_size,
            data_parallel_index=parallel_config.data_parallel_index,
            data_parallel_size=parallel_config.data_parallel_size,
            data_parallel_rank_local=parallel_config.data_parallel_rank_local,
            is_parallelism_agnostic=is_parallelism_agnostic,
        ),
        replicated_layout=replicated_layout,
        canonical_layout=canonical_layout,
        kv_cache_layout=vllm_config.cache_config.kv_cache_layout,
    )
