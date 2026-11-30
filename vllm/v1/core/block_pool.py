# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from vllm.distributed.kv_events import (
    MEDIUM_GPU,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    ExternalBlockHash,
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    generate_block_hash_extra_keys,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
    resolve_block_hashes,
)
from vllm.v1.request import Request

logger = init_logger(__name__)


class BlockHashToBlockMap:
    """从“链式前缀 hash + group_id”定位一个或多个物理块。

    常见情况一个 key 只有一个块，值直接存 KVCacheBlock，避免为每项再创建
    dict；只有相同内容被不同请求各自计算过时才升级为 ``block_id -> block``
    的字典。这里故意不做物理块去重：请求页表一旦发给 worker 应保持只追加，
    不能在块填满后悄悄改成另一个相同内容的 block ID。

    索引中的块既可能仍被请求引用，也可能 ``ref_cnt==0`` 挂在 free queue
    等待惰性驱逐。命中前必须由 manager ``touch``，不能只凭查表结果假定所有权。
    """

    def __init__(self):
        self._cache: dict[
            BlockHashWithGroupId, KVCacheBlock | dict[int, KVCacheBlock]
        ] = {}

    def get_one_block(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
        """返回 key 下任意一个等价块，不改变其引用计数。

        多副本内容等价，prefix lookup 不关心选哪个 block ID；真正采用发生在
        容量检查后的 ``BlockPool.touch``。不存在时返回 None。
        """
        blocks = self._cache.get(key)
        if blocks is not None:
            if isinstance(blocks, KVCacheBlock):
                return blocks
            if isinstance(blocks, dict):
                return next(iter(blocks.values()))
            self._unexpected_blocks_type(blocks)
        return None

    def contain(self, key: BlockHashWithGroupId, block_id: int) -> bool:
        """判断指定物理块是否已经登记在该 hash key 下。

        partial hash 与 full hash 晋升路径用它避免重复插入；纯查询，不改变
        单值/字典表示。
        """
        blocks = self._cache.get(key)
        if blocks is None:
            return False
        if isinstance(blocks, KVCacheBlock):
            return blocks.block_id == block_id
        if isinstance(blocks, dict):
            return block_id in blocks
        self._unexpected_blocks_type(blocks)
        return False

    def insert(self, key: BlockHashWithGroupId, block: KVCacheBlock) -> None:
        """登记块；遇到同 key 第二个物理副本时把值升级为字典。

        调用方必须先设置块自身 hash 元数据。本函数只维护反向索引，不调整
        ref_cnt 或 free queue；重复 block_id 会覆盖为同一对象。
        """
        blocks = self._cache.get(key)
        if blocks is None:
            # When key is not found, attach a single block to the key
            self._cache[key] = block
        elif isinstance(blocks, KVCacheBlock):
            # If there's a block with the same key, merge the original block
            # and the new block into a dict
            self._cache[key] = {blocks.block_id: blocks, block.block_id: block}
        elif isinstance(blocks, dict):
            # If it's already a dict, simply insert the block
            blocks[block.block_id] = block
        else:
            self._unexpected_blocks_type(blocks)

    def pop(self, key: BlockHashWithGroupId, block_id: int) -> KVCacheBlock | None:
        """仅删除 key 下指定 block_id，并在仍有副本时保留其余映射。

        BlockPool 驱逐一个物理块时调用。单值 ID 不匹配会把原值放回，避免
        意外删除别的块；返回值用于确认该映射确实存在。
        """
        blocks = self._cache.pop(key, None)
        if blocks is None:
            # block_hash not found in the cache
            return None
        # TODO(Jialin): If key is found, block_id should always present
        # in blocks. We currently keep the original behaviour for safety.
        #
        # Will add block_id == blocks.block_id assertion and
        # use del blocks[block_id] instead as followup.
        if isinstance(blocks, KVCacheBlock):
            if blocks.block_id == block_id:
                return blocks
            # If the single block ID doesn't match, we should put the
            # block back (it should happen rarely)
            self._cache[key] = blocks
            return None
        if isinstance(blocks, dict):
            # Try to pop block_id from the block dict, and if dict still
            # contain blocks, put back to the cache.
            block = blocks.pop(block_id, None)
            if len(blocks) > 0:
                self._cache[key] = blocks
            return block
        self._unexpected_blocks_type(blocks)
        return None

    def __len__(self) -> int:
        return len(self._cache)

    def _unexpected_blocks_type(self, blocks: Any) -> None:
        raise AssertionError(f"Invalid KV cache block type {type(blocks)}")


class BlockPool:
    """控制面物理块号分配器与 prefix-cache 索引。

    ``blocks[k]`` 对应每个 worker 本地 KV 显存池中的第 k 页；本类不持有
    显存。一个侵入式双向链表同时保存普通空闲块和 ``ref_cnt==0`` 的缓存
    驱逐候选，因而可 O(1) 从队头分配、从中间 touch 命中块。

    释放完整块时保留 hash 和 GPU 内容，并把它放到队尾；只有块号即将分给
    新内容时才惰性删除旧 hash。这样空闲容量与前缀缓存使用同一批页，无需
    预留固定缓存区。block 0 被保留为 null/padding 哨兵，不再分给普通请求；
    它仍对应池中的保留 ID，不能理解成“完全没有 GPU 存储”。

    Args:
        num_gpu_blocks: worker 容量分析得到的总页数，包含 null block。
        enable_caching: 是否启用跨请求前缀索引。
        hash_block_size: Request 计算链式 hash 的 token 粒度。
        enable_kv_cache_events: 是否为外部消费者记录存储/删除事件。
        metrics_collector: 可选的块驻留指标收集器。
        medium: 事件中报告的存储介质。
    """

    def __init__(
        self,
        num_gpu_blocks: int,
        enable_caching: bool,
        hash_block_size: int,
        enable_kv_cache_events: bool = False,
        metrics_collector: KVCacheMetricsCollector | None = None,
        medium: str = MEDIUM_GPU,
    ):
        """预创建固定数量的块元数据、空闲链表、hash 索引和 null block。

        KVCacheCoordinator 初始化时调用一次。所有真实块对象从此不再创建或
        销毁，只在链表、请求页表和 hash 表之间移动引用。初始链表按 block ID
        排序，随后顺序由“无哈希优先复用、缓存块 LRU 驱逐”策略维护。
        """
        assert isinstance(num_gpu_blocks, int) and num_gpu_blocks > 0
        self.num_gpu_blocks = num_gpu_blocks
        self.medium = medium
        self.enable_caching = enable_caching
        self.hash_block_size = hash_block_size
        # 每个元数据对象都回指本池，支持延迟释放列表混合多个池时分流。
        self.blocks: list[KVCacheBlock] = [
            KVCacheBlock(idx, pool=self) for idx in range(num_gpu_blocks)
        ]

        # 链表初始含全部块。紧接着摘掉 ID 0 作为永久 null；若期间没有其他
        # 分配，第一次请求会从 ID 1 开始取得块，但运行中绝不能依赖连续 ID。
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)

        # 正向 hash 索引和按 block_id 收集附加 partial hash 的反向索引。
        self.cached_block_hash_to_block: BlockHashToBlockMap = BlockHashToBlockMap()
        self.cached_block_hashes_by_block: dict[int, set[BlockHashWithGroupId]] = {}

        # null block 只作为页表空洞/图填充的合法 ID；不进入正常 ref_cnt 和
        # free queue 生命周期，释放代码也绝不能把它重新排队。
        self.null_block = self.free_block_queue.popleft()
        self.null_block.is_null = True

        self.enable_kv_cache_events = enable_kv_cache_events
        self.kv_event_queue: list[KVCacheEvent] = []

        self.metrics_collector = metrics_collector
        # Callbacks for blocks released with ``unpin_blocks`` whose contents
        # are still being read until the pool reuses them.
        self._reuse_watchers: dict[int, Callable[[KVCacheBlock], None]] = {}

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        """按同一个前缀 hash 同时查询指定 group 的物理块候选。

        hash key 会附加 group_id，防止不同布局误共享。只要任一 group 缺失就
        返回 None，保证返回边界对这些 group 全部可用；有重复物理副本时任选
        一个。返回块尚未 touch，可能 ``ref_cnt==0`` 且仍在 free queue。

        Args:
            block_hash: 包含从序列起点到当前块的链式内容 hash。
            kv_cache_group_ids: 必须在该边界同时命中的 group。

        Returns:
            与 group_ids 顺序一致的候选块；任一 miss 时为 None。
        """
        cached_blocks = []
        for group_id in kv_cache_group_ids:
            block_hash_with_group_id = make_block_hash_with_group_id(
                block_hash, group_id
            )
            block = self.cached_block_hash_to_block.get_one_block(
                block_hash_with_group_id
            )
            if not block:
                # 不返回部分结果，调用方只能采用所有请求 group 都有效的边界。
                return None
            cached_blocks.append(block)
        return cached_blocks

    def cache_full_blocks(
        self,
        request: Request,
        blocks: list[KVCacheBlock],
        num_cached_blocks: int,
        num_full_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
        block_mask: list[bool] | None = None,
    ) -> None:
        """把请求页表中新填满的一段块发布到 prefix hash 索引。

        SingleTypeKVCacheManager 传入上次已发布块数和当前完整块数，本函数只
        处理半开区间 ``[num_cached_blocks, num_full_blocks)``。Request 已按
        token 块预计算链式 hash；这里把 hash 绑定到物理块并插入反向索引，
        不复制 GPU KV 数据，也不改变 ref_cnt。普通 Qwen2 的 mask 为 None，
        因而每个完整真实块都可成为后续请求的命中入口。

        Args:
            request: 提供 token、预计算 hash 及事件附加键。
            blocks: 本 group 的完整请求页表。
            num_cached_blocks: 已扫描/发布到的逻辑块下标。
            num_full_blocks: 当前完整块的结束下标。
            block_size: 本 group 每页覆盖的 token 数。
            kv_cache_group_id: 加入 hash key 的 group 编号。
            block_mask: 可选的逐新块可达掩码；False 的稀疏块不发布。
        """
        # decode 未跨整块边界时直接返回，这是最常见的热路径。
        if num_cached_blocks >= num_full_blocks:
            return
        new_full_blocks = blocks[num_cached_blocks:num_full_blocks]
        assert block_mask is None or len(block_mask) == len(new_full_blocks)
        block_hashes = resolve_block_hashes(
            request.block_hashes, self.hash_block_size, block_size
        )

        # resolve 后第 i 项标识“截至第 i 个 group 块末端”的完整前缀。
        new_block_hashes = block_hashes[num_cached_blocks:]
        new_hashes: list[ExternalBlockHash] | None = (
            [] if self.enable_kv_cache_events else None
        )
        for i, blk in enumerate(new_full_blocks):
            # null 没有真实可复用内容；稀疏 mask=False 表示该位置即使有内容，
            # lookup 规则也永远不会用到，插表只会浪费索引和驻留空间。
            if blk.is_null or (block_mask is not None and not block_mask[i]):
                continue
            block_hash = new_block_hashes[i]
            # 记录 hash 代表的累计 token 边界，统计/partial 晋升不能只靠块号算。
            num_hash_tokens = (num_cached_blocks + i + 1) * block_size

            block_hash_with_group_id = make_block_hash_with_group_id(
                block_hash, kv_cache_group_id
            )
            if blk.block_hash is not None:
                # 普通完整块第一次到这里应无 hash；已有 hash 的合法情况是同一
                # 页先注册过块内 partial 边界，现在填满并晋升为 full 边界。
                assert (
                    blk.block_hash_num_tokens is not None
                    and blk.block_hash_num_tokens < num_hash_tokens
                )
                removed_hashes = self._remove_cached_block_hashes(blk)
                self._emit_block_removed_events(removed_hashes)
            self._insert_block_hash(
                block_hash_with_group_id,
                blk,
                num_tokens=num_hash_tokens,
            )
            if new_hashes is not None:
                new_hashes.append(maybe_convert_block_hash(block_hash))

        if self.enable_kv_cache_events:
            if num_cached_blocks == 0:
                parent_block_hash: ExternalBlockHash | None = None
            else:
                parent_block_hash = maybe_convert_block_hash(
                    block_hashes[num_cached_blocks - 1]
                )

            # Calculate token range for the blocks being cached
            start_token_idx = num_cached_blocks * block_size
            end_token_idx = num_full_blocks * block_size

            # Generate extra keys for each block individually.
            # Each block may have different extra_keys (e.g., different MM
            # features, or cache_salt only for the first block).
            # Skip null/masked-out blocks to match the length of new_hashes.
            extra_keys_list: list[tuple[Any, ...] | None] = []
            curr_mm_idx = 0
            for i in range(num_cached_blocks, num_full_blocks):
                if blocks[i].is_null:
                    continue
                if block_mask is not None and not block_mask[i - num_cached_blocks]:
                    continue
                block_start = i * block_size
                block_end = block_start + block_size
                extra_keys, curr_mm_idx = generate_block_hash_extra_keys(
                    request, block_start, block_end, curr_mm_idx
                )
                extra_keys_list.append(extra_keys)

            self.kv_event_queue.append(
                self._build_block_stored_event(
                    request,
                    block_hashes=new_hashes,
                    parent_block_hash=parent_block_hash,
                    start_token_idx=start_token_idx,
                    end_token_idx=end_token_idx,
                    block_size=block_size,
                    kv_cache_group_id=kv_cache_group_id,
                    extra_keys_list=extra_keys_list,
                )
            )

    def _build_block_stored_event(
        self,
        request: Request,
        block_hashes: list[ExternalBlockHash] | None,
        parent_block_hash: ExternalBlockHash | None,
        start_token_idx: int,
        end_token_idx: int,
        block_size: int,
        kv_cache_group_id: int,
        extra_keys_list: list[tuple[Any, ...] | None],
    ) -> BlockStored:
        """Build a ``BlockStored`` KV event for ``request``.

        Shared by ``cache_full_blocks`` (newly cached blocks) and
        ``emit_cached_block_events`` (prefix-cache-reused blocks) so both emit
        identical event shapes for downstream consumers.
        """
        return BlockStored(
            block_hashes=block_hashes,
            parent_block_hash=parent_block_hash,
            token_ids=request.all_token_ids[start_token_idx:end_token_idx],
            block_size=block_size,
            lora_id=request.lora_request.adapter_id if request.lora_request else None,
            medium=self.medium,
            lora_name=request.lora_request.name if request.lora_request else None,
            extra_keys=extra_keys_list if extra_keys_list else None,
            group_idx=kv_cache_group_id,
            session_id=request.session_id,
        )

    def emit_cached_block_events(
        self,
        request: Request,
        num_cached_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
    ) -> None:
        """Generate BlockStored events for blocks reused from prefix cache.

        Unlike cache_full_blocks(), this does NOT modify block state —
        the blocks are already cached. It only generates events so that
        external consumers (e.g. gateway) can learn about reused blocks.

        Args:
            request: The request whose prefix cache blocks were reused.
            num_cached_blocks: Number of blocks that were cache hits.
            block_size: Number of tokens per block.
            kv_cache_group_id: The KV cache group ID.
        """
        if not self.enable_kv_cache_events or num_cached_blocks == 0:
            return

        block_hashes = resolve_block_hashes(
            request.block_hashes, self.hash_block_size, block_size
        )

        # Collect external hashes and extra_keys for cached blocks.
        cached_hashes: list[ExternalBlockHash] = []
        extra_keys_list: list[tuple[Any, ...] | None] = []
        curr_mm_idx = 0
        for i in range(num_cached_blocks):
            block_start = i * block_size
            block_end = block_start + block_size
            cached_hashes.append(maybe_convert_block_hash(block_hashes[i]))
            extra_keys, curr_mm_idx = generate_block_hash_extra_keys(
                request, block_start, block_end, curr_mm_idx
            )
            extra_keys_list.append(extra_keys)

        if not cached_hashes:
            return

        # Prefix-cache hits always form a contiguous prefix starting at block 0,
        # so the first (and thus the whole group's) parent block hash is None.
        parent_block_hash: ExternalBlockHash | None = None
        start_token_idx = 0
        end_token_idx = num_cached_blocks * block_size

        logger.debug(
            "EmitCachedBlock event: block_size=%d, "
            "num_cached_blocks=%d, parent_block_hash=%s, "
            "token_ids_len=%d, group_idx=%s",
            block_size,
            num_cached_blocks,
            parent_block_hash,
            len(request.all_token_ids[start_token_idx:end_token_idx]),
            kv_cache_group_id,
        )

        self.kv_event_queue.append(
            self._build_block_stored_event(
                request,
                block_hashes=cached_hashes,
                parent_block_hash=parent_block_hash,
                start_token_idx=start_token_idx,
                end_token_idx=end_token_idx,
                block_size=block_size,
                kv_cache_group_id=kv_cache_group_id,
                extra_keys_list=extra_keys_list,
            )
        )

    def cache_partial_block(
        self,
        request: Request,
        block: KVCacheBlock,
        num_tokens: int,
        kv_cache_group_id: int,
        block_size: int,
        replace_existing_hashes: bool = False,
    ) -> BlockHashWithGroupId | None:
        """Register a partial prefix-cache entry for an existing block.

        Prefix-cache keys normally identify full cache blocks. A partial entry
        makes an existing cache block reachable from a fine-grained prefix
        boundary inside that block without allocating or copying a new
        ``KVCacheBlock``.

        The partial entry is lookup metadata owned by ``block``. If ``block``
        has no primary hash, the key becomes its primary hash. If the block
        already has a primary hash, the partial entry is tracked in
        ``cached_block_hashes_by_block`` so eviction, reset, and promotion can
        remove every hash key that points to the block.

        Args:
            request: Request whose token IDs and block hashes define the
                partial entry.
            block: Existing cache block to make reachable from the partial
                prefix boundary.
            num_tokens: Prefix length represented by the partial entry. It
                must be a positive multiple of ``self.hash_block_size`` and
                cannot exceed the request's computed block hashes.
            kv_cache_group_id: KV cache group that owns the partial entry.
            block_size: Cache block size for the owning group. The partial
                entry hash itself is always the prefix-chain hash at
                ``num_tokens``; ``block_size`` is used to assert that the
                entry is partial within the owning cache block.
            replace_existing_hashes: Whether the block contents were replaced
                and all existing cache entries must be removed before the new
                entry is registered.

        Returns:
            The hash key with group ID if a partial entry can be registered;
            otherwise ``None`` for null blocks.
        """
        if block.is_null:
            return None

        assert block_size % self.hash_block_size == 0
        assert replace_existing_hashes or (
            block_size > self.hash_block_size and num_tokens % block_size != 0
        )
        block_hash = self._get_partial_block_hash(request, num_tokens)
        num_hash_blocks = num_tokens // self.hash_block_size
        block_hash_with_group_id = make_block_hash_with_group_id(
            block_hash, kv_cache_group_id
        )
        already_cached = block.block_hash == block_hash_with_group_id or (
            self.cached_block_hash_to_block.contain(
                block_hash_with_group_id, block.block_id
            )
        )
        if replace_existing_hashes:
            removed_hashes = self._remove_cached_block_hashes(block)
            self._emit_block_removed_events(removed_hashes)
            already_cached = False
        elif (
            not already_cached
            and block.block_hash is not None
            and block.block_hash_num_tokens is not None
            and block.block_hash_num_tokens < num_hash_blocks * self.hash_block_size
        ):
            removed_hashes = self._remove_cached_block_hashes(block)
            self._emit_block_removed_events(removed_hashes)
        self._insert_block_hash(
            block_hash_with_group_id,
            block,
            num_tokens=num_hash_blocks * self.hash_block_size,
        )
        if self.enable_kv_cache_events and not already_cached:
            parent_hash, block_start = self._get_partial_block_parent_hash_and_start(
                request, num_tokens
            )
            parent_block_hash = (
                maybe_convert_block_hash(parent_hash)
                if parent_hash is not None
                else None
            )
            block_end = num_tokens
            curr_mm_idx = -1 if block_start > 0 else 0
            extra_keys, _ = generate_block_hash_extra_keys(
                request, block_start, block_end, curr_mm_idx
            )
            self.kv_event_queue.append(
                BlockStored(
                    block_hashes=[maybe_convert_block_hash(block_hash)],
                    parent_block_hash=parent_block_hash,
                    token_ids=request.all_token_ids[block_start:block_end],
                    block_size=block_end - block_start,
                    lora_id=request.lora_request.adapter_id
                    if request.lora_request
                    else None,
                    medium=self.medium,
                    lora_name=request.lora_request.name
                    if request.lora_request
                    else None,
                    extra_keys=[extra_keys],
                    group_idx=kv_cache_group_id,
                    session_id=request.session_id,
                )
            )
        return block_hash_with_group_id

    def _get_partial_block_hash(
        self,
        request: Request,
        num_tokens: int,
    ) -> BlockHash:
        assert num_tokens % self.hash_block_size == 0
        num_hash_blocks = num_tokens // self.hash_block_size
        assert 0 < num_hash_blocks <= len(request.block_hashes)

        # Each hash_block_size hash chains over its full prefix, so the partial
        # entry for any group block size is the hash at that prefix boundary.
        return request.block_hashes[num_hash_blocks - 1]

    def _get_partial_block_parent_hash_and_start(
        self,
        request: Request,
        num_tokens: int,
    ) -> tuple[BlockHash | None, int]:
        num_hash_blocks = num_tokens // self.hash_block_size
        parent_hash = (
            request.block_hashes[num_hash_blocks - 2] if num_hash_blocks > 1 else None
        )
        block_start = (num_hash_blocks - 1) * self.hash_block_size
        return parent_hash, block_start

    def _remove_cached_block_hashes(
        self,
        block: KVCacheBlock,
    ) -> list[BlockHashWithGroupId]:
        block_hashes: list[BlockHashWithGroupId] = []
        if block.block_hash is not None:
            block_hashes.append(block.block_hash)
        block_hashes.extend(self.cached_block_hashes_by_block.pop(block.block_id, ()))
        if not block_hashes:
            return []

        removed_hashes: list[BlockHashWithGroupId] = []
        for block_hash in block_hashes:
            if (
                self.cached_block_hash_to_block.pop(block_hash, block.block_id)
                is not None
            ):
                removed_hashes.append(block_hash)
        block.reset_hash()
        return removed_hashes

    def _emit_block_removed_events(
        self,
        block_hashes: list[BlockHashWithGroupId],
    ) -> None:
        if not self.enable_kv_cache_events:
            return
        for block_hash in block_hashes:
            self.kv_event_queue.append(
                BlockRemoved(
                    block_hashes=[maybe_convert_block_hash(get_block_hash(block_hash))],
                    medium=self.medium,
                    group_idx=get_group_id(block_hash),
                )
            )

    def _insert_block_hash(
        self,
        block_hash_with_group_id: BlockHashWithGroupId,
        block: KVCacheBlock,
        num_tokens: int | None,
    ) -> None:
        if block.block_hash == block_hash_with_group_id:
            return

        if self.cached_block_hash_to_block.contain(
            block_hash_with_group_id, block.block_id
        ):
            return

        if block.block_hash is None:
            block.set_block_hash(block_hash_with_group_id, num_tokens=num_tokens)
        else:
            self.cached_block_hashes_by_block.setdefault(block.block_id, set()).add(
                block_hash_with_group_id
            )
        self.cached_block_hash_to_block.insert(block_hash_with_group_id, block)

    def move_block_hashes(
        self,
        src_block: KVCacheBlock,
        dst_block: KVCacheBlock,
    ) -> None:
        """Re-point ``src_block``'s prefix-cache entries to ``dst_block``.

        Used when the request owning ``src_block`` keeps writing into it
        : the prefix cache holds a private copy (``dst_block``)
        under the same hashes instead. Entries stay live; no events emitted.
        """
        assert dst_block.block_hash is None
        assert dst_block.block_id not in self.cached_block_hashes_by_block
        num_tokens = src_block.block_hash_num_tokens
        for block_hash in self._remove_cached_block_hashes(src_block):
            # `num_tokens` only applies to the first (primary) insertion.
            self._insert_block_hash(block_hash, dst_block, num_tokens=num_tokens)

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """从 free queue 队头取得块号，并把每块变为一个请求的独占引用。

        调用者通常已做容量预测，这里仍防御性检查。队头可能是无哈希空块，
        也可能是最应驱逐的缓存块；后一种只有在确定要复用其 block ID 时才
        删除旧 hash，这就是惰性驱逐。函数不主动按新请求内容查 prefix
        cache；命中采用必须走 ``get_cached_block`` + ``touch``。

        Args:
            num_blocks: 要从空闲计数中扣除的页数。

        Returns:
            按队列顺序取得、``ref_cnt==1`` 的块。
        """
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        # popleft_n 只改链表和计数，不创建新块对象。
        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)

        if self._reuse_watchers:
            # connector/offload 可能仍把 ref_cnt==0 的块当只读源；块号真正
            # 复用前通知它停止读取。
            self._notify_reuse(ret)

        if self.enable_caching:
            for block in ret:
                # 只有此刻才从 prefix 索引删除旧内容；释放时刻仍保留可命中性。
                self._maybe_evict_cached_block(block)
                assert block.ref_cnt == 0
                block.ref_cnt += 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        else:
            for block in ret:
                assert block.ref_cnt == 0
                block.ref_cnt += 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        return ret

    def _notify_reuse(self, blocks: Iterable[KVCacheBlock]) -> None:
        for block in blocks:
            watcher = self._reuse_watchers.pop(block.block_id, None)
            if watcher is not None:
                watcher(block)

    def unpin_blocks(
        self,
        blocks: Iterable[KVCacheBlock],
        on_reuse: Callable[[KVCacheBlock], None],
    ) -> None:
        """Release references to blocks that stay readable until reused.

        The blocks become last-resort eviction candidates regardless of prefix
        caching: they join the tail of the free queue and count as free.
        ``on_reuse`` fires when ``get_new_blocks`` hands a block out (or the
        cache is reset), so the caller can stop reading it.
        """
        released: list[KVCacheBlock] = []
        for block in blocks:
            assert block.ref_cnt > 0 and not block.is_null
            block.ref_cnt -= 1
            self._reuse_watchers[block.block_id] = on_reuse
            if block.ref_cnt == 0:
                released.append(block)
        self.free_block_queue.append_n(released)

    def _maybe_evict_cached_block(self, block: KVCacheBlock) -> bool:
        """删除指向一个物理块的所有 full/partial hash，并清空块 hash 元数据。

        get_new_blocks 即将覆写旧内容、显式 connector 驱逐和全局清理路径会
        调用。只改前缀索引，不改 ref_cnt/链表；因此正在使用的块也可被
        “取消缓存”而继续服务原请求。返回值表示是否真的存在 hash。

        Args:
            block: 其旧内容不应再被新请求命中的物理块。

        Returns:
            至少删除一个 hash 时为 True。
        """
        # Clean up metrics tracking first to prevent leaks
        if self.metrics_collector:
            self.metrics_collector.on_block_evicted(block)

        evicted_hashes = self._remove_cached_block_hashes(block)
        if not evicted_hashes:
            # The block doesn't have hash, eviction is not needed
            return False

        self._emit_block_removed_events(evicted_hashes)
        return True

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        """让新请求正式共享一组 prefix-cache 命中块。

        lookup 阶段只取得候选；容量门禁成功后才调用这里。若块 ``ref_cnt=0``，
        它仍是 free queue 中的驱逐候选，必须先 O(1) 摘链再加引用；若已有
        请求持有，则只增加计数。hash 与 GPU 内容保持不变。

        Args:
            blocks: 即将加入新请求页表的连续命中块。
        """
        for block in blocks:
            # null 不应来自 hash lookup；判断保留了底层哨兵的特殊生命周期。
            if block.ref_cnt == 0 and not block.is_null:
                self.free_block_queue.remove(block)
            block.ref_cnt += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_accessed(block)

    def is_block_writable(self, block: KVCacheBlock) -> bool:
        """Return whether a block can be mutated by its sole owner."""
        return not block.is_null and block.ref_cnt == 1 and block.block_hash is None

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        """释放请求引用，并按是否可命中把归零块放到不同队列端。

        输入顺序已经表达驱逐优先级；SingleType manager 会按请求尾到头传入。
        每块先 ``ref_cnt -= 1``，只有降到 0 才重新成为可分配容量。无 hash
        尾块 prepend 到队头以 LIFO 方式尽快覆写；带 hash 完整块 append 到
        队尾，形成 LRU 式最长驻留。仍被其他请求共享的块不入队。

        Args:
            ordered_blocks: 从最应先驱逐到最应后驱逐的块迭代器。
        """
        # 延迟释放可能把多个 pool 的块拼在一起；先按 owner 分流，避免把块
        # 挂进错误链表。
        blocks_to_evict_last = []
        blocks_to_evict_first = []
        other_pools: dict[BlockPool, list[KVCacheBlock]] = {}
        for block in ordered_blocks:
            if block.pool is not None and block.pool is not self:
                other_pools.setdefault(block.pool, []).append(block)
                continue
            block.ref_cnt -= 1
            if block.ref_cnt == 0 and not block.is_null:
                if block.block_hash is None or not self.enable_caching:
                    # 不可命中的页没有保留价值；优先复用也改善近期显存局部性。
                    blocks_to_evict_first.append(block)
                else:
                    # hash 保持有效，放队尾让后续同前缀请求有更长命中窗口。
                    blocks_to_evict_last.append(block)

        # 批量接口保持输入相对顺序，不在热路径逐块调整链表哨兵。
        self.free_block_queue.prepend_n(blocks_to_evict_first)
        self.free_block_queue.append_n(blocks_to_evict_last)
        for pool, blocks in other_pools.items():
            pool.free_blocks(blocks)

    def evict_blocks(self, block_ids: set[int]) -> None:
        """evict blocks from the prefix cache by their block IDs.

        only evicts blocks that are currently cached (have a hash). blocks
        with ref_cnt > 0 are not freed from the block pool, only evicted
        from the prefix cache hash table.

        Args:
            block_ids: Set of block IDs to evict from cache.
        """
        for block_id in block_ids:
            assert block_id < len(self.blocks), (
                f"Invalid block_id {block_id} >= {len(self.blocks)}. "
                f"This indicates a bug in the KV connector - workers should "
                f"only report block IDs that were allocated by the scheduler."
            )
            block = self.blocks[block_id]
            self._maybe_evict_cached_block(block)

    def reset_prefix_cache(self) -> bool:
        """在没有活动请求时清除所有 hash、指标和外部读取观察者。

        权重变化后旧 KV 失效，不能只保留物理内容。重置要求除永久 null block
        外所有块都已回到 free queue；否则清掉运行请求的 hash/观察者会破坏
        生命周期，函数返回 False。成功后块仍为空闲，不重新创建链表。

        Returns:
            安全完成重置时为 True；仍有在用块时为 False。
        """
        # num_gpu_blocks 包含已从 free queue 永久摘除的 null block，所以正常
        # 空闲状态的“非空闲块数”恰好为 1。
        num_used_blocks = self.num_gpu_blocks - self.get_num_free_blocks()
        if num_used_blocks != 1:  # The null block is always marked as used
            logger.warning(
                "Failed to reset prefix cache because some "
                "blocks (%d) are not freed yet",
                num_used_blocks - 1,
            )
            return False

        # 先断开全局索引，使重置期间不可能再查到旧内容。
        self.cached_block_hash_to_block = BlockHashToBlockMap()
        self.cached_block_hashes_by_block.clear()
        if self._reuse_watchers:
            self._notify_reuse(
                [self.blocks[block_id] for block_id in list(self._reuse_watchers)]
            )

        # 再清每块正向元数据，恢复 hash 索引与块对象的一致性。
        for block in self.blocks:
            block.reset_hash()

        if self.metrics_collector:
            self.metrics_collector.reset()

        logger.info("Successfully reset prefix cache")

        if self.enable_kv_cache_events:
            self.kv_event_queue.append(AllBlocksCleared())

        return True

    def get_num_free_blocks(self) -> int:
        """返回 free queue 中可立即分配或驱逐的页数。

        其中既含无内容空块，也含 ``ref_cnt==0``、仍可 prefix 命中的缓存块；
        两者都能被 get_new_blocks 使用，所以都是可分配容量。
        """
        return self.free_block_queue.num_free_blocks

    def get_usage(self) -> float:
        """返回被活动引用占用、暂时不能分配的真实页比例。

        分母排除永久 null block，分子由 free queue 反推。已缓存但 ref_cnt==0
        的页算空闲，因为压力来临时可立即惰性驱逐；因此这不是“仍含有效缓存
        内容”的比例，而是调度容量使用率。
        """
        total_gpu_blocks = self.num_gpu_blocks - 1
        if not total_gpu_blocks:
            return 0
        return 1.0 - (self.get_num_free_blocks() / total_gpu_blocks)

    def take_events(self) -> list[KVCacheEvent]:
        """Atomically takes all events and clears the queue.

        Returns:
            A list of KV cache events.
        """
        if not self.enable_kv_cache_events:
            return []
        events = self.kv_event_queue
        self.kv_event_queue = []
        return events
