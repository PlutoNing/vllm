# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, overload

from vllm.distributed.kv_events import BlockStored, KVCacheEvent
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator,
    get_kv_cache_coordinator,
)
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import KVCacheBlock, KVCacheBlockCopy
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    CrossAttentionSpec,
    EncoderOnlyAttentionSpec,
    KVCacheConfig,
    MambaSpec,
    get_kv_cache_spec_kind,
    get_kv_cache_spec_sliding_window,
)
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


@dataclass
class KVCacheBlocks:
    """调度器与 KV 缓存内部实现之间的块表快照。

    外层下标是 KV cache group，内层序列按 token 位置保存块元数据。普通
    Qwen2 的所有 decoder 层使用同一种全注意力布局，因此通常只有一个
    group；这里保留多组形式，是为了让调度器不必知道混合注意力模型的细节。
    本对象只包装 ``KVCacheBlock`` 引用，不拥有块，也不改变引用计数；
    真正的所有权变化只能通过 coordinator/manager/BlockPool 完成。
    """

    blocks: tuple[Sequence[KVCacheBlock], ...]
    """``blocks[group_id][logical_block_index]`` 对应一个逻辑 token 区间。

    group 放在外层，避免假定所有 group 的 block size 和块数都相同。非空组
    通常是可变的 ``list``；没有新块时复用只读空 ``tuple``，避免每个 decode
    步都创建短命空列表并给 Python GC 增压。
    """

    def __add__(self, other: "KVCacheBlocks") -> "KVCacheBlocks":
        """按 group 拼接两个块集合，并返回新的包装对象。

        调度器用它合并同一请求在不同阶段得到的块差量。两个操作数必须来自
        同一份 KV cache 配置，所以 group 数和顺序一致；这里只复制 Python
        容器，不触碰块的 ``ref_cnt``，块仍由底层 manager 持有。
        """
        return KVCacheBlocks(
            tuple(
                # 转成 list，确保即使输入是共享空 tuple，结果也可独立持有。
                list(itertools.chain(blk1, blk2))
                for blk1, blk2 in zip(self.blocks, other.blocks)
            )
        )

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[False] = False,
        *,
        group_ids: Sequence[int] | None = None,
    ) -> tuple[list[int], ...]: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[True] = True,
        *,
        group_ids: Sequence[int] | None = None,
    ) -> tuple[list[int], ...] | None: ...

    def get_block_ids(
        self,
        allow_none: bool = False,
        *,
        group_ids: Sequence[int] | None = None,
    ) -> tuple[list[int], ...] | None:
        """把控制面的块对象转换成可发送给 worker 的整数页表。

        SchedulerOutput 不能把带链表指针和引用计数的 ``KVCacheBlock`` 直接
        发给 worker；worker 只需要稳定的物理块号。``group_ids`` 可选择部分
        group，``allow_none`` 则把“所有所选组均无新增块”压缩为 ``None``，
        让普通 decode 步不产生无意义的页表更新。

        Args:
            allow_none: 所有所选 group 都为空时是否返回 ``None``。
            group_ids: 要导出的 group；默认按原顺序导出全部 group。

        Returns:
            每个 group 的 block ID 列表；允许压缩且全空时返回 ``None``。
        """
        # 切片只改变本次导出的视图，不改变原始 group 顺序或块所有权。
        groups = (
            self.blocks
            if group_ids is None
            else tuple(self.blocks[group_id] for group_id in group_ids)
        )
        # ``None`` 是 worker 侧“页表没有差量”的协议值，不等同于零个 group。
        if allow_none and all(len(group) == 0 for group in groups):
            return None
        return tuple([blk.block_id for blk in group] for group in groups)

    def get_unhashed_block_ids(self) -> list[int]:
        """返回单 group 中尚不能作为前缀缓存入口的块号。

        该辅助接口只服务单组布局，因此先断言 group 数。``block_hash is
        None`` 通常表示块尚未填满，或旧内容已经被驱逐；调用方可据此区分
        可复用的完整前缀块和本请求私有的可写尾块。
        """
        assert len(self.blocks) == 1, "Only one group is supported"
        return [block.block_id for block in self.blocks[0] if block.block_hash is None]

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        """按 group 返回未哈希的真实块号，供多组布局做后续处理。

        ``null_block`` 也没有哈希，但它只是页表空洞/填充哨兵，既不能写入也
        不能被当作新分配块处理，因此必须排除。返回值不修改块状态。
        """
        return [
            [
                block.block_id
                for block in group
                if block.block_hash is None and not block.is_null
            ]
            for group in self.blocks
        ]

    def new_empty(self) -> "KVCacheBlocks":
        """创建 group 形状相同、但每组都为空的结果。

        这适合在保留 group 数量这一协议结构的同时清空块差量。内层使用不可变
        空 tuple，调用方不能误把块追加到共享空对象；本函数不接触原对象中的块。
        """
        return KVCacheBlocks(tuple(() for _ in range(len(self.blocks))))


class KVCacheManager:
    """EngineCore 调度进程中的 KV cache 控制面入口。

    它不持有 GPU 张量，只维护“请求的逻辑 token 区间映射到哪些物理块号”。
    Scheduler 在 prefill 入场、每次 decode 扩容、请求结束或抢占时调用它；
    结果经 SchedulerOutput 发往 worker，worker 再把块号用于 GPU 页表寻址。
    普通 Qwen2 会选择单 group 的 FullAttentionManager；ROCm 与 CUDA 在这里
    共用完全相同的 CPU 路径，9070 XT 的差异只在下游显存布局和注意力内核。

    注意 ``enable_caching`` 指“跨请求的前缀缓存”是否开启，不是是否使用
    KV cache。自回归 Qwen2 即使关闭前缀缓存，仍会为当前请求分配和使用 KV。
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        scheduler_block_size: int,
        hash_block_size: int,
        max_in_flight_tokens: int | None = None,
        enable_caching: bool = True,
        use_eagle: bool = False,
        num_prefill_lookahead: int = 0,
        log_stats: bool = False,
        enable_kv_cache_events: bool = False,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
        metrics_collector: KVCacheMetricsCollector | None = None,
        watermark: float = 0.0,
        enable_mamba_fine_grained_prefix_cache: bool = False,
    ) -> None:
        """建立块池、按模型布局选择 coordinator，并初始化统计与空结果。

        Scheduler 构造时调用一次；此时 worker 已完成 KV cache 容量分析并把
        ``KVCacheConfig`` 传回控制面，但尚未接纳请求。普通单卡 Qwen2 中，
        ``kv_cache_groups`` 只有一个 FullAttention group，工厂会选择
        ``UnitaryKVCacheCoordinator``。所有状态只由调度线程修改，无需锁；
        GPU 是否执行完由 Scheduler 的步骤栅栏负责，不能靠这里的 ``ref_cnt``。
        """
        self.max_model_len = max_model_len
        # 兼容未显式提供上限的调用方。Scheduler 正常会给出真实的在途 token
        # 上限；回退到 max_model_len 等价于不额外收紧可回收布局的准入上限。
        if max_in_flight_tokens is None:
            max_in_flight_tokens = max_model_len

        # 这些开关只影响控制面是否登记前缀哈希、发事件和记指标；它们不会
        # 创建 GPU 内存。真正的显存页已由 worker 按 kv_cache_config 分配。
        self.enable_caching = enable_caching
        self.enable_kv_cache_events = enable_kv_cache_events
        self.use_eagle = use_eagle
        self.log_stats = log_stats
        self.metrics_collector = metrics_collector
        # 仅在请求了日志时维护命中统计，避免热路径无条件更新计数器。
        self.prefix_cache_stats = PrefixCacheStats() if log_stats else None

        # 工厂按“禁用前缀缓存 / 单 group / 多种 group”选择 coordinator。
        # 以 Qwen2 单组路径为例，coordinator 继续创建一个
        # FullAttentionManager 和一个共享 BlockPool。
        self.coordinator = get_kv_cache_coordinator(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            max_in_flight_tokens=max_in_flight_tokens,
            use_eagle=self.use_eagle,
            enable_caching=self.enable_caching,
            enable_kv_cache_events=enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.metrics_collector,
            num_prefill_lookahead=num_prefill_lookahead,
        )
        # 细粒度 Mamba 前缀缓存要求四个条件同时成立，确保 Scheduler 切出的
        # chunk 边界确实能被 manager 登记。普通 Qwen2 没有 Mamba/EAGLE，
        # 此值恒为 False，阅读主路径时可跳过这一特性。
        self.mamba_fine_grained_prefix_cache = (
            enable_mamba_fine_grained_prefix_cache
            and bool(self.coordinator.eagle_group_ids)
            and self.coordinator.enable_partial_hash_hits
            and self.coordinator.num_reprefillable_tokens == 0
        )
        if self.mamba_fine_grained_prefix_cache:
            for manager in self.coordinator.single_type_managers:
                if isinstance(manager, MambaManager):
                    manager.fine_grained_prefix_cache = True
        # 下面保存 coordinator 已建好的静态拓扑。block_pool 是控制面总账本；
        # TP>1 时各 worker 的 GPU 池使用相同块号，而不是每个 rank 各自分配。
        self.num_kv_cache_groups = len(kv_cache_config.kv_cache_groups)
        self.block_pool = self.coordinator.block_pool
        # 只有可能暂存“比全局共同命中更长前缀”的稀疏组进入此集合。Qwen2 的
        # FullAttentionManager 不保留分歧命中，因此通常得到空 tuple。
        self.retained_hit_group_ids = tuple(
            manager.kv_cache_group_id
            for manager in self.coordinator.single_type_managers
            if manager.retains_longer_hit
        )
        self.kv_cache_config = kv_cache_config

        # watermark 只影响等待/恢复请求的准入：例如总块数 1000、watermark
        # 为 0.01 时，必须额外留下 10 块，避免一个新 prefill 把运行中 decode
        # 的扩容余量吃光。默认 0 不保留这层余量。
        assert watermark >= 0.0, "watermark must be non-negative"
        self.watermark_blocks = int(watermark * kv_cache_config.num_blocks)
        # BlockPool 只认识 group_id；事件对外发送前由本类补上注意力类型和
        # sliding-window 语义，避免底层池反向依赖模型配置。
        self.kv_cache_event_metadata = tuple(
            (
                get_kv_cache_spec_kind(group.kv_cache_spec).value,
                get_kv_cache_spec_sliding_window(group.kv_cache_spec),
            )
            for group in kv_cache_config.kv_cache_groups
        )

        # decode 大多数步仍落在已有尾块内，不会新分块。预构造不可变空结果可
        # 让这些高频调用共享同一对象，既保留 group 形状，又避免 GC 抖动。
        self.empty_kv_cache_blocks = KVCacheBlocks(
            tuple(() for _ in range(self.num_kv_cache_groups))
        )

    @property
    def usage(self) -> float:
        """返回控制面块池的占用比例。

        Scheduler/指标采集读取它判断整体压力。分母排除永久保留的 null block；
        空闲但仍带前缀哈希的块算“空闲”，因为池可在需要时立即驱逐并覆写它。
        """
        return self.block_pool.get_usage()

    def make_prefix_cache_stats(self) -> PrefixCacheStats | None:
        """取走当前统计窗口，并换上一个新的空窗口。

        指标线程周期性调用；返回旧对象而不是原地清零，能让调用方在本轮安全
        序列化旧值。未启用日志时热路径没有统计对象，直接返回 ``None``。
        """
        if not self.log_stats:
            return None
        stats = self.prefix_cache_stats
        self.prefix_cache_stats = PrefixCacheStats()
        return stats

    def prefix_cache_lookup_enabled(self, request: Request) -> bool:
        """判断该请求是否允许读取本地跨请求前缀缓存。

        全局开关关闭时仍使用请求自己的 KV，只是不跨请求复用。请求还可因
        prompt logprobs、某些 pooling 语义或用户参数主动跳过读取；“不读”
        不等于“不写”，后续计算出的完整块仍可能按全局策略登记。
        """
        return self.enable_caching and not request.skip_reading_prefix_cache

    def record_prefix_cache_stats(self, request: Request, num_hits: int) -> None:
        """在请求真正获准入场后记录一次前缀查询结果。

        Scheduler 不在初次探测时立即记数，因为资源不足的请求可能被反复探测。
        只有成功 ``allocate_slots`` 后调用这里，避免把未调度尝试算成请求。
        ``num_hits`` 是命中的 token 数，不是块数。
        """
        if not self.log_stats or not self.prefix_cache_lookup_enabled(request):
            return
        assert self.prefix_cache_stats is not None
        self.prefix_cache_stats.record(
            num_tokens=request.num_tokens,
            num_hits=num_hits,
            preempted=request.num_preemptions > 0,
        )

    def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int, int]:
        """为尚未运行的请求查找本地最长可复用前缀。

        Scheduler 在 waiting 请求首次入场或抢占后重入时调用。普通 Qwen2
        单组路径把请求的链式 block hash 逐块交给 FullAttentionManager 查表；
        返回的块此时只是候选，尚未增加引用计数，真正采用要等
        ``allocate_slots`` 容量检查成功后。即使 prompt 全命中，也必须至少
        重算最后一个 token 取得用于首次采样的 logits。

        Args:
            request: 已含完整 token 列表和预计算 block hash 的请求。

        Returns:
            候选命中块、可跳过计算的 token 数，以及混合稀疏布局需要保留的
            共享前缀边界；普通 Qwen2 的第三项为 0。
        """
        # 禁用或请求级跳过时返回预构造空对象。此处没有创建 req_to_blocks
        # 账本，也没有 touch 任何缓存块，后续 allocate_slots 会按冷启动分配。
        if not self.prefix_cache_lookup_enabled(request):
            return self.empty_kv_cache_blocks, 0, 0

        # 例：block_size=16、prompt 长 32。上限设为 31 后，单组命中长度必须
        # 按 16 对齐，最终只能复用前 16 个 token，而不是 31；这是当前
        # allocate_slots 要求已算 token 块对齐带来的整块重算代价。
        max_cache_hit_length = request.num_tokens - 1
        computed_blocks, num_new_computed_tokens, num_uncached = (
            self.coordinator.find_longest_cache_hit(
                request.block_hashes, max_cache_hit_length
            )
        )

        # “full”报告模式要求外部消费者看到本请求复用的全部块，因此命中时
        # 补发 BlockStored。这里只发事件，不修改块哈希或引用计数。
        if (
            num_new_computed_tokens > 0
            and self.enable_kv_cache_events
            and getattr(request, "kv_cache_report_mode", "incremental") == "full"
        ):
            self.coordinator.emit_cached_block_events(request, computed_blocks)

        # 混合布局中，某个稀疏组可能只命中到共同边界，而全注意力组命中更远。
        # 把“共同命中 + 尚未共同缓存的共享段”记为需保留 junction，防止后续
        # 稀疏淘汰把跨请求可复用的衔接点删掉。单组 num_uncached 恒为 0。
        shared_prefix_boundary = (
            num_new_computed_tokens + num_uncached if num_uncached else 0
        )

        # 统一空结果可避免冷 miss 为每个请求再分配一组空容器。
        blocks = self.create_kv_cache_blocks(computed_blocks)
        return blocks, num_new_computed_tokens, shared_prefix_boundary

    def get_computed_blocks_for_connector(
        self, request: Request
    ) -> tuple[KVCacheBlocks, int, int, bool]:
        """为带 KV connector 的请求查询可能分歧的本地混合布局命中。

        仅 Mamba+全注意力混合模型需要该变体：各 group 在块压力下可能保留到
        不同深度，而 connector 又可能补齐缺失状态。它以全注意力组的命中
        作为本地长度，并用 ``hit_diverged`` 告知 Scheduler：若远端没有补齐，
        必须退回所有 group 共同有效的边界。普通 Qwen2 或没有 connector 时
        直接委托 ``get_computed_blocks``。

        Returns:
            与普通查询相同的三项，再加“group 命中是否分歧”。
        """
        coordinator = self.coordinator
        # Qwen2 是单 FullAttention group，会在这里走快路径；不为不存在的
        # Mamba 状态支付逐 group 查询成本。
        if not (
            self.kv_cache_config.has_mamba_layers
            and isinstance(coordinator, HybridKVCacheCoordinator)
            and coordinator.full_attention_group_id is not None
        ):
            return *self.get_computed_blocks(request), False

        if not self.prefix_cache_lookup_enabled(request):
            return self.empty_kv_cache_blocks, 0, 0, False

        fa_group_id = coordinator.full_attention_group_id
        # 此查询故意不先求所有组的共同最短值，让 connector 有机会用远端数据
        # 填补落后 group。结果仍只是候选，尚未 touch。
        computed, per_group_hits = coordinator.find_longest_cache_hit_per_group(
            request.block_hashes, request.num_tokens - 1
        )
        if any(hit > per_group_hits[fa_group_id] for hit in per_group_hits):
            # 若某稀疏组比全注意力组更深，缺的是完整历史 KV，不能只靠一个
            # 边界状态补齐；直接回到共同命中算法，保证所有组语义一致。
            return *self.get_computed_blocks(request), False

        num_local = per_group_hits[fa_group_id]
        blocks = self.create_kv_cache_blocks(computed)
        # 独立查询无法推导共同前缀 junction，故第三项为 0；最后一项表示至少
        # 一个 group 落后于全注意力组，Scheduler 随后结合远端命中做决策。
        return blocks, num_local, 0, min(per_group_hits) < num_local

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
    ) -> KVCacheBlocks | None:
        """为 prefill、续算和 decode 统一落实本步所需的 KV 槽位。

        Scheduler 已算好本步 token 预算后调用。函数先预测所有 group 的净新增
        块数并做容量检查，成功后才正式采用本地命中块、为 connector 命中分
        空壳块，再为待计算 token 分块。返回值只包含本步新分配的块差量；
        请求的完整页表保存在各 manager 的 ``req_to_blocks`` 中。空间不足
        返回 ``None``，由 Scheduler 决定抢占谁，本函数不自行选择牺牲者。

        以普通 Qwen2、block_size=16、20-token 冷 prompt 为例：prefill 需要
        ``ceil(20/16)=2`` 块；随后位置 20～31 的 decode 复用第二块，不产生
        页表差量；准备计算位置 32 时容量变为 33，才追加第三块。具体 block
        ID 取决于空闲/LRU 队列当前状态，不能假定总是 1、2、3。

        Args:
            request: 其 ``num_computed_tokens`` 是调用前已经完成/承诺的长度。
            num_new_tokens: 本步准备送入模型计算的 token 数。
            num_new_computed_tokens: 本地 prefix cache 新命中的 token 数。
            new_computed_blocks: 上述本地命中的每组块；采用前尚未加引用。
            num_lookahead_tokens: 推测解码额外预留但未必最终接受的槽位数。
            num_external_computed_tokens: connector 已算好、但本地尚无块的长度。
            delay_cache_blocks: 异步接收远端 KV 时暂不登记哈希。
            num_encoder_tokens: encoder-decoder 的 cross-attention 长度；
                decoder-only Qwen2 为 0。
            full_sequence_must_fit: 是否先用完整请求做一次准入容量检查。
            reserved_blocks: 必须留给其他在途请求的空闲块数。
            has_scheduled_reqs: 本步是否已有请求；决定 waiting 请求是否应用
                watermark。

        Returns:
            按 group 包装的新分配块；容量不足时返回 ``None``。

        Raises:
            ValueError: 既没有待计算 token，也没有待接收的外部 KV。
        """
        # 普通前向至少计算一个 token；唯一允许 num_new_tokens==0 的情况是
        # connector 只申请接收槽位。两者皆零通常是 Scheduler 的记账错误。
        if num_new_tokens == 0 and num_external_computed_tokens == 0:
            raise ValueError(
                "num_new_tokens must be greater than 0 when there are no "
                "external computed tokens"
            )

        if new_computed_blocks is not None:
            new_computed_block_list = new_computed_blocks.blocks
            if self.retained_hit_group_ids:
                # 混合模型某些组可能返回比最终采用长度更深的候选命中。按
                # ``ceil(reused / group_block_size)`` 截掉多余尾部，避免 touch
                # 一个当前请求并不会引用的块。普通 Qwen2 不进入该分支。
                reused = num_new_computed_tokens + num_external_computed_tokens
                groups = list(new_computed_block_list)
                for group_id in self.retained_hit_group_ids:
                    manager = self.coordinator.single_type_managers[group_id]
                    groups[group_id] = groups[group_id][
                        : cdiv(reused, manager.block_size)
                    ]
                new_computed_block_list = tuple(groups)
        else:
            # running 请求和冷启动都可能没有候选命中；复用共享空结构。
            new_computed_block_list = self.empty_kv_cache_blocks.blocks

        # ``local`` 包含请求此前已算长度与本次本地命中；``total`` 再加远端
        # 命中。max_model_len 裁剪防止异常 connector 长度让容量计算越界。
        num_local_computed_tokens = (
            request.num_computed_tokens + num_new_computed_tokens
        )
        total_computed_tokens = min(
            num_local_computed_tokens + num_external_computed_tokens,
            self.max_model_len,
        )

        watermark_blocks = 0
        # watermark 只拦截新入场/抢占恢复请求。已经 RUNNING 的 decode 必须
        # 能使用这部分余量扩容，否则“为避免抢占而预留”反而会卡死在途请求。
        # 本步还没有其他请求时也不应用，避免空闲设备因保留余量拒绝首请求。
        if has_scheduled_reqs and request.status in (
            RequestStatus.WAITING,
            RequestStatus.PREEMPTED,
        ):
            watermark_blocks = self.watermark_blocks

        if full_sequence_must_fit:
            # Chunked prefill 平时只看当前 chunk，可能连续准入过多长请求。
            # 此门禁用完整已知序列做一次只读预测，失败时尚未 touch/分配任何块。
            full_num_tokens = min(request.num_tokens, self.max_model_len)

            num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=full_num_tokens,
                new_computed_blocks=new_computed_block_list,
                num_encoder_tokens=num_encoder_tokens,
                total_computed_tokens=total_computed_tokens,
                num_local_computed_tokens=num_local_computed_tokens,
                num_tokens_main_model=full_num_tokens,
                apply_admission_cap=True,
            )
            required_blocks = num_blocks_to_allocate + watermark_blocks
            if required_blocks > self.block_pool.get_num_free_blocks():
                return None

        # 主模型需要覆盖“已算/命中 + 本步新算”；lookahead 只预留写槽，不算
        # 主模型已确认长度。例如 20+1 个主 token、4 个 lookahead，需要 25 个
        # 槽，但后面最多只会把前 21 个已确定 token 登记为可复用前缀。
        num_tokens_main_model = total_computed_tokens + num_new_tokens
        num_tokens_need_slot = min(
            num_tokens_main_model + num_lookahead_tokens, self.max_model_len
        )

        # 先释放滑窗等布局已确定不会再读的块，能减少随后从 LRU 驱逐有价值
        # 前缀的概率。释放依据扣除 num_in_flight_tokens 后的已处理边界：
        # GPU 在途步骤可能仍读旧窗口，推测 token 也可能回滚，不能按乐观的
        # total_computed_tokens 直接释放。Qwen2 全注意力返回跳过数 0，无变化。
        self.coordinator.remove_skipped_blocks(
            request.request_id,
            max(0, total_computed_tokens - request.num_in_flight_tokens),
            num_prompt_tokens=request.num_prompt_tokens,
        )

        num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens_need_slot,
            new_computed_blocks=new_computed_block_list,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=num_local_computed_tokens
            + num_external_computed_tokens,
            num_local_computed_tokens=num_local_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
        )

        # 预测值不仅含真正的新块，还含“当前 ref_cnt==0、采用命中后会从空闲
        # 队列摘走”的缓存块，否则容量检查会把同一块既算命中又算可分配而
        # 双重使用。再扣 connector 预留和 waiting watermark 后判断是否可行。
        available_blocks = self.block_pool.get_num_free_blocks() - reserved_blocks
        required_blocks = num_blocks_to_allocate + watermark_blocks
        if required_blocks > available_blocks:
            # remove_skipped_blocks 的释放无需回滚：这些块按注意力语义已经不可
            # 达，即使本请求本步暂不运行，提前归池仍然安全且能帮助其他请求。
            return None

        if (
            new_computed_block_list is not self.empty_kv_cache_blocks.blocks
            or num_external_computed_tokens > 0
        ):
            # 容量确认后才正式采用命中：本地块 touch 增加引用并加入请求页表；
            # 外部命中则先分配目标空块，稍后由 connector 写入。coordinator
            # 先 touch 所有 group 再分外部块，避免前一组分配驱逐后一组命中。
            self.coordinator.allocate_new_computed_blocks(
                request_id=request.request_id,
                new_computed_blocks=new_computed_block_list,
                num_local_computed_tokens=num_local_computed_tokens,
                num_external_computed_tokens=num_external_computed_tokens,
            )

        # 补足到 num_tokens_need_slot。对 20-token、block_size=16 的冷
        # Qwen2，此处追加两个块且 ref_cnt 从 0 变 1；普通 decode 若仍在
        # 第二块内则返回每组空列表，请求的完整页表保持不变。
        new_blocks = self.coordinator.allocate_new_blocks(
            request.request_id,
            num_tokens_need_slot,
            num_tokens_main_model,
            num_encoder_tokens,
        )

        # 异步 P/D 接收尚未把字节写进目标块，不能提前把这些块发布为本地
        # 前缀缓存。块和页表已经保留，待传输完成后 Scheduler 再调用 cache_blocks。
        if delay_cache_blocks:
            return self.create_kv_cache_blocks(new_blocks)

        # 只发布 CPU 已知真实 token ID 的完整前缀。异步 decode 的在途输出以
        # placeholder 计入 num_computed_tokens，但不在 request.num_tokens 中；
        # min 裁剪可防止给未知/可能被拒绝的 draft token 计算错误哈希。真实
        # 输出回到 Scheduler 后，cache_blocks 会再次补登记新填满的块。
        num_tokens_to_cache = min(
            total_computed_tokens + num_new_tokens,
            request.num_tokens,
        )
        self.coordinator.cache_blocks(request, num_tokens_to_cache)

        # 返回的只是 worker 所需差量；完整块表仍应通过 get_blocks 查询。
        return self.create_kv_cache_blocks(new_blocks)

    def free(self, request: Request) -> None:
        """释放请求对所有 KV 块的所有权，但尽量保留可复用内容。

        请求正常结束或被抢占时由 Scheduler 调用；若 GPU 仍可能写这些块，
        Scheduler 必须改走 ``pop_blocks_for_free`` 并延迟归池。各 manager
        从尾到头降低引用计数：无哈希私有尾块回队头优先覆写，带哈希完整块
        保留内容并回队尾充当 LRU 候选。请求账本被删除，但 prefix hash 表可留存。

        Args:
            request: 已结束、抢占或取消的请求。
        """
        self.coordinator.free(request.request_id)

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        """释放注意力窗口已永久越过的块，并在原页表位置放 null block。

        这是给外部调用方的窄接口；``allocate_slots`` 也会在分配前自动调用。
        FullAttention Qwen2 永不跳过历史 token，因此无状态变化；滑窗/Mamba
        则保持列表下标与 token 区间稳定，只把不可达位置替换成哨兵。

        Args:
            request_id: 要收缩页表的请求。
            processed_computed_tokens: 已完成且不会回滚的 token 前缀长度。
            num_prompt_tokens: R-SWA 计算中间空洞时使用的 prompt 长度。
        """
        self.coordinator.remove_skipped_blocks(
            request_id, processed_computed_tokens, num_prompt_tokens
        )

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        """拆除请求账本，但暂不降低块引用计数或放回空闲队列。

        异步 worker/connector 可能仍访问块时，Scheduler 用它把“请求已结束”
        与“物理块可复用”拆成两步。返回值按原分配顺序排列；待步骤栅栏确认
        GPU 写入完成后，调用方必须逆序交给 ``block_pool.free_blocks``。

        Args:
            request: 逻辑上已释放、物理上仍可能在途的请求。

        Returns:
            已从各 manager 账本移除的块，按分配顺序拼接。
        """
        return self.coordinator.pop_blocks_for_free(request.request_id)

    def evict_blocks(self, block_ids: set[int]) -> None:
        """按块号删除前缀哈希映射，但不强制释放正在使用的块。

        connector 可在发现外部失效/冲突时调用。BlockPool 会清除块的所有
        hash key；若 ``ref_cnt>0``，请求仍可继续读写该物理块，只是后来的
        请求不能再通过 prefix cache 找到它。

        Args:
            block_ids: 要从本地前缀索引移除的物理块号。
        """
        self.block_pool.evict_blocks(block_ids)

    def reset_prefix_cache(self) -> bool:
        """在没有活动块引用时清空整个前缀缓存索引。

        权重更新后旧 KV 与新权重不再匹配，RLHF/基准测试会调用此接口。
        BlockPool 若发现除 null block 外仍有在用块会拒绝重置，避免运行请求
        的元数据被中途清掉；成功后同时标记统计窗口发生过 reset。

        Returns:
            所有相关块池均成功重置时为 True，否则为 False。
        """
        if not self.coordinator.reset_prefix_cache():
            return False
        if self.log_stats:
            assert self.prefix_cache_stats is not None
            self.prefix_cache_stats.reset = True
        return True

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        """估算所有持块请求共同拥有的前缀块数，供 cascade attention 使用。

        从一个运行请求的页表开头扫描；某块的 ``ref_cnt`` 等于 manager 中
        持块请求总数时，才认为所有请求共享它，遇到第一个不共享块即停止。
        这是保守值：暂未被本步调度、但仍持块的请求也进入分母，所以“本步
        实际批次都共享”仍可能返回 0，代价只是放弃优化，不影响正确性。

        Args:
            running_request_id: 任意一个当前持块请求，用作扫描样本。

        Returns:
            每个 group 的保守共同前缀块数。
        """
        return self.coordinator.get_num_common_prefix_blocks(running_request_id)

    def take_events(self) -> list[KVCacheEvent]:
        """取走本轮 BlockPool 事件，并补充模型级 KV 布局信息。

        BlockPool 只负责结构事件，不依赖 KVCacheSpec；本层根据 ``group_idx``
        填充注意力类型和滑窗长度。非法 group 只记录警告，不让指标/网关消费
        路径破坏推理。底层队列采用“返回旧列表、换新列表”，调用后即被排空。
        """
        events = self.block_pool.take_events()
        for event in events:
            # 删除/全清等事件没有 BlockStored 的布局字段，无需补充。
            if not isinstance(event, BlockStored):
                continue
            if event.group_idx is None:
                continue
            if event.group_idx < 0 or event.group_idx >= len(
                self.kv_cache_event_metadata
            ):
                logger.warning(
                    "Group index `%s` not in KV cache metadata", event.group_idx
                )
                continue
            kind, sliding_window = self.kv_cache_event_metadata[event.group_idx]
            event.kv_cache_spec_kind = kind
            event.kv_cache_spec_sliding_window = sliding_window
        return events

    def get_blocks(self, request_id: str) -> KVCacheBlocks:
        """返回请求当前完整的分组页表视图。

        Scheduler 在新请求入场、connector 建立传输状态等场景调用。返回对象
        包装 manager 内部列表，不增加引用计数，也不是深拷贝；调用方应只读，
        不能绕过 manager 修改列表或块状态。
        """
        return self.create_kv_cache_blocks(self.coordinator.get_blocks(request_id))

    def get_block_ids(self, request_id: str) -> tuple[list[int], ...]:
        """把请求完整页表转换成 worker/connector 使用的整数块号。

        与 ``get_blocks`` 一样不会改变所有权；区别是这里创建纯整数列表，
        不暴露控制面块对象。普通 Qwen2 返回形如 ``([b0, b1, ...],)`` 的
        单元素 tuple。
        """
        return self.get_blocks(request_id).get_block_ids()

    def get_block_ids_for_computed_tokens(
        self,
        request_id: str,
        num_computed_tokens: int,
    ) -> tuple[list[int], ...]:
        """裁剪出覆盖已计算 token 的块号，排除仅为未来 lookahead 预留的尾块。

        connector/offload 只能传输已有有效内容的注意力页。普通 attention
        group 保留 ``ceil(num_computed_tokens / block_size)`` 个块；Mamba、
        cross-attention 等非普通 AttentionSpec 的状态布局不适用这个裁剪，
        因而保留其完整块表。
        """
        block_ids = self.get_block_ids(request_id)
        clipped_block_ids: list[list[int]] = []
        for group, ids in zip(self.kv_cache_config.kv_cache_groups, block_ids):
            spec = group.kv_cache_spec
            if not isinstance(spec, AttentionSpec) or isinstance(
                spec, (CrossAttentionSpec, EncoderOnlyAttentionSpec)
            ):
                # 这些布局的“一个块覆盖多少 decoder token”语义不同，不能用
                # num_computed_tokens 直接换算。
                clipped_block_ids.append(ids)
                continue

            # 即使最后一个块只写了一部分，也必须包含它，故使用向上取整。
            num_valid_blocks = cdiv(num_computed_tokens, spec.block_size)
            clipped_block_ids.append(ids[:num_valid_blocks])
        return tuple(clipped_block_ids)

    def estimate_cached_tokens(self, request: Request) -> int:
        """估算该请求在所有可前缀缓存 group 中共同发布了多少 token。

        统计上报在请求结束前调用。每组取其块上 ``block_hash_num_tokens`` 的
        最大值，再在 group 间取最小值，因为只有所有参与 group 都具备状态的
        前缀才可完整复用。cross/encoder-only 与不可缓存 scratch group 不参与。
        """
        cached_tokens: int | None = None
        for group, blocks in zip(
            self.kv_cache_config.kv_cache_groups,
            self.get_blocks(request.request_id).blocks,
        ):
            if not group.kv_cache_spec.prefix_cacheable:
                continue
            if isinstance(
                group.kv_cache_spec,
                (CrossAttentionSpec, EncoderOnlyAttentionSpec),
            ):
                # 它们不表示 decoder token 的跨请求可复用前缀。
                continue

            group_cached_tokens = 0
            for block in blocks:
                # 部分哈希入口可能位于 group 块内部，不能简单用块数乘 block_size。
                group_cached_tokens = max(
                    group_cached_tokens,
                    block.block_hash_num_tokens or 0,
                )

            cached_tokens = (
                group_cached_tokens
                if cached_tokens is None
                else min(cached_tokens, group_cached_tokens)
            )

        return cached_tokens or 0

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """把请求新完成的完整块登记为可跨请求命中的前缀。

        ``allocate_slots`` 会为已知 prompt 调用；异步 decode 则在真实 token
        返回 CPU、block hash 可计算后再次调用。关闭 prefix caching 时此处
        完全无操作，但当前请求自己的 KV 仍在。底层用 ``num_cached_block``
        只处理从上次边界到本次边界的增量，不会重复插表。

        Args:
            request: 持有 token ID、block hash 和已分配页表的请求。
            num_computed_tokens: 从序列开头算起、已具备有效 KV 的累计长度。
        """
        if self.enable_caching:
            self.coordinator.cache_blocks(request, num_computed_tokens)

    def create_kv_cache_blocks(
        self, blocks: tuple[list[KVCacheBlock], ...]
    ) -> KVCacheBlocks:
        """包装 coordinator 返回值，并规范化全空结果。

        非空时保留原有 group 列表引用，使 Scheduler 能读取块对象；所有 group
        都为空时返回构造期共享对象，避免每个 token 的 decode 都分配包装器。
        该规范化不改变任何块的引用计数。
        """
        return KVCacheBlocks(blocks) if any(blocks) else self.empty_kv_cache_blocks

    def truncate_computed_blocks(
        self, blocks: KVCacheBlocks, num_computed_tokens: int
    ) -> KVCacheBlocks:
        """把一次 prefix lookup 候选裁到给定的对齐 token 边界。

        Scheduler 在远端命中覆盖本地“部分尾块”时使用，避免先采用本地尾块
        再做无谓 CoW。普通 attention group 必须完整覆盖该边界；Mamba 本地
        状态可比边界短，因为 connector 能提供最终状态。这里只切片生成新列表，
        候选尚未 touch，所以不改变引用计数或原对象。
        """
        truncated: list[list[KVCacheBlock]] = []
        for group_blocks, manager, group in zip(
            blocks.blocks,
            self.coordinator.single_type_managers,
            self.kv_cache_config.kv_cache_groups,
            strict=True,
        ):
            if not group.kv_cache_spec.prefix_cacheable:
                # scratch group 不表示 token 前缀，lookup 本来就应为空，也不
                # 要求其私有 block_size 能整除本次边界。
                assert not group_blocks
                truncated.append([])
                continue
            assert num_computed_tokens % manager.block_size == 0
            num_blocks = num_computed_tokens // manager.block_size
            if isinstance(group.kv_cache_spec, MambaSpec):
                # connector 可补最终状态，因此本地 Mamba 候选不足时不报错。
                num_blocks = min(num_blocks, len(group_blocks))
            else:
                assert num_blocks <= len(group_blocks)
            truncated.append(list(group_blocks[:num_blocks]))
        return self.create_kv_cache_blocks(tuple(truncated))

    def take_new_block_ids(self) -> list[int]:
        """汇总并清空各 group 本步新分配、需要 worker 清零的块号。

        某些布局/后端要求新页先清零，防止未覆盖位置中的旧 NaN 或状态污染计算。
        Scheduler 每步无条件 drain，随后只在配置要求时把列表放进
        SchedulerOutput；因此 manager 内部列表不会无限增长。
        """
        ids: list[int] = []
        for mgr in self.coordinator.single_type_managers:
            ids.extend(mgr.take_new_block_ids())
        return ids

    def get_zeroing_block_ids_in_range(
        self, request_id: str, start_token: int, end_token: int
    ) -> list[int]:
        """返回 token 半开区间覆盖到的、需要清零的真实块号。

        异步 connector 将覆写某段 KV 时，Scheduler 用它把这些块从本步清零
        集合排除，避免清零与 DMA 并发竞争。起点向下取块索引，终点向上取整，
        因而任何与区间相交的块都会被包含；不要求清零的 group 被跳过。
        """
        ids: list[int] = []
        for mgr in self.coordinator.single_type_managers:
            if mgr.records_new_block_ids:
                start_idx = start_token // mgr.block_size
                end_idx = cdiv(end_token, mgr.block_size)
                blocks = mgr.req_to_blocks[request_id]
                ids.extend(blk.block_id for blk in blocks[start_idx:end_idx])
        return ids

    def record_blocks_for_zeroing(self, request_id: str, start_token: int) -> None:
        """把异步加载失败后未写入的尾部块重新列入后续清零队列。

        connector 失败时这些块此前为避免写竞争而跳过了清零，现在必须在本地
        重算前清掉残留内容。``start_token`` 必须按每个相关 group 的块大小
        对齐；否则整块清零会连同已经有效的前缀一起抹掉。
        """
        for mgr in self.coordinator.single_type_managers:
            if mgr.records_new_block_ids:
                assert start_token % mgr.block_size == 0
                start_idx = start_token // mgr.block_size
                blocks = mgr.req_to_blocks[request_id]
                mgr.new_block_ids.extend(blk.block_id for blk in blocks[start_idx:])

    def take_kv_cache_block_copies(
        self,
    ) -> tuple[list[KVCacheBlockCopy], list[KVCacheBlock]]:
        """取走部分前缀命中的待执行 CoW，并返回需继续保活的端点。

        manager 已把共享尾块重定向到私有目标块，但字节复制要由 worker 在
        前向前执行。这里把块对象转成 SchedulerOutput 使用的 ID 对，并额外
        返回源/目标对象；Scheduler 持有这些引用计数，直到对应 GPU copy 步骤
        完成，防止请求同拍结束时块号被提前复用。
        """
        pending_copies: list[tuple[KVCacheBlock, KVCacheBlock]] = []
        for mgr in self.coordinator.single_type_managers:
            pending_copies.extend(mgr.take_pending_cow_copies())
        copies = [
            KVCacheBlockCopy(
                src_block_id=source_block.block_id,
                dst_block_id=cow_block.block_id,
            )
            for source_block, cow_block in pending_copies
        ]
        retained_blocks = [block for pair in pending_copies for block in pair]
        return copies, retained_blocks

    def take_boundary_state_offloads(
        self,
    ) -> dict[str, list[tuple[int, int, int]]]:
        """取走本步 Mamba 边界状态的 connector 交接清单。

        Mamba align 页表会释放内部状态并原位搬迁，connector 不能像全注意力
        一样按页表位置推导边界，必须收到精确的 ``group_id、block_id、
        boundary_tokens``。本函数按 request 聚合并 drain；普通 Qwen2 没有
        Mamba，始终返回空字典。
        """
        offloads: dict[str, list[tuple[int, int, int]]] = {}
        for mgr in self.coordinator.single_type_managers:
            for (
                req_id,
                group_id,
                block,
                boundary_tokens,
            ) in mgr.take_pending_boundary_state_offloads():
                offloads.setdefault(req_id, []).append(
                    (group_id, block.block_id, boundary_tokens)
                )
        return offloads

    def finalize_partial_tail_offloads(
        self, request: Request
    ) -> list[tuple[int, int, int]]:
        """请求结束前确认哪些 Mamba 部分尾状态可安全交给 connector。

        只有尾边界之后没有 token 已送入或仍在 GPU 在途，该表块才准确表示
        结束位置。各 manager 返回精确块号和边界；connector 必须先 pin 再
        异步存储，全部 worker 报告完成后才能释放。普通 Qwen2 返回空列表。
        """
        offloads: list[tuple[int, int, int]] = []
        for mgr in self.coordinator.single_type_managers:
            finalized = mgr.finalize_partial_tail_offload(
                request.request_id,
                request.num_computed_tokens,
                request.num_in_flight_tokens,
            )
            if finalized is None:
                continue
            group_id, block, boundary_tokens = finalized
            offloads.append((group_id, block.block_id, boundary_tokens))
        return offloads

    def new_step_starts(self) -> None:
        """通知各 manager 进入新的调度步，清理仅限同一步的临时约束。

        Scheduler 在每次 ``schedule`` 开头调用。它不分配或释放 Qwen2 块；
        主要供细粒度 Mamba/CoW 路径把“本步刚搬迁、尚不能被另一请求采用”
        的状态推进到下一阶段，避免同一步读到尚未执行的 GPU copy。
        """
        self.coordinator.new_step_starts()
