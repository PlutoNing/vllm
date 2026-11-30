# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SimpleCPUOffloadConnector: minimal CPU KV cache offloading."""

# 轻量级高性能 GPU <-> CPU（或本地 NVMe Disk）KV Cache 分层卸载连接器。
# 设计哲学：直接复用 vLLM V1 核心层成熟的 KVCacheCoordinator 与 BlockPool LRU 机制作为 CPU 侧二级缓存索引，
# 而在数据面采用独立后台线程 + 低优先级 CUDA Stream + 驱动级批量异步 DMA（cuMemcpyBatchAsync / hipMemcpyBatchAsync）实现零 SM 占用的计算通信重叠。
# 支持两种卸载时机策略：
#   - Eager 模式（默认 lazy_offload=False）：请求在 GPU 上每确认算完新块就主动异步备份到 CPU，后续淘汰 GPU 块时零等待；
#   - Lazy 模式（lazy_offload=True）：沿 GPU BlockPool 空闲淘汰链表游标扫描，仅将临近被 LRU 驱逐覆盖且尚未落入 CPU 的热点缓存块按需换出，节省 PCIe 带宽。

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_events import KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.simple_kv_offload.manager import (
    BoundaryStoreStats,
    SimpleCPUOffloadScheduler,
)
from vllm.v1.simple_kv_offload.metadata import (
    SimpleCPUOffloadMetadata,
)
from vllm.v1.simple_kv_offload.worker import (
    SimpleCPUOffloadWorker,
)

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

# Default CPU capacity: 8 GB
DEFAULT_CPU_CAPACITY_BYTES = 8 * (1024**3)

VALID_KV_OFFLOAD_BACKENDS = ("cpu", "disk")
# Keys that only apply to the disk backend, warned about under "cpu".
_DISK_ONLY_KEYS = (
    "disk_path",
    "disk_capacity_bytes",
    "disk_buffer_slots",
    "use_page_cache",
)


class SimpleCPUOffloadConnector(KVConnectorBase_V1, SupportsHMA):
    """CPU KV cache offloading with custom kernel transfers and BlockPool LRU."""

    @property
    def requires_kv_delivery(self) -> bool:
        # 作为本地尽力而为的二级前缀缓存，即使请求在异步保存途中被抢占丢弃也只是少一次未来缓存命中，不需要强制触发重算交付。
        # Runs as kv_both, but is a best-effort cache: a dropped save is just a
        # future cache miss, so opt out of the producer-role default.
        return False

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        # 解析多卡容量切分与后端配置，按进程角色分别实例化 SimpleCPUOffloadScheduler（EngineCore 侧）或 SimpleCPUOffloadWorker（GPUWorker 侧）。
        super().__init__(vllm_config, role, kv_cache_config)

        enable_prefix_caching = vllm_config.cache_config.enable_prefix_caching
        extra_config = self._kv_transfer_config.kv_connector_extra_config or {}

        # 多卡并行下的主机内存容量算账：
        # 默认 cpu_bytes_to_use 表示整台服务器所有并行 Worker 共享的总预算，因此均摊到每个 Worker 的配额为 cpu_capacity_bytes // world_size；
        # 若用户显式指定了 cpu_bytes_to_use_per_rank，则直接以单卡配额为准（多机部署时更直观）。
        cpu_capacity_bytes = int(
            extra_config.get("cpu_bytes_to_use", DEFAULT_CPU_CAPACITY_BYTES)
        )
        # cpu_bytes_to_use is server-wide for compatibility;
        # cpu_bytes_to_use_per_rank overrides for per-rank capacity.
        world_size = vllm_config.parallel_config.world_size
        cpu_capacity_per_rank = cpu_capacity_bytes // world_size
        if "cpu_bytes_to_use_per_rank" in extra_config:
            explicit = int(extra_config["cpu_bytes_to_use_per_rank"])
            if explicit != cpu_capacity_per_rank:
                logger.warning(
                    "cpu_bytes_to_use_per_rank (%.2f GB) != "
                    "cpu_bytes_to_use/world_size (%.2f GB). Using per-rank value.",
                    explicit / (1024**3),
                    cpu_capacity_per_rank / (1024**3),
                )
            cpu_capacity_per_rank = explicit

        lazy_offload = bool(extra_config.get("lazy_offload", False))

        kv_offload_backend = str(extra_config.get("kv_offload_backend", "cpu"))
        if kv_offload_backend not in VALID_KV_OFFLOAD_BACKENDS:
            raise ValueError(
                f"Unknown kv_offload_backend {kv_offload_backend!r}; "
                f"expected one of {VALID_KV_OFFLOAD_BACKENDS}"
            )
        disk_mode = kv_offload_backend == "disk"

        disk_path = extra_config.get("disk_path", None) or None
        disk_capacity_bytes = int(
            extra_config.get("disk_capacity_bytes", 100 * (1024**3))
        )
        disk_buffer_slots = max(1, int(extra_config.get("disk_buffer_slots", 2)))
        use_page_cache = bool(extra_config.get("use_page_cache", False))

        if disk_mode:
            if disk_path is None:
                raise ValueError(
                    'kv_offload_backend="disk" requires disk_path to be set.'
                )
            if disk_capacity_bytes <= 0:
                raise ValueError(
                    'kv_offload_backend="disk" requires disk_capacity_bytes > 0.'
                )
        else:
            ignored = [k for k in _DISK_ONLY_KEYS if k in extra_config]
            if ignored:
                logger.warning(
                    'kv_offload_backend is "cpu", ignoring disk-only config: %s. '
                    'Set kv_offload_backend="disk" to enable the disk backend.',
                    ", ".join(ignored),
                )
            disk_path = None

        self.scheduler_manager: SimpleCPUOffloadScheduler | None = None
        self.worker_handler: SimpleCPUOffloadWorker | None = None

        # CPU 卸载完全依赖块内容哈希（BlockHash）来索引和匹配换出块，若未开启前缀缓存则自动降级为空操作连接器。
        if not enable_prefix_caching:
            logger.warning(
                "Detected prefix caching disabled, disabling CPU offload "
                "since it requires prefix caching."
            )
            return

        logger.info(
            "SimpleCPUOffloadConnector: role=%s, "
            "per_rank=%.2f GB, world_size=%d, mode=%s, backend=%s, disk=%s",
            role.name,
            cpu_capacity_per_rank / (1024**3),
            world_size,
            "lazy" if lazy_offload else "eager",
            kv_offload_backend,
            disk_path or "none",
        )

        if role == KVConnectorRole.SCHEDULER:
            from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

            assert kv_cache_config is not None
            scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
                kv_cache_config, vllm_config
            )
            self.scheduler_manager = SimpleCPUOffloadScheduler(
                vllm_config,
                kv_cache_config,
                cpu_capacity_per_rank,
                scheduler_block_size=scheduler_block_size,
                hash_block_size=hash_block_size,
                lazy_offload=lazy_offload,
                disk_capacity_bytes=disk_capacity_bytes if disk_mode else 0,
            )
        elif role == KVConnectorRole.WORKER:
            self.worker_handler = SimpleCPUOffloadWorker(
                vllm_config,
                kv_cache_config,
                cpu_capacity_per_rank,
                kv_offload_backend=kv_offload_backend,
                disk_path=disk_path,
                disk_capacity_bytes=disk_capacity_bytes,
                disk_buffer_slots=disk_buffer_slots,
                use_page_cache=use_page_cache,
            )

    # --- Worker-side methods ---

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        # Worker 初始化阶段：解析 GPU Paged KV 底层物理存储区域，按配额分配并通过 cudaHostRegister 锁页固定 CPU 缓冲池。
        if self.worker_handler is not None:
            self.worker_handler.register_kv_caches(kv_caches)

    def bind_connector_metadata(
        self,
        connector_metadata: KVConnectorMetadata,
    ) -> None:
        # 每步开始时绑定 SimpleCPUOffloadMetadata 并记录待跟踪的 load_event / store_event 序号。
        super().bind_connector_metadata(connector_metadata)
        if self.worker_handler is not None:
            assert isinstance(connector_metadata, SimpleCPUOffloadMetadata)
            self.worker_handler.bind_connector_metadata(connector_metadata)

    def clear_connector_metadata(self) -> None:
        # 步末清理元数据（内部兜底调用一次 wait_for_save，确保无前向空步也能提交挂起的 store 任务）。
        super().clear_connector_metadata()
        if self.worker_handler is not None:
            self.worker_handler.clear_connector_metadata()

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata) -> None:
        # 当本步发生请求抢占（need_flush=True）时，在前向覆写块前阻塞排空所有在途异步 DMA 传输。
        if self.worker_handler is not None:
            assert isinstance(kv_connector_metadata, SimpleCPUOffloadMetadata)
            self.worker_handler.handle_preemptions(kv_connector_metadata)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        # 在主模型 forward 核函数下发之后被调用：向后台线程与低优先级 load_stream 提交本步的 CPU -> GPU 异步批量 DMA 加载。
        if self.worker_handler is not None:
            self.worker_handler.start_load_kv()

    def wait_for_layer_load(self, layer_name: str) -> None:
        # 采用跨步异步整批加载（请求在加载完成前处于挂起态不跑前向），因此注意力层内无需逐层同步等待（且天然兼容 FULL CUDA Graph）。
        pass  # Always load asynchronously, issued in start_load_kv()

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        # 不在逐层退出时零碎发起拷贝，而是留到下方步末 wait_for_save 用单次 cuMemcpyBatchAsync 打包拷贝全部层，兼容 FULL CUDA Graph。
        pass  # Always save asynchronously, issued in wait_for_save()

    def wait_for_save(self) -> None:
        # 前向核函数全部入流后：在主计算流记录完成事件 _store_compute_done，通知后台 store_stream 等主计算写完 KV 后异步发起 GPU -> CPU 批量 DMA。
        if self.worker_handler is not None:
            self.worker_handler.wait_for_save()

    def get_finished(
        self,
        finished_req_ids: set[str],
    ) -> tuple[set[str] | None, set[str] | None]:
        # 非阻塞轮询 load_stream / store_stream 上的 CUDA Event：返回已完成 H2D 加载的 req_id 集合唤醒请求，并记录已完成的 store_event 序号。
        if self.worker_handler is not None:
            return self.worker_handler.get_finished(finished_req_ids)
        return None, None

    def build_connector_worker_meta(self):
        # 将本卡新完成的 {store_event_idx: 1} 封装为 SimpleCPUOffloadWorkerMetadata 交由 KVOutputAggregator 跨 TP/PP 累加。
        if self.worker_handler is not None:
            return self.worker_handler.build_connector_worker_meta()
        return None

    # --- Scheduler-side methods ---

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        # 绑定 Scheduler 的 GPU BlockPool，用于在异步 DMA 期间通过 touch 增加源/目标 GPU 块的 ref_cnt 防止被提前回收覆写。
        if self.scheduler_manager is not None:
            self.scheduler_manager.bind_gpu_block_pool(gpu_block_pool)

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        # 查询 CPU BlockPool 命中的连续后缀块数，临时 touch 锁定命中的 CPU 块并返回 (hit_length, True) 走跨步异步加载。
        if self.scheduler_manager is not None:
            return self.scheduler_manager.get_num_new_matched_tokens(
                request, num_computed_tokens
            )
        return 0, False

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        # 配对绑定新分配的目标 GPU 块与命中的源 CPU 块，对双端块同时 touch 加引用保护并排入待加载队列。
        if self.scheduler_manager is not None:
            self.scheduler_manager.update_state_after_alloc(
                request, blocks, num_external_tokens
            )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        # 汇总本步所有待执行的 Store 块对（Eager 新确认块或 Lazy 临近淘汰块）与 Load 块对，分配单调递增的 event_idx 下发给全体 Worker。
        if self.scheduler_manager is not None:
            return self.scheduler_manager.build_connector_meta(scheduler_output)
        return SimpleCPUOffloadMetadata()

    def update_connector_output(
        self,
        connector_output: KVConnectorOutput,
    ) -> None:
        # 处理 Worker 聚合回传的完成通知：加载完成释放双端引用；保存凑齐 world_size 个 Worker 确认后正式插入 CPU 哈希表并释放引用。
        if self.scheduler_manager is not None:
            self.scheduler_manager.update_connector_output(connector_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        # 始终返回 (False, None)：因为所有在途异步传输涉及的 GPU 块均已由连接器独立 touch 加了 ref_cnt，Scheduler 可立即释放请求自身的引用。
        if self.scheduler_manager is not None:
            return self.scheduler_manager.request_finished(request, block_ids)
        return False, None

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        # HMA 多组结束入口：在释放请求块前将末尾尚未卸载的已确认块及细粒度部分尾块排入待保存队列。
        if self.scheduler_manager is not None:
            return self.scheduler_manager.request_finished_all_groups(
                request, block_ids
            )
        return False, None

    def has_pending_push_work(self) -> bool:
        # 只要仍有待发或在途的异步保存事件未收齐确认，保持引擎主循环继续步进以排空传输并归还锁定的块引用。
        if self.scheduler_manager is not None:
            return self.scheduler_manager.has_pending_stores()
        return False

    def get_boundary_store_stats(self) -> BoundaryStoreStats | None:
        """Return cumulative boundary-handoff store diagnostics."""
        if self.scheduler_manager is not None:
            return self.scheduler_manager.get_boundary_store_stats()
        return None

    def take_events(self) -> Iterable[KVCacheEvent]:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.take_events()
        return []

    # NOTE: Workers are not contacted. In-flight transfers drain naturally,
    # and stale completions are ignored by the guarded
    # SimpleCPUOffloadScheduler._process_store_event().
    def reset_cache(self) -> bool | None:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.reset()
        return None
