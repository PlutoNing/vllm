# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side handler for SimpleCPUOffloadConnector."""

# SimpleCPUOffloadConnector 在每个 GPUWorker 进程内的数据面执行器。
# 负责四大底层机制：
#   1. 物理块存储视图归一化（register_kv_caches）：将任意形状的多层/打包 GPU KV Cache 统一解构为 [num_blocks, block_bytes] 二维字节视图；
#   2. 零浪费主机锁页内存分配（_init_cpu_mode）：先常规分配再调用 cudaHostRegister 原地锁页，避开 PyTorch 向上取 2 幂次的内存膨胀；
#   3. 计算与 DMA 并发重叠及流间序保护：创建最低优先级的独立 load_stream 与 store_stream，并在发起 D2H 保存前通过 _store_compute_done 事件确保计算流已写完 KV；
#   4. 非阻塞高低水位事件轮询（_poll_stream_events）：利用同流 FIFO 保序特性仅轮询队首事件，零阻塞回收已完成的异步传输。

from typing import TYPE_CHECKING

import torch

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.simple_kv_offload.copy_backend import DmaCopyBackend
from vllm.v1.simple_kv_offload.cuda_mem_ops import pin_tensor
from vllm.v1.simple_kv_offload.disk_backend import DiskBackend
from vllm.v1.simple_kv_offload.metadata import (
    SimpleCPUOffloadMetadata,
    SimpleCPUOffloadWorkerMetadata,
)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


class SimpleCPUOffloadWorker:
    """Worker-side handler for CPU offloading transfers."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: "KVCacheConfig | None",
        cpu_capacity_bytes: int,
        kv_offload_backend: str = "cpu",
        disk_path: str | None = None,
        disk_capacity_bytes: int = 0,
        disk_buffer_slots: int = 2,
        use_page_cache: bool = False,
    ):
        # 初始化 Worker 状态槽位（此时 GPU KV Cache 尚未分配，真实张量与 CUDA Stream 在稍后的 register_kv_caches 中创建）。
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.cpu_capacity_bytes = cpu_capacity_bytes
        self.disk_path = disk_path
        self.disk_capacity_bytes = disk_capacity_bytes
        self.disk_buffer_slots = disk_buffer_slots
        self.use_page_cache = use_page_cache
        self.disk_mode = kv_offload_backend == "disk"

        self.gpu_kv_caches: dict[str, torch.Tensor] | None = None
        self.cpu_kv_caches: dict[str, torch.Tensor] | None = None
        self.device: torch.device | None = None
        self.num_cpu_blocks: int = 0

        # CUDA streams for the async transfers
        self.load_stream: torch.cuda.Stream | None = None
        self.store_stream: torch.cuda.Stream | None = None

        self._backend: DmaCopyBackend | DiskBackend | None = None

        # 按提交顺序排列的在途 (event_idx, CUDA Event) 队列，以及每条流当前已确认完成的最高单调事件水位线（High-Water Mark）。
        # Ordered (event_idx, Event). Events pre-allocated on main thread.
        self._load_events: list[tuple[int, torch.Event]] = []
        self._store_events: list[tuple[int, torch.Event]] = []
        # High-water marks: highest event_idx completed per stream.
        # When the event list is empty, the hwm covers all prior events.
        self._load_hwm: int = -1
        self._store_hwm: int = -1

        # Metadata for the current step
        self._connector_metadata: SimpleCPUOffloadMetadata | None = None
        self._store_submitted = False

        # Compute-done event recorded before each store; reused across steps
        # (get_finished runs once per step, copy queue is FIFO).
        self._store_compute_done: torch.Event | None = None

        # Pending event index sets, populated in bind_connector_metadata
        self._pending_load_event_indices: set[int] = set()
        self._pending_store_event_indices: set[int] = set()
        # Completed store events to report via build_connector_worker_meta
        self._completed_store_events: dict[int, int] = {}

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
    ) -> None:
        """Register GPU KV caches and allocate pinned CPU tensors.
        The worker will infer the underlying raw storage from the kv_caches.

        Args:
            kv_caches: Per-layer GPU KV caches. Values are either a single
                tensor (attention layers) or a list of tensors (Mamba layers
                in hybrid models). All values are included for offloading
                by resolving to their underlying raw storage.
        """
        # 解析模型执行器传入的 GPU KV Cache 底层 UntypedStorage 物理布局，创建低优先级拷贝流并初始化 CPU 锁页缓冲池或磁盘后端。
        if not kv_caches:
            logger.warning("No KV caches to offload.")
            return

        self.device = next(iter(kv_caches.values())).device

        assert self.kv_cache_config is not None
        num_blocks = self.kv_cache_config.num_blocks
        assert self.kv_cache_config.kv_cache_tensors

        # The DMA backend copies blocks as base + block_id * stride(0), so every
        # region is a [num_blocks, block_bytes] view. Block bytes come from each
        # tensor's placement -- layers in one allocation can differ in page size.
        # 遍历 KVCacheConfig.kv_cache_tensors 描述的底层物理显存放置拓扑，区分两种外层排布方式切出无重复的 [num_blocks, block_bytes] int8 视图：
        #   - layer_outermost 为真（如标准 LBHNC / LBNHC，每层独立占据一段连续的 num_blocks * block_bytes 区域）：切成每层（或每 KV 头组）一个区域；
        #   - layer_outermost 为假（如 BLHNC 跨层交错打包布局，同一个物理块内紧挨着存放所有层的页）：直接整合成单一的 [num_blocks, block_bytes] 区域一次搬完所有层。
        unique_gpu_caches: dict[str, torch.Tensor] = {}
        seen: set[tuple[torch.device, int]] = set()
        for kv_cache_tensor in self.kv_cache_config.kv_cache_tensors:
            name = next((n for n in kv_cache_tensor.layers if n in kv_caches), None)
            if name is None:
                continue
            num_layers = len(kv_cache_tensor.layers)
            block_bytes = kv_cache_tensor.block_stride
            blocks_span = num_blocks * block_bytes
            layer_outermost = kv_cache_tensor.layer_stride >= blocks_span
            if layer_outermost:
                # One region per layer, or per KV head group under LHBNC.
                start = kv_cache_tensor.offset
                span = num_layers * kv_cache_tensor.layer_stride
                layer_names = kv_cache_tensor.layers
            else:
                start = 0
                span = blocks_span
                layer_names = kv_cache_tensor.layers[:1]

            cache = kv_caches[name]
            raw = torch.empty(0, dtype=torch.int8, device=cache.device).set_(
                cache.untyped_storage()
            )
            assert raw.numel() >= start + span, (
                f"KV cache {name!r} storage has {raw.numel()} bytes, smaller than "
                f"the {span} bytes it places at offset {start}"
            )
            regions = raw[start : start + span].view(-1, num_blocks, block_bytes)
            groups_per_layer, remainder = divmod(len(regions), len(layer_names))
            assert remainder == 0, (
                f"KV cache {name!r} places {len(layer_names)} layers in "
                f"{len(regions)} block-strided regions"
            )
            for idx, region in enumerate(regions):
                key = (region.device, region.data_ptr())
                if key in seen:
                    continue
                seen.add(key)
                layer_name = layer_names[idx // groups_per_layer]
                key_name = (
                    layer_name
                    if groups_per_layer == 1
                    else f"{layer_name}.{idx % groups_per_layer}"
                )
                unique_gpu_caches[key_name] = region

        # Compute per-tensor bytes_per_block. Tensors may have different
        # page_size_bytes (e.g., UniformTypeKVCacheSpecs with varying head_size).
        # 累加本卡所有区域单个逻辑块占用的总字节数，用本卡 CPU 内存配额整除得出可容纳的 CPU 块总数 num_cpu_blocks。
        per_tensor_bpb = [
            t.stride(0) * t.element_size() for t in unique_gpu_caches.values()
        ]
        total_bytes_per_block = sum(per_tensor_bpb)

        self.num_cpu_blocks = max(1, self.cpu_capacity_bytes // total_bytes_per_block)

        # Use lowest priority so KV cache I/O yields to compute streams.
        # 将异步加载流与保存流均设为 CUDA 支持的最低优先级（数值最大为最低优先级），确保后台拷贝与前台计算争抢硬件资源时优先礼让推理主计算流。
        low_pri, _ = torch.cuda.Stream.priority_range()
        self.load_stream = torch.cuda.Stream(priority=low_pri)
        self.store_stream = torch.cuda.Stream(priority=low_pri)

        self.gpu_kv_caches = unique_gpu_caches

        if self.disk_mode:
            self._init_disk_mode(unique_gpu_caches, total_bytes_per_block, self.device)
        else:
            self._init_cpu_mode(unique_gpu_caches, total_bytes_per_block, self.device)

    def _init_disk_mode(
        self,
        unique_gpu_caches: dict[str, torch.Tensor],
        total_bytes_per_block: int,
        device: torch.device,
    ) -> None:
        # 初始化 NVMe 磁盘卸载后端（每个 rank 创建独立后缀文件 .rank_<id> 避免多卡写同一偏移冲突，中间经少量锁页双缓冲槽位中转）。
        num_disk_slots = max(1, self.disk_capacity_bytes // total_bytes_per_block)
        self.num_cpu_blocks = num_disk_slots

        logger.info(
            "SimpleCPUOffloadWorker [DISK]: %d tensors, %d disk slots (%.2f GB)",
            len(unique_gpu_caches),
            num_disk_slots,
            (num_disk_slots * total_bytes_per_block) / (1024**3),
        )

        assert self.disk_path is not None
        rank_path = f"{self.disk_path}.rank_{device.index or 0}"
        self._backend = DiskBackend()
        self._backend.init(
            unique_gpu_caches,
            device,
            self.load_stream,
            self.store_stream,
            rank_path,
            num_disk_slots,
            total_bytes_per_block,
            self.disk_buffer_slots,
            self.use_page_cache,
        )

    def _init_cpu_mode(
        self,
        unique_gpu_caches: dict[str, torch.Tensor],
        total_bytes_per_block: int,
        device: torch.device,
    ) -> None:
        # 初始化主机内存卸载后端：为每个 GPU 缓存区域分配镜像形状的 CPU 张量并注册为锁页内存（Pinned Memory），启动后台 DMA 线程。
        logger.info(
            "SimpleCPUOffloadWorker [CPU]: %d tensors, %d CPU blocks (%.2f GB)",
            len(unique_gpu_caches),
            self.num_cpu_blocks,
            (self.num_cpu_blocks * total_bytes_per_block) / (1024**3),
        )

        pin_memory = PIN_MEMORY
        if not pin_memory:
            logger.warning(
                "Pinned memory not available. CPU offload performance may be degraded."
            )

        self.cpu_kv_caches = {}
        for name, gpu_tensor in unique_gpu_caches.items():
            cpu_shape = (self.num_cpu_blocks,) + gpu_tensor.shape[1:]
            # Allocate non-pinned first, then pin via cudaHostRegister to
            # bypass PyTorch's CUDACachingHostAllocator which rounds up to
            # the next power of 2 (e.g. 100 GB -> 128 GB).
            # 内存工程细节：不传 pin_memory=True（因为 PyTorch CUDACachingHostAllocator 会将大块分配向上对齐到 2 的整数次幂，例如申请 70GB 实际吞掉 128GB RAM），
            # 而是先通过系统普通页分配精确大小的 CPU 张量并触页填零，再调用 cudaHostRegister 原地锁定物理页供 PCIe DMA 引擎直接访问。
            tensor = torch.zeros(cpu_shape, dtype=gpu_tensor.dtype, device="cpu")
            if pin_memory:
                pin_tensor(tensor)
            self.cpu_kv_caches[name] = tensor

        self._backend = DmaCopyBackend()
        self._backend.init(
            unique_gpu_caches,
            self.cpu_kv_caches,
            device,
            self.load_stream,
            self.store_stream,
        )

    def bind_connector_metadata(self, metadata: SimpleCPUOffloadMetadata) -> None:
        # 绑定当步元数据，重置 _store_submitted 标志并将有效的新事件号加入待轮询集合。
        self._connector_metadata = metadata
        self._store_submitted = False
        if metadata.load_event >= 0:
            self._pending_load_event_indices.add(metadata.load_event)
        if metadata.store_event >= 0:
            self._pending_store_event_indices.add(metadata.store_event)

    def clear_connector_metadata(self) -> None:
        # 兜底确保在无模型前向的空步（kv_connector_no_forward 跳过了正常 wait_for_save）也能将本步带的 store 任务提交出去，然后清空元数据引用。
        # No-forward steps skip the normal wait_for_save hook.
        self.wait_for_save()
        self._connector_metadata = None

    def start_load_kv(self) -> None:
        # Invoked after the forward launch on steps without sync loads
        # (SchedulerOutput.has_sync_kv_loads), so the CPU-side block copy
        # op overhead (~5ms) stays hidden behind GPU compute. Stores are
        # issued in wait_for_save().
        # 将本步的 CPU -> GPU 加载任务压入后台线程队列（由于全部加载均为跨步异步，此处在主模型 forward 启动后执行，完全隐藏描述符组装耗时）。
        metadata = self._connector_metadata
        if metadata is not None and metadata.load_cpu_blocks:
            backend = self._backend
            assert backend is not None
            backend.launch_copy(
                metadata.load_cpu_blocks,
                metadata.load_gpu_blocks,
                is_store=False,
                event_idx=metadata.load_event,
                events_list=self._load_events,
            )

    def wait_for_save(self) -> None:
        """Submit async stores.

        Stores (GPU->CPU) read the live KV cache, which the compute stream may
        still be writing under v1 overlapped execution, so they are ordered
        after a compute-done event recorded on the current stream. See
        #45704 for the bug and #39306 for the srcAccessOrder rationale.
        """
        # 提交 GPU -> CPU 异步保存任务，并保证跨 CUDA Stream 写后读（RAW）顺序正确性：
        # 即使要保存的是上一步计算的块，在 V1 异步重叠调度下当前主计算流上前一步的算子可能仍在 GPU 上执行写入；
        # 因此必须先在主计算流上 record 一个 _store_compute_done 事件传给后台 store_stream 做 wait_event（配合 STREAM 源访问序），防止拷走未写完的半截 KV。
        metadata = self._connector_metadata
        if (
            metadata is not None
            and metadata.store_gpu_blocks
            and not self._store_submitted
        ):
            backend = self._backend
            assert backend is not None
            if self._store_compute_done is None:
                self._store_compute_done = torch.Event()
            self._store_compute_done.record(torch.cuda.current_stream())
            backend.launch_copy(
                metadata.store_gpu_blocks,
                metadata.store_cpu_blocks,
                is_store=True,
                event_idx=metadata.store_event,
                events_list=self._store_events,
                wait_event=self._store_compute_done,
            )
            self._store_submitted = True

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """Report completed transfer events to the scheduler.

        Loads are submitted in start_load_kv() and stores in wait_for_save().

        Returns:
            tuple of (finished_sending, finished_recving).
            - finished_sending: always None (stores use worker metadata).
            - finished_recving: req_ids whose loads have completed.
        """
        # 非阻塞轮询加载流与保存流的高水位线（load_wm / store_wm）：
        #   - 任何 <= load_wm 的待定加载事件已完成，通过 load_event_to_reqs 反查关联的 req_id 放入 finished_recving 唤醒请求；
        #   - 任何 <= store_wm 的待定保存事件已完成，记入 _completed_store_events 待稍后通过 build_connector_worker_meta 上报。
        metadata = self._connector_metadata
        finished_recving: set[str] = set()

        if self._pending_load_event_indices:
            load_wm = self._poll_stream_events(is_store=False)
            for j in [j for j in self._pending_load_event_indices if j <= load_wm]:
                self._pending_load_event_indices.discard(j)
                req_ids = (
                    metadata.load_event_to_reqs.get(j) if metadata is not None else None
                )
                if req_ids:
                    finished_recving.update(req_ids)

        if self._pending_store_event_indices:
            store_wm = self._poll_stream_events(is_store=True)
            for j in [j for j in self._pending_store_event_indices if j <= store_wm]:
                self._pending_store_event_indices.discard(j)
                self._completed_store_events[j] = 1

        return None, finished_recving or None

    def build_connector_worker_meta(self) -> SimpleCPUOffloadWorkerMetadata | None:
        """Return completed store events since the last call."""
        # 取出并清空本步新确认完成的保存事件字典封装返回（无完成项时返回 None 节省 IPC 序列化开销）。
        if not self._completed_store_events:
            return None
        meta = SimpleCPUOffloadWorkerMetadata(
            completed_store_events=self._completed_store_events,
        )
        self._completed_store_events = {}
        return meta

    def handle_preemptions(
        self, kv_connector_metadata: SimpleCPUOffloadMetadata
    ) -> None:
        """Sync all in-flight transfers before preempted blocks are reused."""
        # 当 Scheduler 标记本步发生了抢占（need_flush=True）时，阻塞等待全部在途加载与保存流事件完成，防止被抢占回收重分配的块发生读写冲突。
        if not kv_connector_metadata.need_flush:
            return
        self._flush_and_sync_all()

    def _flush_and_sync_all(self) -> None:
        """Synchronize all in-flight transfer events."""
        for event_idx, event in self._load_events:
            event.synchronize()
            self._load_hwm = event_idx
        self._load_events.clear()

        for event_idx, event in self._store_events:
            event.synchronize()
            self._store_hwm = event_idx
        self._store_events.clear()

    def _poll_stream_events(self, is_store: bool) -> int:
        """Non-blocking poll for completed events and return the high-water mark."""
        # 从队首开始顺序调用非阻塞 event.query()：由于同一条 CUDA Stream 内任务严格 FIFO 顺序完成，
        # 一旦队首事件尚未完成（query() 返回 False）即可立即停止扫描，将最后完成的 event_idx 更新为最高完成水位线返回。
        events = self._store_events if is_store else self._load_events
        hwm = self._store_hwm if is_store else self._load_hwm
        while events:
            event_idx, event = events[0]
            if not event.query():
                break
            hwm = event_idx
            events.pop(0)
        if is_store:
            self._store_hwm = hwm
        else:
            self._load_hwm = hwm
        return hwm
