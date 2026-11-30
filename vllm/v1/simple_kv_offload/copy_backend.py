# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DMA copy backend for GPU<->CPU block transfers."""

# 基于独立后台守护线程驱动 cuMemcpyBatchAsync / hipMemcpyBatchAsync 的异步 DMA 传输后端。
# 单独起一个后台 Python 线程（_copy_loop）做地址数组拼装与驱动调用的原因：
# 即使批量 DMA 只需调一次驱动 API，在 Python/NumPy 层计算数千个块跨数十层的 64 位地址数组以及向驱动提交仍可能耗时约 0.5~2ms；
# 通过无锁 SimpleQueue 卸载给后台线程执行，使主推理线程在 wait_for_save / start_load_kv 中实现微秒级入队即刻返回。

from __future__ import annotations

import queue
import threading

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.simple_kv_offload.cuda_mem_ops import (
    CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
    CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
    BatchMemcpyParams,
    build_params,
    copy_blocks,
)

logger = init_logger(__name__)


class DmaCopyBackend:
    """cuMemcpyBatchAsync copy backend (background thread)."""

    def __init__(self) -> None:
        self._store_params: BatchMemcpyParams | None = None
        self._load_params: BatchMemcpyParams | None = None
        self._load_stream: torch.cuda.Stream | None = None
        self._store_stream: torch.cuda.Stream | None = None
        self._queue: queue.SimpleQueue | None = None
        self._thread: threading.Thread | None = None
        self._shutdown: bool = False

    def init(
        self,
        gpu_caches: dict[str, torch.Tensor],
        cpu_caches: dict[str, torch.Tensor],
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
    ) -> None:
        # 预构建保存与加载两个方向的静态基址与块步长模板 BatchMemcpyParams，并启动后台拷贝工作线程。
        self._load_stream = load_stream
        self._store_stream = store_stream

        # Stores read the live KV cache -> STREAM (paired with the compute-done
        # wait in get_finished); loads read stable pinned host memory -> ANY.
        # 硬件 DMA 源内存访问序区分（关键正确性与性能优化点）：
        #   - Store（GPU -> CPU）：源内存是主计算流刚才正在写入的 GPU KV Cache，必须传 CU_MEMCPY_SRC_ACCESS_ORDER_STREAM(1)，
        #     强制硬件拷贝引擎严格等到 store_stream 上的 wait_event(_store_compute_done) 满足后才开始读取 GPU 源地址；
        #   - Load（CPU -> GPU）：源内存是早已写定且在传输期间由引用计数锁住不变的主机锁页内存，传 CU_MEMCPY_SRC_ACCESS_ORDER_ANY(3)，
        #     允许驱动在流前序任务尚未排空时提前预取主机源内存，提高 PCIe 流水吞吐。
        self._store_params = build_params(
            gpu_caches,
            cpu_caches,
            store_stream,
            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        )
        self._load_params = build_params(
            cpu_caches,
            gpu_caches,
            load_stream,
            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
        )

        self._queue = queue.SimpleQueue()
        self._thread = threading.Thread(
            target=self._copy_loop,
            args=(self._queue, device, load_stream, store_stream),
            daemon=True,
        )
        self._thread.start()

    def launch_copy(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        is_store: bool,
        event_idx: int,
        events_list: list[tuple[int, torch.Event]],
        wait_event: torch.Event | None = None,
    ) -> None:
        # 主线程非阻塞入队接口：将块列表、方向参数与可选的前置计算完成事件放入队列交由后台线程异步下发。
        params = self._store_params if is_store else self._load_params
        assert params is not None and self._queue is not None
        self._queue.put(
            (
                src_blocks,
                dst_blocks,
                params,
                is_store,
                event_idx,
                events_list,
                wait_event,
            )
        )

    def shutdown(self) -> None:
        # 向队列投递哨兵值 None 通知后台线程优雅退出，并最多等待 5 秒回收线程。
        if self._shutdown:
            return
        self._shutdown = True
        if self._queue is not None:
            self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    @staticmethod
    def _copy_loop(
        q: queue.SimpleQueue,
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
    ) -> None:
        # 后台线程主循环：绑定当前 GPU 设备上下文，顺序取出拷贝任务 -> 插入可选的跨流事件等待 -> 调用 copy_blocks 提交批量 DMA ->
        # 在拷贝流末尾记录完成事件并追加到主线程轮询的 events_list（Python list.append 在 GIL 下原子可见，且主线程只在非空时读队首）。
        current_platform.set_device(device)
        while True:
            item = q.get()
            if item is None:
                return
            (
                src_blocks,
                dst_blocks,
                params,
                is_store,
                event_idx,
                events_list,
                wait_event,
            ) = item
            stream = store_stream if is_store else load_stream
            if wait_event is not None:
                stream.wait_event(wait_event)
            copy_blocks(src_blocks, dst_blocks, params)
            event = torch.Event()
            event.record(stream)
            events_list.append((event_idx, event))
