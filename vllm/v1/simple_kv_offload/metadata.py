# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metadata for SimpleCPUOffloadConnector."""

# SimpleCPUOffloadConnector 在 Scheduler 与多卡 Worker 之间传递的正反向轻量级元数据协议。
# 核心解耦设计：每步把多个请求的待搬运块合并扁平化为单批一维块号数组（load_gpu_blocks/load_cpu_blocks 与 store_gpu_blocks/store_cpu_blocks），
# 仅用单调递增的整数序号（load_event / store_event）标识一整批 DMA 事务，使 Worker 无需维护按请求拆分的繁琐状态并最大化单次批量 DMA 吞吐。

from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)

INVALID_JOB_ID = -1


@dataclass
class SimpleCPUOffloadMetadata(KVConnectorMetadata):
    """
    Metadata passed from scheduler to worker for CPU offload operations.

    The worker receives flat block lists keyed by a monotonic event_idx.
    Job->req_id translation is handled by the scheduler-side manager
    (via inverse maps), so the worker never knows about request identities.
    """

    # 本步合并下发的 H2D 加载批次事件号（无加载任务时为 -1），以及一一配对的目标 GPU 块号列表与源 CPU 块号列表。
    # Load event per step. INVALID_JOB_ID means no blocks to load this step.
    load_event: int = INVALID_JOB_ID
    load_gpu_blocks: list[int] = field(default_factory=list)
    load_cpu_blocks: list[int] = field(default_factory=list)
    # 历史及本步所有在途 load_event -> 关联 req_ids 的反向映射表，供 Worker 在某批次 CUDA Event 完成时直接查出需放入 finished_recving 的请求 ID。
    # Reverse map: load_event->req_ids, for tracking requests with finished load events
    load_event_to_reqs: dict[int, list[str]] = field(default_factory=dict)

    # 本步合并下发的 D2H 保存批次事件号（无保存任务时为 -1），以及一一配对的源 GPU 块号列表与目标 CPU 块号列表。
    # Store event per step. INVALID_JOB_ID means no blocks to store this step.
    store_event: int = INVALID_JOB_ID
    store_gpu_blocks: list[int] = field(default_factory=list)
    store_cpu_blocks: list[int] = field(default_factory=list)

    # 本步是否有请求被抢占：为 True 时强制 Worker 在 handle_preemptions 中同步排空所有在途 DMA 流。
    # Whether any requests were preempted this step and need flush pending transfers.
    need_flush: bool = False


@dataclass
class SimpleCPUOffloadWorkerMetadata(KVConnectorWorkerMetadata):
    """Worker -> Scheduler metadata for completed store events.

    Each worker reports {event_idx: 1} for newly completed stores.
    ``aggregate()`` sums counts across workers within a step.
    The scheduler-side manager accumulates across steps and processes
    a store completion only when count reaches ``world_size``.
    """

    # 键为已在本卡完成的 store_event 序号，值在单 Worker 产出时为 1，经 KVOutputAggregator.aggregate 跨卡求和后表示本步完成该事件的卡数。
    completed_store_events: dict[int, int]

    def aggregate(
        self, other: "KVConnectorWorkerMetadata"
    ) -> "KVConnectorWorkerMetadata":
        # 多卡并行（TP/PP）下在 Executor 聚合器中将不同 Worker 上报的同一 store_event 完成计数逐项相加。
        assert isinstance(other, SimpleCPUOffloadWorkerMetadata)
        merged = dict(self.completed_store_events)
        for k, v in other.completed_store_events.items():
            merged[k] = merged.get(k, 0) + v
        return SimpleCPUOffloadWorkerMetadata(completed_store_events=merged)
