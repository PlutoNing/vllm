# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# OffloadingConnector 在 Scheduler 与多卡 Worker 之间传递的作业描述符（TransferJob）与双向元数据结构体定义。
from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from vllm.v1.kv_offload.base import LoadStoreSpec

ReqId = str


# 单方向（Load 或 Store）在单个步长窗口内收集的传输字节数、累计耗时与单次操作体积样本列表。
@dataclass(slots=True)
class DirectionalTransferStats:
    bytes: int = 0
    time: float = 0.0
    sizes: list[int | float] = field(default_factory=list)

    def aggregate(
        self, other: "DirectionalTransferStats"
    ) -> "DirectionalTransferStats":
        # 跨多个 TP/PP Worker 合并统计数据（由 KVOutputAggregator 间接调用）。
        return DirectionalTransferStats(
            bytes=self.bytes + other.bytes,
            time=self.time + other.time,
            sizes=[*self.sizes, *other.sizes],
        )

    def record(self, num_bytes: int, time: float) -> None:
        self.bytes += num_bytes
        self.time += time
        self.sizes.append(num_bytes)

    def is_empty(self) -> bool:
        return self.bytes == 0 and self.time == 0.0 and not self.sizes


@dataclass(slots=True)
class TransferStats:
    load: DirectionalTransferStats = field(default_factory=DirectionalTransferStats)
    store: DirectionalTransferStats = field(default_factory=DirectionalTransferStats)

    def aggregate(self, other: "TransferStats") -> "TransferStats":
        return TransferStats(
            load=self.load.aggregate(other.load),
            store=self.store.aggregate(other.store),
        )

    def is_empty(self) -> bool:
        return self.load.is_empty() and self.store.is_empty()


# 单项卸载或加载作业：将所属请求 ID、源存储位置描述（src_spec）与目标存储位置描述（dst_spec）打包，由 Scheduler 分配唯一整数 job_id 索引。
@dataclass
class TransferJob:
    """A transfer job bundling request context with transfer spec.

    Used for both loads and stores, keyed by scheduler-assigned job ID.
    The worker reports the job ID back when the transfer finishes,
    and the scheduler processes the completion.
    """

    req_id: ReqId
    src_spec: LoadStoreSpec
    dst_spec: LoadStoreSpec


# Scheduler -> All Workers 每步下发的传输指令集：
#   - load_jobs：本步新分配好接收 GPU 块、需发起外部->GPU 加载的作业字典；
#   - store_jobs：本步新达到确认边界、待在 Worker 侧排队发起 GPU->外部 保存的作业字典；
#   - jobs_to_flush：因源 GPU 块在本步发生请求抢占或被新请求重分配即将覆写，要求 Worker 在 handle_preemptions 中立即提交并同步阻塞等待完成的 job_id 集合。
@dataclass
class OffloadingConnectorMetadata(KVConnectorMetadata):
    # Keyed by scheduler-assigned job IDs.
    load_jobs: dict[int, TransferJob]
    store_jobs: dict[int, TransferJob]
    jobs_to_flush: set[int] | None = None


# All Workers -> KVOutputAggregator -> Scheduler 每步回传的作业完成进度与带宽耗时统计。
@dataclass
class OffloadingWorkerMetadata(KVConnectorWorkerMetadata):
    """Worker -> Scheduler metadata for completed transfer jobs.

    Each worker reports {job_id: 1} for newly completed transfer jobs
    (load or store). aggregate() sums counts across workers within a step.
    The scheduler accumulates across steps and processes
    a transfer completion only when count reaches num_workers.
    """

    completed_jobs: dict[int, int] = field(default_factory=dict)
    transfer_stats: TransferStats = field(default_factory=TransferStats)

    def mark_completed(self, job_id: int) -> None:
        """Record a transfer job completion from this worker."""
        # 本卡（或非写角色的副本卡）确认某 job_id 完成后置计数为 1。
        self.completed_jobs[job_id] = 1

    def aggregate(
        self, other: "KVConnectorWorkerMetadata"
    ) -> "KVConnectorWorkerMetadata":
        # 在 Executor 的 KVOutputAggregator 中将所有 Worker 本步上报的相同 job_id 完成次数累加，交由 Scheduler 扣减 pending_count。
        assert isinstance(other, OffloadingWorkerMetadata)

        merged = dict(self.completed_jobs)
        for job_id, v in other.completed_jobs.items():
            merged[job_id] = merged.get(job_id, 0) + v

        return OffloadingWorkerMetadata(
            completed_jobs=merged,
            transfer_stats=self.transfer_stats.aggregate(other.transfer_stats),
        )
