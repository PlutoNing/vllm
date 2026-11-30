# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# vLLM V1 原生完整 KV 分层卸载顶层连接器（当配置 --kv-offloading-size <GiB> 默认 backend="native" 时自动启用）。
# 相比轻量级的 SimpleCPUOffloadConnector，本连接器及子包 offloading/ 提供了完整的工业级多级缓存能力：
#   1. 多级存储分层（Tiering）：支持 GPU <-> Pinned CPU（支持 LRU / ARC 自适应替换）<-> 本地文件系统（FS）/ 对象存储（Obj）/ 跨实例 P2P (NIXL)；
#   2. 粗粒度块聚合（blocks_per_chunk）：支持将多个连续 GPU 块打包为一个卸载单元（Chunk），提升大吞吐存储与网络 I/O 效率；
#   3. 跨并行拓扑规范页格式（Canonical Layout）：支持将 TP / DCP / PCP / MLA 切分后的局部页重排为与并行度无关的标准页存入共享内存或远端存储；
#   4. 全面支持复杂混合模型架构：原生处理 FullAttention + SlidingWindow + ChunkedLocal + Mamba (CoW 部分尾块) + EAGLE/MTP 投机解码波动尾块过滤。

from collections.abc import Iterable
from functools import cached_property
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_events import KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
    get_offloading_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
    OffloadPromMetrics,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.forward_context import ForwardContext
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request


class OffloadingConnector(KVConnectorBase_V1, SupportsHMA):
    """vLLM 原生多级分层异步 KV Cache 卸载连接器。"""

    @cached_property
    def _bounding_group_ids(self) -> tuple[int, ...]:
        """Prefix-cacheable groups this connector does not offload.

        Never offer tokens for a range some group cannot cover: past such a
        group's own cached prefix its KV would be left unwritten.
        """
        # 找出那些支持前缀缓存、但未被本卸载连接器纳管的 KV Cache Group（例如开启了 HiSparse 主机驻留时仅卸载特定索引组）：
        # 后续报告外部命中长度时绝不能超过这些未卸载组自身在本地已持有的命中前缀，否则超出区间内这些组的 KV 将无人填充而产生未初始化脏数据。
        offloaded = set(get_offloading_group_ids(self._kv_cache_config))
        return tuple(
            group_id
            for group_id, group in enumerate(self._kv_cache_config.kv_cache_groups)
            if group.kv_cache_spec.prefix_cacheable and group_id not in offloaded
        )

    @property
    def scheduler(self) -> OffloadingConnectorScheduler:
        assert self.connector_scheduler is not None
        return self.connector_scheduler

    @property
    def requires_kv_delivery(self) -> bool:
        # 本地/多级卸载属于尽力而为的加速缓存，无需开启 PD 分离 Producer 的强制交付重算约束。
        # Runs as kv_both, but is a best-effort cache: a dropped save is just a
        # future cache miss, so opt out of the producer-role default.
        return False

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        # 将 vLLM 全局配置翻译为独立的 OffloadingConfig，通过工厂构建具体的 OffloadingSpec（如 CPUOffloadingSpec 或 TieredOffloadingSpec），
        # 并按当前进程角色分别初始化 OffloadingConnectorScheduler 或 OffloadingConnectorWorker。
        super().__init__(vllm_config, role, kv_cache_config)

        offloading_config = build_offloading_config(vllm_config, kv_cache_config)
        self._canonical_layout = offloading_config.canonical_layout
        spec = OffloadingSpecFactory.create_spec(offloading_config)

        self.connector_scheduler: OffloadingConnectorScheduler | None = None
        self.connector_worker: OffloadingConnectorWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = OffloadingConnectorScheduler(
                spec, vllm_config, kv_cache_config
            )
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = OffloadingConnectorWorker(
                spec, vllm_config, kv_cache_config
            )

    def shutdown(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.shutdown()
        if self.connector_scheduler is not None:
            self.connector_scheduler.shutdown()

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata):
        # 在覆写被抢占或被重分配的物理块前，向底层提交挂起的保存任务并对 jobs_to_flush 集合执行阻塞同步等待。
        assert self.connector_worker is not None
        assert isinstance(kv_connector_metadata, OffloadingConnectorMetadata)
        self.connector_worker.handle_preemptions(kv_connector_metadata)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        # 触发两项异步传输：1) 提交上一步末尾暂存推迟过来的 D2H store 任务；2) 提交本步新下发的 H2D load 任务。
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, OffloadingConnectorMetadata)
        self.connector_worker.start_kv_transfers(self._connector_metadata)

    def wait_for_layer_load(self, layer_name: str) -> None:
        # 全部加载均为跨步整批异步完成，无需逐层阻塞等待。
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs,
    ) -> None:
        pass

    def wait_for_save(self):
        # 不在当前步前向刚结束的 wait_for_save 中立即启动 D2H 拷贝，而是放到下方必定执行的 get_finished 中做跨步延迟入队。
        # Store deferral is handled in get_finished(), which always runs even
        # when wait_for_save() is skipped (e.g. kv_connector_no_forward).
        pass

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, OffloadingConnectorMetadata)

        # Defer store jobs to the next step's start_kv_transfers. Done here
        # (rather than wait_for_save) so stores are queued even on steps where
        # wait_for_save is skipped.
        # 延迟换出编排细节：将本步的 store_jobs 先通过 prepare_store_kv 暂存进 _unsubmitted_store_jobs，留到下一步开头 start_kv_transfers 再提交给 GPU：
        # 一方面避免本步末尾的 D2H PCIe 拷贝与主流程采样后的 token ID D2H 拷回争抢总线增加每步尾延迟；另一方面保证无前向空步也能正常入队。
        self.connector_worker.prepare_store_kv(self._connector_metadata)

        return self.connector_worker.get_finished(finished_req_ids)

    def build_connector_worker_meta(self) -> OffloadingWorkerMetadata | None:
        if self.connector_worker is not None:
            return self.connector_worker.build_connector_worker_meta()
        return None

    def on_new_request(self, request: "Request") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_new_request(request)

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request,
            num_computed_tokens,
            max_num_new_tokens=self._max_loadable_tokens(request, num_computed_tokens),
        )

    def _max_loadable_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> int | None:
        """How far past ``num_computed_tokens`` a load may reach, if bounded.

        Bounded by the deepest prefix the groups this connector does not
        offload already hold, since nothing refills them beyond it.
        """
        # 若存在未参与卸载的前缀缓存组，计算它们在本地已持有的最短命中深度作为本次外部加载不可逾越的上界。
        if not self._bounding_group_ids:
            return None
        assert self._kv_cache_manager is not None
        coordinator = self._kv_cache_manager.coordinator
        assert isinstance(coordinator, HybridKVCacheCoordinator)
        _, per_group_hits = coordinator.find_longest_cache_hit_per_group(
            request.block_hashes, request.num_tokens - 1
        )
        bound = min(per_group_hits[group_id] for group_id in self._bounding_group_ids)
        return max(0, bound - num_computed_tokens)

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def has_pending_push_work(self) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.has_pending_push_work()

    def update_connector_output(self, connector_output: KVConnectorOutput):
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_connector_output(connector_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request)

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request)

    def take_events(self) -> Iterable[KVCacheEvent]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.take_events()

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        # 默认要求连续头块排布 "LBHNC"（Layer-Block-Head-Token-Dim），使每个物理块在单层内成为一片连续字节内存，最大化块级 DMA 效率。
        if vllm_config.attention_config.hisparse_config is not None:
            return "BLHNC"
        return "LBHNC"

    def reset_cache(self) -> bool | None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.reset_cache()
        return True

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        if self.connector_scheduler is not None:
            return self.connector_scheduler.get_stats()
        return None

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        return (
            OffloadingConnectorStats(data=data)
            if data is not None
            else OffloadingConnectorStats()
        )

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return OffloadPromMetrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )
