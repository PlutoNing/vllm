# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
KVConnectorBase_V1 Class for Distributed KV Cache & Hidden State
communication in vLLM v1

The class provides the following primitives:
    Scheduler-side: runs in the scheduler, binds metadata, which
    is used by the worker-side to load/save KV cache.
        get_num_new_matched_tokens() - get number of new tokens
            that exist in the remote KV cache. Might be called multiple
            times for a given request and should be side-effect free.
        update_state_after_alloc() - update KVConnector state after
            temporary buffer alloc by the CacheManager.
        update_connector_output() - update KVConnector state after
            output is received from worker-side connectors.
        request_finished() - called once when a request is finished,
            with the computed kv cache blocks for the request.
            Returns whether KV cache should be freed now or if the
            connector now assumes responsibility for freeing the
            the blocks asynchronously. Also optionally returns KV
            transfer params.
        take_events() - returns new KV events that were collected
            by the connector since the last call.

    Worker-side: runs in each worker, loads/saves KV cache to/from
    the Connector based on the metadata.
        handle_preemptions() - called for handling preempted requests
            or request evicted blocks before they are overwritten

        start_load_kv() - starts loading all KVs (maybe async)
        wait_for_layer_load() - blocks until layer i load is done

        save_kv_layer() - starts saving KV for layer i (maybe async)
        wait_for_save() - blocks until all saves are done

        get_transfer_results() - returns async send/receive completions and
            receive failures in one snapshot.
        build_connector_worker_meta() - builds metadata to be sent
            back to the scheduler-side connector
"""

# vLLM V1 分布式 KV Cache 传输（PD 分离）与分层卸载（CPU / Disk / 远端存储）的核心抽象协议定义。
# 架构核心思想——严格的控制面与数据面双角色进程级分离（Role Separation）：
#   1. SCHEDULER 角色（运行在 EngineCore 主调度进程中，全局仅 1 个实例）：
#      绝不触碰任何真实 KV 张量或 GPU 显存，只操作块哈希（BlockHash）、逻辑/物理块号（block_id）与请求状态机；
#      每步通过 build_connector_meta 生成可序列化的指令包 KVConnectorMetadata，随 SchedulerOutput 经共享内存广播给所有 GPU Worker；
#   2. WORKER 角色（运行在每个 TP/PP GPUWorker 子进程中，每张卡各 1 个实例）：
#      绝不直接访问 Request 对象或全局调度队列，只根据收到的 KVConnectorMetadata 驱动本地 DMA / CUDA Stream / RDMA 网卡搬运真实显存页，
#      并在每步末尾通过 KVConnectorOutput（经 KVOutputAggregator 汇总全组所有卡）向 Scheduler 回报异步完成信号与统计数据。

import enum
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import torch

from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_events import KVCacheEvent, KVConnectorKVEvents
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
        KVConnectorPromMetrics,
        KVConnectorStats,
        PromMetric,
        PromMetricT,
    )
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

# 主机内存与设备显存之间按块列表批量拷贝的回调函数签名：(源各层张量字典, 目标各层张量字典, 源块号列表, 目标块号列表, 方向 "h2d"|"d2h") -> None。
# s_tensor_list, d_tensor_list, s_indices, d_indices, direction
CopyBlocksOp = Callable[
    [
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        list[int],
        list[int],
        Literal["h2d", "d2h"],
    ],
    None,
]

logger = init_logger(__name__)


# 单个 Worker 在单步末尾上报的异步传输完成快照（多卡并行下经 KVOutputAggregator 汇总到全部预期的 Worker 都上报后才最终交付给 Scheduler）。
@dataclass
class KVConnectorTransferResults:
    """Asynchronous transfer completions from one worker snapshot.

    Failed receives also appear in ``finished_recving`` so the scheduler can
    release the request from its transfer wait state.
    """

    # 已完成异步发送/落盘的请求 ID 集合（对应此前在 request_finished 中返回 delay_free_blocks=True 暂缓释放 GPU 块的请求，收齐后 Scheduler 正式释放其物理块）。
    finished_sending: set[str] = field(default_factory=set)
    # 已完成异步接收/换入的请求 ID 集合（对应此前在 get_num_new_matched_tokens 中返回 load_kv_async=True 挂起在 WAITING_FOR_REMOTE_KVS 状态的请求，收齐后唤醒进入运行队列）。
    finished_recving: set[str] = field(default_factory=set)
    # 异步接收失败的请求 ID 集合（注意契约：失败请求必须同时放入 finished_recving 以解除等待挂起态，再由 Scheduler 按失败策略触发本地重算或报错终止）。
    failed_recving: set[str] = field(default_factory=set)


# 声明连接器支持混合内存分配器（Hybrid Memory Allocator，即同一模型中并存 FullAttention + SlidingWindow / Mamba 等多种不同块管理规格的 KV Cache Groups）的混入接口。
class SupportsHMA(ABC):
    """
    The class that indicates the corresponding connector supports hybrid memory
    allocator (HMA).
    This is required to use the connector together with hybrid memory allocator.
    """

    @abstractmethod
    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Called exactly once when a request has finished for all kv cache groups,
        before its blocks are freed for each group.

        NOTE(Kuntai): This function is only supported by connectors that support HMA.

        The connector may assumes responsibility for freeing the blocks
        asynchronously by returning True.

        Returns:
            True if the request is being saved/sent asynchronously and blocks
            should not be freed until the request_id is returned from
            get_finished().
            Optional KVTransferParams to be included in the request outputs
            returned by the engine.
        """
        # 在开启 HMA 时替代单组的 request_finished：当请求结束、各 KV Cache Group 的物理块即将被释放前，由 Scheduler 一次性传入所有组的块号元组 block_ids。
        # 返回值契约与 request_finished 相同：(是否延迟释放该请求的 GPU 物理块直至 finished_sending 确认, 随响应返回给外部路由器的 kv_transfer_params 字典)。
        raise NotImplementedError


def supports_hma(connector: Any) -> bool:
    # 检查连接器类或实例是否实现了 SupportsHMA 协议（供 KVConnectorFactory 在启用混合缓存管理器时做启动期校验）。
    if isinstance(connector, type):
        return issubclass(connector, SupportsHMA)
    else:
        return isinstance(connector, SupportsHMA)


class KVConnectorRole(enum.Enum):
    # 运行在 EngineCore 调度器进程中的控制面角色。
    # Connector running in the scheduler process
    SCHEDULER = 0

    # 运行在每个 GPUWorker 执行进程中的数据面角色。
    # Connector running in the worker process
    WORKER = 1


class KVConnectorHandshakeMetadata(ABC):  # noqa: B024
    """
    Metadata used for out of band connector handshake between
    P/D workers. This needs to serializable.
    """
    # PD 分离场景下 Prefill Worker 与 Decode Worker 之间通过带外控制通道（如 ZMQ / HTTP 路由器）交换 RDMA 内存注册键（rkey）、虚拟地址与拓扑参数的序列化基类。

    pass


class KVConnectorMetadata(ABC):  # noqa: B024
    """
    Abstract Metadata used to communicate
    Scheduler KVConnector -> Worker KVConnector.
    """
    # 每步正向指令载体（Scheduler -> All Workers）：随 SchedulerOutput.kv_connector_metadata 广播给所有 Worker，指示本步需执行的 Load/Store 块映射及抢占冲刷任务。

    pass


class KVConnectorWorkerMetadata(ABC):
    """
    Abstract Metadata used to communicate back
    Worker KVConnector -> Scheduler KVConnector.

    Each worker can output its own metadata.
    For a single engine step, all metadata objects returned by workers
    will be aggregated using the `aggregate` method below, before
    being passed to the Scheduler KVConnector.
    """
    # 每步反向精细状态载体（All Workers -> KVOutputAggregator -> Scheduler）：
    # 当简单的按 req_id 粒度的 finished_sending/recving 不足以表达细粒度状态（例如 CPU 卸载按 job_id / event_idx 统计已完成块传输的 TP/PP Worker 个数）时，
    # 每个 Worker 构造一份子类实例，由聚合器调用下方 aggregate() 跨所有卡累加后再交给 Scheduler 连接器处理。

    @abstractmethod
    def aggregate(
        self, other: "KVConnectorWorkerMetadata"
    ) -> "KVConnectorWorkerMetadata":
        """
        Aggregate metadata with another `KVConnectorWorkerMetadata` object.
        """
        pass


class KVConnectorBase_V1(ABC):
    """
    Base class for KV connectors.
    """

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        """Whether external hits can complete divergent local hybrid hits.

        A capable connector restores lagging recurrent state when the local
        full-attention group reaches a deeper boundary. Defaults to False.
        """
        # 标识在 Attention + Mamba 混合模型中，当本地 GPU 上全注意力组命中了更长的前缀但循环状态组（Mamba）落后时，本连接器能否从外部缓存补齐落后的循环状态。
        return False

    @property
    def requires_kv_delivery(self) -> bool:
        """Whether this connector hands off KV that must be reliably delivered.

        If True, a request preempted while its hand-off is still pending is
        recomputed rather than allowed to finish and hand off blocks that the
        preemption already freed. Defaults to the producer role, since only a
        producer hands KV off when a request completes. Best-effort caches
        return False, as a dropped save is just a future cache miss.
        """
        # 区分“强一致交付（PD 分离 Producer）”与“尽力而为缓存（CPU/Disk Offload）”的关键语义开关：
        #   - PD 分离的 Prefill 实例（is_kv_producer=True）默认返回 True：下游 Decode 实例正等着接管这批 KV 块，若请求在移交前遭遇显存不足抢占释放了块，必须重算补齐而不能把空块移交出去；
        #   - 本地卸载缓存（SimpleCPUOffloadConnector / OffloadingConnector）重写返回 False：某次卸载保存被丢弃只会导致未来请求少一次缓存命中，无需阻碍请求正常完成。
        return self._kv_transfer_config.is_kv_producer

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        # 初始化连接器公共基类状态：保存全局配置、缓存分组配置及当前实例所处的进程角色（SCHEDULER 或 WORKER）。
        logger.warning(
            "Initializing KVConnectorBase_V1. This API is experimental and "
            "subject to change in the future as we iterate the design."
        )
        self._connector_metadata: KVConnectorMetadata | None = None
        self._vllm_config = vllm_config
        if vllm_config.kv_transfer_config is not None:
            self._kv_transfer_config = vllm_config.kv_transfer_config
        else:
            raise ValueError("kv_transfer_config must be set for KVConnectorBase_V1")
        self._kv_cache_config = kv_cache_config
        self._kv_cache_manager: KVCacheManager | None = None
        self._role = role

    @property
    def role(self) -> KVConnectorRole:
        return self._role

    # ==============================
    # Worker-side methods
    # ==============================

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        """Set the connector metadata from the scheduler.

        This function should be called by the model runner every time
        before the model execution. The metadata will be used for runtime
        KV cache loading and saving.

        Args:
            connector_metadata (dict): the connector metadata.
        """
        # Worker 每步推理开始前（由 KVConnectorModelRunnerMixin._get_kv_connector_output 调用）：绑定本步 Scheduler 下发的指令元数据。
        self._connector_metadata = connector_metadata

    def clear_connector_metadata(self) -> None:
        """Clear the connector metadata.

        This function should be called by the model runner every time
        after the model execution.
        """
        # Worker 每步推理（及投机解码草稿模型前向）结束后调用：清除本步元数据引用，防止下一步误用过期指令。
        self._connector_metadata = None

    def _get_connector_metadata(self) -> KVConnectorMetadata:
        """Get the connector metadata.

        This function should only be called inside the connector.

        Returns:
            ConnectorMetadata: the connector metadata.
        """
        # Worker 子类内部辅助方法：读取当前步已绑定的元数据对象（若在未绑定区间非法调用则断言失败）。
        # Should only be called while set to valid metadata.
        assert self._connector_metadata is not None
        return self._connector_metadata

    def has_connector_metadata(self) -> bool:
        """Check whether the connector metadata is currently set.

        Returns:
            bool: True if connector metadata exists, False otherwise.
        """
        # 供注意力层装饰器 maybe_transfer_kv_layer 检查当前是否处于有效的模型执行步内（例如预热 dummy_run 未绑定元数据时直接跳过逐层钩子）。
        return self._connector_metadata is not None

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        """
        Initialize with the KV caches. Useful for pre-registering the
        KV Caches in the KVConnector (e.g. for NIXL).

        Args:
            kv_caches: dictionary of layer names, kv cache
        """
        # 模型执行器分配完全部 GPU Paged KV Cache 张量后（非显存探测阶段）调用一次：
        # 供连接器将各层 GPU KV 显存地址预先注册到 RDMA 网卡（如 NIXL ibv_reg_mr）或构建批量 DMA 跨层指针表（如 CPU Offload）。
        return

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp):
        """
        Set the xPU-specific ops for copying KV between host and device.
        Needed when host buffer is used for kv transfer (e.g., in NixlConnector)
        """
        # 注入平台特定的主机<->设备块拷贝算子（如 utils.copy_kv_blocks），供需要经主机内存中转的 RDMA 连接器调用。
        return

    # TODO(NickLucche): group model-runner lifecycle hooks in the interface.
    def finish_forward(self) -> None:
        """Notify the connector that the model no longer reads this step's KV."""
        # 通知连接器当前步主模型前向已不再读取 KV Cache（供部分连接器安全启动缓冲回收或后续传输）。
        return

    def reset_capture_state(self) -> None:
        """Reset worker state mutated while capturing CUDA graphs."""
        # CUDA Graph 捕图结束后重置录制期间可能被污染的内部流/事件状态。
        return

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata):
        """
        Handle preempted requests or evicted blocks BEFORE they are overwritten.
        Needed for connectors which use async saves (e.g., OffloadingConnector)
        """
        # 在 GPUModelRunner 每步开始覆写任何被抢占请求或被淘汰重分配的 GPU 物理块之前调用（早于模型前向计算）：
        # 对于采用跨步异步 D2H 保存的连接器（如 OffloadingConnector / SimpleCPUOffloadConnector），若上一步正在异步拷出到 CPU 的某个 GPU 块
        # 在本步已被分配给新请求即将被覆写，必须在此处阻塞同步（wait/synchronize）等待该块的拷出彻底完成后才能放行前向计算，防止新请求写脏正在拷出的旧 KV。
        return

    @abstractmethod
    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        """
        Start loading the KV cache from the connector to vLLM's paged
        KV buffer. Loads required by the current forward start before it;
        independent asynchronous loads may start after it is submitted.

        Args:
            forward_context (ForwardContext): the forward context.
            **kwargs: additional arguments for the load operation

        Note:
            The number of elements in kv_caches and layer_names should be
            the same.

        """
        # 启动从外部缓存/远端 Prefill 节点向本地 GPU Paged KV Buffer 加载 KV 数据的操作。
        # 调用时机分两种（见 KVConnectorModelRunnerMixin._get_kv_connector_output）：
        #   1. 若本步存在同步加载请求（has_sync_kv_loads=True，本步前向马上要用这些 KV）：在模型 forward() 之前调用；
        #   2. 若全部为异步跨步加载请求（get_num_new_matched_tokens 返回了 is_async=True，请求要等后续步加载完才上核运行）：
        #      特意推迟到主模型 forward() 核函数全部向 GPU 提交之后再调用，把组装 DMA/RDMA 描述符的数毫秒 CPU 开销完全隐藏在 GPU 计算背后。
        pass

    @abstractmethod
    def wait_for_layer_load(self, layer_name: str) -> None:
        """
        Block until the KV for a specific layer is loaded into vLLM's
        paged buffer. This is called from within attention layer to ensure
        async copying from start_load_kv is complete.

        This interface will be useful for layer-by-layer pipelining.

        Args:
            layer_name: the name of that layer
        """
        # 由注意力层装饰器 maybe_transfer_kv_layer 在进入第 layer_name 层注意力计算前调用：
        # 支持逐层流水线加载（Layer-by-Layer Pipelining）的连接器在此同步等待本层 KV 加载事件就绪（使第 L 层的计算可与第 L+1 层的加载并发重叠）；
        # 纯跨步整批异步加载的连接器（如 SimpleCPUOffload / Offloading）无需逐层等待，直接空实现即可。
        pass

    @abstractmethod
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        """
        Start saving a layer of KV cache from vLLM's paged buffer
        to the connector. This is called from within attention layer to
        enable async copying during execution.

        Args:
            layer_name (str): the name of the layer.
            kv_layer (torch.Tensor): the paged KV buffer of the current
                layer in vLLM.
            attn_metadata (AttentionMetadata): the attention metadata.
            **kwargs: additional arguments for the save operation.
        """
        # 由注意力层装饰器 maybe_transfer_kv_layer 在第 layer_name 层刚把新计算的 K/V 写入 kv_layer 后立即调用：
        # 支持逐层流式发送的连接器（如 PD 分离 Prefill 端边算第 L+1 层边把刚算完的第 L 层通过 RDMA 发往 Decode 端，降低首字延迟 TTFT）在此提交单层异步传输；
        # 整步统一批量保存的连接器则在此空实现，留到步末 wait_for_save 或 get_finished 一次性批量提交全模型各层块拷贝。
        pass

    @abstractmethod
    def wait_for_save(self):
        """
        Block until all the save operations is done. This is called
        as the forward context exits to ensure that the async saving
        from save_kv_layer is complete before finishing the forward.

        This prevents overwrites of paged KV buffer before saving done.
        """
        # 在模型前向计算（若开启投机解码则在草稿模型前向也跑完后）退出时调用：
        #   - 对于不锁定物理块的同步保存连接器，在此阻塞等待所有层的写出完成，防止下一步覆写 GPU 缓冲区；
        #   - 对于异步保存连接器（如 SimpleCPUOffloadWorker），在此记录一条主计算流完成事件并向后台低优先级 DMA 流异步提交整批 D2H 拷贝后立即返回。
        pass

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """
        Notifies worker-side connector ids of requests that have
        finished generating tokens on the worker.
        The scheduler process (via the Executors) will use this output
        to track which workers are done.

        Returns:
            ids of requests that have finished asynchronous transfer
            (requests that previously returned True from request_finished()),
            tuple of (sending/saving ids, recving/loading ids).
            The finished saves/sends req ids must belong to a set provided in a
            call to this method (this call or a prior one).
        """
        # 每步末尾（即使本步无推理请求走 kv_connector_no_forward 空步也会调用）非阻塞轮询底层 DMA 事件或 RDMA 完成队列（CQ）：
        # 返回 (已完成异步发送的 req_id 集合, 已完成异步接收的 req_id 集合)。
        return None, None

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        """Return completed sends, receives, and receive failures together."""
        # 统一包装 get_finished 返回值并附带接收失败集合（支持连接器子类直接重写本方法一并上报 failed_recving）。
        finished_sending, finished_recving = self.get_finished(finished_req_ids)
        return KVConnectorTransferResults(
            finished_sending=set(finished_sending or ()),
            finished_recving=set(finished_recving or ()),
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        """
        Get the set of block IDs that failed to load.

        Returns:
            Set of block IDs that encountered load errors.
            Empty set if no load errors occurred.

        Notes:
            - Applies to both sync- and async-loading requests.
            - Async loading: failed blocks may be reported in any forward pass
              up to and including the pass where the request ID is returned by
              `get_transfer_results()`. Even if failures occur, the request
              must still be reported as finished receiving, and the failed
              block IDs must appear here no later than that same pass.
            - Sync loading: failed blocks should be reported in the forward
              pass in which they are detected.
        """
        # 返回本步检测到的加载损坏或超时失败的目标 GPU 物理块 ID 集合，供 Scheduler 标记失效并驱逐坏块缓存以触发本地重算恢复。
        return set()

    def shutdown(self):
        """
        Shutdown the connector. This is called when the worker process
        is shutting down to ensure that all the async operations are
        completed and the connector is cleaned up properly.
        """
        return None

    def get_kv_connector_stats(self) -> "KVConnectorStats | None":
        """
        Get the KV connector stats collected during the last interval.
        """
        return None

    def get_kv_connector_kv_cache_events(self) -> "KVConnectorKVEvents | None":
        """
        Get the KV connector kv cache events collected during the last interval.
        This function should be called by the model runner every time after the
        model execution and before cleanup.
        """
        return None

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        """
        Get the KVConnector handshake metadata for this connector.
        This metadata is used for out-of-band connector handshake
        between P/D workers.

        Returns:
            KVConnectorHandshakeMetadata: the handshake metadata.
            None if no handshake metadata is available.
        """
        # 导出当前 Worker 用于 PD 分离跨实例握手的连接信息（如本卡 RDMA GID、QP 号、已注册的 KV 显存 rkey 列表）。
        return None

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        """
        Build the KVConnector worker metadata for this engine step.

        Returns:
            KVConnectorWorkerMetadata: the worker metadata.
            None if no worker metadata is available.
        """
        # 构造当前 Worker 在本步末尾需要回传给 Scheduler 连接器的自定义完成计数与统计元数据（经 KVOutputAggregator.aggregate 跨卡合并）。
        return None

    # ==============================
    # Scheduler-side methods
    # ==============================

    def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
        """Bind the scheduler's cache manager after it has been constructed."""
        # 由 Scheduler.__init__ 在构建完 KVCacheManager 后调用：注入管理器及底层 GPU BlockPool 引用，
        # 使连接器能够直接对异步传输中的物理块执行 touch（增加 ref_cnt 锁定防回收）与 free_blocks（传输完成释放锁引用）。
        self._kv_cache_manager = kv_cache_manager
        self.bind_gpu_block_pool(kv_cache_manager.block_pool)

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        """
        Bind the GPU block pool to the connector for per-GPU block status tracking.
        For example, inc/dec ref counts, or iterate over the prefix cache blocks.

        Args:
            gpu_block_pool: the GPU block pool.
        """
        return

    @abstractmethod
    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """
        Get number of new tokens that can be loaded from the
        external KV cache beyond the num_computed_tokens.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            A tuple with the following elements:
                - An optional number of tokens that can be loaded from the
                  external KV cache beyond what is already computed.
                  If None, it means that the connector needs more time to
                  determine the number of matched tokens, and the scheduler
                  should query for this request again later.
                - `True` if external KV cache tokens will be loaded
                  asynchronously (between scheduler steps). Must be
                  'False' if the first element is 0.

        Notes:
            The connector should only consider the largest prefix of prompt-
            tokens for which KV cache is actually available at the time of the
            call. If the cache cannot be loaded for some tokens (e.g., due to
            connectivity issues or eviction), those tokens must not be taken
            into account.
        """
        # Scheduler 在调度等待队列新请求、已查完本地 GPU Prefix Cache 命中了前 num_computed_tokens 个 token 后调用：
        # 询问外部缓存（CPU/Disk）或远端 Prefill 节点还能继续往后额外提供多少个已算好的 token，返回二元组 (num_external_tokens, load_kv_async)：
        #   1. 若返回 (None, False)：表示远端异步查询尚未返回或目标块正在被其他请求加载中，Scheduler 本步暂缓调度该请求，留待后续步重试；
        #   2. 若返回 (N > 0, False)：同步加载模式（如 ExampleConnector），Scheduler 分配物理块后本步立即送入模型运行，Worker 在 forward 前阻塞加载完这 N 个 token；
        #   3. 若返回 (N > 0, True)：异步跨步加载模式（如 PD 分离 Decode 端及 CPU Offload），Scheduler 为这 N 个 token 分配好接收物理块并调用 update_state_after_alloc 后，
        #      将该请求置为 WAITING_FOR_REMOTE_KVS 挂起（本步不参与 GPU 前向计算），待后续步全组 Worker 通过 finished_recving 确认加载完毕后再正式唤醒计算剩余 token。
        pass

    @abstractmethod
    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        """
        Update KVConnector state after block allocation.

        If get_num_new_matched_tokens previously returned True for a
        request, this function may be called twice for that same request -
        first when blocks are allocated for the connector tokens to be
        asynchronously loaded into, and second when any additional blocks
        are allocated, after the load/transfer is complete.

        Decide whether to load based on ``num_external_tokens``, not on
        whether ``blocks`` is empty: ``blocks`` may be non-empty even when
        ``num_external_tokens == 0`` (e.g. a non-chosen sub-connector of
        MultiConnector still receives the request's real blocks).

        Args:
            request (Request): the request object.
            blocks (KVCacheBlocks): the blocks allocated for the request.
            num_external_tokens (int): the number of tokens to load from the
                external KV cache. 0 means nothing should be loaded.
        """
        # Scheduler 调用 kv_cache_manager.allocate_slots 成功为该请求分配了 GPU 物理块后紧接着调用（若分配失败回滚则不会调用）：
        # 连接器在此提取刚分配的目标 GPU block_id 列表（blocks），绑定对应的外部源地址并登记待下发的加载任务（当 num_external_tokens > 0 时）。
        # 注意异步加载请求生命周期内本方法会被调用两次：第一次是挂起前分配外部 KV 接收块（num_external_tokens > 0），第二次是异步加载完成后唤醒分配新计算槽位（num_external_tokens == 0）。
        pass

    @abstractmethod
    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        """
        Build the connector metadata for this step.

        This function should NOT modify fields in the scheduler_output.
        Also, calling this function will reset the state of the connector.

        Args:
            scheduler_output (SchedulerOutput): the scheduler output object.
        """
        # Scheduler 每步调度决策全部敲定后（schedule() 末尾）调用一次：
        # 汇总本步积攒的所有 Load 任务、新达到可卸载边界的 Store 任务以及因抢占/重分配需要强制同步的 Flush 任务，打包成 KVConnectorMetadata 随广播队列发给全体 Worker，并清空当步暂存状态。
        pass

    def on_new_request(self, request: "Request") -> None:
        """Called by the scheduler when a new request is added.

        Connectors can override this to inspect the request and perform
        bookkeeping. The default implementation is a no-op.
        """
        # 新请求刚进入 Scheduler（add_request）时的登记钩子，供连接器解析请求附带的 kv_transfer_params（如远端 Prefill 节点地址或卸载策略过滤条件）。
        return

    def update_connector_output(self, connector_output: KVConnectorOutput):
        """
        Update KVConnector state from worker-side connectors output.

        Args:
            connector_output (KVConnectorOutput): the worker-side
                connectors output.
        """
        # Scheduler 在收到并聚合完全组所有 Worker 返回的 ModelRunnerOutput 后（update_from_output 阶段）调用：
        # 供 Scheduler 侧连接器根据聚合后的完成信号更新二级缓存索引（将已完成拷出的块正式注册为可命中的外部缓存）并释放锁定的源/目标块引用计数。
        return

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Called exactly once when a request has finished, before its blocks are
        freed.

        The connector may assumes responsibility for freeing the blocks
        asynchronously by returning True.

        Returns:
            True if the request is being saved/sent asynchronously and blocks
            should not be freed until the request_id is returned from
            get_finished().
            Optional KVTransferParams to be included in the request outputs
            returned by the engine.
        """
        # 请求完成（EOS / 达到最大长度 / 被取消）且 Scheduler 准备释放其占用的 GPU 物理块前调用：
        #   - 在 PD 分离 Prefill 实例中：通常返回 (True, kv_transfer_params)——第一个 True 要求 Scheduler 暂不释放这批 GPU 物理块，
        #     并将第二个字典随 HTTP 响应返回给路由层转发给 Decode 实例，直到远端 Decode 实例通过 RDMA 拉完数据、Worker 在 finished_sending 中上报该 req_id 后才真正释放显存块；
        #   - 在自管引用计数的卸载连接器中：返回 (False, None)，允许 Scheduler 立即将块放入空闲队列。
        return False, None

    def register_finished_partial_tail(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        """Register finish-time partial-tail sources before block cleanup.

        Returns True when the connector accepts responsibility for the sources
        and the request's blocks must remain alive until ``get_finished()``.
        """
        # 请求结束时注册未填满整块但落在细粒度哈希边界上的尾部部分块卸载任务。
        return False

    def take_events(self) -> Iterable["KVCacheEvent"]:
        """
        Take the KV cache events from the connector.

        Yields:
            New KV cache events since the last call.
        """
        # 导出自上次拉取以来二级缓存新增的块存入（BlockStored）与块驱逐（BlockRemoved）事件流，供外部全局 KV 路由感知调度器订阅。
        return ()

    def has_pending_block_frees(self) -> bool:
        """Whether pending transfers can release blocks instead of preemption."""
        # 当 GPU 显存块不足即将触发抢占时查询：若当前存在在途异步发送完成后即可释放的延迟释放块，返回 True 让调度器等待回收而非立即抢占运行中请求。
        return False

    def has_pending_push_work(self) -> bool:
        """Return True if the connector has push-mode work that requires
        the engine main loop to keep stepping (e.g. a P-side request whose
        KV blocks are waiting to be WRITTEN to a D node).

        Connectors that don't implement push-based KV transfer should
        leave this as False.
        """
        # 告知 EngineCore 主循环是否仍有未排空的后台推送/异步卸载任务：
        # 当返回 True 时，即便当前队列里已没有任何活跃推理请求，EngineCore 也会继续驱动 Worker 执行 kv_connector_no_forward 空步以轮询消费完所有在途传输完成事件。
        # TODO: replace with a more general connector hook for keeping the
        # scheduler alive (e.g. extend has_unfinished_requests).
        return False

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: "VllmConfig") -> str | None:
        """
        Get the required KV cache layout for this connector.
        Args:
            vllm_config (VllmConfig): the vllm config.

        Returns:
            str: the required KV cache layout. e.g. HND, or NHD.
            None if the connector does not require a specific layout.
        """
        # 声明本连接器强制要求的 GPU Paged KV 张量内存维度排布（例如 OffloadingConnector / NIXL 要求头在前的 "LBHNC" 连续页布局以最大化整块搬运吞吐）。
        if cls is KVConnectorBase_V1:
            raise TypeError(
                "get_required_kvcache_layout should not be called "
                "on the abstract base class"
            )
        return None

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        """
        Check if this connector requires PIECEWISE CUDA graph mode.

        Connectors that use asynchronous layer-by-layer operations
        (wait_for_layer_load/save_kv_layer) should override this method
        to return True when those operations are enabled. These operations
        cannot be captured in CUDA graphs and will be skipped during replay,
        causing data races. PIECEWISE mode allows Python code to execute
        between graph pieces, ensuring proper synchronization.

        Args:
            extra_config: The kv_connector_extra_config dict from
                KVTransferConfig.

        Returns:
            True if this connector requires PIECEWISE CUDA graph mode,
            False otherwise.
        """
        # 声明本连接器是否禁止录制跨越注意力层的完整 FULL CUDA Graph：
        # 若连接器依赖在每层注意力前后执行动态 Python 逻辑（wait_for_layer_load / save_kv_layer），FULL 图重放会直接跳过 Python 钩子引发数据竞争，
        # 因此必须返回 True 强制编译器退回分段捕图（PIECEWISE 模式，在注意力算子处切开图回到 Python 执行钩子）。
        return False

    def get_finished_count(self) -> int | None:
        """
        Get the count of requests expected to complete send/receive operations
        via this connector. This method is used to initialize the
        KVOutputAggregator, overwriting the default world_size.

        Returns:
            int: expected sending or receiving completion count.
        """
        # 返回单个请求需要凑齐多少个通知才算完成异步传输（默认返回 None 表示等于本地 world_size，即本引擎所有 TP*PP Worker 都报告完成；
        # 在异构 TP PD 分离 Push 模式下，Prefill 端可重写返回远端消费者分片数以等待所有远端 Decode 卡确认收齐）。
        return None

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> "KVConnectorStats | None":
        """
        KVConnectorStats resolution method. This method allows dynamically
        registered connectors to return their own KVConnectorStats object,
        which can implement custom aggregation logic on the data dict.
        """
        return None

    def set_xfer_handshake_metadata(
        self, metadata: dict[int, KVConnectorHandshakeMetadata]
    ) -> None:
        """
        Set the KV connector handshake metadata for this connector.

        Args:
            metadata (KVConnectorHandshakeMetadata): the handshake metadata to set.
        """
        # 注入按 tp_rank 索引的握手元数据字典（默认单级 PP 下的握手设置接口）。
        return None

    def set_xfer_handshake_metadata_pp_aware(
        self, metadata: dict[tuple[int, int], KVConnectorHandshakeMetadata]
    ) -> None:
        """
        Set handshake metadata keyed by (pp_rank, tp_rank).
        - Default implementation assumes pp_rank is always 0
        - PP-aware connectors override this to consume all PP producer shards.
        """
        # 支持流水线并行（PP）的握手元数据注入接口，键为二维坐标 (pp_rank, tp_rank)：
        # 若连接器尚未支持跨 PP 分片传输但收到了 pp_rank > 0 的握手信息则显式报错拒绝，防止静默丢层。
        if any(pp_rank != 0 for pp_rank, _ in metadata):
            raise ValueError(
                f"{type(self).__name__} received pp_rank > 0 handshake metadata "
                "but does not support PP-disaggregated KV transfer."
            )
        self.set_xfer_handshake_metadata(
            {tp_rank: meta for (_, tp_rank), meta in metadata.items()}
        )

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: "VllmConfig",
        metric_types: dict[type["PromMetric"], type["PromMetricT"]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> "KVConnectorPromMetrics | None":
        """
        Create a KVConnectorPromMetrics subclass which should register
        per-connector Prometheus metrics and implement observe() to
        expose connector transfer stats via Prometheus.
        """
        return None

    def reset_cache(self) -> bool | None:
        """
        Reset the connector's internal cache.

        Returns:
            bool: True if the cache was successfully reset, False otherwise.
        """
        logger.debug(
            "Connector cache reset requested, but %s does not implement reset_cache().",
            type(self).__name__,
        )

        return None
