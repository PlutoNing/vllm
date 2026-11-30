# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
KV cache helper for store.
"""

# 多卡并行与异构 PD 分离场景下的 KVConnector 公共基础设施工具集：
#   1. KVOutputAggregator：Executor 层跨全部 TP/PP Worker 汇总异步传输完成计数、错误块、统计与事件的聚合器；
#   2. copy_kv_blocks 与 kv_postprocess_*：主机<->设备块搬运，以及异构 PD 分离（Prefill 与 Decode 采用不同 block_size 或 NHD/HND 布局）时的接收端张量重排；
#   3. EngineTransferInfo 与 TransferTopology：管理异构 TP / PP / DCP（Decode Context Parallel）及 MLA / GQA 缓存复制关系下的跨实例路由配对算账。

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import torch

from vllm.config import (
    VllmConfig,
    get_current_vllm_config_or_none,
    get_layers_from_vllm_config,
    set_current_vllm_config,
)
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.platforms import current_platform
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBase

logger = init_logger(__name__)

EngineId = str
# block ids as returned by the hybrid KV cache manager. list[list[int]] are allow
# mutability and are for connector internal use only.
BlockIds = tuple[list[int], ...] | list[list[int]]


def get_kv_connector_cache_layout(vllm_config: VllmConfig | None = None):
    # 查询当前配置的 KVConnector 是否对 GPU Paged KV Cache 张量排布有特定要求（例如 NIXL 与 OffloadingConnector 要求连续头块排布 "LBHNC"）。
    # 由缓存初始化阶段调用以覆盖默认的注意力后端布局偏好。
    # NOTE (NickLucche) When running disaggregated PD with NIXL, LBHNC layout is
    # used for faster transfer.
    if vllm_config is None:
        vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return None
    kv_config = vllm_config.kv_transfer_config
    if kv_config is not None:
        connector_cls = KVConnectorFactory.get_connector_class(kv_config)
        required_kvcache_layout = connector_cls.get_required_kvcache_layout(vllm_config)
        if required_kvcache_layout is not None:
            return required_kvcache_layout
    return None


# 多卡模型并行（TP * PP）下位于 Executor 层的 Worker 输出聚合器。
# 设计原因：在 TP=4 或 TP=2*PP=2 等多卡配置下，每个 GPUWorker 只负责搬运属于本卡的 KV 头分片或层分片，且各卡异步 DMA/RDMA 完成的步次可能相差 1~2 步；
# Scheduler 绝对不能看到某一张卡完成就立刻释放源块或唤醒请求，必须通过本类跨步倒计数，等到全部 expected_finished_count 张卡都汇报完成后才向上游输出该 req_id。
class KVOutputAggregator:
    """Utility class to aggregate the output of all workers into a single
    output corresponding to Rank 0 for scheduler."""

    def __init__(self, expected_finished_count: int):
        # 初始化跨步倒计数跟踪字典：键为 req_id，值为尚未上报完成的剩余 Worker（或远端消费者分片）个数。
        # Complete transfer tracker. Used to track finished requests
        # [req_id -> n_remaining_workers]
        self._recv_remaining_count = dict[str, int]()
        self._send_remaining_count = dict[str, int]()
        self._failed_recving_pending = set[str]()
        self._expected_finished_count = expected_finished_count

    @classmethod
    def from_connector(cls, connector: "KVConnectorBase", world_size: int):
        # 优先采用连接器自定义的通知阈值（如异构 PD 分离下远端读取者数量），未指定时默认取本引擎总卡数 world_size。
        return cls(connector.get_finished_count() or world_size)

    def aggregate(
        self, outputs: list[ModelRunnerOutput | None], output_rank: int = 0
    ) -> ModelRunnerOutput | None:
        # 聚合单步内全部 Worker 返回的 ModelRunnerOutput 列表，将合并后的 KVConnectorOutput 写回代表节点 outputs[output_rank] 返回给 Scheduler。
        if not outputs[output_rank]:
            return None

        # Aggregate kv_connector_output from all workers

        def update_finished_set(
            req_ids: set[str] | None,
            remaining_count_dict: dict[str, int],
            finished_set: set[str],
        ) -> None:
            # 对当前单个 Worker 上报的每个完成 req_id 将剩余待确认计数减 1；首次见到时以 _expected_finished_count 初始化；
            # 当且仅当倒计数归零（说明所有分片均已跨步收齐）时，才将该 req_id 放入本步最终向 Scheduler 报告的 finished_set。
            for req_id in req_ids or ():
                remaining_count = remaining_count_dict.get(
                    req_id, self._expected_finished_count
                )
                remaining_count_dict[req_id] = remaining_count - 1
                if remaining_count_dict[req_id] == 0:
                    finished_set.add(req_id)
                    del remaining_count_dict[req_id]

        finished_sending = set[str]()
        finished_recving = set[str]()
        aggregated_kv_connector_stats = None
        aggregated_kv_connector_worker_meta = None
        combined_kv_cache_events = None
        invalid_block_ids = set[int]()
        for model_runner_output in outputs:
            assert model_runner_output is not None
            kv_output = model_runner_output.kv_connector_output
            if not kv_output:
                continue
            # Allow the worker to dynamically update the expected number of
            # finished sending/recving for new requests.
            if (
                kv_output.expected_finished_count > 0
                and kv_output.expected_finished_count != self._expected_finished_count
            ):
                logger.debug(
                    "Expected finished requests updated from %d to %d",
                    self._expected_finished_count,
                    kv_output.expected_finished_count,
                )
                self._expected_finished_count = kv_output.expected_finished_count

            update_finished_set(
                kv_output.finished_sending, self._send_remaining_count, finished_sending
            )
            update_finished_set(
                kv_output.finished_recving, self._recv_remaining_count, finished_recving
            )

            # Aggregate kv_connector_stats from all workers.
            # 依次调用各自定义元数据类型自身的 aggregate 方法，将全组所有 Worker 的监控指标、Worker 元数据（如已完成块拷贝计数）和事件流合并。
            if aggregated_kv_connector_stats is None:
                # Use the first worker's kv_connector_stats as accumulator.
                aggregated_kv_connector_stats = kv_output.kv_connector_stats
            elif kv_connector_stats := kv_output.kv_connector_stats:
                assert isinstance(
                    aggregated_kv_connector_stats, type(kv_connector_stats)
                )
                aggregated_kv_connector_stats = aggregated_kv_connector_stats.aggregate(
                    kv_connector_stats
                )

            # Aggregate kv_connector_worker_meta from all workers.
            if aggregated_kv_connector_worker_meta is None:
                # Use the first worker's kv_connector_worker_meta as accumulator.
                aggregated_kv_connector_worker_meta = kv_output.kv_connector_worker_meta
            elif kv_connector_worker_meta := kv_output.kv_connector_worker_meta:
                aggregated_kv_connector_worker_meta = (
                    aggregated_kv_connector_worker_meta.aggregate(
                        kv_connector_worker_meta
                    )
                )

            # Combine kv_cache_events from all workers.
            if combined_kv_cache_events is None:
                # Use the first worker's kv_cache events as start event list.
                combined_kv_cache_events = kv_output.kv_cache_events
            elif kv_cache_events := kv_output.kv_cache_events:
                assert isinstance(
                    combined_kv_cache_events,
                    type(kv_cache_events),
                )
                worker_kv_cache_events = kv_cache_events.get_all_events()
                combined_kv_cache_events.add_events(worker_kv_cache_events)
                combined_kv_cache_events.increment_workers(1)

            invalid_block_ids |= kv_output.invalid_block_ids
            self._failed_recving_pending |= kv_output.failed_recving

        # 失败接收对齐处理：某张卡可能先报错标记 failed_recving，而其他卡晚一步才上报完成凑齐 finished_recving；
        # 只有当该请求在全组范围凑齐 finished_recving 准备唤醒时，才同步随本步产出其 failed_recving 标志并从暂存集合清除。
        failed_recving = self._failed_recving_pending & finished_recving
        self._failed_recving_pending -= failed_recving

        # select output of the worker specified by output_rank
        output = outputs[output_rank]

        assert output is not None
        output.kv_connector_output = KVConnectorOutput(
            finished_sending=finished_sending or None,
            finished_recving=finished_recving or None,
            kv_connector_stats=aggregated_kv_connector_stats or None,
            kv_cache_events=combined_kv_cache_events or None,
            kv_connector_worker_meta=aggregated_kv_connector_worker_meta or None,
            invalid_block_ids=invalid_block_ids,
            failed_recving=failed_recving,
            expected_finished_count=self._expected_finished_count,
        )

        return output


def _make_src_and_dst_indices(
    src_block_ids: list[int],
    dst_block_ids: list[int],
    src_device: torch.device | str,
    dst_device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    # 将 Python 块号列表转换为对应设备上的 int64 索引张量（目标在 GPU 上时走锁页内存异步 H2D 拷贝避免同步阻塞）。
    def _to(block_ids: list[int], device: torch.device | str) -> torch.Tensor:
        device = torch.device(device) if isinstance(device, str) else device
        if device.type == "cpu":
            return torch.tensor(block_ids, dtype=torch.int64, device=device)
        return async_tensor_h2d(block_ids, dtype=torch.int64, device=device)

    return _to(src_block_ids, src_device), _to(dst_block_ids, dst_device)


def copy_kv_blocks(
    src_kv_caches: dict[str, torch.Tensor],
    dst_kv_caches: dict[str, torch.Tensor],
    src_block_ids: list[int],
    dst_block_ids: list[int],
    direction: Literal["h2d", "d2h"],
) -> None:
    """Copy kv blocks between different buffers."""
    # 默认注入给 KVConnector.set_host_xfer_buffer_ops 的跨层主机<->设备块拷贝辅助函数，逐层调用平台级 insert / swap_out 核函数。
    if (
        not src_kv_caches
        or not dst_kv_caches
        or not src_block_ids
        or not dst_block_ids
        or len(src_block_ids) != len(dst_block_ids)
    ):
        return

    src_device = next(iter(src_kv_caches.values())).device
    dst_device = next(iter(dst_kv_caches.values())).device

    src_indices, dst_indices = _make_src_and_dst_indices(
        src_block_ids=src_block_ids,
        dst_block_ids=dst_block_ids,
        src_device=src_device,
        dst_device=dst_device,
    )

    if direction == "h2d":
        copy_fn = current_platform.insert_blocks_to_device
    else:
        copy_fn = current_platform.swap_out_blocks_to_host
    for layer_name in src_kv_caches:
        src_tensor = src_kv_caches[layer_name]
        dst_tensor = dst_kv_caches[layer_name]
        copy_fn(src_tensor, dst_tensor, src_indices, dst_indices)


def kv_postprocess_blksize_on_receive(cache, indices, block_size_ratio):
    """
    Transforms the layout of received KV cache blocks to the local block_size.
    (Only works for local blocksize > remote blocksize)

    example:
    local blocksize = 16 tokens, remote blocksize = 4 tokens
    local block[0] = remote block[0, 1, 2, 3]
    remote is |h0-b0|h1-b0|h2-b0|h3-b0|h0-b1|h1-b1|h2-b1|h3-b1|...
    local is  |h0-b0..................|h1-b0..................|...
    permute is to:
    1. view => view remote as n_blocks * remote_shape(H,remoteN,D)
    2. permute => (H, nblocks, remoteN, D)
    3. flatten => (H, localN, D)
    """
    # 异构 PD 分离接收端后处理（场景 1：双端均为 HND 物理布局，但本地 Decode block_size 是远端 Prefill block_size 的整数倍 block_size_ratio）：
    # 直接按字节 RDMA 拉入本地大块后，同一大块内部变成了 [子块0全头, 子块1全头, ...] 的交错排列，
    # 此处取出刚接收的块，将 (n_sub_blocks, H, remote_bs, D) 置换展平为本地期望的 (H, local_bs, D) 后原地写回。
    blocks_to_update = cache.index_select(0, indices)
    # use physical order
    blocks_to_update = blocks_to_update.permute(0, 2, 1, 3)
    n_kv_heads, block_size, head_size = blocks_to_update.shape[1:]
    remote_block_size = block_size // block_size_ratio
    n_blocks = block_size_ratio

    permuted_blocks = (
        blocks_to_update.reshape(-1, n_blocks, n_kv_heads, remote_block_size, head_size)
        .permute(0, 2, 1, 3, 4)
        .flatten(2, 3)
    )
    permuted_blocks = permuted_blocks.permute(0, 2, 1, 3)
    cache.index_copy_(0, indices, permuted_blocks)


def kv_postprocess_layout_on_receive(cache, indices):
    """Transforms the layout of received KV cache blocks to the local format.

    This method corrects layout mismatches from direct memory copies by
    permuting the tensor dimensions.

    4D cache:
    - **Source Layout:** `[num_blocks, n_kv_head, block_size, head_dim]`
    - **Target Layout:** `[num_blocks, block_size, n_kv_head, head_dim]`
    5D cache:
    - **Source Layout:** `[num_blocks, kv_dim, n_kv_head, block_size, head_dim]`
    - **Target Layout:** `[num_blocks, kv_dim, block_size, n_kv_head, head_dim]`

    Implementation:
    - x = blocks_to_update.reshape(src_shape) # view local kv with sender layout
    - permuted_blocks = x.permute(*inv_order) # transpose n_kv_heads, block_size
    - cache.index_copy_(0, indices, permuted_blocks) # copy permuted kv back

    """
    # 异构 PD 分离接收端后处理（场景 2：双端 block_size 相同，但远端以 HND 发送、本地以 NHD 布局存储）：
    # 先按发送端真实物理形状 src_shape 重新解释内存视图，再交换 n_kv_head 与 block_size 维写回接收块。
    blocks_to_update = cache.index_select(0, indices)
    target_shape = list(blocks_to_update.shape)
    target_shape[0] = -1
    inv_order = [0, 1, 3, 2, 4] if blocks_to_update.ndim == 5 else [0, 2, 1, 3]
    src_shape = tuple(target_shape[i] for i in inv_order)
    blocks_to_update = cache.index_select(0, indices)
    permuted_blocks = blocks_to_update.reshape(src_shape).permute(*inv_order)
    cache.index_copy_(0, indices, permuted_blocks)


def kv_postprocess_blksize_and_layout_on_receive(cache, indices, block_size_ratio):
    """
    Transforms the layout of received KV cache to the local block_size and LBHNC.
    (Only works for local blocksize > remote blocksize)

    prefill is LBHNC, smaller block_size
    decode(local) is LBNHC, larger block_size
    """
    # 异构 PD 分离接收端后处理（场景 3：远端 Prefill 为小块 HND，本地 Decode 为大块 NHD）：一次性完成子块拼接与头/序列维转置。
    blocks_to_update = cache.index_select(0, indices)

    block_size, n_kv_heads, head_size = blocks_to_update.shape[1:]
    remote_block_size = block_size // block_size_ratio
    n_blocks = block_size_ratio

    permuted_blocks = (
        blocks_to_update.reshape(-1, n_blocks, n_kv_heads, remote_block_size, head_size)
        .permute(0, 1, 3, 2, 4)
        .flatten(1, 2)
    )
    cache.index_copy_(0, indices, permuted_blocks)


def yield_req_data(
    scheduler_output,
) -> Iterator[tuple[str, tuple[list[int], ...] | None, bool]]:
    """
    Yields:
        (req_id, new_block_id_groups, preempted)
    """
    # 统一迭代本步 SchedulerOutput 中所有首次调度的新请求与增量调度的已缓存请求，产出 (req_id, 本步新分配的各组物理块列表, 是否刚从抢占中恢复)。
    # 供 OffloadingConnectorScheduler 与 SimpleCPUOffloadScheduler 每步同步累积请求最新的物理块表。
    # new requests
    for req_data in scheduler_output.scheduled_new_reqs:
        yield req_data.req_id, req_data.block_ids, False

    # cached requests
    cached_reqs = scheduler_output.scheduled_cached_reqs
    yield from zip(
        cached_reqs.req_ids,
        cached_reqs.new_block_ids,
        (req_id in cached_reqs.resumed_req_ids for req_id in cached_reqs.req_ids),
    )


def get_current_attn_backends(
    vllm_config: VllmConfig, layer_names: list[str] | None = None
) -> list[type[AttentionBackend]]:
    """Get all distinct attention backends for the given layers.

    Args:
        vllm_config: The current vLLM configuration.
        layer_names: Optional list of layer names to scope the lookup.
            When None, all attention layers are considered.

    Returns:
        Deduplicated list of attention backend classes.
    """
    # 提取当前模型配置下所有注意力层实际选用的去重后 AttentionBackend 类列表（用于判断 KV 缓存张量步长与维度布局）。
    layer_type = cast(type[Any], AttentionLayerBase)
    layers = get_layers_from_vllm_config(vllm_config, layer_type, layer_names)
    if layers:
        seen: dict[str, type[AttentionBackend]] = {}
        for layer in layers.values():
            backend = layer.get_attn_backend()
            seen[backend.full_cls_name()] = backend
        return list(seen.values())

    # Fallback for tests, when static_forward_context is empty.
    logger.debug(
        "No layers found in the vLLM config. Falling back to default attention backend."
    )
    from vllm.v1.attention.selector import get_attn_backend

    with set_current_vllm_config(vllm_config):
        return [
            get_attn_backend(
                head_size=vllm_config.model_config.get_head_size(),
                dtype=vllm_config.model_config.dtype,
                kv_cache_dtype=vllm_config.cache_config.cache_dtype,
                use_mla=vllm_config.model_config.use_mla,
            )
        ]


def get_current_attn_backend(
    vllm_config: VllmConfig, layer_names: list[str] | None = None
) -> type[AttentionBackend]:
    """Get the first attention backend for the given layers."""
    return get_current_attn_backends(vllm_config, layer_names)[0]


# ---- Per-engine transfer info ----


# PD 分离跨实例握手阶段解析并缓存的远端单个 (engine_id, pp_rank) 分片静态拓扑描述。
@dataclass(frozen=True)
class EngineTransferInfo:
    """Common per-remote-engine transfer state, computed at handshake.

    Stored per ``(engine_id, pp_rank)`` inside ``TransferTopology._engines``.
    """

    remote_tp_size: int

    remote_block_len: int
    """Block length (bytes)"""

    remote_block_size: int
    """Tokens per block."""

    remote_physical_blocks_per_logical: int
    """Physical blocks per logical block."""

    remote_pp_rank: int = 0
    """Remote producer PP rank for this engine."""

    start_layer: int = 0
    """Global index of the first layer owned by this PP rank."""

    end_layer: int = 0
    """Exclusive global index after the last layer owned by this PP rank."""

    remote_dcp_size: int = 1
    """Remote decode context parallel size."""


# ---- Transfer topology ----


# PD 分离连接器（如 NIXL / Mooncake）用于计算本地 TP/DCP Worker 与远端异构 TP/PP/DCP Worker 之间分片配对关系的统一拓扑中心。
# 典型异构场景示例：Prefill 实例采用 TP=4（计算密集），Decode 实例采用 TP=8 或开启了 MLA + DCP=8（访存带宽密集），
# 本类精确回答三个核心路由问题：握手该连远端哪几张卡、拉取 KV 时读哪几张远端卡、以及作为发送端要等多少个远端消费者读完才能释放块。
@dataclass
class TransferTopology:
    """Single source of truth for local TP identity and per-engine remote info."""

    tp_rank: int
    tp_size: int
    block_size: int
    engine_id: EngineId
    is_mla: bool
    is_mamba: bool
    total_num_kv_heads: int
    attn_backends: list[type[AttentionBackend]]
    dcp_size: int = 1
    tensor_shape: torch.Size | None = None

    def __post_init__(self):
        # 计算本卡实际存储的物理 KV 头数（当 GQA 总 KV 头数小于 TP 度或使用单潜在向量 MLA 时，每卡至少保存 1 个复制头）。
        self.local_physical_heads = max(1, self.total_num_kv_heads // self.tp_size)

        self._engines: dict[tuple[EngineId, int], EngineTransferInfo] = {}

    # ============================================================
    # Engine registration
    # ============================================================

    def register_remote_engine(
        self,
        remote_engine_id: EngineId,
        info: EngineTransferInfo,
    ) -> EngineTransferInfo:
        """Register a remote engine, unifying worker dicts state.

        The caller (worker) is responsible for computing the info via
        the transfer policy.  This method only stores and deduplicates.
        """
        # 按 (remote_engine_id, remote_pp_rank) 幂等登记远端实例分片元数据（支持远端 Prefill 开启多级 PP 流水线切分层）。
        assert remote_engine_id != self.engine_id, (
            f"Cannot register local engine {self.engine_id} as remote. "
            f"Local identity is set via __init__ params."
        )
        engine_key = (remote_engine_id, info.remote_pp_rank)
        if engine_key in self._engines:
            return self._engines[engine_key]
        self._engines[engine_key] = info
        return info

    def get_engine_info(
        self, remote_engine_id: EngineId, remote_pp_rank: int = 0
    ) -> EngineTransferInfo:
        return self._engines[(remote_engine_id, remote_pp_rank)]

    def unregister_remote_engine(self, remote_engine_id: EngineId) -> None:
        # 远端实例下线或断连时，清理其所有 PP Stage 的注册条目。
        # Remove all pp_rank entries for the remote engine.
        for key in [k for k in self._engines if k[0] == remote_engine_id]:
            del self._engines[key]

    @property
    def dcp_rank(self) -> int:
        """This rank's DCP coverage rank.

        with ``dcp_size in (1, tp_size)`` enforced at the connector boundary, a
        rank's DCP identity is always exactly ``tp_rank % dcp_size``.
        """
        return self.tp_rank % self.dcp_size

    # ============================================================
    # Common methods
    # ============================================================

    def tp_ratio(self, remote_tp_size: int) -> int:
        """Calculate the tensor parallel ratio between local and remote TP.

        Positive when local_tp >= remote_tp (local workers read from the
        same remote worker in groups of size ``tp_ratio``).  Negative when
        remote_tp > local_tp (ratio is flipped).
        """
        # 用带符号整数编码本地 TP 与远端 TP 的倍数关系：
        #   - 正数 k（local_tp = k * remote_tp，如 Decode TP=8 读 Prefill TP=4 -> +2）：每 k 张本地卡共同读取同一张远端卡的不同头切片（或副本）；
        #   - 负数 -k（remote_tp = k * local_tp，如 Decode TP=2 读 Prefill TP=8 -> -4）：每 1 张本地卡需要从连续 k 张远端卡拉取分片拼齐本地头。
        if self.tp_size >= remote_tp_size:
            assert self.tp_size % remote_tp_size == 0, (
                f"Local tensor parallel size {self.tp_size} is not divisible "
                f"by remote tensor parallel size {remote_tp_size}."
            )
            return self.tp_size // remote_tp_size
        assert remote_tp_size % self.tp_size == 0, (
            f"Remote tensor parallel size {remote_tp_size} is not divisible "
            f"by local tensor parallel size {self.tp_size}."
        )
        return -(remote_tp_size // self.tp_size)

    def block_size_ratio(self, remote_block_size: int) -> int:
        """Calculate the block size ratio between local and remote."""
        assert self.block_size % remote_block_size == 0, (
            f"Local block size {self.block_size} is not divisible "
            f"by remote block size {remote_block_size} or vice versa."
        )
        return self.block_size // remote_block_size

    def is_kv_replicated(
        self, remote_engine_id: EngineId, remote_pp_rank: int = 0
    ) -> bool:
        """Whether the KV cache is replicated across TP workers due to the
        number of TP workers being greater than the number of KV heads.
        """
        return (
            self._engines[(remote_engine_id, remote_pp_rank)].remote_tp_size
            > self.total_num_kv_heads
        )

    def replicates_kv_cache(
        self, remote_engine_id: EngineId, remote_pp_rank: int = 0
    ) -> bool:
        # 判断远端引擎是否在多张 TP 卡间冗余复制了相同的 KV 数据（DeepSeek MLA 压缩潜在向量不可按头切分，在无 DCP 时恒为全 TP 复制；或 GQA 头数小于 TP 数）。
        # MLA is always replicated as the hidden dim can't be split.
        return self.is_mla or self.is_kv_replicated(remote_engine_id, remote_pp_rank)

    @property
    def local_replicates_kv_cache(self) -> bool:
        """Whether the local engine's KV cache is replicated."""
        return self.is_mla or self.tp_size > self.total_num_kv_heads

    def dcp_source_ranks(self, remote_tp_size: int, remote_dcp_size: int) -> list[int]:
        """Remote ranks whose DCP slice overlaps mine (MLA, ``remote_dcp_size > 1``).

        Shared by ``handshake_target_ranks`` (who to query metadata from) and
        ``compute_tp_mapping`` (who to actually read from) — for MLA the two
        questions have the identical answer, since DCP sharding is the only
        thing keeping a remote rank from being interchangeable with any other.
        """
        # 在 MLA 开启远端序列维切分（remote_dcp_size > 1）时，计算持有本卡所需 token 切片的远端 TP rank 列表：
        #   - 若本地切分更粗（local_dcp_size <= remote_dcp_size，例如本地 dcp=1 全复制、远端 dcp=4）：需从所有同余的远端分片拉取拼齐序列；
        #   - 若本地切分更细（local_dcp_size > remote_dcp_size）：只需从覆盖本卡序列子集的唯一远端分片 local_dcp_rank % remote_dcp_size 读取。
        local_dcp_size = self.dcp_size
        local_dcp_rank = self.dcp_rank
        if local_dcp_size <= remote_dcp_size:
            # Keep every remote rank whose slice sits inside mine. When
            # local_dcp_size == 1 (replicated locally), local_dcp_rank == 0 reduces to
            # every remote rank, since no single one holds the whole sequence.
            return [
                r for r in range(remote_tp_size) if r % local_dcp_size == local_dcp_rank
            ]
        # Local finer-grained: exactly one remote rank covers my whole slice
        return [local_dcp_rank % remote_dcp_size]

    def handshake_target_ranks(
        self, remote_tp_size: int, remote_dcp_size: int = 1
    ) -> list[int]:
        """Pre-registration: compute which remote TP ranks to handshake with.

        Pure math based on local/remote TP (and DCP, when the remote shards
        its KV cache) sizes — does not require the remote engine to be
        registered yet.

        DCP support is scoped to ``dcp_size in (1, tp_size)`` on each side
        and DCP sizes that divide one another: neither side ever has a
        partially-duplicated, partially-sharded KV cache. When the
        remote is not sharded (``remote_dcp_size == 1``) this reduces
        exactly to the DTP>=PTP case, since a sharded local side
        already has ``tp_size == dcp_size``.
        """
        # 正式注册前计算当前本地 TP Worker 需要向远端哪几个 TP rank 发起带外 RDMA 握手建连。
        if remote_dcp_size > 1:
            return self.dcp_source_ranks(remote_tp_size, remote_dcp_size)

        tp_ratio = self.tp_ratio(remote_tp_size)
        if tp_ratio > 0:
            return [self.tp_rank // tp_ratio]
        abs_ratio = -tp_ratio
        return [self.tp_rank * abs_ratio + i for i in range(abs_ratio)]

    def dcp_consumer_count(self, remote_tp_size: int, remote_dcp_size: int) -> int:
        """How many local ranks (in aggregate) read from a given remote rank.

        Used by the producer side to know how many reader notifications to
        wait for before freeing a request's blocks. Reuses ``tp_ratio``
        whenever the remote isn't sharded — a sharded local side already
        has ``tp_size == dcp_size``, so the existing TP-ratio formula is
        already correct there unmodified.
        """
        # 计算远端每一张发送卡总共会被多少张消费者卡读取（供 Prefill 发送侧确定需等待多少条读取完成通知后才能安全释放源 GPU 物理块）。
        if remote_dcp_size > 1:
            if self.dcp_size == 1:
                # Replicated locally: every local rank reads every shard.
                return self.tp_size
            # Both sharded, different degrees.
            return max(1, self.dcp_size // remote_dcp_size)
        # Remote replicated: `tp_ratio` local ranks share each remote rank
        # when local_tp >= remote_tp, else each remote rank has one reader.
        return max(1, self.tp_ratio(remote_tp_size))

    def target_remote_ranks(
        self, remote_engine_id: EngineId, remote_pp_rank: int = 0
    ) -> list[int]:
        """Get the remote TP rank(s) that the current local TP rank will
        read from.  When remote tp_size > local tp_size, reads from
        multiple remote ranks.
        """
        # 已完成握手后，查询本卡在拉取某远端 PP Stage 的 KV 时对应读取的远端 TP rank 列表。
        info = self._engines[(remote_engine_id, remote_pp_rank)]
        tp_ratio = self.tp_ratio(info.remote_tp_size)
        if tp_ratio > 0:
            return [self.tp_rank // tp_ratio]
        # remote TP > local TP: read from |tp_ratio| remote workers
        abs_ratio = -tp_ratio
        return [self.tp_rank * abs_ratio + i for i in range(abs_ratio)]

    def describe(self, remote_engine_id: EngineId, remote_pp_rank: int = 0) -> str:
        """One-line summary of transfer config for logging."""
        info = self._engines[(remote_engine_id, remote_pp_rank)]
        return (
            f"TransferTopology("
            f"tp_ratio={self.tp_ratio(info.remote_tp_size)}, "
            f"num_kv_heads={self.total_num_kv_heads if not self.is_mla else 1}, "
            f"local_tp={self.tp_size}, "
            f"remote_tp={info.remote_tp_size}, "
            f"remote_pp={remote_pp_rank}, "
            f"local_dcp={self.dcp_size}, "
            f"remote_dcp={info.remote_dcp_size}, "
            f"local_rank={self.tp_rank}, "
            f"remote_block_len={info.remote_block_len})"
        )
