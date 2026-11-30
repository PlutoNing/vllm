# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.distributed import get_dp_group, get_ep_group, get_pcp_group
from vllm.distributed.utils import StatelessProcessGroup
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.utils.flashinfer import (
    has_flashinfer_nvlink_one_sided,
    has_flashinfer_nvlink_two_sided,
)
from vllm.utils.func_utils import supports_kw
from vllm.utils.import_utils import has_deep_ep, has_deep_ep_v2, has_mori

from .base_device_communicator import All2AllManagerBase, Cache

if has_flashinfer_nvlink_two_sided():
    from flashinfer.comm import Mapping  # type: ignore[import-not-found]
    from flashinfer.comm.mnnvl import MnnvlConfig  # type: ignore[import-not-found]
    from flashinfer.comm.trtllm_alltoall import (
        MnnvlMoe,  # type: ignore[import-not-found]
    )

if has_flashinfer_nvlink_one_sided():
    from flashinfer.comm import Mapping  # type: ignore[import-not-found]
    from flashinfer.comm.mnnvl import MnnvlConfig  # type: ignore[import-not-found]
    from flashinfer.comm.trtllm_moe_alltoall import (
        MoeAlltoAll,  # type: ignore[import-not-found]
        moe_a2a_get_workspace_size_per_rank,
    )


logger = init_logger(__name__)


# MoE（混合专家）模型在数据并行 + 专家并行（DP + EP）下的全部 8 种 All-to-All 通信管理器实现。
# 上游由 CudaCommunicator.__init__ 或 CpuCommunicator.__init__ 在构建 "ep:*" 组且 use_all2all=True 时实例化并持有为 self.all2all_manager。
# 架构上分为两条数据面路径：
#   1. 直接张量转发模式（仅 AgRsAll2AllManager）：直接实现 dispatch / dispatch_router_logits / combine，委托底层组的 all_gatherv 与 reduce_scatterv；
#   2. 底层句柄托管模式（DeepEP HT/LL/V2、NixlEP、FlashInfer TwoSided/OneSided、Mori）：在 FusedMoE 构建阶段通过 get_handle() 向专属的
#      *PrepareAndFinalize 算子交付共享的 C++ / RDMA / MNNVL 通信工作区句柄，并集中负责 SM 配额调节、故障掩码查询、在线弹性扩缩容及进程快照钩子。


class AgRsAll2AllManager(All2AllManagerBase):
    """
    An implementation of all2all communication based on
    all-gather (dispatch) and reduce-scatter (combine).
    """

    # 基于通用集体通信（AllGatherv 收集 + ReduceScatterv 归约切分）的通用 All-to-All 管理器（对应 backend="naive" 或 "allgather_reducescatter"）。
    # 无需专门的 RDMA 网卡或 NVSHMEM 依赖，也是 CPU 后端唯一使用的 MoE 跨进程通信管理器：
    # 分发时将各节点的输入全量收集拼齐到每个节点上，每个节点仅对命中本地专家的 token 计算前向（非本地专家输出置零），合并时跨节点求和并按原长度切回原节点。
    def __init__(self, cpu_group, tcp_store_group=None):
        super().__init__(cpu_group, tcp_store_group)

    def _get_comm_group(self, is_sequence_parallel: bool) -> Any:
        # 根据当前层是否开启了序列并行（SP），选择实际承载 AllGatherv / ReduceScatterv 的并行组：
        #   - 开启 SP 时（is_sequence_parallel=True）：进入 MoE 前输入激活在 TP 维度也是切分的，因此必须跨完整的 EP 组（DP * PCP * TP）全量收集；
        #   - 未开启 SP 时：同一个 DP 副本内部的各张 TP 卡已经持有完全一致的全量激活副本，只需在跨副本的 DP 组（或纯 PCP 组）内通信即可，避免同副本 TP 卡间冗余收发。
        if is_sequence_parallel:
            return get_ep_group()
        if self.dp_world_size > 1:
            return get_dp_group()
        return get_pcp_group()

    def _get_sizes(self, num_local_tokens: int, comm_group: Any) -> list[int]:
        # 获取目标通信组 comm_group 中每个 rank 在当前步持有的第 0 维 token 行数列表，供变长通信 all_gatherv / reduce_scatterv 使用。
        # 单 DP 副本时（仅 SP 或 PCP 切分），各 rank 行数均匀相等；多 DP 副本时，不同 DP 副本调度的请求批次长度可能不等，需从当前步的前向全局上下文 dp_metadata 中读取。
        if self.dp_world_size == 1:
            return [num_local_tokens] * comm_group.world_size

        dp_metadata = get_forward_context().dp_metadata
        assert dp_metadata is not None
        sizes = dp_metadata.get_chunk_sizes_across_dp_rank()
        assert sizes is not None
        return sizes

    def dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """
        Gather hidden_states and router_logits from all dp ranks.
        """
        # 整体式（Monolithic）MoE 层的路由前分发入口，由 naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPMonolithic.prepare 调用。
        # 将当前卡的 hidden_states、路由器打分 router_logits 以及可选的量化缩放因子 extra_tensors 组装进同一个列表，
        # 单次调用 dist_group.all_gatherv（GPU 端内部用 ncclGroupStart/End 合并为单核函数）收集全组所有卡的拼接张量并返回。
        dist_group = self._get_comm_group(is_sequence_parallel)
        sizes = self._get_sizes(hidden_states.shape[0], dist_group)
        assert sizes[dist_group.rank_in_group] == hidden_states.shape[0]

        tensors_to_gather = [hidden_states, router_logits]
        if extra_tensors is not None:
            tensors_to_gather.extend(extra_tensors)

        gathered_tensors = dist_group.all_gatherv(
            tensors_to_gather,
            dim=0,
            sizes=sizes,
        )

        if extra_tensors is not None:
            return (gathered_tensors[0], gathered_tensors[1], gathered_tensors[2:])
        return gathered_tensors[0], gathered_tensors[1]

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """
        Gather hidden_states and router_logits from all dp ranks.
        """
        # 模块化（Modular）MoE 层的 Top-K 路由后分发入口，由 naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular.prepare 调用。
        # 将激活值 hidden_states、门控权重 topk_weights、选中专家编号 topk_ids 及附加张量打包做一次批量变长 all_gatherv 拼齐返回。
        dist_group = self._get_comm_group(is_sequence_parallel)
        sizes = self._get_sizes(hidden_states.shape[0], dist_group)
        assert sizes[dist_group.rank_in_group] == hidden_states.shape[0]

        tensors_to_gather = [hidden_states, topk_weights, topk_ids]
        if extra_tensors is not None:
            tensors_to_gather.extend(extra_tensors)

        gathered_tensors = dist_group.all_gatherv(
            tensors_to_gather,
            dim=0,
            sizes=sizes,
        )

        hidden_states = gathered_tensors[0]
        topk_weights = gathered_tensors[1]
        topk_ids = gathered_tensors[2]

        if extra_tensors is None:
            return hidden_states, topk_weights, topk_ids

        return hidden_states, topk_weights, topk_ids, gathered_tensors[3:]

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        """
        Reduce-scatter hidden_states across all dp ranks.
        """
        # 将各卡本地专家计算出的全量长度输出跨卡归约相加，并按各卡原始输入行数 sizes 切分回本卡（由 naive_dp_ep 的 finalize 调用）。
        # 算账细节：当 dp_world_size == 1 时，进入 combine 的 hidden_states 第 0 维已经是全组拼接后的总长度（单卡长度 * world_size），
        # 因此需先整除 dist_group.world_size 还原单卡行数再传给 _get_sizes（当 dp_world_size > 1 时 _get_sizes 直接忽略首个参数改读 dp_metadata）。
        dist_group = self._get_comm_group(is_sequence_parallel)
        sizes = self._get_sizes(
            hidden_states.shape[0] // dist_group.world_size,
            dist_group,
        )
        hidden_states = dist_group.reduce_scatterv(hidden_states, dim=0, sizes=sizes)
        return hidden_states

    def destroy(self):
        pass


class DeepEPAll2AllManagerBase(All2AllManagerBase):
    """
    All2All communication based on DeepEP High-Throughput kernels.
    """

    # DeepEP v1 系列（High-Throughput 与 Low-Latency 两种模式）的公共中间基类。
    # 采用底层句柄托管模式：Python 层不实现张量 dispatch/combine（误调直接抛 NotImplementedError），而是持有弱值缓存 handle_cache
    # 集中管理 C++ deep_ep.Buffer 的跨层共享与显式析构。
    def __init__(self, cpu_group, tcp_store_group=None):
        assert has_deep_ep(), (
            "DeepEP kernels not found. Please follow https://github.com/vllm-project/vllm/blob/main/tools/ep_kernels/README.md"
            " to install DeepEP kernels."
        )  # noqa
        super().__init__(cpu_group, tcp_store_group)
        self.handle_cache = Cache()

        # This is the DeepEP default. Stick to it till we can establish
        # reasonable defaults based on profiling.
        # 默认为 DeepEP 高吞吐核函数预留 20 个 GPU SM（流式多处理器）用于驱动机内 NVLink 聚合与跨机网卡队列收发。
        self.num_sms = 20

    def get_handle(self, kwargs):
        raise NotImplementedError

    def dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        raise NotImplementedError

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        raise NotImplementedError

    def destroy(self):
        # 通信组销毁时加锁遍历缓存中所有存活的 C++ deep_ep.Buffer 句柄，逐一调用其 destroy() 显式释放预注册的 IPC 与 NVSHMEM/RDMA 内存。
        # 因为创建 Buffer 时传入了 explicitly_destroy=True，若不在拆组前显式释放，底层跨进程硬件资源会泄漏或阻塞后续建链。
        with self.handle_cache._lock:
            for _, handle in self.handle_cache._cache.items():
                handle.destroy()
            self.handle_cache._cache.clear()


class DeepEPHTAll2AllManager(DeepEPAll2AllManagerBase):
    """
    All2All communication based on DeepEP High-Throughput kernels.
    """

    # 面向大批量 Prefill 场景的高吞吐 DeepEP 通信管理器（backend="deepep_high_throughput"）。
    # 底层核函数占用固定数量的 GPU SM（默认 20 个）：单机内走 NVLink P2P，跨机时通过 GPUDirect Async (IBGDA) 由 GPU SM 直接向网卡提交 RDMA 传输。
    def __init__(self, cpu_group, tcp_store_group=None):
        super().__init__(cpu_group, tcp_store_group)

    def _make_all2all_kwargs(self) -> dict[Any, Any]:
        # 组装构造 C++ deep_ep.Buffer(low_latency_mode=False) 所需的机内 NVLink 缓冲字节数、跨机 RDMA 缓冲字节数与每对端队列对（QP）数。
        # Defaults for internode and intranode are taken from DeepEP tests.
        num_nvl_bytes = envs.VLLM_DEEPEP_BUFFER_SIZE_MB * 1024 * 1024
        num_rdma_bytes = None
        num_qps_per_rank = None

        # 若当前 EP 组跨越多个物理节点（self.internode 为 True）且未强制纯机内模式：
        # 分配与 NVLink 等大的对称 RDMA 缓冲区，并按每 2 个通信 SM（一收一发或双通道）配 1 个网卡 QP（默认 20 // 2 = 10 个 QP）；
        # 若全组位于同一台服务器内，则完全走 NVLink，将 num_rdma_bytes 设为 0 以节省对称网卡锁页显存。
        if self.internode and not envs.VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE:
            num_rdma_bytes = envs.VLLM_DEEPEP_BUFFER_SIZE_MB * 1024 * 1024
            num_qps_per_rank = self.num_sms // 2
        else:
            num_rdma_bytes = 0
            num_qps_per_rank = 1

        assert num_rdma_bytes is not None
        assert num_qps_per_rank is not None
        # TODO: remove platform-specific logic
        # once ROCm DeepEP is updated with the latest APIs.
        kwargs = dict(
            group=self.cpu_group,
            num_nvl_bytes=num_nvl_bytes,
            num_rdma_bytes=num_rdma_bytes,
            low_latency_mode=False,
            num_qps_per_rank=num_qps_per_rank,
            explicitly_destroy=True,
        )
        return kwargs

    def get_handle(self, kwargs):
        # 获取或首次创建全模型所有 MoE 层共用的高吞吐 deep_ep.Buffer 句柄（由 all2all_utils.maybe_make_prepare_finalize 调用）。
        # 高吞吐模式按固定缓冲区字节数流式切分传输，不依赖单层隐藏层宽度，故要求调用方传入空字典 kwargs。
        assert len(kwargs) == 0, (
            "DeepEPHTAll2AllManager expects no arguments. All the required "
            "args are computed in the Manager itself."
        )

        import deep_ep  # type: ignore[import-not-found]

        buffer_kwargs = self._make_all2all_kwargs()
        logger.debug("DeepEP all2all args %s", buffer_kwargs)
        handle: deep_ep.Buffer = self.handle_cache.get_or_create(
            buffer_kwargs, deep_ep.Buffer
        )
        return handle

    def set_num_sms(self, num_sms: int):
        # 在 DBO 双微批通信计算重叠上下文中动态下调高吞吐核函数占用的 SM 数。
        # 由于底层通道环形缓冲区在创建时已按初始上限 self.num_sms（20）静态划分，运行期只能调小不能调大，超限时截断至 self.num_sms。
        import deep_ep  # type: ignore[import-not-found]

        # Right now the buffers are sized for only what the kernels were
        # created with. So we can only reduce the number of SMS used
        # but not increase it.
        if num_sms > self.num_sms:
            num_sms = self.num_sms
        deep_ep.Buffer.set_num_sms(num_sms)


class DeepEPLLAll2AllManager(DeepEPAll2AllManagerBase):
    """
    All2All communication based on DeepEP Low-Latency kernels.
    """

    # 面向小批次 Decode 场景的极低延迟 DeepEP 通信管理器（backend="deepep_low_latency"）。
    # 底层通过 NVSHMEM / IBGDA 发起纯 RDMA 单边写入与原子计数通知，网络传输阶段不驻留占用 GPU SM，并支持超时故障节点探测与掩码清理。
    _buffer: Any = None
    _mask: torch.Tensor | None = None
    _last_mask: torch.Tensor | None = None

    def __init__(self, cpu_group, tcp_store_group=None):
        super().__init__(cpu_group, tcp_store_group)
        self.support_fault_tolerance = (
            get_current_vllm_config().parallel_config.enable_fault_tolerance
        )

    def _make_all2all_kwargs(
        self,
        max_num_tokens_per_dp_rank: int,
        token_hidden_size: int,
        num_ep_ranks: int,
        num_global_experts: int,
        num_local_experts: int,
    ) -> dict[Any, Any]:
        """
        max_num_tokens_per_dp_rank : the maximum number of tokens a DP rank
          can dispatch all the ranks must hold the same value.
        token_hidden_size: the hidden dimension of each token.
        num_ep_ranks: the number of EP group ranks.
        num_global_experts: Number of experts in the model.
        num_local_experts: Number of experts in an EP rank.
        """
        # 组装构造低延迟模式 deep_ep.Buffer(low_latency_mode=True) 的参数：
        # 为本卡托管的每一个本地专家单独分配 1 个 RDMA QP（num_qps_per_rank = num_local_experts）以消除不同专家流量间的队头阻塞，
        # 调用 get_low_latency_rdma_size_hint 精确算出双缓冲所需的对称 RDMA 字节数，并在开启容错时传入 enable_shrink=True 启用超时掩码隔离。
        import deep_ep  # type: ignore[import-not-found]

        # Defaults for internode and intranode are taken from DeepEP tests.
        num_nvl_bytes = envs.VLLM_DEEPEP_BUFFER_SIZE_MB * 1024 * 1024
        num_qps_per_rank = num_local_experts
        num_rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(
            num_max_dispatch_tokens_per_rank=max_num_tokens_per_dp_rank,
            hidden=token_hidden_size,
            num_ranks=num_ep_ranks,
            num_experts=num_global_experts,
        )

        assert num_rdma_bytes is not None
        # TODO: remove platform-specific logic
        # once ROCm DeepEP is updated with the latest APIs.
        kwargs = dict(
            group=self.cpu_group,
            num_nvl_bytes=num_nvl_bytes,
            num_rdma_bytes=num_rdma_bytes,
            low_latency_mode=True,
            num_qps_per_rank=num_qps_per_rank,
            allow_nvlink_for_low_latency_mode=True,
            allow_mnnvl=envs.VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL,
            explicitly_destroy=True,
            enable_shrink=self.support_fault_tolerance,
        )
        return kwargs

    def get_handle(self, kwargs):
        """
        The kwargs for DeepEPLLAll2AllManager is dictated by
        _make_all2all_kwargs.
        """
        # 按层规格从弱值缓存获取或创建低延迟 Buffer 句柄，并保存到类属性 _buffer 供容错查询与清理接口访问。
        import deep_ep  # type: ignore[import-not-found]

        buffer_kwargs = self._make_all2all_kwargs(**kwargs)
        logger.debug("DeepEP all2all args %s", buffer_kwargs)
        handle: deep_ep.Buffer = self.handle_cache.get_or_create(
            buffer_kwargs, deep_ep.Buffer
        )
        DeepEPLLAll2AllManager._buffer = handle
        return handle

    # DeepEP LL uses RDMA so no SMs are used for communication
    def max_sms_used(self) -> int | None:
        # 低延迟模式在网络等待窗口完全由网卡 RDMA 引擎搬运，返回 0 告知 DBO 调度器可将整张 GPU 全部 SM 分配给另一个微批的矩阵乘计算。
        return 0

    def query_active_mask(self) -> torch.Tensor:
        # 从底层 C++ Buffer 导出长度为 world_size 的 int32 设备端存活掩码张量（0 表示节点正常，1 表示超时失联已被屏蔽）。
        buf = DeepEPLLAll2AllManager._buffer
        assert buf is not None
        if DeepEPLLAll2AllManager._mask is None:
            DeepEPLLAll2AllManager._mask = torch.zeros(
                self.world_size, device="cuda", dtype=torch.int32
            )
        buf.low_latency_query_mask_buffer(DeepEPLLAll2AllManager._mask)
        return DeepEPLLAll2AllManager._mask

    def query_fault(self) -> torch.Tensor:
        # 将最新存活掩码与上一次正常基线 _last_mask 逐位比较，若有任何 rank 新变为失联状态则返回值为 True 的设备标量张量。
        current = self.query_active_mask()
        if DeepEPLLAll2AllManager._last_mask is None:
            DeepEPLLAll2AllManager._last_mask = torch.zeros_like(current)
        has_fault = (current != DeepEPLLAll2AllManager._last_mask).any()
        return has_fault

    def clean_buffers(self) -> None:
        # 容错重试恢复步骤（由 WorkerSentinel.retry 调用）：
        # 先把本地 RDMA 接收缓冲区整片置零以清除超时中断残留的半截脏 token，同步后清理底层掩码状态并重置 _last_mask 基线。
        buf = DeepEPLLAll2AllManager._buffer
        if buf is None:
            return
        buf.get_local_buffer_tensor(dtype=torch.int8, use_rdma_buffer=True).zero_()
        torch.accelerator.synchronize()
        buf.low_latency_clean_mask_buffer()
        torch.accelerator.synchronize()
        DeepEPLLAll2AllManager._last_mask = None


# 进程级持久化的 NIXL EP 底层缓冲区与连接水位状态体：
# 在在线弹性扩缩容（Elastic EP）过程中，外层的 NixlEPAll2AllManager 会随新旧 EP 组反复销毁重建，但底层的 RDMA 锁页显存池按最大扩容上限
# 一次性预分配后长期驻留在此单例中，依靠 connected_ep_size（已建立 RDMA 连接的卡数）与 active_ep_size（已解除掩码正式参与路由的卡数）追踪两阶段状态。
@dataclass
class _NixlEPBufferState:
    buffer: Any
    max_num_ep_ranks: int
    connected_ep_size: int
    active_ep_size: int


class NixlEPAll2AllManager(All2AllManagerBase):
    """
    All2All communication based on NIXL EP kernels.
    This backend supports elastic EP with dynamic rank connection/disconnection.
    """

    # 基于 NIXL EP RDMA 核函数的通信管理器（backend="nixl_ep"），同时具备在线动态扩缩容（stage_ep_size / commit_ep_size）与节点容错隔离能力。
    _buffer: _NixlEPBufferState | None = None
    _lock = threading.RLock()
    _mask: torch.Tensor | None = None
    _last_mask: torch.Tensor | None = None

    def __init__(self, cpu_group, tcp_store_group=None):
        # 初始化 NIXL EP 管理器并开启容错支持；若调用方未显式提供 StatelessProcessGroup，则从 cpu_group 底层 Store 派生带 "nixl_ep" 前缀的隔离 Store 供连接握手使用。
        if tcp_store_group is None:
            tcp_store_group = StatelessProcessGroup(
                rank=cpu_group.rank(),
                world_size=cpu_group.size(),
                store=dist.PrefixStore("nixl_ep", cpu_group.get_group_store()),
            )
        super().__init__(cpu_group, tcp_store_group)
        self.support_fault_tolerance = True

    @property
    def max_num_ep_ranks(self) -> int:
        assert NixlEPAll2AllManager._buffer is not None
        return NixlEPAll2AllManager._buffer.max_num_ep_ranks

    def _init_buffer(
        self,
        max_num_tokens_per_dp_rank: int,
        token_hidden_size: int,
        num_experts_per_rank: int,
    ) -> None:
        # 进程首次调用 get_handle 时一次性分配持久化 RDMA 内存池：
        # 容量算账：若启用了弹性扩缩容（enable_elastic_ep），直接按最大允许扩容到的 DP 规模换算出 max_num_ep_ranks 预留充足的对称 RDMA 空间，
        # 但初始仅对当前在线的 [0 .. self.world_size - 1] 号节点调用 connect_ranks 建立 RDMA 队列连接并设为活跃。
        from nixl_ep import Buffer  # type: ignore[import-not-found]

        parallel_config = get_current_vllm_config().parallel_config
        max_num_ep_ranks = (
            self.world_size
            * parallel_config.elastic_ep_max_dp_size
            // parallel_config.data_parallel_size
            if parallel_config.enable_elastic_ep
            else self.world_size
        )
        max_num_global_experts = max_num_ep_ranks * num_experts_per_rank
        num_rdma_bytes = Buffer.get_rdma_size_hint(
            num_max_dispatch_tokens_per_rank=max_num_tokens_per_dp_rank,
            hidden=token_hidden_size,
            num_ranks=max_num_ep_ranks,
            num_experts=max_num_global_experts,
        )
        assert NixlEPAll2AllManager._buffer is None, (
            "NIXL EP buffer already initialized"
        )
        buffer = Buffer(
            rank=self.rank,
            tcp_store_group=self.tcp_store_group.store,
        )
        buffer.update_memory_buffers(
            num_ranks=max_num_ep_ranks,
            num_experts_per_rank=num_experts_per_rank,
            num_rdma_bytes=num_rdma_bytes,
        )
        ranks_to_connect = list(range(self.world_size))
        buffer.connect_ranks(ranks_to_connect)
        NixlEPAll2AllManager._buffer = _NixlEPBufferState(
            buffer=buffer,
            max_num_ep_ranks=max_num_ep_ranks,
            connected_ep_size=self.world_size,
            active_ep_size=self.world_size,
        )

    def _connect_to_ep_size(self, ep_size: int, *, make_active: bool) -> None:
        # 扩容时向编号位于 [connected_ep_size, ep_size) 区间的新增节点增量建立底层 RDMA 连接。
        # 当 make_active=False（第一阶段预备建连）时，新连接处于掩码屏蔽态，线上仍在执行的旧规模推理步不会向新节点发送任何流量。
        assert NixlEPAll2AllManager._buffer is not None
        state = NixlEPAll2AllManager._buffer
        if ep_size <= state.connected_ep_size:
            return

        state.buffer.set_tcp_store_group(self.tcp_store_group.store)
        ranks_to_connect = list(range(state.connected_ep_size, ep_size))
        state.buffer.connect_ranks(ranks_to_connect, activate=make_active)
        state.connected_ep_size = ep_size
        if make_active:
            state.active_ep_size = ep_size

    def _disconnect_to_ep_size(self, ep_size: int) -> None:
        # 缩容时正式断开编号位于 [ep_size, connected_ep_size) 区间的下线节点 RDMA 连接，并同步下调连接水位与活跃水位。
        assert NixlEPAll2AllManager._buffer is not None
        state = NixlEPAll2AllManager._buffer
        if ep_size >= state.connected_ep_size:
            return

        state.buffer.set_tcp_store_group(self.tcp_store_group.store)
        ranks_to_disconnect = list(range(ep_size, state.connected_ep_size))
        state.buffer.disconnect_ranks(ranks_to_disconnect)
        state.connected_ep_size = ep_size
        state.active_ep_size = min(state.active_ep_size, ep_size)

    def _unmask_connected_ranks(self, target_ep_size: int) -> None:
        # 扩容提交阶段：将第一阶段已建连但被掩码屏蔽的新节点逐一清零掩码（mask=False），同步 GPU 流后推进 active_ep_size 使其正式接管专家流量。
        assert NixlEPAll2AllManager._buffer is not None
        state = NixlEPAll2AllManager._buffer
        state.buffer.set_tcp_store_group(self.tcp_store_group.store)
        if target_ep_size <= state.active_ep_size:
            return
        assert state.connected_ep_size >= target_ep_size

        for rank in range(state.active_ep_size, target_ep_size):
            state.buffer.update_mask_buffer(rank, mask=False)
        torch.accelerator.synchronize()
        state.active_ep_size = target_ep_size

    def _stage_ep_size(self) -> None:
        # 弹性扩缩容第一阶段内部实现：
        # 扩容时在后台将新增 standby 节点提前连上 RDMA 但保持掩码屏蔽（make_active=False）以隐藏建连耗时；
        # 缩容时在此阶段不做任何断连操作，防止掐断主线程旧 EP 组正在飞行中的 RDMA 通信，留到 commit_ep_size 静默窗口再断开。
        assert NixlEPAll2AllManager._buffer is not None
        state = NixlEPAll2AllManager._buffer
        target_ep_size = self.world_size

        # Scale-up can safely connect standby ranks while leaving them masked.
        # Scale-down must not disconnect active ranks until commit.
        if target_ep_size > state.connected_ep_size:
            self._connect_to_ep_size(target_ep_size, make_active=False)

    def stage_ep_size(self) -> None:
        # 供外部 elastic_execute 调用的线程安全预备扩缩容入口。
        with NixlEPAll2AllManager._lock:
            self._stage_ep_size()

    def commit_ep_size(self) -> None:
        """Commit the staged EP size to the active communication set."""
        # 弹性扩缩容第二阶段提交入口：在引擎静默切换点调用，缩容则断开多余节点，扩容则补齐连接并解除新节点掩码使其正式生效。
        with NixlEPAll2AllManager._lock:
            assert NixlEPAll2AllManager._buffer is not None
            state = NixlEPAll2AllManager._buffer
            target_ep_size = self.world_size

            if target_ep_size < state.connected_ep_size:
                self._disconnect_to_ep_size(target_ep_size)
            elif target_ep_size > state.connected_ep_size:
                self._connect_to_ep_size(target_ep_size, make_active=True)

            self._unmask_connected_ranks(target_ep_size)

    @contextmanager
    def mask_remote_ranks(self) -> Iterator[None]:
        # 在上下文存续期间临时将除本卡（self.rank）外的所有远端节点掩码置为 True（屏蔽跨网收发），退出时在 finally 中全部还原为 False。
        # 用于扩缩容切换后各节点独立执行本地 dummy_run 预热和重录 CUDA Graph，防止预热假请求触发跨节点 RDMA 写入踩坏对端缓冲。
        peers = [rank for rank in range(self.world_size) if rank != self.rank]
        assert NixlEPAll2AllManager._buffer is not None
        buffer = NixlEPAll2AllManager._buffer.buffer
        for rank in peers:
            buffer.update_mask_buffer(rank, mask=True)
        torch.accelerator.synchronize()
        try:
            yield
        finally:
            for rank in peers:
                buffer.update_mask_buffer(rank, mask=False)
            torch.accelerator.synchronize()

    def get_handle(self, kwargs):
        # 线程安全地返回进程级持久共享的 nixl_ep.Buffer 句柄（首次调用时按最大扩容容量初始化）。
        with NixlEPAll2AllManager._lock:
            state = NixlEPAll2AllManager._buffer
            if state is None:
                max_num_tokens_per_dp_rank = kwargs["max_num_tokens_per_dp_rank"]
                self._init_buffer(
                    max_num_tokens_per_dp_rank=max_num_tokens_per_dp_rank,
                    token_hidden_size=kwargs["token_hidden_size"],
                    num_experts_per_rank=kwargs["num_local_experts"],
                )

            assert NixlEPAll2AllManager._buffer is not None
            handle = NixlEPAll2AllManager._buffer.buffer
            return handle

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        raise NotImplementedError

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        raise NotImplementedError

    def destroy(self):
        # NOTE(yongji): NIXLEPAll2AllManager instance is recreated during
        # scale-up/down, so we cannot destroy the persistent buffer here.
        # 扩缩容拆掉旧 EP 组时不能释放被新 EP 组继续持有的全局 _buffer，仅清空其对即将销毁的旧组 TCPStore 的引用。
        assert NixlEPAll2AllManager._buffer is not None
        buffer = NixlEPAll2AllManager._buffer.buffer
        buffer.set_tcp_store_group(None)

    # NIXL EP uses RDMA so no SMs are used for communication
    def max_sms_used(self) -> int | None:
        return 0

    def query_active_mask(self) -> torch.Tensor:
        # 查询最大预留容量下的掩码缓冲，并仅切片返回当前已激活规模 [:active_ep_size] 范围内的存活掩码。
        state = NixlEPAll2AllManager._buffer
        assert state is not None
        if NixlEPAll2AllManager._mask is None:
            NixlEPAll2AllManager._mask = torch.zeros(
                state.max_num_ep_ranks, device="cuda", dtype=torch.int32
            )
        state.buffer.query_mask_buffer(NixlEPAll2AllManager._mask)
        return NixlEPAll2AllManager._mask[: state.active_ep_size]

    def query_fault(self) -> torch.Tensor:
        # 比对当前存活掩码与上次基线是否出现新故障；若刚完成扩缩容导致 active_ep_size 长度改变，自动按新形状重置全零正常基线。
        current = self.query_active_mask()
        last = NixlEPAll2AllManager._last_mask
        if last is None or last.shape != current.shape:
            NixlEPAll2AllManager._last_mask = torch.zeros_like(current)
            last = NixlEPAll2AllManager._last_mask
        has_fault = (current != last).any()
        return has_fault

    def clean_buffers(self) -> None:
        # 故障重试前将本地 RDMA 接收缓冲清零并重置底层故障掩码。
        if NixlEPAll2AllManager._buffer is None:
            return
        state = NixlEPAll2AllManager._buffer
        state.buffer.get_local_buffer_tensor(
            dtype=torch.int8, use_rdma_buffer=True
        ).zero_()
        torch.accelerator.synchronize()
        state.buffer.clean_mask_buffer()
        torch.accelerator.synchronize()
        NixlEPAll2AllManager._last_mask = None


class FlashInferNVLinkTwoSidedManager(All2AllManagerBase):
    """
    All2All communication based on flashinfer all2allv/two-sided NVLink kernels.
    """

    # 基于 FlashInfer（TRT-LLM MnnvlMoe）双边 NVLink / MNNVL 核函数的通信管理器（backend="flashinfer_nvlink_two_sided"）。
    # 构造时仅保存拓扑元数据，真正的 512MB 大页对称 Fabric 显存工作区延迟到 MoE 算子调用 ensure_alltoall_workspace_initialized 时集体分配。
    # This type lint could be removed after all of the work in
    # https://github.com/vllm-project/vllm/issues/26533 done.
    rank: int
    world_size: int

    def __init__(self, cpu_group, tcp_store_group=None):
        assert has_flashinfer_nvlink_two_sided(), (
            "flashinfer all2all module not found. Please install/check flashinfer"
        )  # noqa
        super().__init__(cpu_group, tcp_store_group)
        logger.debug(
            "Initialize for flashinfer All2All rank=%d, world size=%d",
            self.rank,
            self.world_size,
        )
        self.initialized = False
        self.alltoall_info = None

    def initialize(
        self,
        world_size: int,
        rank: int,
        gpus_per_node: int,
    ):
        """Initialize workspace"""
        # 通过 mnnvl_compat.CustomCommunicator 包装完整 EP 组的 cpu_group（要求与 moe_ep_size 等长），
        # 按 512MB Fabric 页粒度集体分配并跨卡映射 MnnvlMoe 数据工作区与路由准备区。
        if self.initialized:
            return

        self.cleanup()
        logger.debug("making map: rank=%d, world size=%d", rank, world_size)
        self.mapping = Mapping(
            world_size,
            rank,
            gpus_per_node,
            tp_size=world_size,
        )

        from vllm.distributed.device_communicators.mnnvl_compat import (
            CustomCommunicator,
        )

        # MNNVL workspace is allocated per rank in the comm_backend's group; the
        # flashinfer kernel asserts workspace.size(0) == moe_ep_size, so the backend
        # must span the EP group (= DP*PCP*TP), not the DP group.
        ep_config = MnnvlConfig(
            comm_backend=CustomCommunicator(self.cpu_group),
            fabric_page_size=1 << 29,  # 512MB
            allocation_granularity=0,  # Auto-detect
        )

        self.workspace_tensor = MnnvlMoe.get_moe_workspaces(self.mapping, ep_config)
        self.prepare_workspace_tensor = MnnvlMoe.get_moe_prepare_workspace(
            self.mapping, ep_config
        )

        self.world_size = world_size
        self.rank = rank
        self.gpus_per_node = gpus_per_node
        self.initialized = True

        logger.info(
            "FlashInfer All2All initialized for rank %s, size %s", rank, world_size
        )

    def ensure_alltoall_workspace_initialized(self):
        """Ensure workspace is initialized"""
        # 供 MoE PrepareAndFinalize 算子在首次运行前幂等触发工作区集体分配。
        if not has_flashinfer_nvlink_two_sided():
            return False

        if self.world_size <= 1:
            return False

        if not self.initialized:
            self.initialize(
                world_size=self.world_size,
                rank=self.rank,
                gpus_per_node=torch.accelerator.device_count,
            )
        return self.initialized

    def get_handle(self, kwargs):
        return self

    def cleanup(self):
        """Clean up workspace"""
        # 释放持有的对称工作区张量引用并重置初始化状态。
        if (
            self.initialized
            and self.workspace_tensor is not None
            and self.prepare_workspace_tensor is not None
        ):
            try:
                del self.workspace_tensor
                del self.prepare_workspace_tensor
            except Exception as e:
                logger.warning("Failed to cleanup FlashInfer workspace: %s", e)
            finally:
                self.workspace_tensor = None
                self.prepare_workspace_tensor = None
                self.mapping = None
                self.initialized = False


class FlashInferNVLinkOneSidedManager(All2AllManagerBase):
    """
    All2All communication based on FlashInfer's MoeAlltoAll/One-sided NVLink kernel.
    This is a newer kernel from trtllm that should perform better than the kernel
    used by flashinfer_nvlink_two_sided.
    """

    # 基于 FlashInfer 新一代单边 NVLink 核函数（MoeAlltoAll）的通信管理器（backend="flashinfer_nvlink_one_sided"）。
    # 相比双边变体延迟更低，且支持异构 MoE 层自动向上扩容共享工作区以及进程级快照卸载/恢复。
    rank: int
    world_size: int

    def __init__(self, cpu_group):
        assert has_flashinfer_nvlink_one_sided(), (
            "flashinfer trtllm_moe_alltoall module not found. "
            "Please install/check flashinfer"
        )
        super().__init__(cpu_group)
        logger.debug(
            "Initialize FlashInfer One-sided NVLink rank=%d, world size=%d",
            self.rank,
            self.world_size,
        )
        self.initialized = False
        self.moe_alltoall: MoeAlltoAll | None = None
        self.mapping = None
        self.workspace_size = 0
        self.max_num_tokens = 0
        self.top_k = 0
        self.num_experts = 0
        self._combine_supports_output = False

    def initialize(
        self,
        max_num_tokens: int,
        top_k: int,
        num_experts: int,
        hidden_size: int,
        x_bytes_per_token: int,
        x_sf_bytes_per_token: int,
    ):
        """Initialize (or grow) the MoeAlltoAll workspace."""
        # 由 FlashInferNVLinkOneSidedPrepareAndFinalize.__init__ 在构建每一层 MoE 时调用，创建或按需向上扩容共享的 MoeAlltoAll 工作区。
        # 单 token 载荷算账：
        #   - dispatch 阶段载荷 = 量化后激活字节 x_bytes_per_token + 缩放因子字节 x_sf_bytes_per_token + top_k 个 int32 专家 ID (4B) + top_k 个 float32 权重 (4B)；
        #   - combine 阶段载荷 = BF16 输出激活字节 (hidden_size * 2B)。
        total_dispatch_payload_size_per_token = (
            x_bytes_per_token
            + x_sf_bytes_per_token
            + top_k * 4  # int32 topks ids
            + top_k * 4  # float32 topk weights
        )
        combine_payload_size_per_token = hidden_size * 2  # bf16 hidden states
        needed_workspace_size = moe_a2a_get_workspace_size_per_rank(
            ep_size=self.world_size,
            max_num_tokens=max_num_tokens,
            total_dispatch_payload_size_per_token=total_dispatch_payload_size_per_token,
            combine_payload_size_per_token=combine_payload_size_per_token,
        )
        # workspace_size and max_num_tokens are kernel-side max-bounds, so
        # heterogeneous MoE layers (e.g. NVFP4 base + bf16 MTP head) only
        # need the shared workspace grown to the union. top_k and num_experts
        # must match across layers: top_k is a strict-equality assert at
        # dispatch (FlashInfer csrc/trtllm_moe_alltoall.cu), and num_experts
        # feeds the expert-to-rank routing math, so any mismatch would crash
        # or silently corrupt routing. All ranks see the same MoE layers in
        # the same order with identical shapes, so the skip / rebuild
        # branches are taken consistently across ranks.
        # 若前面构建的层已经初始化过工作区：强制断言 top_k 和 num_experts 跨层不变；若当前层所需容量不超过已分配容量则直接复用返回，
        # 否则（例如前层为 NVFP4 窄载荷、后层 MTP 预测头为 BF16 宽载荷）释放旧工作区并取并集最大值重新集体分配。
        if self.initialized:
            assert top_k == self.top_k, (
                "FlashInfer one-sided MoeAlltoAll does not support "
                f"heterogeneous top_k across MoE layers (got {top_k}, "
                f"was built with {self.top_k})"
            )
            assert num_experts == self.num_experts, (
                "FlashInfer one-sided MoeAlltoAll does not support "
                f"heterogeneous num_experts across MoE layers (got "
                f"{num_experts}, was built with {self.num_experts})"
            )
            if (
                needed_workspace_size <= self.workspace_size
                and max_num_tokens <= self.max_num_tokens
            ):
                return

        self.workspace_size = max(self.workspace_size, needed_workspace_size)
        self.max_num_tokens = max(self.max_num_tokens, max_num_tokens)
        self.top_k = top_k
        self.num_experts = num_experts

        self.cleanup()
        from vllm.platforms.interface import get_assigned_physical_gpu_ids

        assigned_physical_gpu_ids = get_assigned_physical_gpu_ids()
        gpus_per_node = (
            len(assigned_physical_gpu_ids)
            if assigned_physical_gpu_ids is not None
            else torch.accelerator.device_count()
        )
        logger.debug(
            "Making One-sided NVLink mapping: rank=%d, world size=%d",
            self.rank,
            self.world_size,
        )
        self.mapping = Mapping(
            self.world_size,
            self.rank,
            gpus_per_node,
            tp_size=self.world_size,
            moe_ep_size=self.world_size,
        )

        from vllm.distributed.device_communicators.mnnvl_compat import (
            CustomCommunicator,
        )

        # MNNVL workspace is allocated per rank in the comm_backend's group; the
        # flashinfer kernel asserts workspace.size(0) == moe_ep_size, so the backend
        # must span the EP group (= DP*PCP*TP), not the DP group.
        ep_config = MnnvlConfig(
            comm_backend=CustomCommunicator(self.cpu_group),
        )

        # Release cached allocator blocks before FlashInfer reserves the
        # symmetric MNNVL fabric workspace.
        # 向驱动申请大块连续对称 MNNVL 显存前先清空 PyTorch 缓存分配器的闲置块，减少物理显存碎片导致分配失败的风险。
        torch.accelerator.empty_cache()

        self.moe_alltoall = MoeAlltoAll(
            mapping=self.mapping,
            max_num_tokens=self.max_num_tokens,
            top_k=self.top_k,
            num_experts=self.num_experts,
            workspace_size_per_rank=self.workspace_size,
            mnnvl_config=ep_config,
        )
        # 反射探测当前安装的 FlashInfer combine 方法是否支持直接写入预分配的 output 张量（旧版返回新张量需手动 copy_）。
        try:
            self._combine_supports_output = supports_kw(
                self.moe_alltoall.combine, "output", allow_var_kwargs=False
            )
        except (TypeError, ValueError):
            self._combine_supports_output = False

        self.gpus_per_node = gpus_per_node
        self.initialized = True

        logger.info(
            "FlashInfer One-sided NVLink initialized for rank %s, size %s",
            self.rank,
            self.world_size,
        )
        # Scope barrier to the EP group: with PP, different EP groups can
        # rebuild a different number of times if their MoE layers have
        # different shape sequences, so a world-level barrier would deadlock.
        # 同步屏障严格限定在当前 EP 组（self.cpu_group）而非全局 WORLD 组：开启 PP 时不同流水线 Stage 的异构层扩容次数可能不同，全局屏障会引发死锁。
        dist.barrier(group=self.cpu_group)

    def combine_into(
        self,
        payload: torch.Tensor,
        runtime_max_tokens_per_rank: int,
        output: torch.Tensor,
    ) -> None:
        """Combine into ``output``, with a fallback for older FlashInfer."""
        # 执行单边 NVLink 专家结果合并并将结果落入预分配的 output 缓冲区（自动兼容新旧 FlashInfer 函数签名）。
        assert self.moe_alltoall is not None
        if self._combine_supports_output:
            self.moe_alltoall.combine(
                payload=payload,
                runtime_max_tokens_per_rank=runtime_max_tokens_per_rank,
                output=output,
            )
        else:
            combined_output = self.moe_alltoall.combine(
                payload=payload,
                runtime_max_tokens_per_rank=runtime_max_tokens_per_rank,
            )
            output.copy_(combined_output)

    def get_handle(self, kwargs):
        return self

    def cleanup(self):
        """Clean up resources."""
        if self.initialized and self.moe_alltoall is not None:
            try:
                del self.moe_alltoall
            except Exception as e:
                logger.warning(
                    "Failed to cleanup FlashInfer One-sided NVLink workspace: %s", e
                )
            finally:
                self.moe_alltoall = None
                self.mapping = None
                self.initialized = False

    def checkpoint_prepare(self) -> None:
        # 进程快照导出前释放 MoeAlltoAll 内部持有的跨进程 MNNVL 显存映射句柄。
        if self.initialized:
            assert self.moe_alltoall is not None
            self.moe_alltoall.checkpoint_prepare()

    def checkpoint_restore(self) -> None:
        # 进程快照恢复后借助 EP 组控制面重新交换并绑定对称 MNNVL 工作区。
        if self.initialized:
            assert self.moe_alltoall is not None
            from vllm.distributed.device_communicators.mnnvl_compat import (
                CustomCommunicator,
            )

            self.moe_alltoall.checkpoint_restore(CustomCommunicator(self.cpu_group))


class MoriAll2AllManager(All2AllManagerBase):
    # 面向 AMD ROCm 平台（MI300X gfx942 / MI350 gfx950）的 MoRI SHMEM 通信管理器（支持 mori_high_throughput 与 mori_low_latency）。
    def __init__(self, cpu_group, all2all_backend: str):
        assert has_mori(), (
            "MoRI kernels not found. Please follow https://github.com/ROCm/mori/blob/main/README.md"
            " to install MoRI kernels."
        )  # noqa
        assert all2all_backend in (
            "mori_high_throughput",
            "mori_low_latency",
        ), f"unsupported MoRI all2all backend: {all2all_backend!r}"
        import mori

        super().__init__(cpu_group)
        self._all2all_backend = all2all_backend
        self.handle_cache = Cache()

        # 将本 EP 组的 cpu_group 以固定名称 "mori" 注册进 PyTorch c10d 全局进程组表，供 MoRI C++ SHMEM 运行时按名字提取组完成对称显存握手。
        torch._C._distributed_c10d._register_process_group("mori", cpu_group)
        mori.shmem.shmem_torch_process_group_init("mori")

    def _make_all2all_kwargs(
        self,
        rank: int,
        num_ep_ranks: int,
        input_dtype: torch.dtype,
        quant_dtype: torch.dtype,
        token_hidden_size: int,
        scale_dim: int,
        scale_type_size: int,
        max_num_tokens_per_dp_rank: int,
        num_local_experts: int,
        num_experts_per_token: int,
    ):
        # 根据单机/跨机拓扑（self.internode）与 AMD GPU 型号（gfx942 vs gfx950）组装 EpDispatchCombineConfig 参数：
        #   - 单机内（not self.internode）：选用 IntraNode 核函数，rdma_block_num=0，80 个线程块全走机内 XGMI；
        #   - 跨机（self.internode）：按高吞吐/低延迟分别选用 InterNodeV1 / InterNodeV1LL，并根据 CDNA3/CDNA4 的 CU 架构配比计算块与 RDMA 块数量。
        import mori  # type: ignore[import-not-found]

        from vllm.platforms.rocm import on_gfx942, on_gfx950

        assert on_gfx942() or on_gfx950(), (
            "mori currently only support arch gfx942 and gfx950"
        )

        if not self.internode:
            # single node
            kernel_type = mori.ops.EpDispatchCombineKernelType.IntraNode
            rdma_block_num = 0
            warp_num_per_block = 16
            block_num = 80
        else:
            # Multi-node: kernel follows --all2all-backend (mirrors deepep_* split).
            # mori_low_latency → InterNodeV1LL; mori_high_throughput → V1.
            if self._all2all_backend == "mori_low_latency":
                kernel_type = mori.ops.EpDispatchCombineKernelType.InterNodeV1LL
            else:
                kernel_type = mori.ops.EpDispatchCombineKernelType.InterNodeV1
            if on_gfx942():
                warp_num_per_block = 16
                block_num = 32
                rdma_block_num = 16
            elif on_gfx950():
                warp_num_per_block = 8
                block_num = 64
                rdma_block_num = 32
            else:
                raise NotImplementedError(
                    "mori currently only support arch gfx942 and gfx950"
                )

        return dict(
            rank=rank,
            world_size=num_ep_ranks,
            data_type=quant_dtype,
            hidden_dim=token_hidden_size,
            scale_dim=scale_dim,
            scale_type_size=scale_type_size,
            max_token_type_size=input_dtype.itemsize,
            max_num_inp_token_per_rank=max_num_tokens_per_dp_rank,
            num_experts_per_rank=num_local_experts,
            num_experts_per_token=num_experts_per_token,
            warp_num_per_block=warp_num_per_block,
            block_num=block_num,
            kernel_type=kernel_type,
            rdma_block_num=rdma_block_num,
            gpu_per_node=min(8, num_ep_ranks),
        )

    def _make_handle(self, **kwargs):
        import mori  # type: ignore[import-not-found]

        mori_config = mori.ops.EpDispatchCombineConfig(**kwargs)
        handle = mori.ops.EpDispatchCombineOp(mori_config)
        return handle

    def get_handle(self, kwargs):
        # 按层配置通过弱值缓存获取或创建 MoRI EpDispatchCombineOp 算子句柄。
        import mori  # type: ignore[import-not-found]

        mori_kwargs = self._make_all2all_kwargs(**kwargs)
        logger.debug("MoRI all2all args %s", mori_kwargs)
        handle: mori.ops.EpDispatchCombineOp = self.handle_cache.get_or_create(
            mori_kwargs, self._make_handle
        )
        return handle


class DeepEPV2All2AllManager(All2AllManagerBase):
    """
    All2All communication based on DeepEP v2 ElasticBuffer (unified API).
    Uses NCCL Gin backend with analytical SM calculation.
    """

    # 基于 DeepEP v2 统一 ElasticBuffer 与 NCCL >= 2.30.4 GIN（GPU-Initiated Networking）后端的通信管理器（backend="deepep_v2"）。
    # 直接复用 PyTorch ProcessGroupNCCL（_device_group）底层的 ncclComm_t 发起设备直连网络传输，并支持解析计算理论所需 SM 数量。
    def __init__(self, cpu_group, tcp_store_group=None, device_group=None):
        assert has_deep_ep_v2(), (
            "DeepEP v2 (ElasticBuffer) not available. Requires DeepEP >= 2.0 "
            "(https://github.com/deepseek-ai/DeepEP) and NCCL >= 2.30.4."
        )
        super().__init__(cpu_group, tcp_store_group)
        self._device_group = device_group
        self.handle_cache = Cache()
        self._num_sms: int | None = None
        self._gin_checked = False

    def _make_all2all_kwargs(
        self,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_topk: int,
        use_fp8_dispatch: bool,
    ) -> dict:
        # 优先传入绑定了 NCCL 后端的 self._device_group 供 DeepEP v2 内部提取底层 ncclComm_t。
        return dict(
            group=self._device_group
            if self._device_group is not None
            else self.cpu_group,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            hidden=hidden,
            num_topk=num_topk,
            use_fp8_dispatch=use_fp8_dispatch,
            allow_hybrid_mode=envs.VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE,
            prefer_overlap_with_compute=envs.VLLM_DEEPEP_V2_PREFER_OVERLAP,
            allow_multiple_reduction=(envs.VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION),
            explicitly_destroy=True,
        )

    def _check_gin_support(self, group) -> None:
        # 校验底层 NCCL 通信器是否已激活 GPU 直发网络（GIN，要求具备 IBGDA 支持的 InfiniBand 网卡与驱动）。
        # 关键前置步骤：PyTorch ProcessGroupNCCL 采用懒初始化，在跑过第一次通信前底层 ncclComm_t 指针为空；
        # 此处必须先发射一次 1 元素 all_reduce 强制触发建链，然后再调用 query_nccl_gin_type（底层 ncclCommQueryProperties）读取 ginType。
        from vllm.utils.nccl import query_nccl_gin_type

        # ProcessGroupNCCL creates communicators lazily. Initialize this exact
        # group before querying so a null comm pointer is not mistaken for
        # missing GIN support.
        probe = torch.zeros(1, device="cuda")
        torch.distributed.all_reduce(probe, group=group)

        gin_type = query_nccl_gin_type(group)
        if gin_type is None:
            raise RuntimeError(
                "DeepEPv2 communicator properties query failed; "
                "networking capability could not be determined."
            )
        if gin_type == 0:
            raise RuntimeError(
                "DeepEPv2 requires NCCL GIN (GPU-Initiated Networking). "
                "This usually means IBGDA-capable InfiniBand NICs or drivers "
                "are not available. See tools/ep_kernels/README.md for "
                "requirements."
            )

    def get_handle(self, kwargs):
        # 首次调用时验证一次 GIN 能力，创建或复用 deep_ep.ElasticBuffer，并计算记录通信所需的最大 SM 数供 DBO 调度使用。
        import deep_ep  # type: ignore[import-not-found]

        num_experts = kwargs.pop("num_experts", 256)
        buffer_kwargs = self._make_all2all_kwargs(**kwargs)
        if not self._gin_checked:
            self._check_gin_support(buffer_kwargs["group"])
            self._gin_checked = True
        logger.debug("DeepEP v2 all2all args %s", buffer_kwargs)
        handle: deep_ep.ElasticBuffer = self.handle_cache.get_or_create(
            buffer_kwargs, deep_ep.ElasticBuffer
        )
        if self._num_sms is None:
            self._num_sms = handle.get_theoretical_num_sms(
                num_experts=num_experts,
                num_topk=kwargs["num_topk"],
            )
        return handle

    def max_sms_used(self) -> int | None:
        return self._num_sms

    def destroy(self):
        # 显式销毁缓存中所有存活的 ElasticBuffer 实例。
        with self.handle_cache._lock:
            for _, handle in self.handle_cache._cache.items():
                handle.destroy()
            self.handle_cache._cache.clear()
