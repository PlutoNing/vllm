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


""" 
All2AllManagerBase 是 vLLM 专门为 MoE（混合专家）模型在数据并行 + 专家并行（DP + EP）场景下管理跨卡 Token 分发
（Dispatch）与结果合并（Combine） 设计的抽象基类。它与 DeviceCommunicatorBase 是组合关系而非继承关系：仅当并行组
是 "ep:X" 且启用了 use_all2all=True 时，设备通信器（如 CudaCommunicator）内部才会按后端名称实例化它的一个具体子类
并挂载到 self.all2all_manager 上。

【一、构造挂载】
GroupCoordinator / StatelessGroupCoordinator (unique_name="ep:0", use_all2all=True)
 └──> CudaCommunicator / CpuCommunicator / XpuCommunicator.__init__
       └──> self.all2all_manager = <All2AllManagerBase 的 8 个具体子类之一>

【二、MoE 前向数据面的两条执行路径】
路径 A：直接张量转发模式（仅 AgRsAll2AllManager 实现）
  MoEPrepareAndFinalizeNaiveDPEPModular / Monolithic.{prepare, finalize} (naive_dp_ep.py)
   └──> get_ep_group().{dispatch, dispatch_router_logits, combine}
         └──> CudaCommunicator.* ──> AgRsAll2AllManager.*
               └──> 委托 EP/DP/PCP 组的 all_gatherv (收集) 与 reduce_scatterv (归约切分)

路径 B：底层 C++/RDMA 缓冲区句柄托管模式（其余 7 个高性能后端，dispatch/combine 均抛 NotImplementedError）
  FusedMoE 初始化 ──> maybe_make_prepare_finalize (all2all_utils.py)
   └──> all2all_manager.get_handle(all_to_all_args)
         ├──> DeepEPHT / DeepEPLL / DeepEPV2 / Mori: 经 Cache 弱值字典创建/复用 C++ Buffer 句柄
         ├──> NixlEP: 按最大扩容上限创建进程级持久单例 _NixlEPBufferState
         └──> FlashInferNVLinkTwoSided / OneSided: 返回 Manager 自身并在首次调用/按层向上扩容时建立 MNNVL 工作区
   └──> 注入各后端专属的 *PrepareAndFinalize 算子，前向时直接驱动底层 C++/RDMA 核函数

【三、全局控制面四大横切链路】
1. DBO 双微批 SM 切分 (ubatch_utils.py):
   create_sm_control_context ──> all2all_manager.max_sms_used() + set_num_sms()
2. EP 容错检测与恢复 (async_utils.py + gpu_worker_sentinel.py):
   AsyncModelRunnerOutput ──> query_fault() ──> query_active_mask() ──> WorkerSentinel.retry() ──> clean_buffers()
3. Elastic EP 在线扩缩容 (elastic_execute.py -> NixlEPAll2AllManager):
   准备期 stage_ep_size() (连新卡但掩码屏蔽) ──> 切换期 commit_ep_size() ──> 本地重捕图期 with mask_remote_ranks():
4. 进程快照与组销毁 (cuda_communicator.py):
   checkpoint_prepare / checkpoint_restore (FlashInfer One-Sided) & destroy (清空 Cache 显式释放 C++ Buffer)


"""
class AgRsAll2AllManager(All2AllManagerBase):
    """
    An implementation of all2all communication based on
    all-gather (dispatch) and reduce-scatter (combine).
    """

    # 基于通用集体通信（AllGatherv 收集 + ReduceScatterv 归约切分）实现的兜底 All-to-All 管理器。
    # 当配置为 "naive" 或 "allgather_reducescatter" 后端（或 CPU/XPU 平台回退）时启用，无需专门的 RDMA 网卡或 NVSHMEM 依赖。
    # 它是目前唯一走“直接张量转发模式”（直接实现 dispatch / dispatch_router_logits / combine）的子类：
    # 分发时把各卡的输入全量广播收集到每张卡上，每张卡只计算命中本地专家的那部分 token（非本地专家结果置零），
    # 合并时再跨卡求和并切回原卡。
    def __init__(self, cpu_group, tcp_store_group=None):
        super().__init__(cpu_group, tcp_store_group)

    def _get_comm_group(self, is_sequence_parallel: bool) -> Any:
        # 根据当前层的并行切分状态选择实际承载 AllGatherv / ReduceScatterv 的进程组：
        # 1. 若开启了序列并行（SP），输入激活在进入 MoE 前在 TP 维也是切分的，因此必须跨
        # 完整的 EP 组（DP × PCP × TP）收集；
        # 2. 若未开启 SP，同一 DP 副本内的各 TP 卡已经持有完全相同的全量激活副本，只需在
        # 跨副本的 DP 组（或纯 PCP 组）内通信即可，避免 TP 卡间重复收发。
        if is_sequence_parallel:
            return get_ep_group()
        if self.dp_world_size > 1:
            return get_dp_group()
        return get_pcp_group()

    def _get_sizes(self, num_local_tokens: int, comm_group: Any) -> list[int]:
        # 计算目标通信组 comm_group 中每个成员各自持有的 token 行数列表，供变长通信接口 all_gatherv / reduce_scatterv 使用。
        # 单 DP 副本时（如仅开启 SP 或 PCP），各卡均匀切分，token 数均等于 num_local_tokens；
        # 多 DP 副本时，不同 DP 请求批次的实际调度 token 数可能不同，需从当前步的前向全局上下文 dp_metadata 中读取各 DP 节点的真实长度。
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
        # 整体式（Monolithic）MoE 层的分发入口，由 naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPMonolithic.prepare 调用。
        # 将当前卡的量化后激活 hidden_states、路由器原始打分 router_logits 以及可选量化 scale 打包进同一个列表，
        # 调用底层 all_gatherv（内部通过 ncclGroupStart/End 合并发射）一次性收集全组所有卡的输入并返回。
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

    """ 
所以不同后端的主要区别就在于：
后端	主要设计方向
AgRs	通用、简单、兼容性好
DeepEP HT	高吞吐通信，适合较大批量
DeepEP LL	低延迟通信，适合 Decode 等场景
DeepEP V2	更新的专用 EP 通信实现
Mori	专用 MoE 通信实现
NixlEP	EP 通信及相关弹性扩缩容能力
FlashInfer Two-Sided	面向 NVLink 的专用通信
FlashInfer One-Sided	面向 NVLink 的单边通信方式

虽然它们都属于 All2AllManagerBase，但按照你贴出来的源码，实际上存在两种设计思路。

AgRs Manager 自己直接实现通信接口，而其他高性能 Manager 更多是在管理底层通信资源、句柄和 Buffer，
真正的通信由专属的 PrepareAndFinalize 算子发起。"""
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
        # 模块化（Modular）MoE 层的分发入口，由 naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular.prepare 调用。
        # 将已完成路由选择的 hidden_states、topk_weights、topk_ids 及附加张量（如 scale、LoRA 映射）
        # 批量做一次变长 all_gatherv 拼齐返回。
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
        # 将各卡算出的全量长度本地专家输出跨卡归约相加，并按各卡原始 token 数 sizes 切分发回原卡，
        # 由 naive_dp_ep 的 finalize 调用。
        # 注意当 dp_world_size == 1 时，输入第 0 维总行数是单卡行数的 world_size 倍，因此传入
        # 整除后的单卡长度给 _get_sizes。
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
    # 属于“底层句柄托管模式”：不实现 Python 层张量 dispatch/combine，而是持有 handle_cache 
    # 统一管理 C++ deep_ep.Buffer 的创建与销毁。
    def __init__(self, cpu_group, tcp_store_group=None):
        assert has_deep_ep(), (
            "DeepEP kernels not found. Please follow https://github.com/vllm-project/vllm/blob/main/tools/ep_kernels/README.md"
            " to install DeepEP kernels."
        )  # noqa
        super().__init__(cpu_group, tcp_store_group)
        self.handle_cache = Cache()

        # This is the DeepEP default. Stick to it till we can establish
        # reasonable defaults based on profiling.
        # 默认为 DeepEP 高吞吐核函数分配 20 个 GPU SM（流式多处理器）用于驱动 NVLink 搬运与网卡队列收发。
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
        # 在加锁保护下遍历缓存中所有存活的 deep_ep.Buffer 句柄，显式调用其 destroy() 释放预分配的对称显存和 RDMA 注册内存。
        # 因为构造 Buffer 时传入了 explicitly_destroy=True，若不在拆除通信组前显式释放，底层 NVSHMEM/IPC 资源会残留冲突。
        with self.handle_cache._lock:
            for _, handle in self.handle_cache._cache.items():
                handle.destroy()
            self.handle_cache._cache.clear()


class DeepEPHTAll2AllManager(DeepEPAll2AllManagerBase):
    """
    All2All communication based on DeepEP High-Throughput kernels.
    """

    # 面向 Prefill 大吞吐场景的 DeepEP 管理器（backend="deepep_high_throughput"）。
    # 底层核函数使用专门划分的 GPU SM 线程块，机内通过 NVLink P2P 聚合转发，跨机通过 GPUDirect Async (IBGDA) 由 SM 直接向网卡提交 RDMA 请求。
    def __init__(self, cpu_group, tcp_store_group=None):
        super().__init__(cpu_group, tcp_store_group)

    def _make_all2all_kwargs(self) -> dict[Any, Any]:
        # 组装构造 C++ deep_ep.Buffer(low_latency_mode=False) 所需的缓冲区字节数和 RDMA 队列对（QP）参数。
        # Defaults for internode and intranode are taken from DeepEP tests.
        num_nvl_bytes = envs.VLLM_DEEPEP_BUFFER_SIZE_MB * 1024 * 1024
        num_rdma_bytes = None
        num_qps_per_rank = None

        # 跨机模式（self.internode 为 True）且未强制纯机内模式时，分配对称的 RDMA 显存缓冲区，并按每 2 个通信 SM 配 1 个 QP（默认 10 个 QP）并发打满网卡带宽；
        # 纯单机内通信完全走 NVLink，无需分配 RDMA 缓冲区（num_rdma_bytes = 0）。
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
        # 获取或首次创建全局共享的 DeepEP 高吞吐 Buffer 句柄，由 all2all_utils.maybe_make_prepare_finalize 调用。
        # 高吞吐 Buffer 的大小仅取决于环境变量 VLLM_DEEPEP_BUFFER_SIZE_MB，与单层 MoE 形状无关，因此要求传入空字典且全模型严格共用同一个 Buffer。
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
        # 在 DBO 双微批通信计算重叠期间，动态调整 DeepEP 高吞吐核函数使用的 SM 数量。
        # 由于底层通道缓冲区是按初始 self.num_sms（20）的并发度切分定容的，运行期只能向下调小，超过上限时截断为 self.num_sms。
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

    # 面向 Decode 小批次极低延迟场景的 DeepEP 管理器（backend="deepep_low_latency"）。
    # 底层完全依赖 NVSHMEM / IBGDA 纯 RDMA 单边原子写入传输，不常驻占用 GPU SM，并支持硬件级通信超时与故障节点掩码查询。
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
        # 每个本卡物理专家分配 1 个独立 RDMA QP 以消除专家间队头阻塞，并调用 get_low_latency_rdma_size_hint 精确计算双缓冲所需的 RDMA 字节数；
        # 若开启容错模式，enable_shrink=True 会让底层分配超时状态跟踪掩码区。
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
        # 按层配置创建或复用低延迟 Buffer 句柄，同时将最新活跃句柄记录到类属性 _buffer 上，供下方容错掩码查询接口直接访问。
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
        # 低延迟模式在通信等待窗口由网卡 RDMA 引擎异步搬运，返回 0 告知 DBO 调度器无需从矩阵乘算子扣减任何 GPU SM。
        return 0

    def query_active_mask(self) -> torch.Tensor:
        # 从 C++ Buffer 的设备端掩码区导出长度为 world_size 的存活状态向量（0 为正常，1 为超时失联节点）。
        buf = DeepEPLLAll2AllManager._buffer
        assert buf is not None
        if DeepEPLLAll2AllManager._mask is None:
            DeepEPLLAll2AllManager._mask = torch.zeros(
                self.world_size, device="cuda", dtype=torch.int32
            )
        buf.low_latency_query_mask_buffer(DeepEPLLAll2AllManager._mask)
        return DeepEPLLAll2AllManager._mask

    def query_fault(self) -> torch.Tensor:
        # 将当前活跃掩码与上次恢复基线 _last_mask 逐元素比对，只要任意位置发生变化即返回 True 触发上层容错处理。
        current = self.query_active_mask()
        if DeepEPLLAll2AllManager._last_mask is None:
            DeepEPLLAll2AllManager._last_mask = torch.zeros_like(current)
        has_fault = (current != DeepEPLLAll2AllManager._last_mask).any()
        return has_fault

    def clean_buffers(self) -> None:
        # 故障恢复清理：将本地 RDMA 接收缓冲区整片清零（消除超时中断留下的半截脏数据），清空底层故障计数掩码并重置 _last_mask 基线。
        buf = DeepEPLLAll2AllManager._buffer
        if buf is None:
            return
        buf.get_local_buffer_tensor(dtype=torch.int8, use_rdma_buffer=True).zero_()
        torch.accelerator.synchronize()
        buf.low_latency_clean_mask_buffer()
        torch.accelerator.synchronize()
        DeepEPLLAll2AllManager._last_mask = None


# 进程级持久化的 NIXL EP 缓冲区状态封装：在弹性扩缩容过程中，外层 NixlEPAll2AllManager 实例会随新旧 EP 组反复重建，
# 但底层的 RDMA 内存池按最大扩容上限一次性预分配并长期存活于此结构中，靠 connected_ep_size 和 active_ep_size 追踪动态连接状态。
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

    # 基于 NIXL EP RDMA 核函数的通信管理器（backend="nixl_ep"），专为支持在线弹性扩缩容（Elastic EP）与容错隔离设计。
    # 类属性 _buffer 跨多个 Manager 实例持久复用同一个底层 RDMA Buffer，避免每次扩缩容重新分配和注册大块网卡锁定内存。
    _buffer: _NixlEPBufferState | None = None
    _lock = threading.RLock()
    _mask: torch.Tensor | None = None
    _last_mask: torch.Tensor | None = None

    def __init__(self, cpu_group, tcp_store_group=None):
        # 初始化 NIXL EP 管理器并无条件开启容错标志；若上层未传入无状态 tcp_store_group，则从 cpu_group 底层 Store 包装出一个带前缀的隔离 Store。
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
        # 首次调用 get_handle 时执行一次性物理缓冲区分配：
        # 若开启了弹性 EP，直接按未来允许扩容到的最大 DP 规模（elastic_ep_max_dp_size）计算 max_num_ep_ranks 预留充足的 RDMA 空间，
        # 但初始阶段仅对当前实际在线的 [0 .. self.world_size - 1] 节点建立 RDMA 连接并激活。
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
        # 增量建立从 connected_ep_size 到 ep_size 之间新增节点的底层 RDMA 连接。
        # 当 make_active=False（预备扩容阶段）时，底层连接建立后保持掩码屏蔽，线上正在跑的旧组通信不会向新节点收发数据。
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
        # 缩容时断开编号在 [ep_size .. connected_ep_size - 1] 区间内的待下线节点连接，并同步收窄 connected_ep_size 与 active_ep_size。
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
        # 将此前已建连但处于屏蔽状态的新扩容节点掩码逐个清为 False（解除屏蔽），同步设备流后正式将其纳入活跃通信集合。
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
        # 扩缩容第一阶段内部逻辑：扩容时提前与新增 standby 节点建连但保持屏蔽（make_active=False）；
        # 缩容时在此阶段绝不能提前断连，否则会打断线上旧组尚未跑完的推理步，留到 commit_ep_size 再断。
        assert NixlEPAll2AllManager._buffer is not None
        state = NixlEPAll2AllManager._buffer
        target_ep_size = self.world_size

        # Scale-up can safely connect standby ranks while leaving them masked.
        # Scale-down must not disconnect active ranks until commit.
        if target_ep_size > state.connected_ep_size:
            self._connect_to_ep_size(target_ep_size, make_active=False)

    def stage_ep_size(self) -> None:
        with NixlEPAll2AllManager._lock:
            self._stage_ep_size()

    def commit_ep_size(self) -> None:
        """Commit the staged EP size to the active communication set."""
        # 扩缩容第二阶段提交：若为缩容则正式断开多余节点，若尚未建连则直接建连并激活，最后解除所有目标节点的掩码完成切换。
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
        # 在进入上下文前将除自身以外的所有远端节点掩码置为 True（屏蔽远端收发），退出时在 finally 中恢复为 False。
        # 供 elastic_execute 在本地单卡独立执行 dummy_run 扩容工作区和重录 CUDA Graph 时隔离远端网络副作用。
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
        # 扩缩容切换销毁旧 EP 组时，不能销毁仍被新组继续复用的全局 _buffer，只需解绑旧组即将失效的 TCPStore 引用即可。
        assert NixlEPAll2AllManager._buffer is not None
        buffer = NixlEPAll2AllManager._buffer.buffer
        buffer.set_tcp_store_group(None)

    # NIXL EP uses RDMA so no SMs are used for communication
    def max_sms_used(self) -> int | None:
        return 0

    def query_active_mask(self) -> torch.Tensor:
        # 查询完整预分配容量下的设备掩码缓冲区，并切片返回当前实际已激活范围 [:active_ep_size] 内的节点状态。
        state = NixlEPAll2AllManager._buffer
        assert state is not None
        if NixlEPAll2AllManager._mask is None:
            NixlEPAll2AllManager._mask = torch.zeros(
                state.max_num_ep_ranks, device="cuda", dtype=torch.int32
            )
        state.buffer.query_mask_buffer(NixlEPAll2AllManager._mask)
        return NixlEPAll2AllManager._mask[: state.active_ep_size]

    def query_fault(self) -> torch.Tensor:
        current = self.query_active_mask()
        last = NixlEPAll2AllManager._last_mask
        # 若刚经历过扩缩容导致 active_ep_size 变化（last.shape != current.shape），自动按新长度重建全零正常基线。
        if last is None or last.shape != current.shape:
            NixlEPAll2AllManager._last_mask = torch.zeros_like(current)
            last = NixlEPAll2AllManager._last_mask
        has_fault = (current != last).any()
        return has_fault

    def clean_buffers(self) -> None:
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

    # 基于 FlashInfer（源自 TRT-LLM MnnvlMoe）双边 NVLink / MNNVL 核函数的 All-to-All 管理器。
    # 构造时仅记录组信息，真正的 512MB 大页对称 Fabric 工作区延迟到算子首次调用 ensure_alltoall_workspace_initialized 时分配。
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
        # 通过 CustomCommunicator 包装 EP 组的 cpu_group 交换 MNNVL 多节点 NVLink 句柄，分配数据工作区与路由准备区。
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

    # 基于 FlashInfer 单边 NVLink 核函数（MoeAlltoAll）的通信管理器，支持异构层工作区自动向上扩容以及进程快照卸载/恢复。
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
        # 由 FlashInferNVLinkOneSidedPrepareAndFinalize.__init__ 在构建每个 MoE 层时调用，初始化或按需扩容共享的 MoeAlltoAll 工作区。
        # 先把单 token 分发载荷（激活字节 + 缩放因子字节 + int32 topk_ids + float32 topk_weights）与合并载荷（BF16 激活）传入计算所需总工作区字节数。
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
        # 若此前层已经初始化过：校验 top_k 和 num_experts 跨层严格一致；若当前层所需字节数和 token 上限均未超过已分配大小，则直接复用返回，
        # 否则销毁旧工作区并取两者的最大值重新集体分配对称 MNNVL 显存（例如主模型为 NVFP4 而 MTP 预测头为精度更高更宽的 BF16 层时触发扩容）。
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
        # 在向驱动申请大块连续的对称 MNNVL 物理显存前，先清空 PyTorch 缓存分配器的空闲块以降低物理显存不足风险。
        torch.accelerator.empty_cache()

        self.moe_alltoall = MoeAlltoAll(
            mapping=self.mapping,
            max_num_tokens=self.max_num_tokens,
            top_k=self.top_k,
            num_experts=self.num_experts,
            workspace_size_per_rank=self.workspace_size,
            mnnvl_config=ep_config,
        )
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
        # 必须在当前 EP 组范围（self.cpu_group）内做同步屏障而非全局 WORLD 屏障：因为开启 PP 时不同 Stage 含有的异构 MoE 层可能不同，
        # 重建工作区的次数不一致，使用全局屏障会导致不需要重建的 Stage 卡死。
        dist.barrier(group=self.cpu_group)

    def combine_into(
        self,
        payload: torch.Tensor,
        runtime_max_tokens_per_rank: int,
        output: torch.Tensor,
    ) -> None:
        """Combine into ``output``, with a fallback for older FlashInfer."""
        # 执行单边 NVLink 合并并将结果写入预分配的 output 张量；兼容尚未支持直接传入 output 参数的旧版 FlashInfer。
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
        # 进程快照导出前释放 MoeAlltoAll 内部的跨进程 MNNVL 映射句柄。
        if self.initialized:
            assert self.moe_alltoall is not None
            self.moe_alltoall.checkpoint_prepare()

    def checkpoint_restore(self) -> None:
        # 进程快照恢复后通过 EP 组控制面重新交换并绑定 MNNVL 共享工作区映射。
        if self.initialized:
            assert self.moe_alltoall is not None
            from vllm.distributed.device_communicators.mnnvl_compat import (
                CustomCommunicator,
            )

            self.moe_alltoall.checkpoint_restore(CustomCommunicator(self.cpu_group))


class MoriAll2AllManager(All2AllManagerBase):
    # 面向 AMD ROCm 平台（MI300X gfx942 / MI350 gfx950）的 MoRI SHMEM 通信管理器，支持高吞吐与低延迟两种跨机核函数。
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

        # 将本 EP 组的 cpu_group 以名字 "mori" 注册到 PyTorch c10d 全局表，供 MoRI C++ SHMEM 运行时按组名完成对称内存集体握手。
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
        # 根据单机/跨机拓扑（self.internode）与 AMD GPU 架构型号（gfx942 vs gfx950），选择对应的 MoRI 核函数类型及线程块/RDMA 块配比。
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

    # 基于 DeepEP v2 统一 ElasticBuffer 与 NCCL GIN（GPU-Initiated Networking）后端的管理器（backend="deepep_v2"）。
    # 依赖 NCCL >= 2.30.4 的设备端直发网络能力，可根据专家总数和 top-k 解析计算出理论所需的通信 SM 上限。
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
        # 优先使用绑定了 NCCL 通信器的 _device_group 供 DeepEP v2 提取底层 ncclComm_t。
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
        # 校验底层 NCCL 通信器是否支持 GPU 直发网络（GIN，通常需要具备 IBGDA 支持的 InfiniBand 网卡与驱动）。
        # 由于 PyTorch ProcessGroupNCCL 默认在首次通信时才懒创建底层 ncclComm_t，这里必须先做一次 1 元素 all_reduce 触发初始化，
        # 否则直接调 ncclCommQueryProperties 会因通信器指针为空而误判为不支持。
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
        # 校验一次 GIN 支持后创建或复用 deep_ep.ElasticBuffer，并调用 get_theoretical_num_sms 记录通信所需 SM 数供 DBO 查询。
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
        with self.handle_cache._lock:
            for _, handle in self.handle_cache._cache.items():
                handle.destroy()
            self.handle_cache._cache.clear()
