# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from weakref import WeakValueDictionary

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

logger = init_logger(__name__)


# 线程安全的弱值对象缓存器，供 DeepEP / MoRI 等 All2AllManager 子类按配置参数复用底层 C++ 通信缓冲区句柄。
# 使用 WeakValueDictionary 的原因：一个 MoE 模型通常包含几十个配置相同的专家层，缓存可让所有同配置层共享同一份预分配的
# NVLink / RDMA 显存缓冲区（避免每层重复分配几百 MB 显存导致 OOM）；同时当模型卸载、所有 MoE 层释放对句柄的强引用后，
# 弱值字典会自动清除条目，不会阻碍对象析构。
class Cache:
    def __init__(self):
        self._cache: WeakValueDictionary = WeakValueDictionary()
        # 使用可重入锁 RLock 保护并发读写，允许构造工厂 func 内部间接再次访问同一缓存而不发生自死锁。
        self._lock = threading.RLock()  # Reentrant lock for thread safety

    def get_or_create(self, kwargs, func):
        # 将字典形式的配置参数按键名排序后转为不可变元组，作为可哈希的缓存查找键。
        # 若命中且底层句柄尚未被垃圾回收则直接复用；否则调用 func(**kwargs) 创建新实例并登记到弱值字典中返回。
        # Create a hashable key from the kwargs
        key = tuple(sorted((k, v) for k, v in kwargs.items()))

        with self._lock:
            instance = self._cache.get(key)
            if instance is None:
                instance = func(**kwargs)
                self._cache[key] = instance
            return instance


# MoE（混合专家）跨卡 All-to-All 通信资源与生命周期管理器的统一抽象基类。
# 它与 DeviceCommunicatorBase 是组合关系而非继承关系：仅当并行组为专家并行组（unique_name 前缀为 "ep"）且开启 use_all2all 时，
# 设备通信器（如 CudaCommunicator）才会在内部实例化一个具体的 All2AllManagerBase 子类并挂在 self.all2all_manager 上。
# 在当前架构中，其子类分为两种工作模式：
#   1. 直接张量转发模式（AgRsAll2AllManager）：直接实现下方的 dispatch / dispatch_router_logits / combine 方法完成跨卡收集与归约；
#   2. 底层句柄托管模式（DeepEP / DeepEPv2 / NixlEP / MoRI / FlashInfer NVLink）：不在本类中逐层搬运张量，而是通过 get_handle()
#      向 MoE 算子层（PrepareAndFinalize）提供共享的 C++ / RDMA 通信缓冲区句柄，同时集中承担 SM 数量配额调节、节点故障检测、
#      弹性扩缩容两阶段建连以及进程快照卸载等全局控制面职责。
class All2AllManagerBase:
    rank: int
    world_size: int

    def __init__(self, cpu_group, tcp_store_group=None):
        # 初始化所有 All2All 后端共用的进程组拓扑属性，并探测当前 EP 组是否跨越多个物理机器节点。
        # 由具体子类（如 AgRsAll2AllManager、DeepEPHTAll2AllManager 等）在各自的 __init__ 开头通过 super().__init__ 调用。
        # cpu_group 为本 EP 组的 Gloo 控制面组；tcp_store_group 仅在无状态组（如开启弹性 EP 的 StatelessGroupCoordinator）下非空。
        self.cpu_group = cpu_group
        self.tcp_store_group = tcp_store_group

        # compute some common properties
        from vllm.distributed.parallel_state import (
            get_dp_group,
            get_tp_group,
            in_the_same_node_as,
        )

        # all2all lives in ep group, which is merged from dp and tp group
        # EP 组在 initialize_model_parallel 中排在 DP 组和 TP 组之后创建，且成员由 DP × PCP × TP 展平合并而成。
        # 因此这里可以直接获取已初始化完毕的 dp_group 和 tp_group，但不能调用 get_ep_group()（因为外层 _EP 全局变量此刻尚未完成赋值），
        # 本 EP 组自身的 rank 与 world_size 直接从传入的 cpu_group 查询。
        self.dp_group = get_dp_group()
        self.tp_group = get_tp_group()

        # no self.ep_group since self.ep_group is still in construction
        # when we create this object
        self.dp_rank = self.dp_group.rank_in_group
        self.dp_world_size = self.dp_group.world_size
        self.rank = cpu_group.rank()
        self.world_size = cpu_group.size()

        # all2all communication often has separate implementations for
        # intra-node and inter-node communication
        # 探测本 EP 组内的所有进程是否位于同一台物理服务器上（决定后续是否需要分配跨机 InfiniBand / RoCE RDMA 缓冲区与队列对）：
        # in_the_same_node_as 的做法是由组内 0 号进程在本地 POSIX 共享内存（/dev/shm）创建内存块写入校验串并广播名称，
        # 只要有任何一个进程无法在本地打开该共享内存，all(...) 即为 False，取反后 self.internode 置为 True（跨机模式）。
        if tcp_store_group is None:
            self.internode = not all(in_the_same_node_as(cpu_group, source_rank=0))
        else:
            self.internode = not all(
                in_the_same_node_as(tcp_store_group, source_rank=0)
            )

        # 默认不支持在线容错恢复；仅具备硬件级超时检测与坏点掩码隔离能力的子类（DeepEPLLAll2AllManager、NixlEPAll2AllManager）会将其置为 True。
        self.support_fault_tolerance = False

    def get_handle(self, kwargs):
        # 根据当前 MoE 层的结构参数 kwargs（如 hidden_dim、max_num_tokens、专家数等）获取或创建底层 C++ 通信缓冲区句柄。
        # 由 all2all_utils.maybe_make_prepare_finalize 在构建每一层 MoE 的 PrepareAndFinalize 组件时调用；
        # 异构模型中不同 MoE 层可能具有不同的隐藏层维度，子类通常结合上方的 Cache 按 kwargs 缓存并复用句柄。
        # get a handle for the all2all communication,
        # based on the kwargs.
        # different layers can have different configs,
        # e.g. one layer has hidden size 1024, another has 2048.
        # usually the underlying implementation caches the handle
        # and reuse it for the same config.
        raise NotImplementedError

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
        # 在尚未计算 Top-K 路由权重前，直接将激活张量 hidden_states、路由器原始输出 router_logits（以及可选的量化缩放因子 extra_tensors）跨卡分发。
        # 供内部自带路由计算的整体式（Monolithic）MoE 算子通过 get_ep_group().dispatch_router_logits(...) 调用，当前主要由 AgRsAll2AllManager 实现。
        # Subclasses should either:
        # - implement handling for extra_tensors, or
        # - raise a clear error if extra_tensors is not supported.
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
        # 在完成 Top-K 门控计算后，将 token 激活值、选中的专家权重 topk_weights、专家编号 topk_ids 及附加张量（如动态量化 scale、LoRA 映射）分发到对应设备。
        # 供模块化（Modular）MoE 算子在专家前向计算前通过 get_ep_group().dispatch(...) 调用，当前主要由 AgRsAll2AllManager 实现。
        # Subclasses should either:
        # - implement handling for extra_tensors, or
        # - raise a clear error if extra_tensors is not supported.
        raise NotImplementedError

    def query_active_mask(self) -> torch.Tensor:
        """Return the all2all liveness mask for the EP ranks.

        Returns:
            An int32 device tensor where 0 marks a live rank and 1 marks a
            masked (dead/unreachable) rank.
        """
        # 查询底层通信缓冲区记录的 EP 各节点存活掩码（返回长度为 EP 卡数的 int32 GPU 张量：0 表示存活正常，1 表示超时失联或已被隔离）。
        # 当模型执行器检测到通信故障后，由 AsyncModelRunnerOutput.get_output() 等调用以读取具体故障节点列表并上报异常。
        raise NotImplementedError

    def query_fault(self) -> torch.Tensor:
        """Return a scalar bool tensor, True if a new fault appeared.

        Compares the current mask against the baseline recorded at the last
        recovery point.
        """
        # 检查自上一次恢复基线以来是否新出现了通信超时故障节点，返回设备端标量布尔张量。
        # 在开启容错（check_ep_fault）时，由每步推理末尾的异步输出流调用并异步拷回 CPU，避免在主计算流上引入同步停顿。
        raise NotImplementedError

    def clean_buffers(self) -> None:
        """Reset this rank's RDMA buffers and all2all mask state (rank-local).

        Post-fault cleanup: a dispatch/combine that hit a dead peer or timed
        out can leave partially-written or stale tokens in the RDMA receive
        buffer, so it is zeroed to stop the next forward from reading that
        contaminated data.
        """
        # 故障恢复阶段由 WorkerSentinel.retry() 调用的本卡局部清理接口：
        # 发生对端宕机或 RDMA 超时后，本卡 RDMA 接收缓冲区可能残留写了一半的脏 token 数据，必须清零缓冲区并重置故障掩码基线，防止污染后续推理步。
        raise NotImplementedError

    def set_num_sms(self, num_sms: int):
        # 动态设置 All-to-All 通信核函数允许占用的 GPU SM（流式多处理器）数量上限，默认空操作。
        # 在开启双微批通信计算重叠（DBO，见 ubatch_utils.create_sm_control_context）时调用，用于将一部分 SM 留给通信，其余 SM 留给矩阵乘并发执行。
        pass

    def max_sms_used(self) -> int | None:
        # 返回当前 All-to-All 后端最多会占用的 GPU SM 数量，供 DBO 上下文计算通信 SM 预留配额。
        # 返回 None 表示可能占用整张 GPU 全部 SM；返回 0（如纯 RDMA 驱动的 DeepEP LL / NixlEP）表示完全不占用 SM，无需切分计算资源。
        return None  # None means it could use the whole GPU

    def checkpoint_prepare(self) -> None:
        # 进程快照（Checkpoint）导出前的钩子：由 CudaCommunicator.checkpoint_prepare 调用，用于释放无法跨快照保存的跨进程硬件映射。
        logger.warning_once(
            "%s.checkpoint_prepare is not implemented; skipping.",
            type(self).__name__,
        )

    def checkpoint_restore(self) -> None:
        # 进程快照恢复后的钩子：由 CudaCommunicator.checkpoint_restore 调用，用于重新握手建立跨进程通信缓冲区映射。
        logger.warning_once(
            "%s.checkpoint_restore is not implemented; skipping.",
            type(self).__name__,
        )

    def combine(self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False):
        # 在各卡完成本地专家前向计算与加权后，将专家输出跨卡汇总归约回原 token 所在的设备，与 dispatch 配对使用。
        raise NotImplementedError

    def destroy(self):
        # 销毁当前管理器持有的底层 C++ 通信缓冲区、对称显存或 RDMA 队列资源，由 CudaCommunicator.destroy 在通信组拆除时调用。
        pass

    def stage_ep_size(self) -> None:
        # 弹性专家并行（Elastic EP）扩缩容第一阶段（预备阶段）：由 elastic_execute 在后台 standby 组上调用，
        # 用于在扩缩容正式生效前预先向新增节点建立底层网络连接但保持掩码屏蔽，不影响线上正在运行的推理请求。
        pass

    def commit_ep_size(self) -> None:
        # 弹性专家并行扩缩容第二阶段（提交阶段）：在完成权重迁移和路由表更新后调用，正式断开缩容节点或解除扩容节点的掩码使其参与通信。
        pass

    @contextmanager
    def mask_remote_ranks(self) -> Iterator[None]:
        # 临时屏蔽所有远端 EP 节点的上下文管理器，仅保留本卡自身可用（默认空实现，由 NixlEPAll2AllManager 具体实现）。
        # 用于弹性扩缩容后重新执行本地 dummy_run 预热和 CUDA Graph 捕图时，阻止预热假数据向远端节点发起真实的跨网 RDMA 传输。
        yield


class DeviceCommunicatorBase:
    """
    Base class for device-specific communicator.
    It can use the `cpu_group` to initialize the communicator.
    If the device has PyTorch integration (PyTorch can recognize its
    communication backend), the `device_group` will also be given.
    """

    # [CUDA-COMM-DEEPDIVE: STEP05-BASE-COMMUNICATOR-CONTRACT-AND-RANKS]
    # 明确结论：`DeviceCommunicatorBase` 是全 vLLM 所有硬件设备通信器的统一抽象根类！
    # 一、继承树全景（父类 + 三大平台子类）：
    #   `DeviceCommunicatorBase`
    #     ├── `CudaCommunicator` (`cuda_communicator.py`)：服务 NVIDIA CUDA 与 AMD ROCm 双平台，功能最完整，
    # 重写了除 `gather` 外的全部 16 个方法，
    #     │    并独有扩展了 `custom_all_gather` / `custom_reduce_scatter` 等接口；
    #     ├── `CpuCommunicator` (`cpu_communicator.py`)：服务 CPU 平台（x86/ARM/PPC/s390x），基于 POSIX 共享内存 
    # `_CPUSHMDistributed` 重写
    #     │    `all_reduce`/`gather`/`all_gather`/`dispatch*`/`combine`，并独有扩展了 `send_tensor_dict`/`recv_tensor_dict`；
    #     └── `XpuCommunicator` (`xpu_communicator.py`)：服务 Intel XPU，基于 `torch.distributed` (CCL) 重写集体通信
    # 与 `AgRsAll2AllManager`。
    # 二、基类定义的全部 17 个方法（含 `__init__`）按默认行为精确分为三类：
    #   1) 【有可用 PyTorch `dist.*` 默认实现的 7 个方法】：
    #      - `all_reduce(input_)`（重大差异预警：基类此处是 `dist.all_reduce(input_)` **原地 in-place 修改** `input_`！
    #        而子类 `CudaCommunicator.all_reduce` 与 `XpuCommunicator.all_reduce` 均将其改写为 **非原地 out-of-place** 
    # 返回新张量！）
    #      - `all_gather(input_, dim=-1)`：用 `dist.all_gather_into_tensor` 拼接后再 `reshape + movedim + reshape`（ROCm 
    # 在 `CudaCommunicator` 中直接 `super().all_gather` 复用它！）
    #      - `reduce_scatter(input_, dim=-1)`：`movedim(0, dim).contiguous()` 后调 `dist.reduce_scatter_tensor`
    #      - `gather(input_, dst=0, dim=-1)`：调 `dist.gather` 到目标 rank 后 `torch.cat`（`CudaCommunicator` **唯一未重写、
    # 原封不动继承使用**的方法！）
    #      - `send(tensor, dst=None)` / `recv(size, dtype, src=None)` / `broadcast(tensor, src=0)`：调 `dist.send` / 
    # `dist.recv` / `dist.broadcast`
    #   2) 【默认空操作 No-op（恒等透传）的 8 个生命周期与 MoE 接口】：
    #      - `checkpoint_prepare()` / `checkpoint_restore()` / `suspend()` / `resume()` / `destroy()`：默认什么都不做；
    #      - `dispatch_router_logits(...)` / `dispatch(...)` / `combine(...)`：基类默认原样返回输入张量（单卡或未启用 All2All 
    # 时退化为恒等映射），
    #        而在 `CudaCommunicator` 中被重写为强校验 `assert self.all2all_manager is not None` 并执行跨卡 All2All 路由！
    #   3) 【默认直接抛 `NotImplementedError` 强制子类按需实现的 3 个抽象接口】：
    #      - `all_gatherv(...)`：变长/批量 AllGather（DP Attention / MoE `AgRsAll2AllManager` 强依赖，`CudaCommunicator` 用 
    # NCCL `ncclBroadcast` 组批实现）；
    #      - `reduce_scatterv(...)`：变长 ReduceScatter（`CudaCommunicator` 用 NCCL `ncclReduce` 组批实现）；
    #      - `batch_isend_irecv(p2p_ops)`：批量异步点对点收发（Elastic EP 权重迁移与 EPLB 负载均衡强依赖，`CudaCommunicator` 
    # 用 `ncclGroupStart/End` 实现）。
    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
        global_ranks: list[int] | None = None,
        global_world_size: int | None = None,
        use_all2all: bool = False,
    ):
        self.device = device or torch.device("cpu")
        self.cpu_group = cpu_group
        self.device_group = device_group
        self.unique_name = unique_name

        # Check if this is a stateless process group
        from torch.distributed.distributed_c10d import _world

        # 判别当前 `cpu_group` 是普通有状态组还是 `StatelessGroupCoordinator` 创建的无状态组：
        # PyTorch `torch.distributed.new_group` / `split_group` 创建的组都会注册进全局字典 `_world.pg_map`；
        # 而 `stateless_init_torch_distributed_process_group` 直接调 C++ `ProcessGroupGloo(...)` 构造，不在 `_world.pg_map` 中（查出来为 `None`）。
        is_stateless = _world.pg_map.get(cpu_group, None) is None

        # 彻底厘清 6 个极易混淆的 Rank / WorldSize 属性（以 2 机 8 卡 `global_world_size=8`、当前进程全局 `global_rank=5`、
        # 所属 TP=2 子组成员为 `[4, 5]` 为例逐个代入算账）：
        #   - `self.ranks`             = `[4, 5]`（本子组所有成员在全局 WORLD 中的进程号列表，按组内序号 0..world_size-1 排列）
        #   - `self.world_size`        = `2`（本子组包含的 GPU 卡数，注意不是全局 8 卡！）
        #   - `self.rank`              = `1`（当前进程在本子组 `cpu_group` 内的局部序号，等价于 `self.rank_in_group`！注意：在 `GroupCoordinator` 中
        #                                `gc.rank` 是全局序号 `5`，而在 `DeviceCommunicatorBase` 中 `comm.rank` 是组内局部序号 `1`，看代码时千万别混！）
        #   - `self.rank_in_group`     = `1`（当前进程在本子组内的局部序号 `0` 或 `1`）
        #   - `self.global_rank`       = `5`（当前进程在全局 WORLD 中的序号，`self.ranks[self.rank_in_group] == 5`）
        #   - `self.global_world_size` = `8`（全局总卡数）
        # ⚠️ 这一组映射在下方 `send` / `recv` / `gather` / `broadcast` 中至关重要：
        #    因为 `torch.distributed.send(tensor, dst, group)` 的 `dst` 参数要求传**全局序号** `self.ranks[dst]`（如 `5`），
        #    而 `PyNcclCommunicator.send(tensor, dst)` 的 `dst` 参数要求传**组内局部序号** `dst`（如 `1`）！
        if is_stateless:
            # For stateless groups, we can't use torch.distributed methods
            self.rank = cpu_group.rank()
            self.world_size = cpu_group.size()
            assert global_ranks is not None
            assert global_world_size is not None
            self.ranks = global_ranks
            self.global_rank = self.ranks[self.rank]
            self.global_world_size = global_world_size
            self.rank_in_group = self.rank
        else:
            self.rank = dist.get_rank(cpu_group)
            self.world_size = dist.get_world_size(cpu_group)
            self.ranks = dist.get_process_group_ranks(cpu_group)
            self.global_rank = dist.get_rank()
            self.global_world_size = dist.get_world_size()
            self.rank_in_group = dist.get_group_rank(self.cpu_group, self.global_rank)

        all2all_backend = None
        from vllm.config import get_current_vllm_config_or_none

        config = get_current_vllm_config_or_none()
        if config is not None:
            all2all_backend = config.parallel_config.all2all_backend

        # 严格限定只有 `unique_name` 前缀精确等于 `"ep"`（例如 `"ep:0"`，排除 `"tp:0"`、`"dp:0"`、`"eplb:0"`）且传入 `use_all2all=True` 时，
        # `self.use_all2all` 才为 `True`，后续子类 `CudaCommunicator.__init__` 才会实例化对应的 `All2AllManagerBase` 子类。
        self.is_ep_communicator = unique_name.split(":")[0] == "ep"
        self.use_all2all = self.is_ep_communicator and use_all2all
        self.all2all_backend = all2all_backend
        self.all2all_manager: All2AllManagerBase | None = None

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        # ⚠️ 真实代码行为挑明：基类默认 `dist.all_reduce` 是 **in-place 原地累加修改 `input_`**；
        # 但在 `CudaCommunicator` 中被完全重写为 **out-of-place 返回新张量**（见 `STEP15`）。
        dist.all_reduce(input_, group=self.device_group)
        return input_

    def checkpoint_prepare(self) -> None:
        """Prepare reclaimable communicator state for checkpoint (default: no-op)."""

    def checkpoint_restore(self) -> None:
        """Restore communicator state after checkpoint (default: no-op)."""

    def suspend(self) -> None:
        """Release reclaimable communicator memory (default: no-op)."""

    def resume(self) -> None:
        """Restore memory released by ``suspend`` (default: no-op)."""

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # [CUDA-COMM-DEEPDIVE: STEP05-BASE-COMMUNICATOR-CONTRACT-AND-RANKS]（续：基类 `all_gather` 默认实现，ROCm 在 `CudaCommunicator` 中直接复用此处！）
        # 明确结论：为什么不用 `dist.all_gather` (list of tensors) 或 stack，而要先把第 0 维乘以 `world_size` 再做 `reshape + movedim + reshape`？
        # 1) C10d `all_gather_into_tensor` 要求输出缓冲区必须是第 0 维拼接的连续平坦显存 `[world_size * d0, d1, ...]`，底层映射为单次 `ncclAllGather`；
        # 2) 当调用方要求沿非 0 维（如 `LogitsProcessor` 传 `dim=-1` 拼词表 `[B, V_local] -> [B, V_total]`）拼接时：
        #    假设 `world_size=2, input_size=(4, 128), dim=1`：
        #      - `output_tensor` 初始形状为 `(8, 128)`：前半 `(0..3, :)` 是 Rank 0 数据，后半 `(4..7, :)` 是 Rank 1 数据；
        #      - `.reshape((2, 4, 128))`（零拷贝改 stride 视图）-> 第 0 维代表 rank，第 1 维代表 batch，第 2 维代表 hidden；
        #      - `.movedim(0, 1)`（零拷贝交换 stride，形状变为 `(4, 2, 128)`，此时内存变得**不连续**！）；
        #      - 最后 `.reshape((4, 256))`：因前一步跨度不连续，PyTorch 在此处触发一次 GPU Device-to-Device `contiguous` 拷贝重排，最终得到每个 token 完整拼接的 `(4, 256)`！
        #    反之若 `dim == 0`，`movedim(0, 0)` 是恒等无操作，最后的 `reshape` 全程零拷贝视图返回！
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()
        input_size = input_.size()
        # NOTE: we have to use concat-style all-gather here,
        # stack-style all-gather has compatibility issues with
        # torch.compile . see https://github.com/pytorch/pytorch/issues/138795
        output_size = (input_size[0] * self.world_size,) + input_size[1:]
        # Allocate output tensor.
        output_tensor = torch.empty(
            output_size, dtype=input_.dtype, device=input_.device
        )
        # All-gather.
        dist.all_gather_into_tensor(output_tensor, input_, group=self.device_group)
        # Reshape
        output_tensor = output_tensor.reshape((self.world_size,) + input_size)
        output_tensor = output_tensor.movedim(0, dim)
        output_tensor = output_tensor.reshape(
            input_size[:dim]
            + (self.world_size * input_size[dim],)
            + input_size[dim + 1 :]
        )
        return output_tensor

    def all_gatherv(
        self,
        input_: torch.Tensor | list[torch.Tensor],
        dim: int = 0,
        sizes: list[int] | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        raise NotImplementedError

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        world_size = self.world_size
        # Bypass the function if we are using only 1 GPU.
        if world_size == 1:
            return input_
        assert -input_.dim() <= dim < input_.dim(), (
            f"Invalid dim ({dim}) for input tensor with shape {input_.size()}"
        )

        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        # Note: This will produce an incorrect answer if we don't make
        # the input_tensor contiguous. Possible bug in reduce_scatter_tensor?
        input_tensor = input_.movedim(0, dim).contiguous()

        assert input_tensor.shape[0] % world_size == 0
        chunk_size = input_tensor.shape[0] // world_size
        output_shape = (chunk_size,) + input_tensor.shape[1:]

        output_tensor = torch.empty(
            output_shape, dtype=input_tensor.dtype, device=input_tensor.device
        )

        # Perform reduce-scatter operation
        torch.distributed.reduce_scatter_tensor(
            output_tensor, input_tensor, group=self.device_group
        )

        # Reshape before returning
        return output_tensor.movedim(0, dim).contiguous()

    def reduce_scatterv(
        self, input_: torch.Tensor, dim: int = -1, sizes: list[int] | None = None
    ) -> torch.Tensor:
        raise NotImplementedError

    def gather(
        self, input_: torch.Tensor, dst: int = 0, dim: int = -1
    ) -> torch.Tensor | None:
        """
        NOTE: We assume that the input tensor is on the same device across
        all the ranks.
        NOTE: `dst` is the local rank of the destination rank.
        """
        world_size = self.world_size
        assert -input_.dim() <= dim < input_.dim(), (
            f"Invalid dim ({dim}) for input tensor with shape {input_.size()}"
        )
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        # Allocate output tensor.
        if self.rank_in_group == dst:
            gather_list = [torch.empty_like(input_) for _ in range(world_size)]
        else:
            gather_list = None
        # Gather.
        torch.distributed.gather(
            input_, gather_list, dst=self.ranks[dst], group=self.device_group
        )
        if self.rank_in_group == dst:
            output_tensor = torch.cat(gather_list, dim=dim)
        else:
            output_tensor = None
        return output_tensor

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        """Sends a tensor to the destination rank in a blocking way"""
        """NOTE: `dst` is the local rank of the destination rank."""
        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size
        torch.distributed.send(tensor, self.ranks[dst], self.device_group)

    def recv(
        self, size: torch.Size, dtype: torch.dtype, src: int | None = None
    ) -> torch.Tensor:
        """Receives a tensor from the source rank."""
        """NOTE: `src` is the local rank of the source rank."""
        if src is None:
            src = (self.rank_in_group - 1) % self.world_size

        tensor = torch.empty(size, dtype=dtype, device=self.device)
        torch.distributed.recv(tensor, self.ranks[src], self.device_group)
        return tensor

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Broadcast a tensor from source rank to all ranks."""
        if self.world_size == 1:
            return tensor
        torch.distributed.broadcast(tensor, self.ranks[src], self.device_group)
        return tensor

    def destroy(self):
        pass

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
        Dispatch the hidden states and router logits to the appropriate device.
        This is a no-op in the base class.
        """
        if extra_tensors is not None:
            return hidden_states, router_logits, extra_tensors
        return hidden_states, router_logits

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
        Dispatch the hidden states and topk weights/ids to the appropriate device.
        This is a no-op in the base class.
        """
        if extra_tensors is not None:
            return hidden_states, topk_weights, topk_ids, extra_tensors
        return hidden_states, topk_weights, topk_ids

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        """
        Combine the hidden states and router logits from the appropriate device.
        This is a no-op in the base class.
        """
        return hidden_states

    def batch_isend_irecv(self, p2p_ops: list):
        raise NotImplementedError
