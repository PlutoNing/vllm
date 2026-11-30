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
# 弱值字典会自动清除条目，不会阻碍底层对象析构。
class Cache:
    def __init__(self):
        # 初始化空弱值字典与可重入互斥锁，在 All2AllManager 子类构造阶段调用。
        self._cache: WeakValueDictionary = WeakValueDictionary()
        # 使用可重入锁 RLock 而非普通 Lock：若外部构造回调 func 在初始化过程中间接再次查询同一缓存，同线程可安全重入而不发生自死锁。
        self._lock = threading.RLock()  # Reentrant lock for thread safety

    def get_or_create(self, kwargs, func):
        # 根据参数字典 kwargs 查找已缓存的通信句柄；若未命中或已被 GC 回收，则调用工厂函数 func 创建新实例并缓存。
        # 由 DeepEPHT / DeepEPLL / DeepEPV2 / Mori 等管理器的 get_handle 方法在构建每个 MoE 层时调用。
        # 将无序字典 kwargs 按键名排序后转为不可变元组，使其可作为字典的哈希键（要求 kwargs 的所有值本身也是可哈希标量或进程组对象）。
        # Create a hashable key from the kwargs
        key = tuple(sorted((k, v) for k, v in kwargs.items()))

        # 加锁保证多线程并发构建模型层时不会针对同一配置重复执行集体通信缓冲区分配（否则跨卡握手次数错位会导致死锁）。
        with self._lock:
            instance = self._cache.get(key)
            if instance is None:
                # 缓存未命中时调用工厂函数构造底层 C++ 通信句柄，并存入弱值字典（调用方拿到返回值并保存在算子属性中即形成强引用）。
                instance = func(**kwargs)
                self._cache[key] = instance
            return instance


# MoE（混合专家）跨卡 All-to-All 通信资源与生命周期管理器的统一抽象基类。
# 它与 DeviceCommunicatorBase 是组合关系而非继承关系：仅当并行组为专家并行组（unique_name 前缀为 "ep"）且开启 use_all2all 时，
# 设备通信器（如 CudaCommunicator / CpuCommunicator）才会在内部实例化一个具体的 All2AllManagerBase 子类并挂在 self.all2all_manager 上。
# 子类按职责分为两类实现模式：
#   1. 直接张量转发模式（AgRsAll2AllManager）：直接实现 dispatch / dispatch_router_logits / combine 完成跨卡收集与归约；
#   2. 底层句柄托管模式（DeepEP / DeepEPv2 / NixlEP / MoRI / FlashInfer NVLink）：通过 get_handle() 向 MoE 算子层（PrepareAndFinalize）
#      提供共享的 C++ / RDMA 通信缓冲区句柄，同时集中承担 SM 数量配额调节、节点故障检测、弹性扩缩容两阶段建连以及进程快照卸载等控制面职责。
class All2AllManagerBase:
    rank: int
    world_size: int

    def __init__(self, cpu_group, tcp_store_group=None):
        # 初始化所有 All2All 后端共用的进程组拓扑属性，并探测当前 EP 组是否跨越多个物理机器节点。
        # 由具体子类在各自的 __init__ 开头通过 super().__init__ 调用。
        # cpu_group 为本 EP 组的 Gloo 控制面组；tcp_store_group 仅在无状态组（如弹性 EP 的 StatelessGroupCoordinator）下非空。
        self.cpu_group = cpu_group
        self.tcp_store_group = tcp_store_group

        # compute some common properties
        # 延迟导入 parallel_state 辅助函数，打破 base_device_communicator 与 parallel_state 之间的模块顶层循环导入。
        from vllm.distributed.parallel_state import (
            get_dp_group,
            get_tp_group,
            in_the_same_node_as,
        )

        # all2all lives in ep group, which is merged from dp and tp group
        # EP 组在 initialize_model_parallel 中排在 DP 组和 TP 组之后创建，成员由 DP * PCP * TP 展平合并而成。
        # 因此此时可以直接获取已就绪的 dp_group 和 tp_group，但不能调用 get_ep_group()（因为外层 _EP 全局变量此刻尚未完成构造赋值），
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
        # 探测本 EP 组内的所有进程是否位于同一台物理服务器上，结果保存在 self.internode 中供子类决定是否分配跨机 RDMA 缓冲区与队列对：
        # in_the_same_node_as 由组内 0 号进程在本地 POSIX 共享内存（/dev/shm）创建内存块写入校验串并广播名称，
        # 只要组内有任何一个进程在其他机器上打不开该共享内存，返回列表中就会出现 False，all(...) 为 False，取反后 self.internode 为 True。
        if tcp_store_group is None:
            self.internode = not all(in_the_same_node_as(cpu_group, source_rank=0))
        else:
            # 无状态组没有注册到全局 torch.distributed 表中，改用基于 TCPStore 的 StatelessProcessGroup 执行同机探测。
            self.internode = not all(
                in_the_same_node_as(tcp_store_group, source_rank=0)
            )

        # 默认不支持在线容错恢复；仅具备硬件级超时检测与故障节点掩码隔离能力的子类（DeepEPLLAll2AllManager、NixlEPAll2AllManager）会将其置为 True。
        self.support_fault_tolerance = False

    def get_handle(self, kwargs):
        # 根据当前 MoE 层的结构参数 kwargs（如 hidden_dim、max_num_tokens、专家数等）获取或创建底层 C++ 通信缓冲区句柄。
        # 由 all2all_utils.maybe_make_prepare_finalize 在构建每一层 MoE 的 PrepareAndFinalize 组件时调用；基类强制子类按需实现。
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
        # 在尚未计算 Top-K 路由权重前，将激活张量 hidden_states、路由器原始输出 router_logits（及可选量化缩放因子 extra_tensors）跨卡分发。
        # 供内部自带路由计算的整体式（Monolithic）MoE 算子通过 get_ep_group().dispatch_router_logits(...) 调用，由 AgRsAll2AllManager 具体实现。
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
        # 在完成 Top-K 门控计算后，将 token 激活值、选中的专家权重 topk_weights、专家编号 topk_ids 及附加张量（如量化 scale、LoRA 映射）分发到对应设备。
        # 供模块化（Modular）MoE 算子在专家前向计算前通过 get_ep_group().dispatch(...) 调用，由 AgRsAll2AllManager 具体实现。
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
        # 查询底层通信缓冲区记录的 EP 各节点存活掩码（返回长度为活跃 EP 卡数的 int32 GPU 张量：0 表示正常存活，1 表示超时失联或已被隔离）。
        # 当模型执行器检测到通信故障后，由 AsyncModelRunnerOutput.get_output() 等调用以定位具体故障节点列表。
        raise NotImplementedError

    def query_fault(self) -> torch.Tensor:
        """Return a scalar bool tensor, True if a new fault appeared.

        Compares the current mask against the baseline recorded at the last
        recovery point.
        """
        # 检查自上一次恢复基线以来是否新出现了通信超时故障节点，返回设备端标量布尔张量。
        # 在开启容错（check_ep_fault）时，由每步推理末尾的异步输出流调用并异步拷回 CPU，避免阻塞主计算流。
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
        # 进程快照（Checkpoint）导出前的钩子：由 CudaCommunicator.checkpoint_prepare 调用，用于释放无法直接跨快照保存的跨进程硬件映射。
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
        # 用于在扩缩容正式生效前预先向新增节点建立底层网络连接但保持掩码屏蔽，不影响线上正在运行的旧组推理请求。
        pass

    def commit_ep_size(self) -> None:
        # 弹性专家并行扩缩容第二阶段（提交阶段）：在完成权重迁移和路由表更新后调用，正式断开缩容节点或解除扩容节点的掩码使其参与通信。
        pass

    @contextmanager
    def mask_remote_ranks(self) -> Iterator[None]:
        # 临时屏蔽所有远端 EP 节点的上下文管理器，仅保留本卡自身可用（默认空实现，由 NixlEPAll2AllManager 具体实现）。
        # 用于弹性扩缩容后重新执行本地 dummy_run 预热和 CUDA Graph 捕图时，阻止预热假数据向远端节点发起真实的跨网 RDMA 传输。
        yield


# 全框架硬件设备通信器的统一抽象根类。
# 上游由 GroupCoordinator.__init__ 或 StatelessGroupCoordinator.__init__ 在并行组 world_size > 1 且 use_device_communicator=True 时创建；
# 下游派生出 GPU 端的 CudaCommunicator（覆盖 NVIDIA CUDA 与 AMD ROCm）与 CPU 端的 CpuCommunicator 等子类。
# 基类本身基于标准 PyTorch torch.distributed (c10d) 提供了集体通信与点对点收发的默认实现，当特定平台未重写某方法（例如 CudaCommunicator 未重写 gather）
# 或底层加速库被禁用时，可直接回退复用基类的标准实现。
class DeviceCommunicatorBase:
    """
    Base class for device-specific communicator.
    It can use the `cpu_group` to initialize the communicator.
    If the device has PyTorch integration (PyTorch can recognize its
    communication backend), the `device_group` will also be given.
    """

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
        # 解析并统一记录本通信器绑定的目标设备、控制面/数据面进程组、全局与组内局部 Rank 映射，以及 MoE All2All 启用开关。
        # 由各平台子类（CudaCommunicator、CpuCommunicator）在各自 __init__ 首行通过 super().__init__ 调用。
        self.device = device or torch.device("cpu")
        self.cpu_group = cpu_group
        self.device_group = device_group
        self.unique_name = unique_name

        # Check if this is a stateless process group
        from torch.distributed.distributed_c10d import _world

        # 判别传入的 cpu_group 是常规有状态进程组还是 StatelessGroupCoordinator（如弹性 EP）直接构造的无状态组：
        # 通过 torch.distributed.new_group 创建的常规组都会登记在 c10d 全局表 _world.pg_map 中；
        # 而直接调用底层 C++ ProcessGroupGloo 构造的无状态组不在 _world.pg_map 中（查询返回 None），不能对其调用 dist.get_rank 等全局函数。
        is_stateless = _world.pg_map.get(cpu_group, None) is None

        # 计算并保存 6 个核心拓扑属性（以 2 机 8 卡 global_world_size=8、当前进程全局号 5、所属 TP=2 子组成员 [4, 5] 为例）：
        #   - self.ranks             = [4, 5]：本子组所有成员在全局 WORLD 中的进程号列表，按组内局部序号 0..world_size-1 排列；
        #   - self.world_size        = 2：本子组包含的设备数（非全局总设备数 8）；
        #   - self.rank              = 1：当前进程在本子组内的局部序号，等价于 self.rank_in_group
        #                                （注意对比：GroupCoordinator.rank 存的是全局序号 5，而此处 DeviceCommunicatorBase.rank 存的是组内局部序号 1）；
        #   - self.rank_in_group     = 1：当前进程在本子组内的局部序号；
        #   - self.global_rank       = 5：当前进程在全局 WORLD 中的序号（满足 self.ranks[self.rank_in_group] == 5）；
        #   - self.global_world_size = 8：全局总进程数。
        # 这组映射用于抹平不同底层通信库的坐标系差异：torch.distributed.send/recv/gather/broadcast 的目标参数要求传全局序号 self.ranks[dst]，
        # 而 PyNcclCommunicator 等底层库要求直接传组内局部序号 dst。
        if is_stateless:
            # 无状态组分支：直接调用 C++ ProcessGroup 对象自身的方法读取组内 rank 和 size，并使用调用方显式传入的全局拓扑列表。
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
            # 常规有状态组分支：通过 torch.distributed 全局 API 查询本子组及全局 WORLD 的进程编号映射。
            self.rank = dist.get_rank(cpu_group)
            self.world_size = dist.get_world_size(cpu_group)
            self.ranks = dist.get_process_group_ranks(cpu_group)
            self.global_rank = dist.get_rank()
            self.global_world_size = dist.get_world_size()
            self.rank_in_group = dist.get_group_rank(self.cpu_group, self.global_rank)

        # 从当前上下文配置中读取用户指定的 MoE All2All 通信后端名称（如 "naive", "deepep_low_latency" 等；在纯单元测试无全局配置时保持 None）。
        all2all_backend = None
        from vllm.config import get_current_vllm_config_or_none

        config = get_current_vllm_config_or_none()
        if config is not None:
            all2all_backend = config.parallel_config.all2all_backend

        # 严格校验组名前缀精确等于 "ep"（如 "ep:0"，排除 "tp:0"、"dp:0"、"eplb:0"）且上层显式传入 use_all2all=True 时，
        # 才将 self.use_all2all 置为 True，通知后续子类 __init__ 实例化对应的 All2AllManagerBase 管理器。
        self.is_ep_communicator = unique_name.split(":")[0] == "ep"
        self.use_all2all = self.is_ep_communicator and use_all2all
        self.all2all_backend = all2all_backend
        self.all2all_manager: All2AllManagerBase | None = None

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        # 基类默认的跨组求和实现：直接在数据面进程组 self.device_group 上调用 PyTorch 原生 dist.all_reduce。
        # 注意语义差异：此处 dist.all_reduce 会原地（in-place）修改 input_ 的内存并返回它；
        # 而在子类 CudaCommunicator.all_reduce 中被重写为非原地（out-of-place）分配并返回全新输出张量，以适配 PyTorch Custom Op 函数化要求。
        dist.all_reduce(input_, group=self.device_group)
        return input_

    def checkpoint_prepare(self) -> None:
        """Prepare reclaimable communicator state for checkpoint (default: no-op)."""
        # 导出进程级快照前的默认空钩子，不需要特殊卸载处理的后端无需重写。

    def checkpoint_restore(self) -> None:
        """Restore communicator state after checkpoint (default: no-op)."""
        # 进程级快照恢复后的默认空钩子。

    def suspend(self) -> None:
        """Release reclaimable communicator memory (default: no-op)."""
        # 引擎进入睡眠模式（Sleep Mode）释放通信器内部缓存显存的默认空钩子，由 CudaCommunicator 重写对接 ncclCommSuspend。

    def resume(self) -> None:
        """Restore memory released by ``suspend`` (default: no-op)."""
        # 引擎从睡眠模式唤醒恢复通信器显存的默认空钩子，由 CudaCommunicator 重写对接 ncclCommResume。

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # 基类默认的等长全收集实现：收集本组所有 rank 的 input_ 并沿指定维度 dim 拼接成新张量返回。
        # 调用方包括：未启用 PyNCCL 时的兜底路径，以及 CudaCommunicator 在 AMD ROCm 平台上为避免额外拷贝直接通过 super().all_gather 复用的主路径。
        # 将负数维度索引（如默认的 -1 表示最后一维）转换为非负正索引，便于后续切片拼接输出形状元组。
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()
        input_size = input_.size()
        # NOTE: we have to use concat-style all-gather here,
        # stack-style all-gather has compatibility issues with
        # torch.compile . see https://github.com/pytorch/pytorch/issues/138795
        # c10d 的 all_gather_into_tensor 要求输出缓冲区按各 rank 顺序沿第 0 维首尾相接平铺，因此初始分配形状为 (world_size * d0, d1, ...)。
        output_size = (input_size[0] * self.world_size,) + input_size[1:]
        # Allocate output tensor.
        output_tensor = torch.empty(
            output_size, dtype=input_.dtype, device=input_.device
        )
        # All-gather.
        # 执行单次底层连续内存收集：执行完毕后 output_tensor 前 d0 行来自 rank 0，接着 d0 行来自 rank 1，依此类推。
        dist.all_gather_into_tensor(output_tensor, input_, group=self.device_group)
        # Reshape
        # 将第 0 维拆解为独立的 (world_size, d0, d1, ...) 视图（零拷贝），然后用 movedim(0, dim) 把代表 rank 的第 0 维交换到目标维度 dim 的位置：
        #   - 若 dim == 0：movedim(0, 0) 为恒等变换，步长仍连续，末尾 reshape 全程零拷贝直接返回视图；
        #   - 若 dim != 0（例如词表拼接 dim=1，输入 (4, 128)，world_size=2）：movedim 后形状为 (4, 2, 128) 且内存跨度不再连续，
        #     末尾 reshape((4, 256)) 会由 PyTorch 自动触发一次设备内内存重排拷贝，最终得到每个样本特征完整拼接的连续张量。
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
        # 支持各 rank 第 0 维长度不等（sizes）或批量张量列表的全收集抽象接口；基类不提供默认实现，由 CudaCommunicator 重写实现。
        raise NotImplementedError

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # 基类默认的归约切分实现：跨组对 input_ 求和，并将求和结果沿 dim 维均分为 world_size 份，返回当前 rank 对应的那一份新张量。
        world_size = self.world_size
        # Bypass the function if we are using only 1 GPU.
        # 单设备组无需通信，直接原样返回输入张量。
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
        # 必须先把目标切分维度 dim 移到第 0 维并调用 .contiguous() 强制转为物理连续内存：
        # 因为底层 reduce_scatter_tensor 直接按裸指针物理地址把输入均分为 world_size 段连续内存块分别归约给各 rank，
        # 若 dim != 0 时只改 stride 视图而不做物理重排，各 rank 拿到的将是按旧第 0 维切出的错误数据块。
        input_tensor = input_.movedim(0, dim).contiguous()

        # 校验切分维度长度可被组大小整除，并分配当前 rank 接收的 1 / world_size 分片输出张量。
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
        # 归约切分完成后，将位于第 0 维的分片维移回调用方期望的原始维度 dim，并保证输出张量物理连续。
        return output_tensor.movedim(0, dim).contiguous()

    def reduce_scatterv(
        self, input_: torch.Tensor, dim: int = -1, sizes: list[int] | None = None
    ) -> torch.Tensor:
        # 支持各 rank 输出分片长度不等（sizes）的变长归约切分抽象接口，由 CudaCommunicator 重写实现。
        raise NotImplementedError

    def gather(
        self, input_: torch.Tensor, dst: int = 0, dim: int = -1
    ) -> torch.Tensor | None:
        """
        NOTE: We assume that the input tensor is on the same device across
        all the ranks.
        NOTE: `dst` is the local rank of the destination rank.
        """
        # 将组内所有 rank 的等长张量收集到组内局部序号为 dst 的目标进程上，并沿维度 dim 拼接。
        # 注意 CudaCommunicator 未重写本方法，GPU 端调用 tensor_model_parallel_gather 时直接走本实现。
        world_size = self.world_size
        assert -input_.dim() <= dim < input_.dim(), (
            f"Invalid dim ({dim}) for input tensor with shape {input_.size()}"
        )
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        # Allocate output tensor.
        # 仅目标接收进程（rank_in_group == dst）需要预分配长度为 world_size 的接收张量列表；其余发送进程传 None 即可节省显存。
        if self.rank_in_group == dst:
            gather_list = [torch.empty_like(input_) for _ in range(world_size)]
        else:
            gather_list = None
        # Gather.
        # 注意 torch.distributed.gather 的 dst 参数要求传全局 WORLD 进程号，因此必须通过 self.ranks[dst] 将局部序号映射为全局序号。
        torch.distributed.gather(
            input_, gather_list, dst=self.ranks[dst], group=self.device_group
        )
        # 目标进程将收齐的列表沿 dim 拼接成单个连续张量返回，其余非目标进程返回 None。
        if self.rank_in_group == dst:
            output_tensor = torch.cat(gather_list, dim=dim)
        else:
            output_tensor = None
        return output_tensor

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        """Sends a tensor to the destination rank in a blocking way"""
        """NOTE: `dst` is the local rank of the destination rank."""
        # 基类默认的点对点张量发送实现，典型用于流水线并行（PP）向下一 Stage 传递中间激活。
        # 未指定局部目标序号 dst 时，默认发往组内环状拓扑的下一个邻居 (rank_in_group + 1) % world_size。
        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size
        # 将局部序号 dst 转换为全局进程号 self.ranks[dst] 后调用 c10d send。
        torch.distributed.send(tensor, self.ranks[dst], self.device_group)

    def recv(
        self, size: torch.Size, dtype: torch.dtype, src: int | None = None
    ) -> torch.Tensor:
        """Receives a tensor from the source rank."""
        """NOTE: `src` is the local rank of the source rank."""
        # 基类默认的点对点张量接收实现，按指定形状 size 和类型 dtype 在本设备上分配新张量并从局部源节点 src 接收填充数据。
        # 未指定 src 时，默认从组内环状拓扑的上一个邻居 (rank_in_group - 1) % world_size 接收。
        if src is None:
            src = (self.rank_in_group - 1) % self.world_size

        tensor = torch.empty(size, dtype=dtype, device=self.device)
        torch.distributed.recv(tensor, self.ranks[src], self.device_group)
        return tensor

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Broadcast a tensor from source rank to all ranks."""
        # 将组内局部源节点 src 上的张量内容原地广播覆盖到本组其余所有节点的 tensor 中并返回该张量。
        if self.world_size == 1:
            return tensor
        torch.distributed.broadcast(tensor, self.ranks[src], self.device_group)
        return tensor

    def destroy(self):
        # 通信组销毁时的清理钩子，基类默认无需释放额外资源。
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
        # 基类对 MoE 路由前分发的默认恒等透传实现（单卡或未启用设备级 All2All 时原样返回输入）；
        # 在 CudaCommunicator 与 CpuCommunicator 中会被重写为断言 self.all2all_manager 非空并转发跨卡分发。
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
        # 基类对 MoE Top-K 后分发的默认恒等透传实现；子类重写后委托给 self.all2all_manager.dispatch。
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
        # 基类对 MoE 专家结果合并的默认恒等透传实现；子类重写后委托给 self.all2all_manager.combine。
        return hidden_states

    def batch_isend_irecv(self, p2p_ops: list):
        # 批量并发执行一组异步点对点收发操作（P2POp 列表）的抽象接口，由 CudaCommunicator 基于 ncclGroupStart/End 实现。
        raise NotImplementedError
