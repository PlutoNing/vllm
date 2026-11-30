# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from typing import Any

import torch
from torch.distributed import ProcessGroup

from vllm.distributed.utils import pickle
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.platforms.interface import CpuArchEnum

from .base_device_communicator import DeviceCommunicatorBase

logger = init_logger(__name__)


# 面向多核 CPU 推理后端（x86_64 / AArch64 / PowerPC / s390x）的专用设备通信器。
# 上游由 GroupCoordinator.__init__ 在 CPU 平台且并行组 world_size > 1 时实例化并持有；
# 下游采用双引擎策略：对于单机内的张量并行（tp）与流水线并行（pp）组，优先挂载基于 POSIX 共享内存与 OpenMP 向量化指令的
# _CPUSHMDistributed（底层对应 csrc/cpu/shm.cpp），绕过 PyTorch Gloo 的 TCP Socket 内核协议栈拷贝与锁竞争；
# 若跨物理机或不满足共享内存一致性条件，则无缝回退到标准 torch.distributed (Gloo) 模块。
class CpuCommunicator(DeviceCommunicatorBase):
    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
        use_all2all: bool = False,
    ):
        # 初始化 CPU 通信器：先完成父类 Rank 拓扑解析，再判定是否启用 C++ POSIX 共享内存加速后端及 MoE All2All 管理器。
        # 由 GroupCoordinator.__init__ 在创建多进程 CPU 并行组时调用。
        super().__init__(
            cpu_group, device, device_group, unique_name, use_all2all=use_all2all
        )
        # 默认将底层通信分派目标设为标准 torch.distributed（Gloo 后端），作为所有不支持共享内存场景的安全基线。
        self.dist_module = torch.distributed

        # 启用高性能 C++ POSIX 共享内存通信后端（_CPUSHMDistributed）必须同时满足四个条件：
        #   1. CPU 架构属于已实现 SIMD 向量化与内存屏障适配的四大主流架构（X86 / ARM / POWERPC / S390X）；
        #   2. vLLM C++ CPU 扩展已编译并注册了 torch.ops._C.init_shm_manager 算子；
        #   3. 当前组是延迟敏感的 "tp*"（高频 all_reduce / all_gather）或 "pp*"（高频 send/recv_tensor_dict）并行组；
        #   4. 本组内所有进程计算出的共享内存组名完全一致（确保都在同一实例命名空间下且环境变量 VLLM_DIST_IDENT 未发生不一致）。
        if (
            (
                current_platform.get_cpu_architecture() == CpuArchEnum.X86
                or current_platform.get_cpu_architecture() == CpuArchEnum.ARM
                or current_platform.get_cpu_architecture() == CpuArchEnum.POWERPC
                or current_platform.get_cpu_architecture() == CpuArchEnum.S390X
            )
            and hasattr(torch.ops._C, "init_shm_manager")
            and (unique_name.startswith("tp") or unique_name.startswith("pp"))
            and self._all_group_ranks_share_shm_group_name()
        ):
            # 满足全部准入条件：用 _CPUSHMDistributed 替换 self.dist_module（两者暴露兼容的 all_reduce / gather / all_gather_into_tensor 方法签名）。
            self.dist_module = _CPUSHMDistributed(self)
        elif unique_name.startswith("tp") or unique_name.startswith("pp"):
            # 若属于 tp/pp 组但未通过上述门禁（如组内进程环境变量标识不一致或未编译 SHM 算子），记录日志并保留默认的 torch.distributed。
            logger.info(
                "CPU SHM communicator disabled for group %s: ranks do not share "
                "the same SHM group name, falling back to torch.distributed.",
                unique_name,
            )

        # send/recv tensor_dict is only supported through the SHM communicator backend
        # 标记是否支持基于共享内存的整包张量字典同步收发快路径：
        # 上游 GroupCoordinator.__init__ 会读取此标志设置 use_cpu_custom_send_recv，为 True 时 PP 流水线 Stage 间传递
        # IntermediateTensors 将跳过 Gloo 元数据拆包和逐张量异步通信，直接走下方 send_tensor_dict / recv_tensor_dict。
        self.supports_tensor_dict = isinstance(self.dist_module, _CPUSHMDistributed)

        # 若当前通信器属于专家并行组（"ep:*"）且启用了 MoE All2All：
        # CPU 平台没有 GPU 专属的 DeepEP / NVSHMEM / MNNVL 硬件，因此强制使用基于通用 AllGatherv + ReduceScatterv 的 AgRsAll2AllManager。
        if self.use_all2all:
            if self.all2all_backend not in (
                "naive",
                "allgather_reducescatter",
            ):  # type: ignore[has-type]
                logger.warning(
                    "`%s` all2all manager is not supported on CPU. "
                    "Falling back to `allgather_reducescatter` manager.",
                    self.all2all_backend,  # type: ignore[has-type]
                )
            from .all2all import AgRsAll2AllManager

            self.all2all_manager = AgRsAll2AllManager(self.cpu_group)
            logger.info("Using allgather_reducescatter all2all manager.")

    def _all_group_ranks_share_shm_group_name(self) -> bool:
        """
        CPUSHM requires all ranks in this group to agree on one SHM group name.
        This is a lightweight consistency check for VLLM_DIST_IDENT/name inputs.
        """
        # 校验本组内所有进程各自拼装出的 POSIX 共享内存文件名前缀是否严格相同。
        # 若不同进程拿到的 VLLM_DIST_IDENT 不同，后续 join_shm_manager 调用 shm_open 打开对端共享内存文件时会因找不到文件直接崩溃，
        # 因此在创建共享内存前先通过 Gloo all_gather_object 汇总全组字符串，去重集合长度为 1 才放行。
        local_name = _CPUSHMDistributed.make_group_name(self)
        names: list[str] = [""] * self.world_size
        torch.distributed.all_gather_object(
            names,
            local_name,
            group=self.device_group,
        )
        return len(set(names)) == 1

    def all_reduce(self, input_):
        # 对输入 CPU 张量执行跨进程原地（in-place）求和归约并返回该张量。
        # 根据构造期的路由结果，self.dist_module 可能是 _CPUSHMDistributed（走 OpenMP 共享内存向量化归约）或 torch.distributed（走 Gloo）。
        self.dist_module.all_reduce(input_, group=self.device_group)
        return input_

    def gather(
        self, input_: torch.Tensor, dst: int = 0, dim: int = -1
    ) -> torch.Tensor | None:
        """
        NOTE: We assume that the input tensor is on the same device across
        all the ranks.
        NOTE: `dst` is the local rank of the destination rank.
        """
        # 将组内所有进程的张量收集到组内局部序号为 dst 的目标进程上，并沿维度 dim 拼接返回；非目标进程返回 None。
        # 与父类 DeviceCommunicatorBase.gather 逻辑结构一致，区别在于底层调用转发给多态的 self.dist_module.gather 以利用共享内存加速。
        world_size = self.world_size
        assert -input_.dim() <= dim < input_.dim(), (
            f"Invalid dim ({dim}) for input tensor with shape {input_.size()}"
        )
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        # Allocate output tensor.
        # 仅在目标接收进程上预分配 world_size 个与 input_ 同形状的空张量接收槽位。
        if self.rank_in_group == dst:
            gather_list = [torch.empty_like(input_) for _ in range(world_size)]
        else:
            gather_list = None

        # Gather.
        # 注意此处传入的是全局进程号 self.ranks[dst]（兼容 torch.distributed.gather 接口契约；
        # 若底层是 _CPUSHMDistributed.gather，它内部会再通过 get_group_rank 转回局部序号传给 C++ shm_gather）。
        self.dist_module.gather(
            input_, gather_list, dst=self.ranks[dst], group=self.device_group
        )

        if self.rank_in_group == dst:
            output_tensor = torch.cat(gather_list, dim=dim)
        else:
            output_tensor = None
        return output_tensor

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # 收集组内所有进程的等长 CPU 张量并沿维度 dim 拼接成完整新张量返回。
        # 先委托 self.dist_module.all_gather_into_tensor 按第 0 维平铺收集，再通过 reshape + movedim + reshape 调整到目标拼接维度 dim。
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
        self.dist_module.all_gather_into_tensor(
            output_tensor, input_, group=self.device_group
        )

        # Reshape
        output_tensor = output_tensor.reshape((self.world_size,) + input_size)
        output_tensor = output_tensor.movedim(0, dim)
        output_tensor = output_tensor.reshape(
            input_size[:dim]
            + (self.world_size * input_size[dim],)
            + input_size[dim + 1 :]
        )
        return output_tensor

    def send_tensor_dict(
        self,
        tensor_dict: dict[str, torch.Tensor | Any],
        dst: int,
    ) -> None:
        # 通过共享内存直传通道向组内局部目标进程 dst 同步发送整个张量字典。
        # 上游调用方为 GroupCoordinator.send_tensor_dict 与 isend_tensor_dict（当 use_cpu_custom_send_recv 为 True 时，主要服务 CPU PP 流水线并行）。
        if not self.supports_tensor_dict:
            raise NotImplementedError(
                "CpuCommunicator does not support tensor dict fastpath with "
                "torch.distributed backend."
            )
        return self.dist_module.send_tensor_dict(tensor_dict, dst)

    def recv_tensor_dict(
        self,
        src: int,
    ) -> dict[str, torch.Tensor | Any]:
        # 通过共享内存直传通道从组内局部源进程 src 同步接收并还原张量字典，与上方 send_tensor_dict 配对使用。
        # 上游调用方为 GroupCoordinator.irecv_tensor_dict（及外层封装 recv_tensor_dict）。
        if not self.supports_tensor_dict:
            raise NotImplementedError(
                "CpuCommunicator does not support tensor dict fastpath with "
                "torch.distributed backend."
            )
        return self.dist_module.recv_tensor_dict(src)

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
        # 重写基类空操作：将整体式 MoE 层的路由前张量分发委托给构造期创建的 AgRsAll2AllManager。
        assert self.all2all_manager is not None
        return self.all2all_manager.dispatch_router_logits(
            hidden_states,
            router_logits,
            is_sequence_parallel,
            extra_tensors,
        )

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
        # 重写基类空操作：将模块化 MoE 层的 Top-K 路由后张量分发委托给 AgRsAll2AllManager。
        assert self.all2all_manager is not None
        return self.all2all_manager.dispatch(
            hidden_states,
            topk_weights,
            topk_ids,
            is_sequence_parallel,
            extra_tensors=extra_tensors,
        )

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        """
        Combine the hidden states and router logits from the appropriate device.
        This is a no-op in the base class.
        """
        # 重写基类空操作：将 MoE 专家计算后的结果合并委托给 AgRsAll2AllManager。
        assert self.all2all_manager is not None
        return self.all2all_manager.combine(
            hidden_states,
            is_sequence_parallel,
        )


# CPU 共享内存分布式通信后端的 Python 适配层，底层一对一绑定 C++ SHMManager 单例句柄（定义于 csrc/cpu/shm.cpp）。
# 该类特意模仿了 torch.distributed 模块在 all_reduce / gather / all_gather_into_tensor 上的函数签名，
# 使外层 CpuCommunicator 可以通过 self.dist_module 多态无缝切换而无需在每个通信方法里写分支判断。
class _CPUSHMDistributed:
    def __init__(self, communicator: CpuCommunicator):
        # 为所属的 CpuCommunicator 生成全局唯一的 POSIX 共享内存文件名前缀，并执行全组两阶段共享内存映射握手。
        self.communicator = communicator

        self.group_name = self.make_group_name(communicator)

        # 完成底层 C++ SHMManager 的创建与跨进程 mmap 挂载，保存返回的整数槽位索引句柄（SingletonInstances 数组下标）。
        self.handle = self._init_cpu_shm()

    @staticmethod
    def make_group_name(communicator: CpuCommunicator) -> str:
        # 构造当前通信组在 /dev/shm 下的唯一共享内存命名前缀，格式示例："<UUID>-tp:0-[0-1-2-3]-cpushm"。
        # 包含三层隔离维度以避免冲突：
        #   1. VLLM_DIST_IDENT：单台物理机启动多个独立 vLLM 服务实例时的实例级隔离 UUID；
        #   2. unique_name（如 "tp:0", "pp:0"）：同一实例内不同类型并行组之间的隔离；
        #   3. group_ranks（如 "[0-1]" vs "[2-3]"）：同一并行类型下不同子组之间的隔离。
        # C++ 侧 SHMManager 会在此前缀后继续拼接 "_<local_rank>" 生成每个进程负责创建的共享内存文件名。
        instance_identifier = os.environ["VLLM_DIST_IDENT"]
        unique_name = communicator.unique_name
        instance_identifier = f"{instance_identifier}-{unique_name}"
        group_ranks = [str(rank) for rank in communicator.ranks]
        shm_group_identifier = f"[{'-'.join(group_ranks)}]"
        return f"{instance_identifier}-{shm_group_identifier}-cpushm"

    def _init_cpu_shm(self) -> int:
        # 协调组内所有 CPU 进程集体初始化并互相挂载 POSIX 共享内存段，返回本进程的 C++ SHMManager 句柄。
        # 第一步：协商全组统一的 OpenMP 通信线程数 thread_num。
        # C++ 侧（csrc/cpu/shm.cpp）要求组内每个进程的 ThreadSHMContext 数组长度严格相等（第 i 号线程直接跨进程轮询对端第 i 号线程的时间戳），
        # 若各进程绑核数或 OMP_NUM_THREADS 配置略有差异，必须通过 MIN 归约取全组最小线程数，否则 join_shm_manager 中的 TORCH_CHECK_EQ 会直接报错。
        thread_num_tensor = torch.tensor(
            [torch.get_num_threads()],
            dtype=torch.int64,
        )
        torch.distributed.all_reduce(
            thread_num_tensor,
            op=torch.distributed.ReduceOp.MIN,
            group=self.communicator.device_group,
        )
        thread_num = thread_num_tensor.item()

        # 第二步：本进程调用 C++ init_shm_manager 创建属于本 rank 的共享内存文件（shm_open(O_CREAT|O_EXCL) + ftruncate + mmap），
        # 并在头部原地构造 thread_num 个 64B 对齐的 ThreadSHMContext 控制块（后跟每线程 4MB 双缓冲数据区）。
        handle = torch.ops._C.init_shm_manager(
            self.group_name,
            self.communicator.world_size,
            self.communicator.rank,
            thread_num,
        )
        # 第一道全局屏障：确保组内所有进程都已在 /dev/shm 中创建并初始化好各自的共享内存文件，防止快进程提前去打开慢进程尚未创建的文件报 ENOENT。
        torch.distributed.barrier(self.communicator.device_group)
        # 第三步：调用 C++ join_shm_manager 打开并 mmap 本组其余所有对端 rank 的共享内存文件，将对端每线程的控制块与缓冲区指针填入本地路由表。
        torch.ops._C.join_shm_manager(
            handle,
            self.group_name,
        )
        # 第二道全局屏障：确保所有进程都已经完成 mmap 挂载后才允许开始执行数据面通信（同时即便后续某进程异常退出触发 shm_unlink，已挂载的虚拟内存映射依然有效）。
        torch.distributed.barrier(self.communicator.device_group)

        return handle

    def all_reduce(
        self, input: torch.Tensor, group: ProcessGroup | None = None
    ) -> None:
        # 调用 C++ shm_allreduce（csrc/cpu/shm.cpp）：多线程分块通过 Non-temporal store 写入本地共享内存，
        # 跨进程自旋等待对端时间戳就绪后，用 Streaming load 读取各对端数据升格为 FP32 向量累加并原地写回 input（支持组大小 2/3/4/8）。
        torch.ops._C.shm_allreduce(self.handle, input)

    def gather(
        self,
        input: torch.Tensor,
        gather_list: list[torch.Tensor] | None,
        dst: int = -1,
        group: ProcessGroup | None = None,
    ) -> None:
        # 调用 C++ shm_gather 将各进程的连续张量 input 收集到目标进程的 gather_list 中。
        # 坐标系转换：外层 CpuCommunicator.gather 按 c10d 习惯把目标进程转成了全局序号 dst 传入，
        # 而 C++ shm_gather_impl 内部用局部序号索引 shm_contexts[0..world_size-1]，因此此处必须用 get_group_rank 转回组内局部序号。
        # Note: different from the torch gather, here we use local dst rank.
        torch.ops._C.shm_gather(
            self.handle,
            input,
            gather_list,
            torch.distributed.get_group_rank(group, dst),
        )

    def all_gather_into_tensor(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        group: ProcessGroup | None = None,
    ) -> None:
        # 调用 C++ shm_all_gather：在 C++ 内部将连续输出张量 output 按每个进程 input.numel() 切分成 world_size 个指针槽位，
        # 复用 shm_gather_impl（将每个进程自身的 rank 作为汇聚目标）并行拉取全组所有对端的共享内存分片拼入 output。
        torch.ops._C.shm_all_gather(self.handle, input, output)

    def send_tensor_dict(
        self,
        tensor_dict: dict[str, torch.Tensor | Any],
        dst: int,
    ) -> None:
        # 将纯张量字典编码为紧凑张量列表，经 C++ 共享内存点对点通道同步发送给组内局部目标进程 dst。
        # 为什么需要把 key_list 和各张量的多维形状 size_list 单独 pickle 成最后一个 uint8 张量附在末尾？
        # 因为底层 C++ TensorListMeta（见 csrc/cpu/shm.cpp）为保持 64B 定长结构只记录每个张量的总字节数 tensor_bytes 和元素类型 tensor_types，
        # 接收端生成出来的是一维扁平张量（torch::empty({elem_num})），不携带字典键名与原始高维 shape！
        # 因此发送端将 [key_list, size_list] 序列化为一个一维 uint8 CPU 张量追加到 value_list 尾部一并传输（注意加上此元数据张量与 C++ 头部的
        # TensorListMeta 占位张量后，单次最多支持 MAX_P2P_SEND_TENSOR_NUM - 2 = 6 个业务张量）。
        key_list = list(tensor_dict.keys())
        value_list = list(tensor_dict.values())
        size_list = []
        for v in value_list:
            if not isinstance(v, torch.Tensor):
                raise RuntimeError("CpuCommunicator only supports sending tensors.")
            size_list.append(v.size())
        key_size_tensor = torch.frombuffer(
            pickle.dumps([key_list, size_list]), dtype=torch.uint8
        )
        value_list.append(key_size_tensor)

        torch.ops._C.shm_send_tensor_list(self.handle, value_list, dst)

        return None

    def recv_tensor_dict(
        self,
        src: int,
    ) -> dict[str, torch.Tensor | Any]:
        # 从组内局部源进程 src 经 C++ 共享内存通道同步接收扁平张量列表，并结合尾部元数据张量零拷贝还原出完整的字典结构。
        tensor_list = torch.ops._C.shm_recv_tensor_list(self.handle, src)

        # 切分出前 N 个业务数据的一维扁平张量，以及最后一个承载 [key_list, size_list] 序列化字节流的 uint8 张量。
        value_list: list[torch.Tensor] = tensor_list[:-1]
        key_size_tensor = tensor_list[-1]

        # 反序列化恢复原始键名列表与多维形状列表，校验数量匹配后，对每个一维张量调用 .view(size) 零拷贝还原高维形状装入字典返回。
        key_size = pickle.loads(key_size_tensor.numpy().tobytes())
        key_list = key_size[0]
        size_list = key_size[1]
        assert len(key_list) == len(size_list)
        assert len(key_list) == len(value_list)

        tensor_dict: dict[str, torch.Tensor] = {}
        for key, size, t in zip(key_list, size_list, value_list):
            tensor_dict[key] = t.view(size)
        return tensor_dict
