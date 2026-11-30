# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager
from typing import cast

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.distributed.device_communicators.all_reduce_utils import (
    CUSTOM_ALL_REDUCE_MAX_SIZES,
    gpu_p2p_access_check,
)
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform

# 模块导入期探测 C++ 自定义归约扩展算子（定义于 csrc/libtorch_stable/custom_all_reduce.cu）是否已编译可用；在纯 CPU 环境中置为 False。
try:
    ops.meta_size()
    custom_ar = True
except Exception:
    # For CPUs
    custom_ar = False

try:
    import torch.distributed._symmetric_memory as torch_symm_mem
except ImportError:
    torch_symm_mem = None

logger = init_logger(__name__)


def _has_local_multicast_support(device: torch.device) -> bool:
    """Return whether this CUDA device can allocate multicast memory."""
    # 探测当前单张 CUDA GPU 驱动与硬件是否支持分配 NVSwitch 多播对称显存（MNNVL / NVLS 能力探测）。
    if torch_symm_mem is None or not current_platform.is_cuda():
        return False
    if device.index is None:
        return False

    try:
        from torch._C._autograd import DeviceType
        from torch._C._distributed_c10d import _SymmetricMemory

        return _SymmetricMemory.has_multicast_support(
            DeviceType.CUDA,
            device.index,
        )
    except Exception as error:
        logger.debug("MNNVL capability probe failed: %s", error)
        return False


def _group_can_attempt_mnnvl(
    group: ProcessGroup,
    device: torch.device,
) -> bool:
    """Return whether every rank can enter the cross-node MNNVL path.

    MNNVL is available only on Blackwell-class GPUs. Local multicast support
    is necessary but does not establish that the process group spans an MNNVL
    domain; the symmetric-memory rendezvous below performs that group-level
    check. The CPU all-reduce keeps every rank on the same control-flow path
    when a heterogeneous or partially configured group is encountered.
    """
    # 集体校验跨机通信组内的每一个 rank 是否都满足尝试建立 MNNVL（多节点 NVLink）的硬件前提（Blackwell SM >= 10.0 且支持本地多播）。
    # 必须通过 CPU 组做一次 ReduceOp.MIN 归约的原因：后续 _init_mnnvl_buffer 中的 torch_symm_mem.rendezvous 是全组集体阻塞操作，
    # 若集群中部分节点配置缺失导致本地返回 False 直接退出、而另一部分节点返回 True 进入 rendezvous，会导致进入的节点永久死锁；
    # 取全组最小值确保只要任一节点不支持，全组一致同步放弃。
    device_index = device.index
    local_support = (
        device_index is not None
        and current_platform.has_device_capability(100, device_index)
        and _has_local_multicast_support(device)
    )
    group_support = torch.tensor(
        int(local_support),
        dtype=torch.int32,
        device="cpu",
    )
    dist.all_reduce(
        group_support,
        op=dist.ReduceOp.MIN,
        group=group,
    )
    return bool(group_support.item())


def _can_p2p(rank: int, world_size: int) -> bool:
    # 检查本机局部序号 rank 是否能与本组其余所有局部序号 0..world_size-1 建立双向 P2P 显存直通访问。
    for i in range(world_size):
        if i == rank:
            continue
        if envs.VLLM_SKIP_P2P_CHECK:
            logger.debug("Skipping P2P check and trusting the driver's P2P report.")
            # can_device_access_peer takes visible device ordinals, while
            # rank and i are logical local IDs.
            # 注意此处存在提前返回细节：开启 VLLM_SKIP_P2P_CHECK 时直接查询首个非自身邻居的驱动报告并返回；
            # 常规默认路径则走下方 gpu_p2p_access_check 完整检查所有对端。
            return torch.cuda.can_device_access_peer(
                current_platform.logical_device_id_to_visible_device_id(rank),
                current_platform.logical_device_id_to_visible_device_id(i),
            )
        if not gpu_p2p_access_check(rank, i):
            return False
    return True


from vllm.distributed.utils import is_weak_contiguous  # noqa: E402


# vLLM 内置的低延迟跨卡集体通信引擎（覆盖 NVIDIA CUDA 与 AMD ROCm 双平台）。
# 上游由 CudaCommunicator.__init__ 在 "tp" 组构造并持有为 self.ca_comm，同时与 GroupCoordinator.graph_capture 协同完成捕图期零拷贝地址注册。
# 底层 C++/CUDA 实现位于 csrc/custom_all_reduce.cuh 与 csrc/custom_all_gather_reduce_scatter.cuh，包含两套硬件机制：
#   1. 单机 CUDA/HIP IPC P2P 直读机制（2/4/6/8 卡）：绕过 NCCL 环形协议栈，由核函数直接跨 NVLink/XGMI/PCIe 读取对端显存完成 AllReduce / AG / RS；
#   2. 跨机/同机 Blackwell MNNVL Lamport 多播机制（2/4/6/8/16 卡）：基于无栅栏 -0.0f 哨兵与 multimem.st 指令实现跨机超低延迟 AG / RS。
class CustomAllreduce:
    _SUPPORTED_WORLD_SIZES = [2, 4, 6, 8, 16]
    _DEFAULT_ALL_GATHER_MAX_SIZE = 2 * 1024 * 1024
    _DEFAULT_MNNVL_ALL_GATHER_MAX_SIZES = {
        2: 8 * 1024 * 1024,
        4: 4 * 1024 * 1024,
        6: 2 * 1024 * 1024,
        8: 2 * 1024 * 1024,
        16: 2 * 1024 * 1024,
    }
    _DEFAULT_REDUCE_SCATTER_MAX_SIZE = 16 * 1024 * 1024
    _DEFAULT_MNNVL_REDUCE_SCATTER_MAX_SIZE = 16 * 1024 * 1024

    # max_size: max supported allreduce size
    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        max_size=8192 * 1024,
        max_all_gather_size=_DEFAULT_ALL_GATHER_MAX_SIZE,
        max_mnnvl_all_gather_size=None,
        max_reduce_scatter_size=_DEFAULT_REDUCE_SCATTER_MAX_SIZE,
        max_mnnvl_reduce_scatter_size=_DEFAULT_MNNVL_REDUCE_SCATTER_MAX_SIZE,
        symm_mem_enabled=False,
    ) -> None:
        """
        Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the CustomAllreduce to. If None,
                it will be bound to f"cuda:{local_rank}".
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device, and all communicators in this group
        are in the same node.
        """
        # 采用失败关闭（Fail-Closed）策略初始化：先置 self.disabled = True，依次通过编译扩展、组大小、跨机 MNNVL、NVLink 全互联及 P2P 实测五道门禁后才激活。
        self._IS_CAPTURING = False
        self._ptr = 0
        self.disabled = True
        self.mnnvl_buffer = None
        self.mnnvl_handle = None
        self.mnnvl_peer_buffers: list[torch.Tensor] | None = None
        self.mnnvl_multicast_ptr = 0
        self.mnnvl_buffer_size = 0
        self.mnnvl_lamport_ag_local_ptr = 0
        self.mnnvl_lamport_ag_multicast_ptr = 0
        self.mnnvl_lamport_rs_local_ptr = 0
        self.mnnvl_lamport_epochs = None
        self.mnnvl_lamport_ag_epoch_ptr = 0
        self.mnnvl_lamport_rs_epoch_ptr = 0
        self.mnnvl_only = False

        # 门禁 1：C++ 自定义算子库必须可用。
        if not custom_ar:
            # disable because of missing custom allreduce library
            # e.g. in a non-GPU environment
            logger.info_once(
                "Custom allreduce is disabled because "
                "of missing custom allreduce library"
            )
            return

        self.group = group

        assert dist.get_backend(group) != dist.Backend.NCCL, (
            "CustomAllreduce should be attached to a non-NCCL group."
        )

        # 通过 /dev/shm 共享内存探测全组是否位于同一物理节点；若跨机，则标记 mnnvl_only = True（跨机无法使用单机 CUDA IPC，仅尝试 MNNVL AG/RS）。
        same_node = all(in_the_same_node_as(group, source_rank=0))
        self.mnnvl_only = not same_node

        rank = dist.get_rank(group=self.group)
        self.rank = rank
        world_size = dist.get_world_size(group=self.group)
        if world_size == 1:
            # No need to initialize custom allreduce for single GPU case.
            return

        # 门禁 2：组大小必须属于受支持的偶数拓扑 [2, 4, 6, 8, 16]（其中 16 卡仅支持 MNNVL AG/RS，should_custom_ar 中限制 AR <= 8 卡）。
        if world_size not in CustomAllreduce._SUPPORTED_WORLD_SIZES:
            logger.warning_once(
                "Custom allreduce is disabled due to an unsupported world"
                " size: %d. Supported world sizes: %s. To silence this "
                "warning, specify disable_custom_all_reduce=True explicitly.",
                world_size,
                str(CustomAllreduce._SUPPORTED_WORLD_SIZES),
            )
            return

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        # now `device` is a `torch.device` object
        assert isinstance(device, torch.device)
        self.device = device
        # 门禁 3：跨节点组若不具备全员 Blackwell MNNVL 能力则直接禁用退出。
        if not same_node and not _group_can_attempt_mnnvl(group, device):
            logger.warning(
                "Custom collectives are disabled because this multi-node "
                "group does not have MNNVL-capable GPUs on every rank."
            )
            return
        # 若外层同时开启了 SymmMemCommunicator，按架构查表调小 max_size，使中大张量让路给硬件多播对称显存。
        device_capability = current_platform.get_device_capability()
        if (
            current_platform.is_cuda()
            and symm_mem_enabled
            and device_capability is not None
        ):
            device_capability_str = device_capability.as_version_str()
            if (
                device_capability_str in CUSTOM_ALL_REDUCE_MAX_SIZES
                and world_size in CUSTOM_ALL_REDUCE_MAX_SIZES[device_capability_str]
            ):
                max_size = min(
                    CUSTOM_ALL_REDUCE_MAX_SIZES[device_capability_str][world_size],
                    max_size,
                )
        # device.index is a visible ordinal, not a logical local ID.
        # 门禁 4：同机模式下汇总全组物理 GPU 序号并查询 NVML/RSMI 判断是否 NVLink/XGMI 全互联（fully_connected）。
        # 若超过 2 卡（4/6/8 卡）且仅靠 PCIe 连接，多卡全互拉会在 PCIe Root Complex 造成严重拥塞反慢于 NCCL Ring，因此直接禁用（2 卡纯 PCIe 允许放行）。
        fully_connected = False
        if same_node:
            physical_device_id = (
                current_platform.visible_device_id_to_physical_device_id(device.index)
            )
            tensor = torch.tensor([physical_device_id], dtype=torch.int, device="cpu")
            gather_list = [
                torch.tensor([0], dtype=torch.int, device="cpu")
                for _ in range(world_size)
            ]
            dist.all_gather(gather_list, tensor, group=self.group)
            physical_device_ids = [t.item() for t in gather_list]
            assert current_platform.is_cuda_alike()
            fully_connected = current_platform.is_fully_connected(physical_device_ids)
        if same_node and world_size > 2 and not fully_connected:
            logger.warning(
                "Custom allreduce is disabled because it's not supported on"
                " more than two PCIe-only GPUs. To silence this warning, "
                "specify disable_custom_all_reduce=True explicitly."
            )
            return
        # test P2P capability, this checks software/cudaruntime support
        # this is expensive to compute at the first time
        # then we cache the result
        # On AMD GPU, p2p is always enabled between XGMI connected GPUs
        # 门禁 5：同机 CUDA 平台实测验证任意两卡之间的跨进程 IPC + P2P 读写是否真正畅通。
        if (
            same_node
            and not current_platform.is_rocm()
            and not _can_p2p(rank, world_size)
        ):
            logger.warning(
                "Custom allreduce is disabled because your platform lacks "
                "GPU P2P capability or P2P test failed. To silence this "
                "warning, specify disable_custom_all_reduce=True explicitly."
            )
            return

        self.disabled = False
        # Buffers memory are owned by this Python class and passed to C++.
        # Metadata composes of two parts: metadata for synchronization and a
        # temporary buffer for storing intermediate allreduce results.
        # 分配三块核心设备显存并传入 C++ CustomAllreduce 实例托管：
        #   1. self.meta_ptrs（同机每卡 sizeof(Signal) + max_size 字节）：头部存放 128B 对齐的跨卡栅栏计数器 Signal，尾部存放 2-stage 归约的中间结果缓冲区；
        #      同机下调用 create_shared_buffer 导出并互开全组 IPC 句柄，跨机 MNNVL 下仅在本地分配占位指针（不使用 IPC 栅栏）；
        if same_node:
            self.meta_ptrs = self.create_shared_buffer(
                ops.meta_size() + max_size, group=group, uncached=True
            )
        else:
            meta_ptr, _ = ops.allocate_shared_buffer_and_handle(ops.meta_size())
            self.meta_ptrs = [meta_ptr] * world_size
        # This is a pre-registered IPC buffer. In eager mode, input tensors
        # are first copied into this buffer before the operation is performed
        #   2. self.buffer_ptrs（每卡默认 16MB）：Eager 模式及单机 custom_all_gather / custom_reduce_scatter 使用的静态预注册 IPC 输入中转区；
        legacy_buffer_size = max(max_size, max_all_gather_size, max_reduce_scatter_size)
        if same_node:
            self.buffer_ptrs = self.create_shared_buffer(
                legacy_buffer_size,
                group=group,
            )
        else:
            buffer_ptr, _ = ops.allocate_shared_buffer_and_handle(legacy_buffer_size)
            self.buffer_ptrs = [buffer_ptr] * world_size
        # This stores tuples of pointers to IPC buffers from all ranks.
        # Each registered tuple contains at most 16 addresses.
        # Allocating 8MB is enough for 65536 such tuples. The largest model uses
        # fewer than 10000 registered tuples.
        #   3. self.rank_data（本卡私有 8MB 显存，可存 8MB / 128B = 65536 个 RankData 槽位）：
        #      供 GPU 核函数在设备端查表读取每个已注册缓冲区在全部对端卡上的虚拟地址数组 ptrs[0..world_size-1]。
        self.rank_data = torch.empty(
            8 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )
        self.max_size = max_size
        self.max_all_gather_size = max_all_gather_size
        if max_mnnvl_all_gather_size is None:
            max_mnnvl_all_gather_size = self._DEFAULT_MNNVL_ALL_GATHER_MAX_SIZES[
                world_size
            ]
        self.max_mnnvl_all_gather_size = max_mnnvl_all_gather_size
        self.max_reduce_scatter_size = max_reduce_scatter_size
        self.max_mnnvl_reduce_scatter_size = max_mnnvl_reduce_scatter_size
        self.rank = rank
        self.world_size = world_size
        self.fully_connected = fully_connected
        # 构造底层 C++ vllm::CustomAllreduce 对象并将静态中转区 self.buffer_ptrs 作为首个已注册缓冲区登记进 d_rank_data_base_。
        self._ptr = ops.init_custom_ar(
            self.meta_ptrs, self.rank_data, rank, self.fully_connected
        )
        ops.register_buffer(self._ptr, self.buffer_ptrs)
        # 尝试初始化支持 MNNVL Lamport 多播 AG/RS 的对称多播缓冲区；若为跨机模式但未能拿到有效多播地址，则回滚释放资源并置 disabled=True。
        self._init_mnnvl_buffer(
            max(
                max_mnnvl_all_gather_size * world_size,
                max_mnnvl_reduce_scatter_size,
            )
        )
        if not same_node and not self.mnnvl_multicast_ptr:
            logger.warning(
                "Custom collectives are disabled because this multi-node "
                "group does not support MNNVL multicast."
            )
            self.close()
            self.disabled = True

    def _init_mnnvl_buffer(self, stage_size: int) -> None:
        # 初始化供 MNNVL Lamport 无栅栏 AllGather 与 ReduceScatter 核函数使用的 3-Stage 环形对称显存区与轮次状态字。
        if torch_symm_mem is None or not current_platform.is_cuda():
            return
        try:
            # 内存总大小算账：buffer_size = stage_size * 6，分为前后各 3 个 stage_size 槽位：
            #   - [0, 3 * stage_size)：供 mnnvl_lamport_all_gather 轮转使用（epoch % 3 选当前槽位，同时清理两轮前的槽位）；
            #   - [3 * stage_size, 6 * stage_size)：供 mnnvl_lamport_reduce_scatter_kernel 轮转使用。
            buffer_size = stage_size * 6
            buffer = torch_symm_mem.empty(
                buffer_size, dtype=torch.uint8, device=self.device
            )
            handle = torch_symm_mem.rendezvous(buffer, self.group.group_name)
            if handle.multicast_ptr == 0:
                return
            # 导出全组所有 peer 的单播映射视图并把 AG / RS 两段基址元组注册进 C++ buffers_ 表，使核函数能直接索引任意对端的单播槽位。
            peer_buffers = [
                handle.get_buffer(
                    peer,
                    (buffer_size,),
                    torch.uint8,
                    storage_offset=0,
                )
                for peer in range(self.world_size)
            ]
            ptrs = [peer_buffer.data_ptr() for peer_buffer in peer_buffers]
            lamport_ag_offset = 0
            lamport_rs_offset = stage_size * 3
            lamport_ag_ptrs = [ptr + lamport_ag_offset for ptr in ptrs]
            lamport_rs_ptrs = [ptr + lamport_rs_offset for ptr in ptrs]
            ops.register_buffer(self._ptr, lamport_ag_ptrs)
            ops.register_buffer(self._ptr, lamport_rs_ptrs)

            # 将整片对称缓冲区按 32 位有符号整数填满 -2147483648（十六进制补码恰好为 0x80000000U，即 IEEE-754 FP32 的负零 -0.0f）：
            # 这是 Lamport 无栅栏协议的“未就绪脏哨兵”；发送核函数会把真实数据中碰巧等于 -0.0f 的字正规化为数值等价的 +0.0f (0x00000000U)，
            # 接收方自旋轮询看到 16B 包内 4 个字均不等于 0x80000000U 即可断定跨机写入已完整到达，省去独立前后跨机栅栏。
            buffer.view(torch.int32).fill_(-2147483648)
            # 分配两行设备端状态计数器 epochs[0]（给 AG 用）和 epochs[1]（给 RS 用），每行前 5 个 uint32 分别存放：
            # [0]: 当前阶段号 0..2；[1]: 已到达的 CTA 线程块计数；[2..4]: 阶段 0..2 上一轮实际写脏的包数（待两轮后擦回哨兵）。
            epochs = torch.zeros(
                (2, 32),
                dtype=torch.int32,
                device=self.device,
            )
            # 必须先同步本卡流并执行全组进程屏障，确保所有卡的负零哨兵都彻底落盘后，才允许任何一张卡发射第一轮多播写入。
            torch.accelerator.synchronize()
            dist.barrier(group=self.group)

            self.mnnvl_buffer = buffer
            self.mnnvl_handle = handle
            self.mnnvl_peer_buffers = peer_buffers
            self.mnnvl_multicast_ptr = handle.multicast_ptr
            self.mnnvl_buffer_size = stage_size
            self.mnnvl_lamport_ag_local_ptr = lamport_ag_ptrs[self.rank]
            self.mnnvl_lamport_ag_multicast_ptr = (
                handle.multicast_ptr + lamport_ag_offset
            )
            self.mnnvl_lamport_rs_local_ptr = lamport_rs_ptrs[self.rank]
            self.mnnvl_lamport_epochs = epochs
            self.mnnvl_lamport_ag_epoch_ptr = epochs[0].data_ptr()
            self.mnnvl_lamport_rs_epoch_ptr = epochs[1].data_ptr()
        except RuntimeError as error:
            logger.debug("MNNVL AG/RS initialization failed: %s", error)

    @contextmanager
    def capture(self):
        """
        The main responsibility of this context manager is the
        `register_graph_buffers` call at the end of the context.
        It records all the buffer addresses used in the CUDA graph.
        """
        # 包裹整个 CUDA Graph 预热与录制流程的上下文管理器，由 GroupCoordinator.graph_capture() 调用。
        # 进入时置 _IS_CAPTURING=True 使录制期间走零拷贝槽位预留路径；退出时在 finally 块中调用 register_graph_buffers
        # 统一交换全组在录制期间新出现的激活张量 IPC 句柄并回填设备端指针表，使随后重放 CUDA Graph 时可直接跨卡读取激活地址。
        try:
            self._IS_CAPTURING = True
            yield
        finally:
            self._IS_CAPTURING = False
            if not self.disabled:
                self.register_graph_buffers()

    def register_graph_buffers(self):
        # 在 CUDA Graph 录制刚结束时调用：汇总全组录制期间收集到的激活张量底层分配基址 IPC 句柄与页内偏移，打开对端映射并写入 GPU 指针表。
        handle, offset = ops.get_graph_buffer_ipc_meta(self._ptr)
        logger.debug("Registering %d cuda graph addresses", len(offset))
        # We cannot directly use `dist.all_gather_object` here
        # because it is incompatible with `gloo` backend under inference mode.
        # see https://github.com/pytorch/pytorch/issues/126032 for details.
        # 避开 PyTorch inference_mode 下 Gloo all_gather_object 的内部张量构造报错：按排序后的全局 rank 依次用 broadcast_object_list 收集全组元数据。
        all_data: list[list[list[int] | None]]
        all_data = [[None, None] for _ in range(dist.get_world_size(group=self.group))]
        all_data[self.rank] = [handle, offset]
        ranks = sorted(dist.get_process_group_ranks(group=self.group))
        for i, rank in enumerate(ranks):
            dist.broadcast_object_list(
                all_data[i], src=rank, group=self.group, device="cpu"
            )
        # Unpack list of tuples to tuple of lists.
        handles = cast(list[list[int]], [d[0] for d in all_data])
        offsets = cast(list[list[int]], [d[1] for d in all_data])
        ops.register_graph_buffers(self._ptr, handles, offsets)

    def should_custom_ar(self, inp: torch.Tensor):
        # 判断当前输入张量是否满足单机 IPC 自定义 AllReduce 的六项运行期门禁：
        # 1. 实例已启用且 world_size <= 8（16 卡实例仅服务 MNNVL AG/RS，不支持 AR）；
        # 2. 元素类型为 FP32 / FP16 / BF16；
        # 3. 总字节数为 16 的整数倍（底层核函数固定按 128-bit = 16B 向量化指令读写）；
        # 4. 满足弱连续（is_weak_contiguous，数据紧密分布在 [data_ptr, data_ptr + nbytes) 内，允许转置切片但不允许空洞）；
        # 5. 双卡或 NVLink/XGMI 全互联，且字节数严格小于 self.max_size。
        if self.disabled or self.world_size > 8:
            return False
        if inp.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return False
        inp_size = inp.numel() * inp.element_size()
        # custom allreduce requires input byte size to be multiples of 16
        if inp_size % 16 != 0:
            return False
        if not is_weak_contiguous(inp):
            return False
        # for 4 or more non NVLink-capable GPUs, custom allreduce provides
        # little performance improvement over NCCL.
        if self.world_size == 2 or self.fully_connected:
            return inp_size < self.max_size
        return False

    def all_reduce(
        self, inp: torch.Tensor, *, out: torch.Tensor = None, registered: bool = False
    ):
        """Performs an out-of-place all reduce.

        If registered is True, this assumes inp's pointer is already
        IPC-registered. Otherwise, inp is first copied into a pre-registered
        buffer.
        """
        # 分配非原地输出张量并调用底层 C++ ops.all_reduce：
        #   - registered=True（CUDA Graph 录制期）：传 _reg_buffer=0，底层不拷贝 inp 而是直接记录 inp 地址槽位，重放时零拷贝跨卡直读；
        #   - registered=False（Eager 期）：传入预注册好的静态中转区 self.buffer_ptrs[self.rank]，底层先 cudaMemcpyAsync 拷入中转区再归约。
        if out is None:
            out = torch.empty_like(inp)
        if registered:
            ops.all_reduce(self._ptr, inp, out, 0, 0)
        else:
            ops.all_reduce(
                self._ptr, inp, out, self.buffer_ptrs[self.rank], self.max_size
            )
        return out

    def custom_all_reduce(self, input: torch.Tensor) -> torch.Tensor | None:
        """The main allreduce API that provides support for cuda graph."""
        # CudaCommunicator.all_reduce 第 6 关调用的主入口，按当前所处的图捕获阶段分三种模式处理：
        #   1. 正在录制 CUDA Graph（_IS_CAPTURING 且 is_current_stream_capturing 为真）：以 registered=True 录制零拷贝核函数并收集待注册指针；
        #   2. 处于 capture() 上下文内但尚未开启流捕获（即正式录图前的 Warmup 预热前向）：不发射通信核函数，仅返回 empty_like(input) 复刻相同的显存分配轨迹；
        #   3. 常规 Eager 运行期（_IS_CAPTURING 为假）：以 registered=False 先拷入静态 IPC 缓冲区再执行跨卡归约。
        # When custom allreduce is disabled, this will be None.
        if self.disabled or not self.should_custom_ar(input):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                return self.all_reduce(input, registered=True)
            else:
                # If warm up, mimic the allocation pattern since custom
                # allreduce is out-of-place.
                return torch.empty_like(input)
        else:
            # Note: outside of cuda graph context, custom allreduce incurs a
            # cost of cudaMemcpy, which should be small (<=1% of overall
            # latency) compared to the performance gain of using custom kernels
            return self.all_reduce(input, registered=False)

    def should_custom_all_gather(self, inp: torch.Tensor) -> bool:
        # 判断当前张量是否满足自定义第 0 维 AllGather 门禁（要求 CUDA 平台、FP32/FP16/BF16、非空且 <= max_size、16B 对齐、弱连续，且具备全互联或 MNNVL 多播）。
        if self.disabled or not current_platform.is_cuda():
            return False
        if self.world_size == 16 and not self.mnnvl_only:
            return False
        inp_size = inp.nbytes
        if inp.dtype not in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ):
            return False
        max_size = (
            self.max_mnnvl_all_gather_size
            if self.mnnvl_multicast_ptr
            else self.max_all_gather_size
        )
        return (
            0 < inp_size <= max_size
            and inp_size % 16 == 0
            and is_weak_contiguous(inp)
            and (self.fully_connected or bool(self.mnnvl_multicast_ptr))
        )

    def custom_all_gather(self, inp: torch.Tensor) -> torch.Tensor | None:
        # 执行自定义第 0 维 AllGather（由 CudaCommunicator.custom_all_gather 调用）：
        # 若已初始化 MNNVL 多播指针则发射无栅栏 Lamport multimem.st 核函数；否则走单机静态 IPC 缓冲区直读核函数。
        if not self.should_custom_all_gather(inp):
            return None
        out_shape = (inp.shape[0] * self.world_size,) + inp.shape[1:]
        if self.mnnvl_multicast_ptr:
            logger.info_once(
                "Using the MNNVL Lamport all-gather kernel.",
                scope="global",
            )
            out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
            ops.mnnvl_lamport_all_gather(
                self._ptr,
                inp,
                out,
                self.mnnvl_lamport_ag_local_ptr,
                self.mnnvl_lamport_ag_multicast_ptr,
                self.mnnvl_lamport_ag_epoch_ptr,
                self.mnnvl_buffer_size,
            )
        else:
            out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
            ops.custom_all_gather(
                self._ptr,
                inp,
                out,
                self.buffer_ptrs[self.rank],
                self.max_all_gather_size,
            )
        return out

    def should_custom_reduce_scatter(self, inp: torch.Tensor) -> bool:
        # 判断当前张量是否满足自定义第 0 维 ReduceScatter 门禁（要求第 0 维可被 world_size 整除，且切分后每份分片字节数 output_size 为 16 的整数倍）。
        if self.disabled or not current_platform.is_cuda():
            return False
        if self.world_size == 16 and not self.mnnvl_only:
            return False
        inp_size = inp.nbytes
        if inp.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return False
        if inp.shape[0] % self.world_size != 0:
            return False
        output_size = inp_size // self.world_size
        max_size = (
            self.max_mnnvl_reduce_scatter_size
            if self.mnnvl_multicast_ptr
            else self.max_reduce_scatter_size
        )
        return (
            0 < inp_size <= max_size
            and output_size % 16 == 0
            and is_weak_contiguous(inp)
            and (self.fully_connected or bool(self.mnnvl_multicast_ptr))
        )

    def custom_reduce_scatter(self, inp: torch.Tensor) -> torch.Tensor | None:
        # 执行自定义第 0 维 ReduceScatter：优先走 MNNVL Lamport 跨卡单播推入 + 本地归约核函数，否则走单机 IPC 直读归约切分核函数。
        if not self.should_custom_reduce_scatter(inp):
            return None
        out_shape = (inp.shape[0] // self.world_size,) + inp.shape[1:]
        out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
        if self.mnnvl_multicast_ptr:
            logger.info_once(
                "Using the MNNVL Lamport reduce-scatter kernel.",
                scope="global",
            )
            ops.mnnvl_lamport_reduce_scatter(
                self._ptr,
                inp,
                out,
                self.mnnvl_lamport_rs_local_ptr,
                self.mnnvl_lamport_rs_epoch_ptr,
                self.mnnvl_buffer_size,
            )
        else:
            ops.custom_reduce_scatter(
                self._ptr,
                inp,
                out,
                self.buffer_ptrs[self.rank],
                self.max_reduce_scatter_size,
            )
        return out

    def close(self):
        # 幂等释放底层资源：先调用 ops.dispose 关闭 C++ 缓存的动态图 IPC 映射句柄，再释放本卡分配的 meta 与 buffer 共享显存及 MNNVL 引用。
        if not self.disabled and self._ptr:
            if ops is not None:
                ops.dispose(self._ptr)
            self._ptr = 0
            self.free_shared_buffer(self.meta_ptrs, rank=self.rank)
            self.free_shared_buffer(self.buffer_ptrs, rank=self.rank)
            self.mnnvl_peer_buffers = None
            self.mnnvl_handle = None
            self.mnnvl_buffer = None
            self.mnnvl_lamport_epochs = None

    def __del__(self):
        self.close()

    @staticmethod
    def create_shared_buffer(
        size_in_bytes: int,
        group: ProcessGroup | None = None,
        uncached: bool | None = False,
    ) -> list[int]:
        # 在组内每张 GPU 上各分配一块 size_in_bytes 的物理显存并导出 IPC 句柄，经 Gloo all_gather_object 汇总后：
        # 本卡槽位直接保留本地分配指针 pointer，其余对端卡槽位调用 ops.open_mem_handle 映射进本卡虚拟地址空间，返回长度为 world_size 的设备指针列表。
        pointer, handle = ops.allocate_shared_buffer_and_handle(size_in_bytes)

        world_size = dist.get_world_size(group=group)
        rank = dist.get_rank(group=group)
        handles = [None] * world_size
        dist.all_gather_object(handles, handle, group=group)

        pointers: list[int] = []
        for i, h in enumerate(handles):
            if i == rank:
                pointers.append(pointer)  # type: ignore
            else:
                pointers.append(ops.open_mem_handle(h))
        return pointers

    @staticmethod
    def free_shared_buffer(
        pointers: list[int],
        group: ProcessGroup | None = None,
        rank: int | None = None,
    ) -> None:
        # 释放本卡自己在 create_shared_buffer 中通过 cudaMalloc 分配的那块物理显存 pointers[rank]。
        if rank is None:
            rank = dist.get_rank(group=group)
        if ops is not None:
            ops.free_shared_buffer(pointers[rank])
