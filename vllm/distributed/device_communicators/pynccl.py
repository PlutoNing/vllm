# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


# ===================== import region =====================
import contextlib
import threading

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp

import vllm.envs as envs
from vllm.distributed.device_communicators.pynccl_wrapper import (
    NCCL_UNIQUE_ID_BYTES,
    NCCLLibrary,
    buffer_type,
    cudaStream_t,
    ncclComm_t,
    ncclDataTypeEnum,
    ncclRedOpTypeEnum,
    ncclUniqueId,
)
from vllm.distributed.utils import StatelessProcessGroup
from vllm.logger import init_logger
from vllm.utils.torch_utils import current_stream

logger = init_logger(__name__)

# 线程局部存储（TLS）：记录当前线程在构造 PyNcclCommunicator 时是否需要跳过末尾的 1 元素预热 all_reduce。
_warmup_tls = threading.local()


def _warmup_deferred() -> bool:
    # 查询当前线程是否处于延迟预热上下文（defer_comm_warmup_on_rocm）中，默认为 False。
    return getattr(_warmup_tls, "deferred", False)


@contextlib.contextmanager
def defer_comm_warmup_on_rocm():
    """Build communicators on this thread without their warm-up on ROCm, where
    the warm-up can deadlock if built next to a live engine whose existing
    communicators still have collectives in flight; instead the warm-up is
    deferred to when the engine is quiet (during commit).
    """
    # 在 AMD ROCm 平台上后台构建弹性扩缩容备用（standby）通信器时使用的上下文管理器（由 parallel_state / elastic_ep 调用）。
    # 背景原因：在 ROCm 上若主引擎旧通信器仍有未完成的 GPU 集体通信核函数在执行，后台线程新通信器立即发起同步 warmup all_reduce
    # 并在其上调 stream.synchronize() 会与线上流争抢硬件队列资源引发死锁；因此在 CUDA 上直接透传，在 ROCm 上临时置 _warmup_tls.deferred=True
    # 跳过构造期预热，推迟到主引擎静默提交（commit）阶段再预热。
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        yield
        return
    prev = _warmup_deferred()
    _warmup_tls.deferred = True
    try:
        yield
    finally:
        _warmup_tls.deferred = prev


_NCCL_SYMM_OPS_REGISTERED = False

# 传给 ncclCommSuspend 的标志位常量：0x01（NCCL_SUSPEND_MEM）指示释放通信器内部动态分配的 GPU 通道显存缓冲。
_NCCL_SUSPEND_MEM = 0x01


def register_nccl_symmetric_ops(pynccl_comm):
    # 向 PyTorch Custom Op 注册表幂等注册一次 torch.ops.vllm.all_reduce_symmetric_with_copy 自定义算子。
    # 上游由 CudaCommunicator.__init__ 在开启 VLLM_USE_NCCL_SYMM_MEM=1 时调用；运行时由 CudaCommunicator.all_reduce 第 1 关调用。
    # 注册为 Custom Op（含 fake_impl 元形状推导函数）是为了让 torch.compile Dynamo 图捕获将对称内存分配、拷入与归约视为单一不透明算子节点，
    # 避免 Dynamo 尝试追踪内部的自定义内存池切换上下文。
    from vllm.distributed.device_communicators.pynccl_allocator import (
        nccl_symm_mem_context,
    )
    from vllm.utils.torch_utils import direct_register_custom_op

    global _NCCL_SYMM_OPS_REGISTERED
    if _NCCL_SYMM_OPS_REGISTERED:
        return
    _NCCL_SYMM_OPS_REGISTERED = True

    def all_reduce_symmetric_with_copy_impl(input_tensor: torch.Tensor) -> torch.Tensor:
        # 算子真实执行体：切入 nccl_symm_mem_context 对称显存池分配输入/输出张量（若池新扩容则在退出 with 时自动集体注册多播窗口），
        # 将普通显存中的 input_tensor 拷贝至对称显存 symm_input 后调用 pynccl_comm.all_reduce 触发 NVSwitch Sharp (NVLS) 硬件多播归约。
        with nccl_symm_mem_context(pynccl_comm):
            symm_input = torch.empty_like(input_tensor)
            symm_output = torch.empty_like(input_tensor)
        symm_input.copy_(input_tensor)
        symm_output = pynccl_comm.all_reduce(symm_input, symm_output)
        return symm_output

    def all_reduce_symmetric_with_copy_fake(input_tensor: torch.Tensor) -> torch.Tensor:
        # 供 torch.compile 符号追踪阶段推导输出张量形状、精度与设备的 FakeTensor 占位实现。
        return torch.empty_like(input_tensor)

    direct_register_custom_op(
        op_name="all_reduce_symmetric_with_copy",
        op_func=all_reduce_symmetric_with_copy_impl,
        fake_impl=all_reduce_symmetric_with_copy_fake,
    )


# 直接管理单个底层 ncclComm_t 通信器生命周期与全部集体/点对点通信原语的核心包装类。
# 上游主要持有者包括：CudaCommunicator.pynccl_comm（模型并行数据面主通道）以及跨实例权重传输引擎（如 NCCLWeightTransferEngine）。
class PyNcclCommunicator:
    # None for communicators built via `from_unique_id_bytes` (no process group).
    group: ProcessGroup | StatelessProcessGroup | None

    def __init__(
        self,
        group: ProcessGroup | StatelessProcessGroup,
        device: int | str | torch.device,
        library_path: str | None = None,
    ):
        """
        Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the PyNcclCommunicator to. If None,
                it will be bound to f"cuda:{local_rank}".
            library_path: the path to the NCCL library. If None, it will
                use the default library path.
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device.
        """
        # 通过控制面进程组广播 128B ncclUniqueId 并完成底层 ncclCommInitRank 跨卡建链与预热。
        # 步骤 1：校验并提取本进程在组内的局部 rank 与组大小 world_size。
        # 若传入的是标准 PyTorch ProcessGroup，强制断言其后端不是 NCCL（必须传 CPU Gloo 组做控制面握手，避免触发 PyTorch NCCL 组懒分配显存）。
        if not isinstance(group, StatelessProcessGroup):
            assert dist.is_initialized()
            assert dist.get_backend(group) != dist.Backend.NCCL, (
                "PyNcclCommunicator should be attached to a non-NCCL group."
            )
            # note: this rank is the rank in the group
            self.rank = dist.get_rank(group)
            self.world_size = dist.get_world_size(group)
        else:
            # 无状态进程组（基于 TCPStore 的 StatelessProcessGroup，用于弹性扩缩容或 RL 训练推理权重同步）直接读取属性。
            self.rank = group.rank
            self.world_size = group.world_size

        self.group = group

        # if world_size == 1, no need to create communicator
        # 单卡组或显式设置 VLLM_DISABLE_PYNCCL=1 时直接标记为 disabled 并提前返回，不加载动态库也不分配 GPU 通道显存。
        if self.world_size == 1 or envs.VLLM_DISABLE_PYNCCL:
            self.available = False
            self.disabled = True
            return
        try:
            self.nccl = NCCLLibrary(library_path)
        except Exception:
            # disable because of missing NCCL library
            # e.g. in a non-GPU environment
            self.available = False
            self.disabled = True
            return

        self.available = True
        self.disabled = False
        self._suspended = False

        # 步骤 2：由组内局部 rank 0 调用 ncclGetUniqueId 生成 128 字节握手令牌，其余 rank 构造全零占位结构体等待接收。
        self.nccl_version = self.nccl.ncclGetRawVersion()
        if self.rank == 0:
            # get the unique id from NCCL
            self.unique_id = self.nccl.ncclGetUniqueId()
            logger.info_once("vLLM is using nccl==%s", self.nccl.ncclGetVersion())
        else:
            # construct an empty unique id
            self.unique_id = ncclUniqueId()

        # 步骤 3：将 rank 0 的 128 字节令牌广播给组内所有其他成员。
        if not isinstance(group, StatelessProcessGroup):
            # 标准 Gloo 组路径：将 ctypes 字节数组包装为 CPU ByteTensor，注意 dist.broadcast 的 src 需传 rank 0 对应的全局进程号 ranks[0]，
            # 广播完成后再逐字节写回本进程的 self.unique_id.internal。
            tensor = torch.ByteTensor(list(self.unique_id.internal))
            ranks = dist.get_process_group_ranks(group)
            # arg `src` in `broadcast` is the global rank
            dist.broadcast(tensor, src=ranks[0], group=group)
            byte_list = tensor.tolist()
            for i, byte in enumerate(byte_list):
                self.unique_id.internal[i] = byte
        else:
            # 无状态组路径：直接通过底层 TCPStore 键值广播序列化后的 ncclUniqueId 对象。
            self.unique_id = group.broadcast_obj(self.unique_id, src=0)

        # 步骤 4：进入公共建链辅助函数创建 ncclComm_t 并执行单元素预热。
        self._init_comm(device)

    def _init_comm(self, device: int | str | torch.device) -> None:
        """Create the communicator on `device` from the already-resolved
        `self.unique_id` / `self.rank` / `self.world_size`, then run the
        one-element warm-up all_reduce. Shared by `__init__` and
        `from_unique_id_bytes` so the init handshake stays identical on both.
        """
        # 在指定 GPU 设备上下文中执行 ncclCommInitRank 集体建链，并发起一次 1 元素预热归约。
        # 由 __init__ 与类方法 from_unique_id_bytes 共同调用，确保带内与带外两种建链方式的握手序列严格一致。
        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        # now `device` is a `torch.device` object
        assert isinstance(device, torch.device)
        self.device = device
        # nccl communicator and stream will use this device
        # 切换到目标 GPU 设备索引：调用 ncclCommInitRank 探测 PCIe/NVLink/RDMA 拓扑并分配环形/树形通道 FIFO 显存。
        with torch.accelerator.device_index(device.index):
            self.comm: ncclComm_t = self.nccl.ncclCommInitRank(
                self.world_size, self.unique_id, self.rank
            )

            # 若处于 ROCm 后台延迟预热模式，直接返回，不在此时刻向 GPU 提交预热核函数。
            if _warmup_deferred():
                return

            # 立即在当前默认计算流上执行一次 1 元素全零张量的 all_reduce 并同步等待完成：
            # 这一步强制 NCCL 在建链期完成所有懒加载的 P2P 映射与代理线程初始化，防止首次进入 CUDA Graph 录制时触发非法同步 API。
            stream = current_stream()
            # A small all_reduce for warmup.
            data = torch.zeros(1, device=device)
            self.all_reduce(data)
            stream.synchronize()
            del data

    @classmethod
    def from_unique_id_bytes(
        cls,
        unique_id_bytes: bytes,
        rank: int,
        world_size: int,
        device: int | str | torch.device,
        library_path: str | None = None,
    ) -> "PyNcclCommunicator":
        """Build a communicator from pre-shared ``ncclUniqueId`` bytes.

        For peers that cannot join a ``StatelessProcessGroup`` / TCPStore (e.g. a
        torch-free JAX trainer): every rank passes the same id, minted once via
        ``ncclGetUniqueId`` and shared out of band. There is no barrier, so all
        ranks must enter init concurrently or ``ncclCommInitRank`` hangs.

        Warm-up handshake: immediately after ``ncclCommInitRank`` this issues a
        one-element ``all_reduce`` (mirroring ``__init__``). It is a collective,
        so every peer -- including a foreign, non-vLLM rank -- must issue a
        matching one-element ``all_reduce`` before any other collective, or all
        ranks deadlock.
        """
        # 无需 PyTorch ProcessGroup 或 TCPStore、直接凭外部预先分发好的 128 字节 unique_id_bytes 构造通信器的替代工厂方法。
        # 典型调用方是跨框架权重同步场景（例如外部无 PyTorch 依赖的 JAX 训练器通过 HTTP/RPC 将 ncclUniqueId 字节串传给 vLLM Worker）。
        if len(unique_id_bytes) != NCCL_UNIQUE_ID_BYTES:
            raise ValueError(
                f"expected a {NCCL_UNIQUE_ID_BYTES}-byte NCCL unique id, "
                f"got {len(unique_id_bytes)} bytes"
            )
        if not 0 <= rank < world_size:
            raise ValueError(f"rank {rank} out of range for world_size {world_size}")

        # 跳过常规 __init__，通过 __new__ 创建裸实例并置 self.group = None。
        self = cls.__new__(cls)
        self.rank = rank
        self.world_size = world_size
        self.group = None

        if self.world_size == 1 or envs.VLLM_DISABLE_PYNCCL:
            self.available = False
            self.disabled = True
            return self
        try:
            self.nccl = NCCLLibrary(library_path)
        except Exception as e:
            # Unlike the TCPStore path, silently disabling here leaves the peer
            # blocked in ncclCommInitRank until timeout. The caller explicitly
            # asked to join from a unique id, so fail loudly instead.
            # 与常规 __init__ 静默降级不同：此处远端非 vLLM 节点已经在等待进入集体握手，若本端静默跳过会导致对端死等超时，因此必须显式抛错。
            raise RuntimeError(
                "failed to load the NCCL library for unique-id rendezvous"
            ) from e

        self.available = True
        self.disabled = False
        self.nccl_version = self.nccl.ncclGetRawVersion()
        self.unique_id = self.nccl.unique_id_from_bytes(unique_id_bytes)
        self._init_comm(device)
        return self

    def destroy(self):
        # 安全中止并释放底层 ncclComm_t 通信器资源，由 CudaCommunicator.destroy 在关闭引擎或缩容拆组时调用。
        # 两重防死锁机制：
        #   1. 选用非集体单边生效的 ncclCommAbort 而非集体同步的 ncclCommDestroy，即使远端进程已崩溃退出或析构顺序不同也不会永久卡死；
        #   2. 启动独立的 daemon=True 后台守护线程执行 ncclCommAbort 并设置最多 5 秒超时等待：
        #      因为若当前主线程此前录制过捕获了该 comm 算子的 CUDA Graph，在图对象尚未被释放前 ncclCommAbort 会在驱动内部阻塞等待图引用归零；
        #      如果主线程直接同步调用就会卡在当前位置无法继续往下执行释放 CUDA Graph 的析构代码，形成主线程自死锁。
        #      放入守护线程超时放行后，主线程得以继续向下销毁 CUDA Graph，一旦图释放完毕，后台线程中的 ncclCommAbort 便立即解除阻塞完成回收。
        if self.available and not self.disabled:
            # ncclCommAbort can block until all CUDA graphs that
            # captured NCCL ops on this comm are destroyed — and
            # those graphs are released later in this same main-
            # thread teardown, so a direct call here self-deadlocks.
            # Run it in a daemon thread with a timeout: the main
            # thread proceeds, the graphs drop, and the abort returns.
            def _abort():
                with torch.accelerator.device_index(self.device.index):
                    self.nccl.ncclCommAbort(self.comm)

            abort_thread = threading.Thread(target=_abort, daemon=True)
            abort_thread.start()
            abort_thread.join(timeout=5.0)
            self.available = False
            self.disabled = True

    def all_reduce(
        self,
        in_tensor: torch.Tensor,
        out_tensor: torch.Tensor = None,
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ) -> torch.Tensor:
        # 向指定 GPU Stream（默认当前流）提交跨卡归约核函数并返回输出张量。
        # 若调用方未传入预分配的 out_tensor，内部自动分配同形状新张量执行非原地归约；若传入 out_tensor（如对称显存路径）则直接写入该缓冲区。
        if self.disabled:
            return None
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        # 严格校验张量所在设备与建链设备一致，防止将其他 GPU 或 CPU 指针传给当前通信器引发 CUDA 非法内存访问（IMA）。
        assert in_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {in_tensor.device}"
        )

        if out_tensor is None:
            out_tensor = torch.empty_like(in_tensor)

        if stream is None:
            stream = current_stream()
        self.nccl.ncclAllReduce(
            buffer_type(in_tensor.data_ptr()),
            buffer_type(out_tensor.data_ptr()),
            in_tensor.numel(),
            ncclDataTypeEnum.from_torch(in_tensor.dtype),
            ncclRedOpTypeEnum.from_torch(op),
            self.comm,
            cudaStream_t(stream.cuda_stream),
        )
        return out_tensor

    def all_gather(
        self, output_tensor: torch.Tensor, input_tensor: torch.Tensor, stream=None
    ):
        # 向指定 GPU Stream 提交等长全收集核函数：将各 rank 的 input_tensor 按 rank 顺序连续平铺写入预分配的 output_tensor。
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        self.nccl.ncclAllGather(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(output_tensor.data_ptr()),
            input_tensor.numel(),
            ncclDataTypeEnum.from_torch(input_tensor.dtype),
            self.comm,
            cudaStream_t(stream.cuda_stream),
        )

    def all_gatherv(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        stream=None,
    ):
        # 变长全收集（AllGatherv）：各 rank 的 input_tensor 第 0 维长度由 sizes[rank] 指定，总输出行数为 sum(sizes)。
        # 实现原理：NCCL C 库没有提供原生 ncclAllGatherv 接口，此处利用 ncclGroupStart / ncclGroupEnd 开启组批融合，
        # 按偏移切出 output_tensor 对应第 root 号卡的接收切片 dst_slice，循环发射 world_size 条 ncclBroadcast(root=0..world_size-1)，
        # 在 ncclGroupEnd 时由 NCCL 合并进单次 GPU 核函数中并发完成所有不等长分片的广播拼装。
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        assert output_tensor.shape[0] == sum(sizes)
        split_offset = 0
        self.nccl.ncclGroupStart()
        for root, split_size in enumerate(sizes):
            dst_slice = output_tensor[split_offset : split_offset + split_size]
            # 注意在非 root 卡上 input_tensor 的长度可能与 dst_slice 不同，但 ncclBroadcast 在非 root 端仅读取 recvbuff（即 dst_slice），
            # 传输元素个数必须以本次广播源对应的 dst_slice.numel() 为准。
            self.nccl.ncclBroadcast(
                buffer_type(input_tensor.data_ptr()),
                buffer_type(dst_slice.data_ptr()),
                dst_slice.numel(),
                ncclDataTypeEnum.from_torch(input_tensor.dtype),
                root,
                self.comm,
                cudaStream_t(stream.cuda_stream),
            )
            split_offset += split_size
        self.nccl.ncclGroupEnd()

    def reduce_scatter(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ):
        # 向指定 Stream 提交等长归约切分核函数：将 input_tensor 跨组归约并均分，本 rank 属于自己的那一份写入 output_tensor。
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        self.nccl.ncclReduceScatter(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(output_tensor.data_ptr()),
            output_tensor.numel(),
            ncclDataTypeEnum.from_torch(input_tensor.dtype),
            ncclRedOpTypeEnum.from_torch(op),
            self.comm,
            cudaStream_t(stream.cuda_stream),
        )

    def reduce_scatterv(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ):
        # 变长归约切分（ReduceScatterv）：input_tensor 第 0 维总长为 sum(sizes)，归约后第 root 号卡接收长度为 sizes[root] 的那一段到 output_tensor。
        # 实现原理与 all_gatherv 对称：通过 ncclGroupStart / ncclGroupEnd 将针对每段切片 chunk 的 world_size 次 ncclReduce(..., root=root)
        # 聚合为单次硬件通信发射（ncclReduce 仅在当前卡等于 root 时才会把归约结果写入 recvbuff 即 output_tensor）。
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if stream is None:
            stream = current_stream()

        split_offset = 0
        self.nccl.ncclGroupStart()
        for root, split_size in enumerate(sizes):
            chunk = input_tensor[split_offset : split_offset + split_size, ...]
            self.nccl.ncclReduce(
                buffer_type(chunk.data_ptr()),
                buffer_type(output_tensor.data_ptr()),
                chunk.numel(),
                ncclDataTypeEnum.from_torch(input_tensor.dtype),
                ncclRedOpTypeEnum.from_torch(op),
                root,
                self.comm,
                cudaStream_t(stream.cuda_stream),
            )
            split_offset += split_size
        self.nccl.ncclGroupEnd()

    def reduce(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        root: int,
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ):
        # 将全组的 input_tensor 归约汇聚到单个局部目标节点 root 的 output_tensor 中（用于 VLLM_BATCH_INVARIANT 确定性归约切分第一步）。
        if self.disabled:
            return
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        self.nccl.ncclReduce(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(output_tensor.data_ptr()),
            input_tensor.numel(),
            ncclDataTypeEnum.from_torch(input_tensor.dtype),
            ncclRedOpTypeEnum.from_torch(op),
            root,
            self.comm,
            cudaStream_t(stream.cuda_stream),
        )

    def scatter(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        root: int = 0,
        stream=None,
    ):
        # 由局部源节点 root 将连续拼接的 input_tensor 按 sizes 列表切分并点对点分发给组内各个节点（用于确定性归约切分第二步）。
        # NCCL 无原生 ncclScatter 接口，故在 ncclGroupStart/End 块内：root 节点将自身那份直接本地 copy_，其余非空分片调用 send 发往各节点；
        # 非 root 节点若分到的长度 > 0 则调用 recv 接收，最后统一由 ncclGroupEnd 并发推进避免阻塞。
        if self.disabled:
            return
        assert output_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the output tensor is on {output_tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        self.nccl.ncclGroupStart()
        if self.rank == root:
            split_offset = 0
            for dst, split_size in enumerate(sizes):
                if split_size == 0:
                    continue

                chunk = input_tensor[split_offset : split_offset + split_size, ...]
                if dst == root:
                    output_tensor.copy_(chunk)
                else:
                    self.send(chunk, dst, stream)
                split_offset += split_size
        elif sizes[self.rank] > 0:
            self.recv(output_tensor, root, stream)
        self.nccl.ncclGroupEnd()

    def send(self, tensor: torch.Tensor, dst: int, stream=None):
        # 向组内局部目标序号 dst 异步发送张量。
        # FP8 类型兼容处理：点对点发送只做原始字节搬运而不做算术归约，对于 e5m2 / e4m3fn / fnuz 等各种 1 字节 FP8 变体，
        # 统一将其伪装成单字节无符号整型 uint8 传给 ncclSend，使不支持特定 FP8 枚举的旧版 NCCL/RCCL 也能按精确字节数无损传输。
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        if tensor.dtype in [
            torch.float8_e5m2,
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
            torch.float8_e5m2fnuz,
        ]:
            nccl_dtype = ncclDataTypeEnum.from_torch(torch.uint8)
        else:
            nccl_dtype = ncclDataTypeEnum.from_torch(tensor.dtype)
        self.nccl.ncclSend(
            buffer_type(tensor.data_ptr()),
            tensor.numel(),
            nccl_dtype,
            dst,
            self.comm,
            cudaStream_t(stream.cuda_stream),
        )

    def recv(self, tensor: torch.Tensor, src: int, stream=None):
        # 从组内局部源序号 src 异步接收数据填入预分配的 tensor（同样对 4 种 FP8 格式按 uint8 原始字节接收）。
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        if tensor.dtype in [
            torch.float8_e5m2,
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
            torch.float8_e5m2fnuz,
        ]:
            nccl_dtype = ncclDataTypeEnum.from_torch(torch.uint8)
        else:
            nccl_dtype = ncclDataTypeEnum.from_torch(tensor.dtype)
        self.nccl.ncclRecv(
            buffer_type(tensor.data_ptr()),
            tensor.numel(),
            nccl_dtype,
            src,
            self.comm,
            cudaStream_t(stream.cuda_stream),
        )

    def broadcast(self, tensor: torch.Tensor, src: int, stream=None):
        # 从组内局部源序号 src 向全组原地广播 tensor。
        # 注意 NCCL 接口契约：在发送方（src == self.rank）上必须同时传入有效的 sendbuff 和 recvbuff（传同一指针表示原地不动），
        # 而在非源接收方上 sendbuff 可传空指针 buffer_type()（NULL），仅需提供有效的 recvbuff 接收数据。
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        if src == self.rank:
            sendbuff = buffer_type(tensor.data_ptr())
            # NCCL requires the sender also to have a receive buffer
            recvbuff = buffer_type(tensor.data_ptr())
        else:
            sendbuff = buffer_type()
            recvbuff = buffer_type(tensor.data_ptr())
        self.nccl.ncclBroadcast(
            sendbuff,
            recvbuff,
            tensor.numel(),
            ncclDataTypeEnum.from_torch(tensor.dtype),
            src,
            self.comm,
            cudaStream_t(stream.cuda_stream),
        )

    def group_start(self):
        # 开启 NCCL 批量操作组（配合 group_end 将中间多次通信调用融合为单次 GPU 核函数下发）。
        self.nccl.ncclGroupStart()

    def group_end(self):
        # 结束 NCCL 批量操作组并触发底层融合发射。
        self.nccl.ncclGroupEnd()

    def register_comm_window(self, tensor: torch.Tensor):
        # 将由 ncclMemAlloc 分配的对称显存张量集体注册到当前通信器的对称多播窗口（win_flags=1 即 NCCL_WIN_COLL_SYMMETRIC）。
        return self.nccl.ncclCommWindowRegister(
            self.comm,
            buffer_type(tensor.data_ptr()),
            tensor.numel() * tensor.element_size(),
            1,
        )

    def register_comm_window_raw(self, ptr: int, size: int):
        # 按裸虚拟地址 ptr 与段总字节数 size 集体注册整个对称显存物理段（由 pynccl_allocator.nccl_symm_mem_context.__exit__ 调用）。
        return self.nccl.ncclCommWindowRegister(self.comm, buffer_type(ptr), size, 1)

    def deregister_comm_window(self, window):
        # 集体注销对称显存窗口句柄。
        return self.nccl.ncclCommWindowDeregister(self.comm, window)

    def suspend(self):
        """Release comm GPU memory (collective, idempotent); keeps topology."""
        # 集体挂起通信器释放其内部通道显存池（幂等操作：已禁用或已处于挂起态时直接返回；旧版 NCCL/RCCL 无此符号时打印警告跳过）。
        if self.disabled or self._suspended:
            return
        if not self.nccl.has_symbol("ncclCommSuspend"):
            logger.warning_once(
                "ncclCommSuspend is not available in the loaded NCCL/RCCL "
                "library (requires NCCL >= 2.29.7); skipping communicator "
                "memory suspension."
            )
            return
        self.nccl.ncclCommSuspend(self.comm, _NCCL_SUSPEND_MEM)
        self._suspended = True

    def resume(self):
        """Restore a suspended comm (collective); no-op unless suspended."""
        # 集体唤醒此前已挂起的通信器并恢复其内部显存池（仅当 _suspended 为 True 时执行）。
        if self.disabled or not self._suspended:
            return
        self.nccl.ncclCommResume(self.comm)
        self._suspended = False

    def batch_isend_irecv(self, p2p_ops: list, stream=None):
        # 在一对 group_start / group_end 内部遍历 PyTorch P2POp 描述对象列表，将所有 isend 与 irecv 聚合进单次 GPU 核函数并发执行，
        # 注意这里读取的是 op.group_peer（组内局部序号）而非全局 rank。
        if self.disabled:
            return
        if stream is None:
            stream = current_stream()
        self.group_start()
        for op in p2p_ops:
            if op.op is torch.distributed.isend:
                self.send(op.tensor, op.group_peer, stream)
            elif op.op is torch.distributed.irecv:
                self.recv(op.tensor, op.group_peer, stream)

        self.group_end()
