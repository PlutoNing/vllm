# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copyreg
import functools
import io
import os
import pickle
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from pickle import PickleBuffer
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

import torch
import torch.distributed as dist
import zmq
from torch.distributed import ProcessGroup
from zmq import (  # type: ignore
    IPV6,  # type: ignore
    PUB,
    SUB,
    SUBSCRIBE,
    XPUB,
    XPUB_VERBOSE,
    Context,
)

import vllm.envs as envs
from vllm.distributed.utils import StatelessProcessGroup, sched_yield
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.network_utils import (
    get_ip,
    get_open_zmq_inproc_path,
    get_open_zmq_ipc_path,
    is_valid_ipv6_address,
)

logger = init_logger(__name__)


# 基于 POSIX 共享内存无锁环形队列（ShmRingBuffer）与 ZeroMQ（PUB/SUB 跨机及超长溢出旁路 + 双速唤醒通知）的一写多读广播消息队列实现。
# 核心上游调用方有两个：
#   1. V1 EngineCore 与多进程 GPU/CPU Worker 之间的控制通道（Executor 每步向全部本地/远端 Worker 广播 SchedulerOutput 调度批次指令）；
#   2. GroupCoordinator.mq_broadcaster（当 use_message_queue_broadcaster=True 时加速组内 broadcast_object / broadcast_tensor_dict 元数据广播）。

SPINLOOP_EXT_ENABLED = False
if envs.VLLM_USE_SPINLOOP_EXT:
    try:
        from vllm.spinloop import spinloop

        SPINLOOP_EXT_ENABLED = True
    except ImportError:
        logger.warning(
            "spinloop extension could not be loaded, disabling VLLM_USE_SPINLOOP_EXT!"
        )
SPINLOOP_TIMEOUT_SECONDS = 0.1

if TYPE_CHECKING:
    from _typeshed import SizedBuffer

VLLM_RINGBUFFER_WARNING_INTERVAL = envs.VLLM_RINGBUFFER_WARNING_INTERVAL
# Cap on how long an idle reader parks before re-reading the authoritative SHM
# written-flag. Bounds lost-notify recovery latency to ~5s while the periodic
# wakeup stays negligible (one flag check per reader every 5s).
# 空闲进入 ZMQ poll 睡眠的读端最长每 5000ms 自动醒来重检一次共享内存标志位，为极低概率的 PUB/SUB 通知丢包提供确定性的自愈上界。
SHM_READER_RECHECK_INTERVAL_MS = 5000


from_bytes_big = functools.partial(int.from_bytes, byteorder="big")


# Memory fence for cross-process shared memory visibility.
# Required for correct producer-consumer synchronization when using
# shared memory without locks.
_memory_fence_lock = threading.Lock()


def memory_fence():
    """
    Full memory barrier for shared memory synchronization.

    Ensures all prior memory writes are visible to other processes before
    any subsequent reads. This is critical for lock-free producer-consumer
    patterns using shared memory.

    Implementation acquires and immediately releases a lock. Python's
    threading.Lock provides sequentially consistent memory barrier semantics
    across all major platforms (POSIX, Windows). This is a lightweight
    operation (~20ns) that guarantees:
    - All stores before the barrier are visible to other threads/processes
    - All loads after the barrier see the latest values
    """
    # 跨进程无锁共享内存全序内存屏障（Full Memory Barrier）：
    # Python 标准库未直接暴露 CPU mfence / dmb 指令，此处借用获取并立即释放进程私有的 threading.Lock（底层 pthread_mutex_lock/unlock 必含原子指令与全内存屏障），
    # 强制刷空当前 CPU 核心的 Store Buffer 并使失效队列生效，防止弱内存序 CPU（如 ARM64）将标志位写入重排到实际数据写入之前。
    # Lock acquire/release provides full memory barrier semantics.
    # Using context manager ensures lock release even on exceptions.
    with _memory_fence_lock:
        pass


def to_bytes_big(value: int, size: int) -> bytes:
    return value.to_bytes(size, byteorder="big")


LONG_WAIT_TIME_LOG_MSG = (
    "No available shared memory broadcast block found "
    "in %d seconds. This typically happens "
    "when some processes are hanging or doing some "
    "time-consuming work (e.g. compilation, "
    "weight/kv cache quantization)."
)


# 面向共享内存读端与写端的自适应双速唤醒同步器（热态忙轮询 + 冷态 ZMQ epoll 休眠）。
# 解决的核心矛盾：若每次读共享内存都先走内核态 ZMQ socket 唤醒，会白白增加十微秒级系统调用延迟；若纯死循环忙等，在无请求空闲期又会烧满 100% CPU。
# 因此在距离上次读取不超过 busy_loop_s（默认 1 秒）的连续推理热态下直接用户态 sched_yield 快速轮询共享内存；空闲超 1 秒后自动切入 ZMQ Poller 休眠。
class SpinCondition:
    """
    This class implements an interface similar to a threading.Condition. It
    allows a writer to notify readers to wake up and read from the shared memory
    buffer. This notification is done over a zmq socket.

    For optimal performance under load we don't want the readers to need to poll
    the zmq socket for every read. So the `wait` method here will return
    immediately when reads are frequent, and will only enter "idle mode" and
    await a notification on the zmq socket after a period of inactivity. This
    allows the readers to spin quickly, hence "SpinCondition".

    To support clean shutdown, a separate thread in the reader's process must be
    able to wake the reader so that it can exit. A separate cancel() method is
    implemented with an in-process socket to allow this interruption.
    """

    def __init__(
        self,
        is_reader: bool,
        context: zmq.Context,
        notify_address: str,
        busy_loop_s: float = 1,
    ):
        # 根据角色（读端或写端）初始化 ZMQ 唤醒套接字以及读端进程内优雅退出中断管道。
        self.is_reader = is_reader

        if is_reader:
            # Time of last shm buffer read
            self.last_read = time.monotonic()

            # Time to keep busy-looping on the shm buffer before going idle
            self.busy_loop_s = busy_loop_s

            # Readers subscribe to write notifications
            # 读端创建 SUB 套接字连接写端的本地 IPC 通知地址；
            # 开启 zmq.CONFLATE=1 仅保留最后一条未读通知，防止热态忙轮询期间不消费 socket 导致通知消息在接收缓冲中无限堆积。
            self.local_notify_socket: zmq.Socket = context.socket(SUB)
            # Set zmq.CONFLATE to only keep the last message that the socket
            # receives. This prevents us from piling up notification messages
            # under high load when we aren't polling the socket.
            self.local_notify_socket.setsockopt(zmq.CONFLATE, 1)
            # Subscribe to all messages on the socket
            self.local_notify_socket.setsockopt_string(SUBSCRIBE, "")
            self.local_notify_socket.connect(notify_address)

            # Readers require a process-local socket to poll for cancellation
            # 创建一对进程内（inproc://）PAIR 套接字并同时注册进 Poller：
            # 允许读端进程内的监控线程调用 cancel() 向 write_cancel_socket 写 1 字节，立即打断正在 poll 阻塞的读线程使其优雅退出。
            cancel_path = get_open_zmq_inproc_path()
            self.write_cancel_socket: zmq.Socket = context.socket(zmq.PAIR)
            self.write_cancel_socket.bind(cancel_path)
            self.read_cancel_socket: zmq.Socket = context.socket(zmq.PAIR)
            self.read_cancel_socket.connect(cancel_path)

            # Poller allows waiting on either `.notify()` or `.cancel()`
            self.poller = zmq.Poller()
            self.poller.register(self.read_cancel_socket, zmq.POLLIN)
            self.poller.register(self.local_notify_socket, zmq.POLLIN)
        else:
            # Writer side publishes write notifications
            # 写端创建 PUB 套接字并将发送高水位 SNDHWM 设为 1：一旦队列里已有未发出的唤醒字节，后续高频写入自动静默丢弃多余唤醒信号，绝不阻塞写端。
            self.local_notify_socket: zmq.Socket = context.socket(PUB)  # type: ignore
            # Set high water mark to 1 - we don't need to send a massive amount of
            # pings during busy operation. PUB sockets will silently drop subsequent
            # messages after the high water mark is reached.
            self.local_notify_socket.setsockopt(zmq.SNDHWM, 1)
            self.local_notify_socket.bind(notify_address)

            self.last_read = 0
            self.busy_loop_s = 0
            self.read_cancel_socket = None
            self.write_cancel_socket = None
            self.poller = None

    def record_read(self):
        # 每次成功消费共享内存块后刷新最近活跃时间戳，延长热态忙轮询窗口。
        self.last_read = time.monotonic()

    def cancel(self):
        # 由读端同进程内的监控/关闭线程调用，向进程内管道发送 1 字节唤醒阻塞在 wait() 中的读线程。
        # Sends cancellation ping that will cause the reader to wake up.
        # This is done from a monitor thread in the same process as the reader.
        if self.is_reader:
            logger.debug("Canceling waiting reads on SHM Buffer")
            self.write_cancel_socket.send(b"\x00")

    def wait(self, timeout_ms: int | None = None) -> None:
        """Wait for data on the shared memory buffer.

        Yields the scheduler then returns immediately if it has been less than
        self.busy_loop_s since the last read.

        Otherwise, enters idle mode and awaits a socket ping for at most
        `timeout_ms` milliseconds, or indefinitely if timeout_ms is None.
        """
        # 读端发现当前槽位尚未就绪时的等待入口：
        #   - 热态（距上次读取 <= busy_loop_s）：调用 sched_yield() 让出一次 CPU 调度片后立即返回重检共享内存标志；
        #   - 冷态（空闲超时）：调用 poller.poll 进入内核态阻塞等待写端 notify() 通知、本地 cancel() 取消或超时唤醒。
        assert self.is_reader, "Only readers can wait"

        current_time = time.monotonic()
        if current_time <= self.last_read + self.busy_loop_s:
            sched_yield()
        else:
            events = dict(self.poller.poll(timeout=timeout_ms))

            if self.read_cancel_socket in events:
                logger.debug("Poller received cancel event")
            elif self.local_notify_socket in events:
                logger.debug("Poller received notify event")
                # Since zmq.CONFLATE is set, there will only be one notification
                # to read from the socket
                self.local_notify_socket.recv(flags=zmq.NOBLOCK, copy=False)
            else:
                logger.debug("Poller timed out")

    def notify(self):
        """Notifies all readers to wake up"""
        # 写端每写完一个数据块后广播 1 字节唤醒所有可能处于冷态休眠的本地读端。
        assert not self.is_reader, "Only writers can notify"
        self.local_notify_socket.send(b"\x00")


SHM_PATH = "/dev/shm"


def check_shm_free_space(required_bytes: int, shm_path: str = SHM_PATH) -> None:
    """Raise if ``shm_path`` cannot fit a ``required_bytes`` shared segment.

    Args:
        required_bytes: Size of the shared-memory segment to be created.
        shm_path: Mount point backing POSIX shared memory; skipped if absent.

    Raises:
        RuntimeError: If ``required_bytes`` exceeds the free space.
    """
    # 创建大型共享内存前预检 /dev/shm 可用空间（例如 Docker 容器默认仅挂载 64MB /dev/shm），不足时给出明确的 --shm-size / --ipc=host 扩容提示。
    if not os.path.isdir(shm_path):
        return
    free_bytes = shutil.disk_usage(shm_path).free
    if required_bytes <= free_bytes:
        return
    mib = 1 << 20
    raise RuntimeError(
        f"Insufficient space in {shm_path}: {required_bytes / mib:.0f} MiB "
        f"required, {free_bytes / mib:.0f} MiB free. Increase {shm_path} "
        "(e.g. --shm-size or --ipc=host)."
    )


# 底层基于 Python multiprocessing.shared_memory（POSIX /dev/shm）的无锁定长槽位环形广播缓冲区。
# 内存物理布局（以 n_reader=2, max_chunk_bytes=24MiB, max_chunks=10 为例）：
#   - 前半部分 [0, 240MiB)：连续排列 10 个 24MiB 的数据槽位（chunk0 .. chunk9）；
#   - 后半部分 [240MiB, 240MiB + 30B)：连续排列 10 组状态字节，每组占 1 + n_reader = 3 字节 [written_flag, reader0_flag, reader1_flag]。
class ShmRingBuffer:
    def __init__(
        self,
        n_reader: int,
        max_chunk_bytes: int,
        max_chunks: int,
        name: str | None = None,
    ):
        """
        A shared memory ring buffer implementation for broadcast communication.
        Essentially, it is a queue where only one will `enqueue` and multiple
        will `dequeue`. The max size of each item, together with the max number
        of items that can be stored in the buffer are known in advance.
        In this case, we don't need to synchronize the access to
         the buffer.

        Buffer memory layout:
                  data                                 metadata
                    |                                      |
                    | (current_idx)                        | (current_idx)
                    v                                      v
        +-------------------------------+----------------------------------------+
        | chunk0 | chunk1 | ... | chunk | metadata0 | metadata1 | ... | metadata |
        +-------------------------------+----------------------------------------+
        | max_chunks x max_chunk_bytes  | max_chunks x (1 + n_reader) bytes      |

        metadata memory layout: each byte is a flag, the first byte is the written
        flag, and the rest are reader flags. The flags are set to 0 by default.
        +--------------+--------------+--------------+-----+--------------+
        | written_flag | reader0_flag | reader1_flag | ... | readerN_flag |
        +--------------+--------------+--------------+-----+--------------+

        The state of metadata is as follows:

        (case 1) 0???...???: the block is not written yet, cannot read, can write
        (case 2) 1000...000: the block is just written, can read, cannot write
        (case 3) 1???...???: the block is written and read by some readers, can read if not read, cannot write
        (case 4) 1111...111: the block is written and read by all readers, cannot read, can write

        State transition for readers:

        When a reader finds a block that it can read (case 2 or 3), it can yield the block for caller to read.
        Only after the caller finishes reading the block, the reader can mark the block as read.
        Readers only mark the block as read (from 0 to 1), the writer marks the block as ready to read (from 1 to 0).

        State transition for writer:

        When the writer writes to a block (case 1 or 4), it first resets the written flag to 0, converting either case
        to case 1. Then it can yield the block for caller to write. After the caller finishes writing the block, the writer
        can reset the reader flags to 0, and mark the block as written (from 0 to 1).
        NOTE: the order is important here, first reset the reader flags (so that we are still in case 1), then mark the block as written. The state transition is atomic. If we do it in the reverse order, it will go through case 3 and then back to case 2, and readers might read the intermediate case 3, which is not correct.

        During creation, `name` is None and the buffer is created. We can pass the
        created object to other processes by pickling it. The other processes will
        get the name of the shared memory and open it, so that they can access the
        same shared memory buffer.
        """  # noqa
        self.n_reader = n_reader
        self.metadata_size = 1 + n_reader
        self.max_chunk_bytes = max_chunk_bytes
        self.max_chunks = max_chunks
        self.total_bytes_of_buffer = (
            self.max_chunk_bytes + self.metadata_size
        ) * self.max_chunks
        self.data_offset = 0
        self.metadata_offset = self.max_chunk_bytes * self.max_chunks

        if name is None:
            # we are creating a buffer
            # 写端创建路径（name 为 None）：检查可用空间后调用 SharedMemory(create=True) 创建共享内存，并将尾部全部元数据标志字节清零（初始均为未写入态 0）。
            self.is_creator = True
            check_shm_free_space(self.total_bytes_of_buffer)
            self.shared_memory = shared_memory.SharedMemory(
                create=True, size=self.total_bytes_of_buffer
            )
            assert self.shared_memory.buf is not None, "Buffer was not created"
            # initialize the metadata section to 0
            with self.shared_memory.buf[self.metadata_offset :] as metadata_buffer:
                torch.frombuffer(metadata_buffer, dtype=torch.uint8).fill_(0)
        else:
            # we are opening an existing buffer
            # 读端挂载路径（传入写端生成的共享内存名 name）：
            # 临时屏蔽 Python resource_tracker.register——因为 Python 标准库存在缺陷，非创建方读进程退出时若触发了 resource_tracker，
            # 会越权把仍在被其他进程使用的共享内存文件直接 unlink 删掉并刷出警告。
            self.is_creator = False
            # fix to https://stackoverflow.com/q/62748654/9191338
            # Python incorrectly tracks shared memory even if it is not
            # created by the process. The following patch is a workaround.
            with patch(
                "multiprocessing.resource_tracker.register",
                lambda *args, **kwargs: None,
            ):
                try:
                    self.shared_memory = shared_memory.SharedMemory(name=name)
                    # See https://docs.python.org/3/library/multiprocessing.shared_memory.html # noqa
                    # Some platforms allocate memory based on page size,
                    # so the shared memory block size may be larger or equal
                    # to the requested size. The size parameter is ignored
                    # when attaching to an existing block.
                    assert self.shared_memory.size >= self.total_bytes_of_buffer
                except FileNotFoundError:
                    # we might deserialize the object in a different node
                    # in this case, this object is not used,
                    # and we should suppress the error
                    # 跨机广播 Handle 时，远端节点没有写端所在的本地 /dev/shm 文件（远端实际走 TCP ZMQ 通道），因此静默忽略 FileNotFoundError。
                    pass

    def handle(self):
        # 导出供跨进程重建 ShmRingBuffer 所需的四元组句柄参数。
        return (
            self.n_reader,
            self.max_chunk_bytes,
            self.max_chunks,
            self.shared_memory.name,
        )

    def __reduce__(self):
        return (
            self.__class__,
            self.handle(),
        )

    def __del__(self):
        # 析构时所有进程均调用 close() 解除本地 mmap 映射；仅创建方（写端）调用 unlink() 删除 /dev/shm 下的共享内存文件。
        if hasattr(self, "shared_memory"):
            self.shared_memory.close()
            if self.is_creator:
                self.shared_memory.unlink()

    @contextmanager
    def get_data(self, current_idx: int):
        # 切出并返回第 current_idx 号槽位的 max_chunk_bytes 字节数据区 memoryview 视图。
        start = self.data_offset + current_idx * self.max_chunk_bytes
        end = start + self.max_chunk_bytes
        assert self.shared_memory.buf is not None, "Buffer has been closed"
        with self.shared_memory.buf[start:end] as buf:
            yield buf

    @contextmanager
    def get_metadata(self, current_idx: int):
        # 切出并返回第 current_idx 号槽位的 1 + n_reader 字节状态标志区 memoryview 视图。
        start = self.metadata_offset + current_idx * self.metadata_size
        end = start + self.metadata_size
        assert self.shared_memory.buf is not None, "Buffer has been closed"
        with self.shared_memory.buf[start:end] as buf:
            yield buf


def _rebuild_tensor(buf: Any, shape: tuple[int, ...], dtype_str: str) -> torch.Tensor:
    """Rebuild a tensor from an out-of-band pickle buffer.

    Counterpart of `_reduce_tensor`. Note that pickle passes the original
    buffer-providing object from `loads(buffers=...)` straight to this
    function (no `PickleBuffer` wrapper on the receiving side), so `buf` is
    a `zmq.Frame`, a `memoryview` of a shared-memory ring chunk, or `bytes`
    if the buffer was serialized in-band.
    """
    # 接收端配合下方 _reduce_tensor 从 Pickle Protocol 5 带外缓冲区还原 CPU 张量的重构函数。
    # 区分两种底层缓冲区生命周期：
    #   - 若来自 ZMQ 多帧套接字（buf 为 zmq.Frame）：该 Frame 独立拥有接收内存块所有权，直接 torch.frombuffer 零拷贝别名引用即可；
    #   - 若来自共享内存环形槽位（buf 为槽位切片 memoryview）：一旦读端退出 acquire_read 将标志置为已读，写端后续轮次就会复用覆盖该槽位，
    #     因此必须通过 bytearray(buf) 拷贝一份独立可写内存再构造张量，防止后续推理步数据被写端异步踩坏。
    dtype = getattr(torch, dtype_str)
    assert isinstance(dtype, torch.dtype)
    if isinstance(buf, zmq.Frame):
        # ZMQ frames own their message memory independently of any context,
        # so the tensor can safely alias it with zero copies. The tensor's
        # storage keeps the frame (and thus its bytes) alive via a strong
        # reference for as long as the tensor is.
        try:
            return torch.frombuffer(buf, dtype=torch.uint8).view(dtype).view(shape)
        except ValueError:
            # Empty or read-only frame buffer; fall through to the copy path.
            pass
    # Shared-memory ring buffer chunks are reused by the writer once all
    # readers have marked them read, so we must copy out of them. bytearray
    # (vs bytes) keeps the resulting tensor writable, matching normal tensor
    # semantics.
    raw = bytearray(buf)
    if not raw:
        assert 0 in shape
        return torch.empty(shape, dtype=dtype)
    return torch.frombuffer(raw, dtype=torch.uint8).view(dtype).view(shape)


def _reduce_tensor(tensor: torch.Tensor):
    """Reduce a CPU tensor to a `PickleBuffer` for out-of-band pickling.

    `torch.Tensor.__reduce_ex__` copies the tensor bytes into the pickle
    byte stream via `torch.serialization` and never emits a `PickleBuffer`,
    which defeats the out-of-band buffer handling in `MessageQueue.enqueue`.
    This reducer instead exposes the tensor's memory directly, so large
    tensors (e.g. `prompt_embeds` in `SchedulerOutput`) traverse the queue
    without being copied into and back out of the pickled message.
    """
    # 发送端针对普通连续/跨步无梯度 CPU 张量的自定义序列化器（注入到 Pickler.dispatch_table[torch.Tensor]）：
    # PyTorch 默认的 Tensor 序列化会把全部字节先拷贝进 BytesIO 主流；此处将其转为 uint8 numpy 视图包装进 PickleBuffer 走带外回调，
    # 对于 >=1MiB 的大张量（如多模态嵌入 prompt_embeds 或语法掩码）可直接零中间拷贝写入共享内存槽位或 ZMQ 发送帧。
    if (
        tensor.device.type == "cpu"
        and tensor.layout == torch.strided
        and not tensor.requires_grad
    ):
        try:
            # The uint8 view exposes the raw bytes via the buffer protocol,
            # including for dtypes numpy doesn't recognize (bfloat16, fp8, ...).
            # reshape(-1) first so that 0-dim tensors can be viewed as well.
            raw = tensor.contiguous().reshape(-1).view(torch.uint8).numpy()
        except RuntimeError:
            # Exotic tensors (e.g. with the conjugate bit set) that don't
            # support aliasing views; let torch handle them.
            pass
        else:
            dtype_str = str(tensor.dtype).removeprefix("torch.")
            return _rebuild_tensor, (PickleBuffer(raw), tuple(tensor.shape), dtype_str)

    # Fall back to torch's default (copying) reduction.
    return tensor.__reduce_ex__(pickle.HIGHEST_PROTOCOL)


# 写端导出并广播给所有本地/远端读端用于连接同一广播队列的元数据句柄。
@dataclass
class Handle:
    local_reader_ranks: list[int] = field(default_factory=list)

    buffer_handle: tuple[int, int, int, str] | None = None
    local_subscribe_addr: str | None = None
    local_notify_addr: str | None = None
    remote_subscribe_addr: str | None = None
    remote_addr_ipv6: bool = False


# 统一封装“同机共享内存环形队列 + 同机超长消息 IPC ZMQ 旁路 + 跨机 TCP ZMQ 通道”的一写多读广播队列。
class MessageQueue:
    def __init__(
        self,
        n_reader,  # number of all readers
        n_local_reader,  # number of local readers through shared memory
        local_reader_ranks: list[int] | None = None,
        # Default of 24MiB chosen to be large enough to accommodate grammar
        # bitmask tensors for large batches (1024 requests).
        max_chunk_bytes: int = 1024 * 1024 * 24,
        max_chunks: int = 10,
        connect_ip: str | None = None,
    ):
        # 写端（Writer）构造函数：按本地读端数与远端读端数分别建立共享内存环、IPC XPUB 溢出套接字、SpinCondition 唤醒器及 TCP XPUB 远端套接字。
        if local_reader_ranks is None:
            local_reader_ranks = list(range(n_local_reader))
        else:
            assert len(local_reader_ranks) == n_local_reader
        self.n_local_reader = n_local_reader
        n_remote_reader = n_reader - n_local_reader
        self.n_remote_reader = n_remote_reader
        self.shutting_down = False
        context = Context()

        if n_local_reader > 0:
            # for local readers, we will:
            # 1. create a shared memory ring buffer to communicate small data
            # 2. create a publish-subscribe socket to communicate large data
            # 存在同机读端时：
            # 1) 创建默认 10 * 24MiB 的共享内存环处理绝大多数常规控制消息；
            # 2) 创建开启了 XPUB_VERBOSE 的本地 IPC XPUB 套接字（一方面用于在 wait_until_ready 中确认全部订阅者就绪，另一方面作为 >=24MiB 超大对象的溢出旁路）；
            # 3) 创建写端 SpinCondition 用于唤醒空闲休眠的读端。
            self.buffer = ShmRingBuffer(n_local_reader, max_chunk_bytes, max_chunks)

            # XPUB is very similar to PUB,
            # except that it can receive subscription messages
            # to confirm the number of subscribers
            self.local_socket = context.socket(XPUB)
            # set the verbose option so that we can receive every subscription
            # message. otherwise, we will only receive the first subscription
            # see http://api.zeromq.org/3-3:zmq-setsockopt for more details
            self.local_socket.setsockopt(XPUB_VERBOSE, True)
            local_subscribe_addr = get_open_zmq_ipc_path()
            logger.debug("Binding to %s", local_subscribe_addr)
            self.local_socket.bind(local_subscribe_addr)

            self.current_idx = 0

            # Create the notification side of the SpinCondition
            local_notify_addr = get_open_zmq_ipc_path()
            self._spin_condition = SpinCondition(
                is_reader=False, context=context, notify_address=local_notify_addr
            )
        else:
            self.buffer = None  # type: ignore
            local_subscribe_addr = None
            self.local_socket = None
            self.current_idx = -1
            local_notify_addr = None
            self._spin_condition = None  # type: ignore

        remote_addr_ipv6 = False
        # 存在跨机远端读端时：绑定随机空闲端口（:0）创建 TCP XPUB 套接字并读回实际绑定的端口号存入 Handle。
        if n_remote_reader > 0:
            # for remote readers, we will:
            # create a publish-subscribe socket to communicate large data
            if not connect_ip:
                connect_ip = get_ip()
            self.remote_socket = context.socket(XPUB)
            self.remote_socket.setsockopt(XPUB_VERBOSE, True)
            if is_valid_ipv6_address(connect_ip):
                self.remote_socket.setsockopt(IPV6, 1)
                remote_addr_ipv6 = True
                connect_ip = f"[{connect_ip}]"
            self.remote_socket.bind(f"tcp://{connect_ip}:0")
            last_endpoint = self.remote_socket.getsockopt(zmq.LAST_ENDPOINT)
            remote_subscribe_port = last_endpoint.decode().rsplit(":", 1)[1]
            remote_subscribe_addr = f"tcp://{connect_ip}:{remote_subscribe_port}"
        else:
            remote_subscribe_addr = None
            self.remote_socket = None

        self._is_writer = True
        self._is_local_reader = False
        self.local_reader_rank = -1
        # rank does not matter for remote readers
        self._is_remote_reader = False

        self.handle = Handle(
            local_reader_ranks=local_reader_ranks,
            buffer_handle=self.buffer.handle() if self.buffer is not None else None,
            local_subscribe_addr=local_subscribe_addr,
            local_notify_addr=local_notify_addr,
            remote_subscribe_addr=remote_subscribe_addr,
            remote_addr_ipv6=remote_addr_ipv6,
        )

        logger.debug("vLLM message queue communication handle: %s", self.handle)

    def export_handle(self) -> Handle:
        return self.handle

    @staticmethod
    def create_from_handle(handle: Handle, rank) -> "MessageQueue":
        # 读端（Reader）工厂方法：根据写端广播过来的 Handle 以及自身在组内的 rank，判断自己是同机本地读端还是跨机远端读端并挂载对应资源。
        self = MessageQueue.__new__(MessageQueue)
        self.handle = handle
        self._is_writer = False

        context = Context()

        if rank in handle.local_reader_ranks:
            # 同机读端：打开写端创建的 ShmRingBuffer，记录自己在本地读端列表中的紧凑下标 local_reader_rank（对应元数据区的第 local_reader_rank + 1 字节），
            # 并连接本地 IPC SUB 溢出套接字与 SpinCondition 唤醒器。
            assert handle.buffer_handle is not None
            self.buffer = ShmRingBuffer(*handle.buffer_handle)
            self.current_idx = 0
            self.local_reader_rank = handle.local_reader_ranks.index(rank)
            self._is_local_reader = True
            self._is_remote_reader = False

            self.local_socket = context.socket(SUB)
            self.local_socket.setsockopt_string(SUBSCRIBE, "")
            socket_addr = handle.local_subscribe_addr
            logger.debug("Connecting to %s", socket_addr)
            self.local_socket.connect(socket_addr)

            self.remote_socket = None
            assert isinstance(handle.local_notify_addr, str)
            self._spin_condition = SpinCondition(
                is_reader=True, context=context, notify_address=handle.local_notify_addr
            )
        else:
            # 跨机读端：不访问共享内存，直接通过 TCP SUB 套接字连接写端的 remote_subscribe_addr 接收所有广播消息。
            self.buffer = None  # type: ignore
            self.current_idx = -1
            self.local_reader_rank = -1
            self._is_local_reader = False
            self._is_remote_reader = True

            self.local_socket = None

            self.remote_socket = context.socket(SUB)
            self.remote_socket.setsockopt_string(SUBSCRIBE, "")
            if handle.remote_addr_ipv6:
                self.remote_socket.setsockopt(IPV6, 1)
            socket_addr = handle.remote_subscribe_addr
            logger.debug("Connecting to %s", socket_addr)
            self.remote_socket.connect(socket_addr)
            self._spin_condition = None  # type: ignore

        self.shutting_down = False
        return self

    def wait_until_ready(self):
        """This is a collective operation. All processes (including the
        readers and the writer) should call this function.
        """
        # 解决 ZeroMQ PUB/SUB 经典“慢连接丢包（Slow Joiner）”问题的集体握手屏障：
        # ZMQ SUB connect 是后台异步建连的，若写端不等所有读端连上就直接发第一条业务消息，未完成握手的读端会静默丢失消息。
        # 因此写端在 XPUB 套接字上精确收齐全部 n_local_reader / n_remote_reader 条订阅帧后再下发 b"READY"，所有读端阻塞等到 b"READY" 后才退出建链阶段。
        if self._is_writer:
            # wait for all readers to connect

            # local readers
            for i in range(self.n_local_reader):
                # wait for subscription messages from all local readers
                self.local_socket.recv()
            if self.n_local_reader > 0:
                # send a message to all local readers
                # to make sure the publish channel is working
                self.local_socket.send(b"READY")

            # remote readers
            for i in range(self.n_remote_reader):
                # wait for subscription messages from all remote readers
                self.remote_socket.recv()
            if self.n_remote_reader > 0:
                # send a message to all remote readers
                # to make sure the publish channel is working
                self.remote_socket.send(b"READY")
        elif self._is_local_reader:
            # wait for the writer to send a message
            recv = self.local_socket.recv()
            assert recv == b"READY"
        elif self._is_remote_reader:
            # wait for the writer to send a message
            recv = self.remote_socket.recv()
            assert recv == b"READY"

    def shutdown(self):
        """If this is an idle reader, wakes it up so it can clean up and shut
        down"""
        # 标记队列正在关闭并触发 SpinCondition.cancel() 唤醒阻塞在读等待中的本地读端线程。
        self.shutting_down = True
        if self._spin_condition is not None:
            self._spin_condition.cancel()

    @contextmanager
    def acquire_write(self, timeout: float | None = None):
        # 写端获取下一个可写环形槽位（self.current_idx）并在写入完成后发布状态标志的上下文管理器。
        assert self._is_writer, "Only writers can acquire write"
        start_time = time.monotonic()
        n_warning = 1
        while True:
            with self.buffer.get_metadata(self.current_idx) as metadata_buffer:

                def check():
                    # 槽位可写的充要条件：要么尚未写入过（written_flag == 0），要么上一轮写入的数据已被全部 n_reader 个本地读端读完（read_count == n_reader）。
                    memory_fence()
                    read_count = sum(metadata_buffer[1:])
                    written_flag = metadata_buffer[0]
                    return not (written_flag and read_count != self.buffer.n_reader)

                if SPINLOOP_EXT_ENABLED and not check():
                    spinloop(metadata_buffer, check, timeout=SPINLOOP_TIMEOUT_SECONDS)

                if not check():
                    # this block is written and not read by all readers
                    # for writers, `self.current_idx` is the next block to write
                    # if this block is not ready to write,
                    # we need to wait until it is read by all readers
                    # 当前槽位仍有慢读端尚未消费完毕（队列满背压）：让出 CPU 时间片，检查超时并定期打印慢节点等待日志后重试。

                    # Release the processor to other threads
                    sched_yield()

                    # if we time out, raise an exception
                    elapsed = time.monotonic() - start_time
                    if timeout is not None and elapsed > timeout:
                        raise TimeoutError

                    # if we wait for a long time, log a message
                    if elapsed > VLLM_RINGBUFFER_WARNING_INTERVAL * n_warning:
                        logger.info(
                            LONG_WAIT_TIME_LOG_MSG, VLLM_RINGBUFFER_WARNING_INTERVAL
                        )
                        n_warning += 1

                    continue
                # found a block that is either
                # (1) not written
                # (2) read by all readers

                # 拿到可写槽位后的状态翻转顺序（无锁并发安全关键点）：
                #   1. 先把 written_flag 置 0（状态从 [1, 1..1] 变为 [0, 1..1]，确保写数据期间任何读端看到 written_flag==0 都不会误读）；
                #   2. yield buf 交给外层 enqueue 写入真实载荷字节；
                #   3. 写完载荷后，必须先将所有 reader_flag 清零（变为 [0, 0..0]），插入第一道 memory_fence() 确保数据与清零标志对全核可见，
                #      最后才把 written_flag 置 1（变为 [1, 0..0]）并插入第二道 memory_fence() 刷出写缓冲，推进槽位指针到下一格。
                #      若反过来先置 written_flag=1 再清零 reader_flag，中间会出现 [1, 1, 0] 瞬态，导致 0 号读端误以为自己已读过而漏读消息。
                # mark the block as not written
                metadata_buffer[0] = 0
                # let caller write to the buffer
                with self.buffer.get_data(self.current_idx) as buf:
                    yield buf

                # caller has written to the buffer
                # NOTE: order is important here
                # first set the read flags to 0
                # then set the written flag to 1
                # otherwise, the readers may think they already read the block
                for i in range(1, self.buffer.n_reader + 1):
                    # set read flag to 0, meaning it is not read yet
                    metadata_buffer[i] = 0
                # Memory fence here ensures the order of the buffer and flag
                # writes. This guarantees that when `metadata_buffer[0] = 1` is
                # visible to readers, `buf` can be completely ready. Without
                # this, some CPU architectures with weak ordering may incur
                # memory inconsistency.
                memory_fence()
                # mark the block as written
                metadata_buffer[0] = 1
                # Memory fence ensures the write is visible to readers on other cores
                # before we proceed. Without this, readers may spin indefinitely
                # waiting for a write that's stuck in our CPU's store buffer.
                memory_fence()
                self.current_idx = (self.current_idx + 1) % self.buffer.max_chunks
                break

    # 管理读端等待超时截止时间、5s 周期性兜底唤醒间隔与长耗时警告节奏的内部计时器。
    class ReadTimeoutWithWarnings:
        def __init__(self, timeout: float | None, should_warn: bool) -> None:
            self.started = time.monotonic()
            self.deadline = sys.maxsize if timeout is None else self.started + timeout

            # if should_warn, we need to wake up periodically to log
            self.warning_wait_time_ms: int | None = (
                VLLM_RINGBUFFER_WARNING_INTERVAL * 1000 if should_warn else None
            )

            self._should_warn = should_warn
            self.n_warning = 1
            self.timeout = timeout

        def timeout_ms(self) -> int:
            """Returns a timeout, capped at the recheck interval, that is:
            - min(time to deadline, time to next warning) if we're logging warnings
            - time to deadline, if we're not logging warnings
            - recheck interval if the timeout is None and we're not logging warnings
            - raise TimeoutError if we are past the deadline
            """
            # 计算单次传给 ZMQ poller.poll 的毫秒超时上限（不超过 5000ms 自愈重检周期，超时则抛出 TimeoutError）。
            wait_ms = SHM_READER_RECHECK_INTERVAL_MS
            if self.warning_wait_time_ms is not None:
                wait_ms = min(wait_ms, self.warning_wait_time_ms)
            if self.timeout is None:
                return wait_ms
            time_left_ms = int((self.deadline - time.monotonic()) * 1000)
            if time_left_ms <= 0:
                raise TimeoutError
            return min(wait_ms, time_left_ms)

        def should_warn(self) -> bool:
            """Returns true if it's time to log a warning for a timeout that is not
            indefinite"""
            if self._should_warn:
                elapsed = time.monotonic() - self.started
                if elapsed >= VLLM_RINGBUFFER_WARNING_INTERVAL * self.n_warning:
                    self.n_warning += 1
                    return True
            return False

    @contextmanager
    def acquire_read(
        self,
        timeout: float | None = None,
        indefinite: bool = False,
    ):
        # 本地读端等待下一个可读槽位（self.current_idx）并在读取完成后标记已读标志的上下文管理器。
        assert self._is_local_reader, "Only readers can acquire read"
        read_timeout = self.ReadTimeoutWithWarnings(
            timeout=timeout, should_warn=not indefinite
        )
        with self.buffer.get_metadata(self.current_idx) as metadata_buffer:
            while True:

                def check():
                    # 本读端可读的充要条件：写端已完成写入（written_flag == 1）且本读端对应的标志位尚未置 1（read_flag == 0）。
                    memory_fence()
                    read_flag = metadata_buffer[self.local_reader_rank + 1]
                    written_flag = metadata_buffer[0]
                    return not (not written_flag or read_flag)

                if SPINLOOP_EXT_ENABLED and not check():
                    spinloop(
                        metadata_buffer[0 : self.local_reader_rank + 1],
                        check,
                        timeout=SPINLOOP_TIMEOUT_SECONDS,
                    )

                if not check():
                    # this block is either
                    # (1) not written
                    # (2) already read by this reader

                    # for readers, `self.current_idx` is the next block to read
                    # if this block is not ready,
                    # we need to wait until it is written
                    # 槽位尚无新数据：委托 SpinCondition.wait 执行双速等待（热态快速让出时间片，冷态 epoll 睡眠），醒来后检查是否收到退出取消信号。
                    self._spin_condition.wait(timeout_ms=read_timeout.timeout_ms())

                    if self.shutting_down:
                        raise RuntimeError("cancelled")

                    # if we wait for a long time, log a message
                    if read_timeout.should_warn():
                        logger.info(
                            LONG_WAIT_TIME_LOG_MSG, VLLM_RINGBUFFER_WARNING_INTERVAL
                        )

                    continue
                # found a block that is not read by this reader
                # let caller read from the buffer
                # 槽位就绪：将数据区视图交给外层 dequeue 解包；无论解包成功或异常，在 finally 中将本读端的标志位置 1、刷入内存屏障并推进槽位下标。
                with self.buffer.get_data(self.current_idx) as buf:
                    try:
                        yield buf
                    finally:
                        # caller has read from the buffer; set the read flag.
                        metadata_buffer[self.local_reader_rank + 1] = 1
                        # Memory fence ensures the read flag is visible to the writer.
                        # Without this, writer may not see our read completion and
                        # could wait indefinitely for all readers to finish.
                        memory_fence()
                        next_idx = self.current_idx + 1
                        self.current_idx = next_idx % self.buffer.max_chunks
                        self._spin_condition.record_read()
                break

    def enqueue(self, obj, timeout: float | None = None):
        """Write to message queue with optional timeout (in seconds)"""
        # 写端将任意 Python 对象（支持内嵌大 CPU Tensor 带外提取）序列化并广播给全体本地与远端读端。
        assert self._is_writer, "Only writers can enqueue"
        # all_buffers[0] 预留给 pickle 主结构字节流，all_buffers[1:] 存放体积 >= 1MiB 的带外大缓冲区（如 CPU Tensor 裸内存视图）。
        # total_bytes 初始记 6 字节头部开销：1B 溢出标记（循环外隐含在 < 比较中）+ 2B 缓冲区总数 + 首帧 4B 长度前缀。
        all_buffers: list[SizedBuffer] = [b""]
        total_bytes = 6  # 2 bytes for oob buffer count, 4 for main buffer size

        def oob_callback(buf: PickleBuffer) -> bool:
            # Pickle Protocol 5 带外缓冲区判定回调：小于 1MiB 的小缓冲返回 True 直接内联进主流减少帧数；
            # >= 1MiB 的大缓冲返回 False 收集到 all_buffers 列表中单独传递，避免在 BytesIO 中发生额外内存拷贝。
            raw_buf = buf.raw()
            if len(raw_buf) < 1024 * 1024:
                # In-line buffers smaller than 1MiB.
                return True
            all_buffers.append(raw_buf)
            nonlocal total_bytes
            total_bytes += len(raw_buf) + 4
            return False

        # CPU tensors are routed through `_reduce_tensor` so that their
        # bytes are emitted as out-of-band buffers instead of being
        # copied into the pickle stream by torch's default reducer.
        # Start from `copyreg.dispatch_table` to preserve globally
        # registered reducers (e.g. `re.Pattern`); the per-pickler
        # dispatch table would otherwise shadow them.
        dispatch_table = dict(copyreg.dispatch_table)
        dispatch_table[torch.Tensor] = _reduce_tensor
        with io.BytesIO() as bio:
            pickler = pickle.Pickler(
                bio,
                protocol=pickle.HIGHEST_PROTOCOL,
                buffer_callback=oob_callback,
            )
            pickler.dispatch_table = dispatch_table
            pickler.dump(obj)
            all_buffers[0] = bio.getvalue()
        if self.n_local_reader > 0:
            # 判断打包后的总体积是否装得下单个 24MiB 共享内存槽位：
            #   - 超长溢出路径（>= max_chunk_bytes）：在共享内存槽位第 0 字节写溢出标记 1 告知读端切换通道，实际多帧数据经本地 IPC XPUB 套接字零拷贝（copy=False）发出；
            #   - 常规快路径（< max_chunk_bytes）：按 [1B 溢出标记 0][2B 缓冲帧个数][4B 帧长 + 帧内容]... 的紧凑大端二进制协议直接写入共享内存槽位。
            if total_bytes + len(all_buffers[0]) >= self.buffer.max_chunk_bytes:
                with self.acquire_write(timeout) as buf:
                    buf[0] = 1  # overflow
                self.local_socket.send_multipart(all_buffers, copy=False)
            else:
                # Byte 0: 0
                # Bytes 1-2: Count of buffers
                # Then each buffer follows, preceded by 4 bytes containing its length:
                # [4 byte int L][L bytes of buffer content] ...
                with self.acquire_write(timeout) as buf:
                    buf[0] = 0  # not overflow
                    offset = 3
                    buf[1:offset] = to_bytes_big(len(all_buffers), 2)  # oob buf count
                    for buffer in all_buffers:
                        buf_len = len(buffer)
                        # prepend each buffer with 4 bytes containing its size.
                        buf_offset = offset + 4
                        buf[offset:buf_offset] = to_bytes_big(buf_len, 4)
                        buf[buf_offset : (offset := buf_offset + buf_len)] = buffer

            # 通知唤醒可能处于空闲休眠状态的本地读端。
            self._spin_condition.notify()

        # 若存在跨机远端读端，通过 TCP XPUB 套接字发送相同的多帧列表。
        if self.n_remote_reader > 0:
            self.remote_socket.send_multipart(all_buffers, copy=False)

    def dequeue(
        self,
        timeout: float | None = None,
        indefinite: bool = False,
    ):
        """Read from message queue with optional timeout (in seconds)"""
        # 读端从广播队列读取并反序列化下一条消息对象（indefinite=True 用于引擎待命等正常无限期阻塞场景，抑制超时慢告警日志）。
        if self._is_local_reader:
            # 本地读端：先获取共享内存槽位检查首字节溢出标志：
            #   - 未溢出（buf[0] == 0）：在持有槽位期间按 [2B 帧数][4B 帧长 + 帧切片] 解析并调用 pickle.loads（内部 _rebuild_tensor 会将带外张量拷出共享内存）；
            #   - 已溢出（buf[0] == 1）：立即退出 with 块释放共享内存槽位，转身从本地 IPC SUB 套接字接收超大对象的多帧消息。
            with self.acquire_read(timeout, indefinite) as buf:
                overflow = buf[0] == 1
                if not overflow:
                    offset = 3
                    buf_count = from_bytes_big(buf[1:offset])
                    all_buffers = []
                    for i in range(buf_count):
                        buf_offset = offset + 4
                        buf_len = from_bytes_big(buf[offset:buf_offset])
                        offset = buf_offset + buf_len
                        all_buffers.append(buf[buf_offset:offset])
                    obj = pickle.loads(all_buffers[0], buffers=all_buffers[1:])
            if overflow:
                obj = MessageQueue.recv(self.local_socket, timeout)
        elif self._is_remote_reader:
            # 远端读端直接从 TCP SUB 套接字阻塞接收多帧消息。
            obj = MessageQueue.recv(self.remote_socket, timeout)
        else:
            raise RuntimeError("Only readers can dequeue")
        return obj

    @staticmethod
    def recv(socket: zmq.Socket, timeout: float | None) -> Any:
        # 从 ZMQ SUB 套接字带超时轮询接收多帧消息（copy=False 返回 zmq.Frame 对象供 _rebuild_tensor 零拷贝包装为 Tensor）。
        # Ensure non-negative timeout passed to zmq poll.
        timeout_ms = None if timeout is None else max(0, int(timeout * 1000))
        if not socket.poll(timeout=timeout_ms):
            raise TimeoutError
        recv, *recv_oob = socket.recv_multipart(copy=False)
        return pickle.loads(recv, buffers=recv_oob)

    def broadcast_object(self, obj=None):
        # 对齐集体通信习惯的对等广播接口：写端调用 enqueue 广播并原样返回 obj，读端忽略传入参数直接调用 dequeue 返回收到的对象。
        if self._is_writer:
            self.enqueue(obj)
            return obj
        return self.dequeue()

    @staticmethod
    def create_from_process_group_single_reader(
        pg: ProcessGroup,
        max_chunk_bytes,
        max_chunks,
        reader_rank: int = 0,
        blocking: bool = False,
    ) -> tuple["MessageQueue", list[Handle]]:
        """
        Creates a MessageQueue for a process group with a single reader.

        This method is designed for scenarios where only one process (the reader)
        will consume messages, and all other processes are writers. It sets up
        the shared memory buffer and communication handles accordingly, and
        gathers the handles from all processes to the reader.

        Args:
            pg (ProcessGroup): The torch distributed process group.
            max_chunk_bytes (int): Maximum size in bytes for each chunk in the buffer.
            max_chunks (int): Maximum number of chunks in the buffer.
            reader_rank (int, optional): The global rank that will act as the reader.
                Defaults to 0.
            blocking (bool, optional): If True, blocks until all processes are ready.
                Defaults to False.

        Returns:
            tuple[MessageQueue, list[Handle]]:
            The MessageQueue instance for the calling process,
            and a list of handles (only non-empty for the reader process).
        """
        # 反向收集拓扑工厂方法（多写单读）：每个进程各自创建一个 1 读端的写队列，并通过 gather_object 将所有写队列的 Handle 汇总给唯一的 reader_rank 进程
        # （例如用于各 Worker 向主控节点上报执行结果或统计指标）。
        from vllm.platforms.interface import get_assigned_physical_gpu_ids

        assigned_physical_gpu_ids = get_assigned_physical_gpu_ids()
        if assigned_physical_gpu_ids is not None:
            local_size = len(assigned_physical_gpu_ids)
        else:
            local_size = current_platform.device_count()
        rank = dist.get_rank()
        same_node = rank // local_size == reader_rank // local_size
        buffer_io = MessageQueue(
            n_reader=1,
            n_local_reader=1 if same_node else 0,
            max_chunk_bytes=max_chunk_bytes,
            max_chunks=max_chunks,
        )
        handle = buffer_io.export_handle()
        handles = [None] * dist.get_world_size(pg) if rank == reader_rank else None
        dist.gather_object(handle, handles, dst=reader_rank, group=pg)
        if blocking:
            buffer_io.wait_until_ready()
        return buffer_io, cast(list[Handle], handles or [])

    @staticmethod
    def create_from_process_group(
        pg: ProcessGroup | StatelessProcessGroup,
        max_chunk_bytes,
        max_chunks,
        writer_rank: int = 0,
        external_writer_handle=None,
        blocking: bool = True,
    ) -> "MessageQueue":
        """
        Creates a MessageQueue for a distributed process group with one writer and
        multiple readers.

        This method is designed for scenarios where one process (the writer) sends
        messages, and all other processes (the readers) receive messages. It sets up
        the shared memory buffer and socket communication handles accordingly, and
        broadcasts the handle from the writer to all readers.

        Args:
            pg (ProcessGroup | StatelessProcessGroup): The torch distributed process
                group.
            max_chunk_bytes (int): Maximum size in bytes for each chunk in the buffer.
            max_chunks (int): Maximum number of chunks in the buffer.
            writer_rank (int, optional): The global rank that will act as the writer.
                Defaults to 0.
            external_writer_handle (Handle, optional): Used when there is a handle
                from an external Message Queue. If provided, use this handle to init
                PG writer message queue instead of creating a new one. Defaults to None.
            blocking (bool, optional): If True, blocks until all processes are ready.
                Defaults to True.

        Returns:
            MessageQueue: The MessageQueue instance for the calling process.

        """
        # 标准一写多读广播队列工厂方法（由 GroupCoordinator.__init__ 等调用）：
        #   1. 调用 in_the_same_node_as 探测组内哪些成员与 writer_rank 位于同一物理机（走共享内存），哪些位于远端节点（走 TCP ZMQ）；
        #   2. writer_rank 创建主写端 MessageQueue（或挂载外部 EngineCore 传入的 external_writer_handle 转为读端）并向全组广播 Handle；
        #   3. 其余所有读进程收到 Handle 后调用 create_from_handle 挂载队列，最后当 blocking=True 时集体调用 wait_until_ready 完成订阅同步。
        if isinstance(pg, ProcessGroup):
            group_rank = dist.get_rank(pg)
            group_world_size = dist.get_world_size(pg)
            global_ranks = dist.get_process_group_ranks(pg)
        else:
            group_rank = pg.rank
            group_world_size = pg.world_size
            global_ranks = list(range(pg.world_size))
        from vllm.distributed.parallel_state import in_the_same_node_as

        status = in_the_same_node_as(pg, source_rank=writer_rank)
        if group_rank == writer_rank:
            if external_writer_handle is not None:
                buffer_io = MessageQueue.create_from_handle(
                    external_writer_handle, group_rank
                )
            else:
                same_node_ranks = [i for i, s in enumerate(status) if s]
                n_reader = group_world_size - 1
                n_local_reader = len(same_node_ranks) - 1
                local_reader_ranks = [i for i in same_node_ranks if i != writer_rank]
                buffer_io = MessageQueue(
                    n_reader=n_reader,
                    n_local_reader=n_local_reader,
                    local_reader_ranks=local_reader_ranks,
                    max_chunk_bytes=max_chunk_bytes,
                    max_chunks=max_chunks,
                )
            handle = buffer_io.export_handle()
            if isinstance(pg, ProcessGroup):
                dist.broadcast_object_list(
                    [handle], src=global_ranks[writer_rank], group=pg
                )
            else:
                pg.broadcast_obj(handle, writer_rank)
        else:
            if isinstance(pg, ProcessGroup):
                recv = [None]
                dist.broadcast_object_list(
                    recv, src=global_ranks[writer_rank], group=pg
                )
                handle = recv[0]  # type: ignore
            else:
                handle = pg.broadcast_obj(None, writer_rank)
            buffer_io = MessageQueue.create_from_handle(handle, group_rank)
        if blocking:
            buffer_io.wait_until_ready()
        return buffer_io
