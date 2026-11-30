# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import json
import os
import pickle
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from itertools import product
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import vllm.envs as envs
from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.system_utils import update_environment_variables

logger = init_logger(__name__)

KiB = 1024
MiB = 1024 * 1024
# Max size for each world size in case symmetric memory is available
# For different SM architectures
# 当 PyTorch 原生对称显存（SymmMemCommunicator）同时启用时，vLLM 内置 CustomAllreduce 允许接管的最大张量字节上限表。
# 键为 GPU 计算能力版本字符串（9.0 为 Hopper H100/H200，10.0/10.3 为 Blackwell B200/GB200，10.7 为 Rubin），内层键为 TP 卡数：
# 例如在 SM90 8 卡上将 CustomAllreduce 上限收窄至 256 KB，超过 256 KB 的张量交由带宽利用率更高的 NVSwitch 多播对称显存处理。
CUSTOM_ALL_REDUCE_MAX_SIZES = {
    "9.0": {
        2: 64 * MiB,  # 64 MB
        4: 32 * MiB,  # 32 MB
        6: MiB // 2,  # 512 KB
        8: MiB // 4,  # 256 KB
    },
    "10.0": {
        2: 2 * MiB,  # 2 MB
        4: 2 * MiB,  # 2 MB
        6: 1 * MiB,  # 1 MB
        8: 1 * MiB,  # 1 MB
    },
    "10.3": {
        2: 4 * MiB,  # 4 MB
        4: 4 * MiB,  # 4 MB
        6: 8 * MiB,  # 8 MB
        8: 4 * MiB,  # 4 MB
    },
    "10.7": {  # sm_107 (Rubin): reuse 10.3 all-reduce thresholds
        2: 4 * MiB,  # 4 MB
        4: 4 * MiB,  # 4 MB
        6: 8 * MiB,  # 8 MB
        8: 4 * MiB,  # 4 MB
    },
}

# PyTorch 原生对称显存通信器（SymmMemCommunicator）在不同架构与卡数下预分配及允许处理的最大张量字节上限表；
# 超过此上限的超大批次张量会继续向下回退给常规 PyNcclCommunicator 处理。
SYMM_MEM_ALL_REDUCE_MAX_SIZES = {
    "9.0": {
        2: 64 * MiB,  # 64 MB
        4: 32 * MiB,  # 32 MB
        6: 64 * MiB,  # 64 MB
        8: 64 * MiB,  # 64 MB
    },
    "10.0": {
        2: 8 * MiB,  # 8 MB
        4: 32 * MiB,  # 32 MB
        6: 128 * MiB,  # 128 MB
        8: 128 * MiB,  # 128 MB
    },
    "10.3": {
        2: 4 * MiB,  # 4 MB
        4: 32 * MiB,  # 32 MB
        6: 32 * MiB,  # 32 MB
        8: 64 * MiB,  # 64 MB
    },
    "10.7": {  # sm_107 (Rubin): reuse 10.3 all-reduce thresholds
        2: 4 * MiB,  # 4 MB
        4: 32 * MiB,  # 32 MB
        6: 32 * MiB,  # 32 MB
        8: 64 * MiB,  # 64 MB
    },
}

# Per-rank input limit for standalone FlashInfer MNNVL all-reduce.
# The key is (compute capability, world size, node count).
# 独立运行（未融合 RMSNorm）的 FlashInfer MNNVL AllReduce 单卡输入上限表（单位 MiB），键为 (架构整数, TP卡数, 跨节点数)。
FI_MNNVL_ALLREDUCE_MAX_SIZE_MB: dict[tuple[int, int, int], float] = {
    (103, 4, 1): 80,
    (103, 8, 1): 64,
    (103, 8, 2): 64,
    (103, 16, 4): 8,
}

# NCCL symmetric memory allreduce configuration based on H100 and GB200 benchmarks.
# PyNCCL-symm outperforms custom_AR for small and large tensor sizes,
# while custom_AR wins for mid-range sizes.
#
# Benchmark results (8 GPUs):
#   2K - 16K:   PyNCCL-symm wins (1.35x - 1.48x faster)
#   32K - 64K:  custom_AR wins
#   128K - 1G:  PyNCCL-symm wins (1.12x - 6.14x faster)
#
# Benchmark results (4 GPUs):
#   2K - 16K:   PyNCCL-symm wins (1.21x - 1.30x faster)
#   32K - 256K: custom_AR wins (1.07x - 1.35x faster)
#   512K - 1G:  PyNCCL-symm wins (1.10x - 2.32x faster)
#
# The config defines ranges where custom_AR is preferred (symm_mem disabled).
# NCCL 对称显存（NVLS）与 vLLM CustomAllreduce 的分段性能决策配置表：
# 实测表明在 4/8 卡上，极小尺寸（<=16KB，NVSwitch 单跳多播同步延迟低于软件栅栏）与大尺寸（NVSwitch 硬件内归约节省一半带宽）都是 NCCL 对称显存更快；
# 而在中等尺寸区间（4 卡 32K~256K，8 卡 32K~64K），CUDA Graph 下的 CustomAllreduce 零拷贝直读比对称显存多一次输入拷贝的开销更低。
NCCL_SYMM_MEM_ALL_REDUCE_CONFIG: dict[str, Any] = {
    "min_world_size": 4,
    # Ranges where custom_AR outperforms NCCL symm_mem: (lower_bound, upper_bound)
    # NCCL symm_mem will NOT be used for sizes in range: lower < size < upper
    "custom_ar_preferred_ranges": {
        4: (16 * KiB, 512 * KiB),  # custom_AR wins for 32K-256K
        8: (16 * KiB, 128 * KiB),  # custom_AR wins for 32K-64K
    },
    "always_use_above_world_size": 8,  # Always use symm mem for world_size > 8
}


def should_nccl_symm_mem_allreduce(world_size: int, input_tensor: torch.Tensor) -> bool:
    """
    Determine if NCCL symmetric memory allreduce should be used.

    Based on H100 and GB200 benchmarks, NCCL symm_mem is preferred for:
    - Small tensors (≤16K): Lower latency than custom_AR
    - Large tensors (≥128K for 8 GPUs, ≥512K for 4 GPUs): Better bandwidth

    Custom_AR is preferred for mid-range sizes where its P2P approach
    has lower overhead than the symm_mem copy-in/copy-out pattern.
    """
    # CudaCommunicator.all_reduce 第 1 关的动态准入判定函数，决定当前张量是否走 NCCL 对称显存归约。
    from vllm.distributed.device_communicators.pynccl_allocator import (
        is_symmetric_memory_enabled,
    )

    # 开启严格批次无关逐位确定性时禁用（NVSwitch 硬件内归约顺序与软件树归约不同）。
    if envs.VLLM_BATCH_INVARIANT:
        return False

    if not is_symmetric_memory_enabled():
        return False

    # 卡数小于 4（如 TP=2）时不使用 NCCL 对称显存，直接让给双卡点对点直读的 CustomAllreduce。
    if world_size < NCCL_SYMM_MEM_ALL_REDUCE_CONFIG["min_world_size"]:
        return False

    tensor_size = input_tensor.nbytes
    custom_ar_range = NCCL_SYMM_MEM_ALL_REDUCE_CONFIG["custom_ar_preferred_ranges"].get(
        world_size
    )

    # 若当前卡数（4 或 8）配置了中段避让区间 (lower_bound, upper_bound)：
    # 仅在 <= lower_bound（极小张量）或 >= upper_bound（大张量）时返回 True；严格落在开区间内部的中等张量返回 False 让路给 CustomAllreduce。
    if custom_ar_range is not None:
        lower_bound, upper_bound = custom_ar_range
        # Use symm_mem for small sizes (≤ lower_bound) and large sizes (≥ upper_bound)
        # Use custom_AR (not symm_mem) for mid-range sizes
        return tensor_size <= lower_bound or tensor_size >= upper_bound
    # 若卡数不在字典中：5/6/7 卡返回 False，大于 8 卡（如跨节点 MNNVL TP=16，CustomAllreduce 不支持 >8 卡 AR）全尺寸返回 True。
    return world_size > NCCL_SYMM_MEM_ALL_REDUCE_CONFIG["always_use_above_world_size"]


def should_nccl_symm_mem_ag_rs() -> bool:
    """Check whether NCCL symmetric memory should be used for
    AllGather / ReduceScatter collectives."""
    # 判断等长 AllGather 与 ReduceScatter 是否启用 NCCL 对称显存快路径（由 CudaCommunicator 调用）。
    from vllm.distributed.device_communicators.pynccl_allocator import (
        is_symmetric_memory_enabled,
    )

    if envs.VLLM_BATCH_INVARIANT:
        return False
    return is_symmetric_memory_enabled()


def producer(
    batch_src: Sequence[int],
    producer_queue,
    consumer_queue,
    result_queue,
    cuda_visible_devices: str | None = None,
):
    # P2P 可达性实测的源端（Producer）子进程入口函数，由 can_actually_p2p 通过 spawn 方式启动。
    # 负责在一批源 GPU（batch_src）上依次分配显存、填充初值 1、导出 CUDA IPC 句柄发给 consumer 子进程，并验证对端跨卡修改后的内存值是否变为 2。
    if cuda_visible_devices is not None:
        update_environment_variables({"CUDA_VISIBLE_DEVICES": cuda_visible_devices})

    lib = CudaRTLibrary()
    for i in batch_src:
        # 切换到源 GPU i，分配 1024 字节显存并将每个字节初始化为 1，同步等待写入落盘后导出 IPC 内存句柄发往队列。
        lib.cudaSetDevice(i)
        pointer = lib.cudaMalloc(1024)
        lib.cudaMemset(pointer, 1, 1024)
        lib.cudaDeviceSynchronize()
        handle = lib.cudaIpcGetMemHandle(pointer)
        producer_queue.put(handle)
        # 等待 consumer 反馈是否成功打开了该 IPC 句柄。
        open_success = consumer_queue.get()
        if open_success:
            # use two queues to simulate barrier
            # 通过一发一收两个阻塞队列模拟跨进程同步屏障，等待 consumer 在目标 GPU 上通过 P2P 将这 1024 字节改写为 2 并完成设备同步。
            producer_queue.put(0)
            consumer_queue.get()
            # check if the memory is modified
            # 将本卡显存拷回主机内存逐字节核对：若存在 PCIe ACS 拦截或 IOMMU 映射故障，此处读回的数据可能仍为 1 或全 0，即判定 P2P 不可用。
            host_data = (ctypes.c_char * 1024)()
            lib.cudaMemcpy(host_data, pointer, 1024)  # type: ignore
            for i in range(1024):
                if ord(host_data[i]) != 2:
                    open_success = False
                    break
        result_queue.put(open_success)
        # 销毁当前 GPU 上的 CUDA 上下文以释放显存与句柄状态，避免单子进程连续测试多对 GPU 时累积上下文开销。
        lib.cudaDeviceReset()


def consumer(
    batch_tgt: Sequence[int],
    producer_queue,
    consumer_queue,
    result_queue,
    cuda_visible_devices: str | None = None,
):
    # P2P 可达性实测的目标端（Consumer）子进程入口函数，与上方 producer 一一配对运行。
    # 负责在目标 GPU（batch_tgt）上打开源端发来的 IPC 句柄，直接发起跨卡 P2P 写入将内存改为 2 并回读校验。
    if cuda_visible_devices is not None:
        update_environment_variables({"CUDA_VISIBLE_DEVICES": cuda_visible_devices})

    lib = CudaRTLibrary()
    for j in batch_tgt:
        lib.cudaSetDevice(j)
        handle = producer_queue.get()
        open_success = False
        # 尝试将源 GPU 的物理显存通过 BAR1 / NVLink P2P 映射进目标 GPU j 的虚拟地址空间；
        # 若不支持 P2P 抛出 RuntimeError，此处必须捕获异常继续向队列回传 False，否则对端 producer 会在 get() 上永久阻塞。
        try:
            pointer = lib.cudaIpcOpenMemHandle(handle)  # type: ignore
            open_success = True
        except RuntimeError:
            # cannot error out here, because the producer process
            # is still waiting for the response.
            pass
        consumer_queue.put(open_success)
        if open_success:
            # modify the memory
            # 在目标 GPU j 上直接向映射指针发起 cudaMemset 写入字节 2（触发真实的跨卡 PCIe/NVLink 写事务），同步后与 producer 交换屏障信号。
            lib.cudaMemset(pointer, 2, 1024)
            lib.cudaDeviceSynchronize()
            # use two queues to simulate barrier
            producer_queue.get()
            consumer_queue.put(0)
            # check if the memory is modified
            # 在目标端同样通过 P2P 读回 1024 字节（触发真实的跨卡读事务）验证全部字节均为 2。
            host_data = (ctypes.c_char * 1024)()
            lib.cudaMemcpy(host_data, pointer, 1024)  # type: ignore
            for i in range(1024):
                if ord(host_data[i]) != 2:
                    open_success = False
                    break
        result_queue.put(open_success)
        lib.cudaDeviceReset()


def can_actually_p2p(
    batch_src: Sequence[int],
    batch_tgt: Sequence[int],
) -> Sequence[bool]:
    """
    Usually, checking if P2P access is enabled can be done by
    `torch.cuda.can_device_access_peer(src, tgt)`. However, sometimes
    the driver might be broken, and `torch.cuda.can_device_access_peer(src, tgt)`
    returns `True` even if P2P access is not actually possible.
    See https://github.com/vllm-project/vllm/issues/2728 and
    https://forums.developer.nvidia.com/t/direct-gpu-gpu-communication-does-not-seem-to-work-properly/283264/10
    Therefore, we have to perform a real P2P access to check if it is actually
    possible.

    Note on p2p and cuda IPC:
    Usually, one process uses one GPU:
    GPU src --> cuda context src --> tensor src --> process src

    We need to combine p2p and cuda IPC, so that:
    GPU src --> cuda context src --> tensor src --> process src
                                      |shared|
    GPU tgt --> cuda context tgt --> tensor tgt --> process tgt
    That is to say, process src creates a tensor in GPU src, passes IPC handle to
    process tgt, and process tgt accesses the tensor in GPU tgt. Any operation on the
    tensor in process tgt will be reflected in the tensor in process src, because
    they are the same memory segment.
    It is important to note that process tgt accesses the tensor in GPU tgt, not
    GPU src. That's why we need p2p access.

    The most time-consuming part is the process creation. To avoid creating
    processes for every pair of GPUs, we use batched testing. We create two
    processes for testing all pairs of GPUs in batch. The trick is to reset
    the device after each test (which is not available in PyTorch).
    """  # noqa
    # 批量实测一组 (src, tgt) GPU 设备对之间是否支持跨进程 CUDA IPC + 硬件 P2P 直接读写。
    # 背景原因：部分服务器主板开启了 PCIe ACS 重定向或 IOMMU 配置异常时，驱动 API can_device_access_peer 会误报 True，
    # 但实际发起跨进程 IPC P2P 读写时会静默失败或挂死；因此拉起一对干净的 spawn 子进程一次性跑完全部卡对的闭环读写验证。
    cuda_visible_devices = envs.CUDA_VISIBLE_DEVICES
    # pass the CUDA_VISIBLE_DEVICES to the child process
    # to make sure they see the same set of GPUs

    # make sure the processes are spawned
    # 必须使用 spawn 而非 fork：CUDA 运行时不支持在已初始化上下文后 fork 子进程。
    smp = mp.get_context("spawn")
    producer_queue = smp.Queue()
    consumer_queue = smp.Queue()
    result_queue = smp.Queue()
    p_src = smp.Process(
        target=producer,
        args=(
            batch_src,
            producer_queue,
            consumer_queue,
            result_queue,
            cuda_visible_devices,
        ),
    )
    p_tgt = smp.Process(
        target=consumer,
        args=(
            batch_tgt,
            producer_queue,
            consumer_queue,
            result_queue,
            cuda_visible_devices,
        ),
    )
    p_src.start()
    p_tgt.start()
    p_src.join()
    p_tgt.join()
    assert p_src.exitcode == 0 and p_tgt.exitcode == 0
    # 每一对 (src, tgt) 测试结束时，producer 和 consumer 会各往 result_queue 放入一个布尔值；
    # 只有双端都成功且结论一致为 True 时才认定该方向 P2P 可用。
    result: list[bool] = []
    for src, tgt in zip(batch_src, batch_tgt):
        a = result_queue.get()
        b = result_queue.get()
        if a != b:
            logger.warning(
                "Two processes do not agree on the P2P access"
                " status on %d -> %d, treat as disabled.",
                src,
                tgt,
            )
            result.append(False)
        else:
            result.append(a)
    return result


# why do we need this cache?
# we are testing peer-to-peer (p2p) access between GPUs,across processes.
# if we test it every time, it will be very slow, because we need to create
#  N * N * 2 processes, where N is the world size. This is very slow.
# to reduce the time, we use a cache file to store the p2p access status.
# the cache file is generated by the master process if it does not exist.
# then all the processes can read the cache file to check the p2p access status.
# Note that the cache file is suffixed by the CUDA_VISIBLE_DEVICES, so that we
#  can have different cache files for different CUDA_VISIBLE_DEVICES settings,
#  e.g. used by different vllm engines. The device id in the cache file is a
#  **local** device id, i.e. from 0 to num_dev-1, where num_dev is the number
#  of visible devices in the vllm engine.
_gpu_p2p_access_cache: dict[str, bool] | None = None


def gpu_p2p_access_check(src: int, tgt: int) -> bool:
    """Check if GPU src can access GPU tgt."""
    # 查询本机逻辑局部设备序号 src 到 tgt 的 P2P 访问能力（由 CustomAllreduce.__init__ -> _can_p2p 调用）。
    # 采用“进程内内存字典 -> 磁盘持久化 JSON 缓存 -> 单主进程独立脚本实测”三级缓存加速，避免每次启动引擎都拉起测试子进程。

    # if the cache variable is already calculated,
    # read from the cache instead of checking it again
    global _gpu_p2p_access_cache
    if _gpu_p2p_access_cache is not None:
        return _gpu_p2p_access_cache[f"{src}->{tgt}"]

    is_distributed = dist.is_initialized()

    from vllm.platforms.interface import get_assigned_physical_gpu_ids

    # 计算与当前可见物理 GPU 列表及排列顺序严格绑定的缓存文件名后缀 cache_key（例如 "0,1,2,3" 与 "2,3,0,1" 对应不同缓存文件）。
    assigned_physical_gpu_ids = get_assigned_physical_gpu_ids()
    if assigned_physical_gpu_ids is not None:
        # Key by the ordered list: the cache stores directed local-index
        # pairs, so permutations of the same set are distinct mappings.
        cache_key = ",".join(str(i) for i in assigned_physical_gpu_ids)
        num_dev = len(assigned_physical_gpu_ids)
    else:
        num_dev = current_platform.device_count()
        cuda_visible_devices = envs.CUDA_VISIBLE_DEVICES
        cache_key = cuda_visible_devices or ",".join(str(i) for i in range(num_dev))

    path = os.path.join(
        envs.VLLM_CACHE_ROOT, f"gpu_p2p_access_cache_for_{cache_key}.json"
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    from vllm.distributed.parallel_state import get_world_group

    # 当磁盘缓存文件尚不存在时，仅由本机主进程（local_rank == 0）负责生成缓存，其余同机进程在下方 barrier() 处等待。
    if (not is_distributed or get_world_group().local_rank == 0) and (
        not os.path.exists(path)
    ):
        # only the local master process (with local_rank == 0) can
        #  enter this block to calculate the cache
        logger.info("generating GPU P2P access cache in %s", path)
        cache: dict[str, bool] = {}
        # The probe subprocesses inherit this process's device-control env
        # var, so they must be given visible ordinals, not physical IDs.
        # 将逻辑局部序号 0..num_dev-1 转换为子进程可见的 CUDA 设备序号，生成全排列笛卡尔积 (ids x ids)。
        if assigned_physical_gpu_ids is not None:
            ids = [
                current_platform.logical_device_id_to_visible_device_id(local)
                for local in range(num_dev)
            ]
        else:
            ids = list(range(num_dev))
        # batch of all pairs of GPUs
        batch_src, batch_tgt = zip(*list(product(ids, ids)))
        # NOTE: we use `subprocess` rather than `multiprocessing` here
        # because the caller might not have `if __name__ == "__main__":`,
        # in that case we cannot use spawn method in multiprocessing.
        # However, `can_actually_p2p` requires spawn method.
        # The fix is, we use `subprocess` to call the function,
        # where we have `if __name__ == "__main__":` in this file.

        # use a temporary file to store the result
        # we don't use the output of the subprocess directly,
        # because the subprocess might produce logging output
        # 通过 subprocess.run 将当前模块作为独立脚本执行（触发文件末尾的 if __name__ == "__main__"），
        # 既满足内部 spawn 子进程要求，又通过临时文件回传二进制结果以避免与子进程标准输出日志混杂。
        with tempfile.NamedTemporaryFile() as output_file:
            input_bytes = pickle.dumps((batch_src, batch_tgt, output_file.name))
            returned = subprocess.run(
                [sys.executable, __file__], input=input_bytes, capture_output=True
            )
            # check if the subprocess is successful
            try:
                returned.check_returncode()
            except Exception as e:
                # wrap raised exception to provide more information
                raise RuntimeError(
                    f"Error happened when batch testing "
                    f"peer-to-peer access from {batch_src} to {batch_tgt}:\n"
                    f"{returned.stderr.decode()}"
                ) from e
            with open(output_file.name, "rb") as f:
                result = pickle.load(f)
        # Cache entries must be keyed by local indices (0..N-1) because
        # gpu_p2p_access_check() is called with local ranks.
        # 将可见设备序号反向映射回本引擎的逻辑局部序号 0..N-1，写入 JSON 缓存文件落盘。
        id_to_local = {device_id: local for local, device_id in enumerate(ids)}
        for _i, _j, r in zip(batch_src, batch_tgt, result):
            cache[f"{id_to_local[_i]}->{id_to_local[_j]}"] = r
        with open(path, "w") as f:
            json.dump(cache, f, indent=4)
    # 分布式环境下所有进程在此同步，确保 local_rank == 0 已经写完 JSON 文件后再由各进程统一读取加载进内存。
    if is_distributed:
        get_world_group().barrier()
    logger.info("reading GPU P2P access cache from %s", path)
    with open(path) as f:
        cache = json.load(f)
    _gpu_p2p_access_cache = cache
    return _gpu_p2p_access_cache[f"{src}->{tgt}"]


__all__ = ["gpu_p2p_access_check"]

if __name__ == "__main__":
    # 独立子进程脚本入口：从标准输入读取待测卡对列表与结果临时文件路径，调用 can_actually_p2p 并将结果写盘。
    batch_src, batch_tgt, output_file = pickle.loads(sys.stdin.buffer.read())
    result = can_actually_p2p(batch_src, batch_tgt)
    with open(output_file, "wb") as f:
        f.write(pickle.dumps(result))
