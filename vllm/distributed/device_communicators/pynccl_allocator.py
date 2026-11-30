# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import atexit
import contextlib
import tempfile
from typing import Any

import torch
from packaging import version
from torch.cuda.memory import CUDAPluggableAllocator
from torch.utils.cpp_extension import load_inline

from vllm import envs
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.nccl import find_nccl_include_paths, find_nccl_library_paths

logger = init_logger(__name__)

# 供 PyTorch CUDAPluggableAllocator 动态加载的最小 C 桥接源码：
# 将 PyTorch 可插拔分配器要求的 (size, device, stream) 签名适配到底层 NCCL 的 ncclMemAlloc / ncclMemFree。
# 底层驱动原理：普通 cudaMalloc 分配的显存不支持跨进程多播地址映射；而 ncclMemAlloc 内部使用 CUDA Driver VMM API（cuMemCreate）
# 申请带跨进程共享句柄（单机 POSIX fd 或跨机 GB200 MNNVL Fabric 句柄）的物理页，这是后续调用 ncclCommWindowRegister 启用 NVLS 多播的硬件前提。
nccl_allocator_source = """
#include <nccl.h>
extern "C" {

void* nccl_alloc_plug(size_t size, int device, void* stream) {
  void* ptr;
  ncclResult_t err = ncclMemAlloc(&ptr, size);
  return ptr;

}

void nccl_free_plug(void* ptr, size_t size, int device, void* stream) {
  ncclResult_t err = ncclMemFree(ptr);
}

}
"""

_allocator = None
_allocator_wrapper = None
_mem_pool = None
# 记录每个通信器（以 128B unique_id 字节串为键）已完成 ncclCommWindowRegister 注册的底层物理内存段（segment）起始基地址集合，避免重复集体注册。
_registered_base_addrs: dict[bytes, set] = {}
# 当前正在录制 CUDA Graph 时使用的图私有内存池 ID（由 GPU 模型执行器在捕图前通过 set_graph_pool_id 注入）。
_graph_pool_id = None
_nccl_allocator_failed_to_compile = False
# 最近一次退出 nccl_symm_mem_context 时保存的对称显存池快照，用于快速判断任意张量是否分配自对称显存池。
_cached_pool_snapshot = None


def is_symmetric_memory_enabled():
    # 判断全局是否启用了 NCCL 对称显存且底层可插拔分配器未发生编译失败。
    global _nccl_allocator_failed_to_compile
    return envs.VLLM_USE_NCCL_SYMM_MEM and not _nccl_allocator_failed_to_compile


def is_symmetric_memory_tensor(tensor: torch.Tensor):
    # 检查给定张量的底层存储起始地址是否位于对称显存池已分配的内存块中（由 CudaCommunicator._reduce_scatter_symm_mem 调用以决定是否省去输入拷贝）。
    if not is_symmetric_memory_enabled() or _cached_pool_snapshot is None:
        return False
    # 遍历最近一次缓存的内存池快照：每个 segment 代表一次底层 ncclMemAlloc 大块分配，其下的 blocks 为切分给各个 Tensor Storage 的子块。
    for segment in _cached_pool_snapshot:
        for block in segment["blocks"]:
            if block["address"] == tensor.untyped_storage().data_ptr():
                return True
    return False


def set_graph_pool_id(graph_pool_id: Any) -> None:
    # 记录当前 CUDA Graph 录制所使用的私有内存池 ID，供下方 nccl_symm_mem_context 在捕图期间临时暂停和恢复图内存池。
    global _graph_pool_id
    _graph_pool_id = graph_pool_id


def compile_nccl_allocator():
    # 在首次请求对称显存池时，通过 load_inline 即时编译 nccl_allocator.so 并构造 PyTorch CUDAPluggableAllocator。
    # 若机器缺少 nccl.h 头文件或非 CUDA 平台导致编译失败，将 _nccl_allocator_failed_to_compile 置 True 自动降级回普通 NCCL 通信，不中断服务启动。
    global _allocator, _allocator_wrapper, _nccl_allocator_failed_to_compile
    if not current_platform.is_cuda():
        _nccl_allocator_failed_to_compile = True
        return
    try:
        out_dir = tempfile.gettempdir()
        nccl_allocator_libname = "nccl_allocator"
        nccl_include_paths = find_nccl_include_paths()
        ldflags = ["-l:libnccl.so.2"]
        nccl_lib_paths = find_nccl_library_paths()
        if nccl_lib_paths:
            ldflags = [f"-L{p}" for p in nccl_lib_paths] + ldflags
        load_inline(
            name=nccl_allocator_libname,
            cpp_sources=nccl_allocator_source,
            with_cuda=True,
            extra_ldflags=ldflags,
            verbose=envs.VLLM_LOGGING_LEVEL == "DEBUG",
            is_python_module=False,
            build_directory=out_dir,
            extra_include_paths=nccl_include_paths,
        )
        _allocator_wrapper = CUDAPluggableAllocator(
            f"{out_dir}/{nccl_allocator_libname}.so",
            "nccl_alloc_plug",
            "nccl_free_plug",
        )
        _allocator = _allocator_wrapper.allocator()
    except Exception as e:
        _nccl_allocator_failed_to_compile = True
        logger.warning(
            "Failed to compile NCCL memory allocator. "
            "Symmetric memory will be disabled. "
            "This is expected if NCCL headers are not available. "
            "optionally set VLLM_NCCL_INCLUDE_PATH to point to a directory "
            "containing the NCCL header. "
            "Error: %s",
            str(e),
        )


def get_nccl_mem_pool():
    # 懒创建并返回基于 ncclMemAlloc 可插拔分配器的全局单例 torch.cuda.MemPool。
    global _mem_pool, _nccl_allocator_failed_to_compile
    if _mem_pool is None and not _nccl_allocator_failed_to_compile:
        compile_nccl_allocator()
        if _allocator is not None:
            _mem_pool = torch.cuda.MemPool(_allocator)
    return _mem_pool


def _cleanup_nccl_mem_pool():
    global _mem_pool
    _mem_pool = None


def _cleanup_nccl_allocator_wrapper():
    global _allocator_wrapper
    _allocator_wrapper = None


# 注意 atexit 注册为后进先出（LIFO）顺序执行：此处先注册 _cleanup_nccl_mem_pool、后注册 _cleanup_nccl_allocator_wrapper，
# 退出时会先释放外层 wrapper 引用，紧接着释放 _mem_pool（在 CUDA 驱动卸载前清理池对象）。
atexit.register(_cleanup_nccl_mem_pool)
atexit.register(_cleanup_nccl_allocator_wrapper)


# 将 with 块内的所有 PyTorch GPU 张量分配路由至 NCCL 对称显存池，并在退出块时自动为新分配的物理段完成跨卡集体窗口注册的上下文管理器。
# 上游调用方为：register_nccl_symmetric_ops（AllReduce 对称拷贝）、CudaCommunicator._get_symm_scratch 及 _all_gather_batched_symm_mem。
class nccl_symm_mem_context:
    def __init__(
        self,
        pynccl_comm: PyNcclCommunicator,
        disabled: bool = False,
    ):
        # 校验对称显存上下文的六项启用前提（显式开关、全局环境变量、多卡组、CUDA 平台、内存池编译成功、PyTorch >= 2.8 支持 MemPool API）；
        # 任一条件不满足时自动退化为空操作上下文（nullcontext）。
        self.disabled = (
            disabled
            or not is_symmetric_memory_enabled()
            or pynccl_comm.world_size == 1
            or not current_platform.is_cuda()
            or get_nccl_mem_pool() is None
            or version.parse(torch.__version__) < version.parse("2.8.0.a0")
        )
        if self.disabled:
            self.pynccl_comm: PyNcclCommunicator | None = None
            self._mem_pool_ctx: contextlib.AbstractContextManager[Any] = (
                contextlib.nullcontext()
            )
            self.is_graph_capture = None
            self.device = None
        else:
            self.pynccl_comm = pynccl_comm
            self._mem_pool_ctx = torch.cuda.use_mem_pool(get_nccl_mem_pool())
            self.is_graph_capture = torch.cuda.is_current_stream_capturing()
            self.device = torch.accelerator.current_device_index()

    def __enter__(self):
        # 进入对称显存分配区间：
        # 校验 NCCL 版本 >= 2.27.3；若当前线程正在录制 CUDA Graph，PyTorch 已经将当前线程绑定到了图私有内存池 _graph_pool_id 上，
        # 直接叠加 use_mem_pool 会触发嵌套内存池冲突报错，因此必须先调用 _cuda_endAllocateToPool 临时解绑图内存池，再激活对称显存池。
        if self.disabled:
            return self
        assert self.pynccl_comm is not None, (
            "Symmetric memory requires pynccl to be initialized"
        )
        assert self.pynccl_comm.nccl_version >= 22703, (
            "NCCL version 2.27.3 or higher is required for NCCL symmetric memory"
        )
        if self.is_graph_capture:
            assert _graph_pool_id is not None, (
                "graph_pool_id is not set under graph capture"
            )
            # Pause graph memory pool to use symmetric memory with cuda graph
            torch._C._cuda_endAllocateToPool(self.device, _graph_pool_id)
        self._mem_pool_ctx.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # 退出对称显存分配区间：
        # 1. 先切回原默认内存池，并对对称显存池拍摄最新快照 _cached_pool_snapshot；
        # 2. 遍历池中所有大块物理段（segment）：若发现本次分配触发了向底层 ncclMemAlloc 申请新物理段（基地址未在 _registered_base_addrs[comm_key] 中），
        #    立即对该整段调用 register_comm_window_raw（底层 ncclCommWindowRegister）完成全组跨卡共享句柄交换与 NVSwitch 多播虚拟地址映射，
        #    并记入已注册集合（后续落在该段内的子块分配直接复用该窗口，无需再次集体注册）；
        # 3. 若此前暂停了 CUDA Graph 私有内存池，最后调用 _cuda_beginAllocateCurrentThreadToPool 恢复绑定。
        if self.disabled:
            return
        global _cached_pool_snapshot
        global _registered_base_addrs
        self._mem_pool_ctx.__exit__(exc_type, exc_val, exc_tb)
        _pool = get_nccl_mem_pool()
        assert _pool is not None
        _cached_pool_snapshot = _pool.snapshot()
        assert self.pynccl_comm is not None
        comm_key = bytes(self.pynccl_comm.unique_id.internal)
        if comm_key not in _registered_base_addrs:
            _registered_base_addrs[comm_key] = set()
        for segment in _cached_pool_snapshot:
            if segment["address"] not in _registered_base_addrs[comm_key]:
                self.pynccl_comm.register_comm_window_raw(
                    segment["address"], segment["total_size"]
                )
                _registered_base_addrs[comm_key].add(segment["address"])
        if self.is_graph_capture:
            torch._C._cuda_beginAllocateCurrentThreadToPool(self.device, _graph_pool_id)
