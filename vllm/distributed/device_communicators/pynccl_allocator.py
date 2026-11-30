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
_registered_base_addrs: dict[bytes, set] = {}
_graph_pool_id = None
_nccl_allocator_failed_to_compile = False
_cached_pool_snapshot = None


def is_symmetric_memory_enabled():
    global _nccl_allocator_failed_to_compile
    return envs.VLLM_USE_NCCL_SYMM_MEM and not _nccl_allocator_failed_to_compile


def is_symmetric_memory_tensor(tensor: torch.Tensor):
    if not is_symmetric_memory_enabled() or _cached_pool_snapshot is None:
        return False
    for segment in _cached_pool_snapshot:
        for block in segment["blocks"]:
            if block["address"] == tensor.untyped_storage().data_ptr():
                return True
    return False


def set_graph_pool_id(graph_pool_id: Any) -> None:
    global _graph_pool_id
    _graph_pool_id = graph_pool_id


def compile_nccl_allocator():
    # [CUDA-COMM-DEEPDIVE: STEP10-NCCL-SYMM-MEM-ALLOCATOR-AND-NVLS-WINDOW]
    # 明确结论：首次启用 `VLLM_USE_NCCL_SYMM_MEM=1` 时，在运行期通过 `torch.utils.cpp_extension.load_inline` 即时编译 `nccl_allocator.so`，
    # 将 C 函数 `ncclMemAlloc` / `ncclMemFree` 包装成 PyTorch 的 `CUDAPluggableAllocator` 并放进专属 `torch.cuda.MemPool`！
    # 硬件/OS 内核态底层原理：普通 `cudaMalloc` 分配的显存页不可跨进程做多播地址折叠；而 `ncclMemAlloc` 在底层调用 CUDA Driver VMM API `cuMemCreate`
    # 向 `nvidia.ko` 内核驱动申请支持共享导出的物理 HBM 页（单机导出 POSIX 文件描述符 `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR` 经 Unix Domain Socket 传递，
    # 多机 GB200 MNNVL 经 `nvidia-imex` 守护进程导出 `CU_MEM_HANDLE_TYPE_FABRIC` 句柄），这是后续注册 NVSwitch Sharp 多播窗口的先决条件！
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


atexit.register(_cleanup_nccl_mem_pool)
atexit.register(_cleanup_nccl_allocator_wrapper)


class nccl_symm_mem_context:
    def __init__(
        self,
        pynccl_comm: PyNcclCommunicator,
        disabled: bool = False,
    ):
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
        # [CUDA-COMM-DEEPDIVE: STEP10-NCCL-SYMM-MEM-ALLOCATOR-AND-NVLS-WINDOW]（续：`nccl_symm_mem_context` 进出窗口注册与捕图池切换）
        # 明确结论：进入 `with nccl_symm_mem_context(pynccl_comm):` 时把当前线程的 PyTorch CUDA 显存分配路由切到 `_mem_pool`（底层调 `ncclMemAlloc`）。
        # ⚠️ 捕图期关键细节：若当前正处于 CUDA Graph Capture 中（`self.is_graph_capture == True`），PyTorch 默认已经把当前线程锁死在 CUDA Graph 私有内存池 `_graph_pool_id` 上，
        # 此时若直接调 `use_mem_pool` 会触发嵌套池冲突断言崩溃！因此这里必须先调底层 C++ API `_cuda_endAllocateToPool` 暂停 Graph 私有池，分配完后再在 `__exit__` 恢复！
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
        # 退出 `with` 块时的集体窗口注册（Collective Window Registration）：
        # 1) 调 `_pool.snapshot()` 拿到当前对称内存池向 `ncclMemAlloc` 申请过的所有大物理段（segment）；
        # 2) 查 `_registered_base_addrs[comm_key]` 去重表：凡是新扩容出来的 `segment["address"]`，立即调 `ncclCommWindowRegister`（`winFlags=1` 即 `NCCL_WIN_COLL_SYMMETRIC`）：
        #    全组所有 Rank 在此集体交换各自该 segment 的 `cuMem` 共享句柄，由 CUDA Driver 在 NVSwitch 与各卡 GPU MMU 中绑定同一个多播虚拟地址区间（Multicast VA），
        #    此后落在该 segment 内的任何张量执行 `ncclAllReduce`/`ncclAllGather`/`ncclReduceScatter` 均可零句柄拷贝直走硬件 `multimem` 指令！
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
