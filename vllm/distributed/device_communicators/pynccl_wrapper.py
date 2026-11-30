# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# This file is a pure Python wrapper for the NCCL library.
# The main purpose is to use NCCL combined with CUDA graph.
# Before writing this script, we tried the following approach:
# 1. We tried to use `cupy`, it calls NCCL correctly, but `cupy` itself
#  often gets stuck when initializing the NCCL communicator.
# 2. We tried to use `torch.distributed`, but `torch.distributed.all_reduce`
#  contains many other potential cuda APIs, that are not allowed during
#  capturing the CUDA graph. For further details, please check
# https://discuss.pytorch.org/t/pytorch-cudagraph-with-nccl-operation-failed/ .
#
# Another rejected idea is to write a C/C++ binding for NCCL. It is usually
# doable, but we often encounter issues related with nccl versions, and need
# to switch between different versions of NCCL. See
# https://github.com/NVIDIA/nccl/issues/1234 for more details.
# A C/C++ binding is not flexible enough to handle this. It requires
# recompilation of the code every time we want to switch between different
# versions. This current implementation, with a **pure** Python wrapper, is
# more flexible. We can easily switch between different versions of NCCL by
# changing the environment variable `VLLM_NCCL_SO_PATH`, or the `so_file`
# variable in the code.

# 基于 Python ctypes 动态绑定底层 libnccl.so.2（NVIDIA CUDA）或 librccl.so（AMD ROCm）的纯 Python C ABI 封装层。
# 上游调用方主要为 pynccl.PyNcclCommunicator 以及 vllm.utils.nccl 中的属性查询工具。
# 采用 ctypes 动态加载而非 PyTorch ProcessGroupNCCL 或 C++ 编译期绑定的两个核心原因：
#   1. 纯净兼容 CUDA Graph 录制：直接向底层 ncclAllReduce 等函数传入裸指针与 cudaStream_t，避开 PyTorch C10d 包装层在通信前后可能插入的
#      跨流事件创建/同步等在 Stream Capture 期间被禁止的 CUDA Runtime 调用；
#   2. 免重编译动态切换通信库版本：用户只需设置环境变量 VLLM_NCCL_SO_PATH 即可在运行时无缝热换不同版本的 NCCL/RCCL 动态库。

import ctypes
import functools
import platform
from dataclasses import dataclass
from typing import Any

import torch
from torch.distributed import ReduceOp

from vllm import envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.nccl import find_nccl_library

logger = init_logger(__name__)

# === export types and functions from nccl to Python ===
# for the original nccl definition, please check
# https://github.com/NVIDIA/nccl/blob/master/src/nccl.h.in

# 对应 C 头文件 nccl.h 中的基础句柄与状态码类型别名：状态码为 32 位整型（0 代表 ncclSuccess），通信器与对称窗口句柄均为不透明指针。
ncclResult_t = ctypes.c_int
ncclComm_t = ctypes.c_void_p
ncclWindow_t = ctypes.c_void_p


# 对应 C 结构体 ncclUniqueId（固定 128 字节数组）：由 rank 0 调用 ncclGetUniqueId 生成，内含 rank 0 临时监听的 TCP bootstrap 地址与会话随机码。
class ncclUniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_byte * 128)]


NCCL_UNIQUE_ID_BYTES = ctypes.sizeof(ncclUniqueId)


# Mirror of NCCL's versioned ncclCommProperties_t (nccl_device/core.h,
# v2.31.2-1, 144 bytes). ncclCommQueryProperties fills fields gated by the
# version the caller declares in props.version, not by props.size, so never
# declare a version newer than this layout: clamp to
# NCCL_COMM_PROPERTIES_LAYOUT_VERSION. To use fields added in a newer NCCL,
# extend the layout and bump the constant.
# 对应 NCCL >= 2.29 引入的通信器运行时属性查询结构体 ncclCommProperties_t（例如用于 DeepEP v2 查询 ginType 判断是否支持网卡 GPU 直发）。
# 安全边界约束：底层 C 函数根据调用方写入 props.version 的版本号决定填充哪些字段，调用方必须将请求版本号截断在 23102 以内，防止新版库越界覆写 Python 内存。
NCCL_COMM_PROPERTIES_LAYOUT_VERSION = 23102  # NCCL_VERSION(2, 31, 2)


class ncclCommProperties(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_size_t),
        ("magic", ctypes.c_uint),
        ("version", ctypes.c_uint),
        ("rank", ctypes.c_int),
        ("nRanks", ctypes.c_int),
        ("cudaDev", ctypes.c_int),
        ("nvmlDev", ctypes.c_int),
        ("deviceApiSupport", ctypes.c_bool),
        ("multimemSupport", ctypes.c_bool),
        ("ginType", ctypes.c_int),
        ("nLsaTeams", ctypes.c_int),
        ("hostRmaSupport", ctypes.c_bool),
        ("railedGinType", ctypes.c_int),
        # Filled only when the declared version is >= NCCL_VERSION(2, 31, 0).
        ("commHash", ctypes.c_uint64),
        ("ginMinStride", ctypes.c_int),
        ("ginConnectionType", ctypes.c_int),
        ("ginSupport", ctypes.c_bool * 64),
        ("devCommRuntimeVersionSize", ctypes.c_size_t),
    ]


cudaStream_t = ctypes.c_void_p
buffer_type = ctypes.c_void_p

ncclDataType_t = ctypes.c_int


# 对应 C 枚举 ncclDataType_t：负责将 PyTorch 的张量元素类型转换为 NCCL C 接口识别的整数编码。
class ncclDataTypeEnum:
    ncclInt8 = 0
    ncclChar = 0
    ncclUint8 = 1
    ncclInt32 = 2
    ncclInt = 2
    ncclUint32 = 3
    ncclInt64 = 4
    ncclUint64 = 5
    ncclFloat16 = 6
    ncclHalf = 6
    ncclFloat32 = 7
    ncclFloat = 7
    ncclFloat64 = 8
    ncclDouble = 8
    ncclBfloat16 = 9
    ncclFloat8e4m3 = 10
    ncclNumTypes = 11

    @classmethod
    @functools.lru_cache(maxsize=1)
    def _torch_to_nccl_map(cls) -> dict[torch.dtype, int]:
        # 延迟构造并缓存 PyTorch dtype 到 NCCL 枚举值的映射字典。
        # 通过 current_platform.fp8_dtype() 动态适配不同硬件平台的默认 FP8 格式（NVIDIA CUDA 为 float8_e4m3fn，AMD MI300 为 float8_e4m3fnuz）。
        return {
            torch.int8: cls.ncclInt8,
            torch.uint8: cls.ncclUint8,
            torch.int32: cls.ncclInt32,
            torch.int64: cls.ncclInt64,
            torch.float16: cls.ncclFloat16,
            torch.float32: cls.ncclFloat32,
            torch.float64: cls.ncclFloat64,
            torch.bfloat16: cls.ncclBfloat16,
            current_platform.fp8_dtype(): cls.ncclFloat8e4m3,
        }

    @classmethod
    def supports_torch_dtype(cls, dtype: torch.dtype) -> bool:
        return dtype in cls._torch_to_nccl_map()

    @classmethod
    def try_from_torch(cls, dtype: torch.dtype) -> int | None:
        return cls._torch_to_nccl_map().get(dtype)

    @classmethod
    def from_torch(cls, dtype: torch.dtype) -> int:
        # 查询 PyTorch dtype 对应的 NCCL 整数编码；若不在支持列表中（如复数或未映射的 FP8 变体）立即抛出 ValueError。
        nccl_dtype = cls.try_from_torch(dtype)
        if nccl_dtype is not None:
            return nccl_dtype
        raise ValueError(
            f"Unsupported dtype {dtype}: should be one of "
            f"int8, uint8, int32, int64, float16, float32, float64, bfloat16,"
            " float8e4m3."
        )


ncclRedOp_t = ctypes.c_int


# 对应 C 枚举 ncclRedOp_t：将 torch.distributed.ReduceOp 归约算子枚举映射为 NCCL 整数编码。
class ncclRedOpTypeEnum:
    ncclSum = 0
    ncclProd = 1
    ncclMax = 2
    ncclMin = 3
    ncclAvg = 4
    ncclNumOps = 5

    @classmethod
    def from_torch(cls, op: ReduceOp) -> int:
        if op == ReduceOp.SUM:
            return cls.ncclSum
        if op == ReduceOp.PRODUCT:
            return cls.ncclProd
        if op == ReduceOp.MAX:
            return cls.ncclMax
        if op == ReduceOp.MIN:
            return cls.ncclMin
        if op == ReduceOp.AVG:
            return cls.ncclAvg
        raise ValueError(f"Unsupported op: {op}")


# 描述单个待导出 C 函数签名元数据（符号名、返回值 ctypes 类型、参数 ctypes 类型列表）的数据类。
@dataclass
class Function:
    name: str
    restype: Any
    argtypes: list[Any]


# 动态加载 NCCL/RCCL 共享库并绑定所有导出 C 函数指针的封装类，支持单进程内多通信组共享底层 CDLL 句柄。
class NCCLLibrary:
    exported_functions = [
        # const char* ncclGetErrorString(ncclResult_t result)
        Function("ncclGetErrorString", ctypes.c_char_p, [ncclResult_t]),
        # ncclResult_t  ncclGetVersion(int *version);
        Function("ncclGetVersion", ncclResult_t, [ctypes.POINTER(ctypes.c_int)]),
        # ncclResult_t ncclGetUniqueId(ncclUniqueId* uniqueId);
        Function("ncclGetUniqueId", ncclResult_t, [ctypes.POINTER(ncclUniqueId)]),
        # ncclResult_t  ncclCommInitRank(
        #   ncclComm_t* comm, int nranks, ncclUniqueId commId, int rank);
        # note that ncclComm_t is a pointer type, so the first argument
        # is a pointer to a pointer
        Function(
            "ncclCommInitRank",
            ncclResult_t,
            [ctypes.POINTER(ncclComm_t), ctypes.c_int, ncclUniqueId, ctypes.c_int],
        ),
        # ncclResult_t  ncclAllReduce(
        #   const void* sendbuff, void* recvbuff, size_t count,
        #   ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm,
        #   cudaStream_t stream);
        # note that cudaStream_t is a pointer type, so the last argument
        # is a pointer
        Function(
            "ncclAllReduce",
            ncclResult_t,
            [
                buffer_type,
                buffer_type,
                ctypes.c_size_t,
                ncclDataType_t,
                ncclRedOp_t,
                ncclComm_t,
                cudaStream_t,
            ],
        ),
        # ncclResult_t  ncclReduce(
        #   const void* sendbuff, void* recvbuff, size_t count,
        #   ncclDataType_t datatype, ncclRedOp_t op, int root,
        #   ncclComm_t comm,  cudaStream_t stream);
        # note that cudaStream_t is a pointer type, so the last argument
        # is a pointer
        Function(
            "ncclReduce",
            ncclResult_t,
            [
                buffer_type,
                buffer_type,
                ctypes.c_size_t,
                ncclDataType_t,
                ncclRedOp_t,
                ctypes.c_int,
                ncclComm_t,
                cudaStream_t,
            ],
        ),
        # ncclResult_t  ncclAllGather(
        #   const void* sendbuff, void* recvbuff, size_t count,
        #   ncclDataType_t datatype, ncclComm_t comm,
        #   cudaStream_t stream);
        # note that cudaStream_t is a pointer type, so the last argument
        # is a pointer
        Function(
            "ncclAllGather",
            ncclResult_t,
            [
                buffer_type,
                buffer_type,
                ctypes.c_size_t,
                ncclDataType_t,
                ncclComm_t,
                cudaStream_t,
            ],
        ),
        # ncclResult_t  ncclReduceScatter(
        #   const void* sendbuff, void* recvbuff, size_t count,
        #   ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm,
        #   cudaStream_t stream);
        # note that cudaStream_t is a pointer type, so the last argument
        # is a pointer
        Function(
            "ncclReduceScatter",
            ncclResult_t,
            [
                buffer_type,
                buffer_type,
                ctypes.c_size_t,
                ncclDataType_t,
                ncclRedOp_t,
                ncclComm_t,
                cudaStream_t,
            ],
        ),
        # ncclResult_t  ncclSend(
        #   const void* sendbuff, size_t count, ncclDataType_t datatype,
        #   int dest, ncclComm_t comm, cudaStream_t stream);
        Function(
            "ncclSend",
            ncclResult_t,
            [
                buffer_type,
                ctypes.c_size_t,
                ncclDataType_t,
                ctypes.c_int,
                ncclComm_t,
                cudaStream_t,
            ],
        ),
        # ncclResult_t  ncclRecv(
        #   void* recvbuff, size_t count, ncclDataType_t datatype,
        #   int src, ncclComm_t comm, cudaStream_t stream);
        Function(
            "ncclRecv",
            ncclResult_t,
            [
                buffer_type,
                ctypes.c_size_t,
                ncclDataType_t,
                ctypes.c_int,
                ncclComm_t,
                cudaStream_t,
            ],
        ),
        # ncclResult_t ncclBroadcast(
        #   const void* sendbuff, void* recvbuff, size_t count,
        #   ncclDataType_t datatype, int root, ncclComm_t comm,
        #   cudaStream_t stream);
        Function(
            "ncclBroadcast",
            ncclResult_t,
            [
                buffer_type,
                buffer_type,
                ctypes.c_size_t,
                ncclDataType_t,
                ctypes.c_int,
                ncclComm_t,
                cudaStream_t,
            ],
        ),
        # be cautious! this is a collective call, it will block until all
        # processes in the communicator have called this function.
        # because Python object destruction can happen in random order,
        # it is better not to call it at all.
        # ncclResult_t  ncclCommDestroy(ncclComm_t comm);
        Function("ncclCommDestroy", ncclResult_t, [ncclComm_t]),
        # ncclCommAbort frees resources associated with the communicator
        # without requiring a collective synchronization. Unlike
        # ncclCommDestroy, it is safe to call during an uncoordinated
        # shutdown when peer ranks may already be gone.
        # ncclResult_t  ncclCommAbort(ncclComm_t comm);
        Function("ncclCommAbort", ncclResult_t, [ncclComm_t]),
        # ncclResult_t ncclCommSuspend(ncclComm_t comm, int flags);
        Function("ncclCommSuspend", ncclResult_t, [ncclComm_t, ctypes.c_int]),
        # ncclResult_t ncclCommResume(ncclComm_t comm);
        Function("ncclCommResume", ncclResult_t, [ncclComm_t]),
        # ncclResult_t ncclGroupStart();
        Function("ncclGroupStart", ncclResult_t, []),
        # ncclResult_t ncclGroupEnd();
        Function("ncclGroupEnd", ncclResult_t, []),
        # ncclResult_t ncclCommWindowRegister(
        #   ncclComm_t comm, void* buff, size_t size,
        #   ncclWindow_t* win, int winFlags);
        Function(
            "ncclCommWindowRegister",
            ncclResult_t,
            [
                ncclComm_t,
                buffer_type,
                ctypes.c_size_t,
                ctypes.POINTER(ncclWindow_t),
                ctypes.c_int,
            ],
        ),
        # ncclResult_t ncclCommWindowDeregister(
        #   ncclComm_t comm, ncclWindow_t win);
        Function("ncclCommWindowDeregister", ncclResult_t, [ncclComm_t, ncclWindow_t]),
        # Query runtime properties of a specific initialized communicator.
        Function(
            "ncclCommQueryProperties",
            ncclResult_t,
            [ncclComm_t, ctypes.POINTER(ncclCommProperties)],
        ),
    ]

    # class attribute to store the mapping from the path to the library
    # to avoid loading the same library multiple times
    path_to_library_cache: dict[str, Any] = {}

    # class attribute to store the mapping from library path
    #  to the corresponding dictionary
    path_to_dict_mapping: dict[str, dict[str, Any]] = {}

    def __init__(self, so_file: str | None = None):
        # 加载指定的（或自动探测到的）NCCL/RCCL 共享对象文件，解析全部 C 符号并完成参数与返回类型绑定。
        # 由 PyNcclCommunicator.__init__ / from_unique_id_bytes 在构造通信器时调用。
        so_file = so_file or find_nccl_library()

        # 利用类属性字典按文件路径缓存 ctypes.CDLL 实例，确保同一进程创建多个并行组（TP/PP/EP 等）时只执行一次 dlopen。
        try:
            if so_file not in NCCLLibrary.path_to_dict_mapping:
                lib = ctypes.CDLL(so_file)
                NCCLLibrary.path_to_library_cache[so_file] = lib
            self.lib = NCCLLibrary.path_to_library_cache[so_file]
        except Exception as e:
            logger.error(
                "Failed to load NCCL library from %s. "
                "It is expected if you are not running on NVIDIA/AMD GPUs."
                "Otherwise, the nccl library might not exist, be corrupted "
                "or it does not support the current platform %s. "
                "If you already have the library, please set the "
                "environment variable VLLM_NCCL_SO_PATH"
                " to point to the correct nccl library path.",
                so_file,
                platform.platform(),
            )
            raise e

        # 首次加载该路径下的动态库时，遍历 exported_functions 绑定每个 C 函数的 restype 与 argtypes。
        if so_file not in NCCLLibrary.path_to_dict_mapping:
            _funcs: dict[str, Any] = {}
            for func in NCCLLibrary.exported_functions:
                try:
                    f = getattr(self.lib, func.name)
                    f.restype = func.restype
                    f.argtypes = func.argtypes
                    _funcs[func.name] = f
                except AttributeError:
                    # 针对高版本 NCCL 才新增的可选符号做优雅降级处理（旧版 NCCL 或 AMD RCCL 可能未导出这些符号）：
                    # 1. 对称显存窗口注册符号（需 NCCL >= 2.27.3）：ROCm 下的 RCCL 不支持，直接跳过；CUDA 旧库若未开启对称显存则触发异常提醒升级。
                    if func.name in [
                        "ncclCommWindowRegister",
                        "ncclCommWindowDeregister",
                    ]:
                        if envs.VLLM_USE_NCCL_SYMM_MEM:
                            logger.warning_once(
                                "The symbol %s is not found in the NCCL "
                                "library %s. To enable VLLM_USE_NCCL_SYMM_MEM "
                                " please update your NCCL version to >= "
                                "2.27.03.",
                                func.name,
                                so_file,
                            )
                        if current_platform.is_rocm():
                            # Having an exception here on ROCm platform is
                            # not allowed during graph capturing
                            continue
                    # 2. 通信器属性查询符号（需 NCCL >= 2.29）：作为可选能力静默跳过，调用方使用前通过 has_symbol 检查。
                    elif func.name == "ncclCommQueryProperties":
                        # Optional on NCCL versions older than 2.29.
                        continue
                    # 3. 通信器显存休眠/唤醒符号（需 NCCL >= 2.29.7）：RCCL 尚未实现该组符号，在 ROCm 上允许跳过，调用前由 suspend() 检查 has_symbol。
                    elif func.name in ("ncclCommSuspend", "ncclCommResume"):
                        # RCCL doesn't export these; NCCL >= 2.29.7 does, and
                        # vLLM's CUDA path already requires that version.
                        # PyNcclCommunicator checks has_symbol() before
                        # calling either.
                        if current_platform.is_rocm():
                            continue
                    raise
            NCCLLibrary.path_to_dict_mapping[so_file] = _funcs
        self._funcs = NCCLLibrary.path_to_dict_mapping[so_file]

    def has_symbol(self, name: str) -> bool:
        """Whether the loaded NCCL/RCCL library exports the given symbol."""
        return name in self._funcs

    def ncclGetErrorString(self, result: ncclResult_t) -> str:
        # 将非零错误码转换为可读的 UTF-8 错误描述字符串。
        return self._funcs["ncclGetErrorString"](result).decode("utf-8")

    def NCCL_CHECK(self, result: ncclResult_t) -> None:
        # 统一检查每个 NCCL C API 调用的返回状态码：0（ncclSuccess）放行，任何非零错误码立即查询错误详情并抛出 RuntimeError。
        if result != 0:
            error_str = self.ncclGetErrorString(result)
            raise RuntimeError(f"NCCL error: {error_str}")

    def ncclGetRawVersion(self) -> int:
        # 查询整数形式的原始版本号（编码规则：major * 10000 + minor * 100 + patch，例如 2.19.3 返回 21903，2.27.3 返回 22703）。
        version = ctypes.c_int()
        self.NCCL_CHECK(self._funcs["ncclGetVersion"](ctypes.byref(version)))
        # something like 21903
        return version.value

    def ncclGetVersion(self) -> str:
        # 将五位整数版本号按位切片解析为点分十进制字符串（如 21903 -> "2.19.3"）供日志展示。
        version_str = str(self.ncclGetRawVersion())
        # something like 21903 --> "2.19.3"
        major = version_str[0].lstrip("0")
        minor = version_str[1:3].lstrip("0")
        patch = version_str[3:].lstrip("0")
        return f"{major}.{minor}.{patch}"

    def ncclGetUniqueId(self) -> ncclUniqueId:
        # 在调用进程（通常为组内 rank 0）启动后台 TCP bootstrap 监听套接字，并将地址与会话标识填入 128B ncclUniqueId 返回。
        unique_id = ncclUniqueId()
        self.NCCL_CHECK(self._funcs["ncclGetUniqueId"](ctypes.byref(unique_id)))
        return unique_id

    def unique_id_from_bytes(self, data: bytes) -> ncclUniqueId:
        # 将通过带外通道（如 gRPC / ZMQ）传来的原始 128 字节 bytes 拷贝还原为 ctypes ncclUniqueId 结构体实例。
        if len(data) != 128:
            raise ValueError(
                f"Expected 128 bytes for ncclUniqueId, got {len(data)} bytes"
            )
        unique_id = ncclUniqueId()
        ctypes.memmove(ctypes.addressof(unique_id.internal), data, 128)
        return unique_id

    def ncclCommInitRank(
        self, world_size: int, unique_id: ncclUniqueId, rank: int
    ) -> ncclComm_t:
        # 集体阻塞调用：所有 rank 凭同一份 unique_id 连接到 rank 0 完成拓扑探测、Ring/Tree/NVLS 图搜索及 GPU 通道缓冲区分配，返回通信器指针。
        comm = ncclComm_t()
        self.NCCL_CHECK(
            self._funcs["ncclCommInitRank"](
                ctypes.byref(comm), world_size, unique_id, rank
            )
        )
        return comm

    def ncclAllReduce(
        self,
        sendbuff: buffer_type,
        recvbuff: buffer_type,
        count: int,
        datatype: int,
        op: int,
        comm: ncclComm_t,
        stream: cudaStream_t,
    ) -> None:
        # 向指定的 CUDA/HIP Stream 异步提交跨组归约核函数（count 为元素个数而非字节数）。
        # `datatype` actually should be `ncclDataType_t`
        # and `op` should be `ncclRedOp_t`
        # both are aliases of `ctypes.c_int`
        # when we pass int to a function, it will be converted to `ctypes.c_int`
        # by ctypes automatically
        self.NCCL_CHECK(
            self._funcs["ncclAllReduce"](
                sendbuff, recvbuff, count, datatype, op, comm, stream
            )
        )

    def ncclReduce(
        self,
        sendbuff: buffer_type,
        recvbuff: buffer_type,
        count: int,
        datatype: int,
        op: int,
        root: int,
        comm: ncclComm_t,
        stream: cudaStream_t,
    ) -> None:
        # 向指定 Stream 异步提交向单个局部目标节点 root 汇聚归约的核函数（仅 root 节点的 recvbuff 会被写入归约结果）。
        # `datatype` actually should be `ncclDataType_t`
        # and `op` should be `ncclRedOp_t`
        # both are aliases of `ctypes.c_int`
        # when we pass int to a function, it will be converted to `ctypes.c_int`
        # by ctypes automatically
        self.NCCL_CHECK(
            self._funcs["ncclReduce"](
                sendbuff, recvbuff, count, datatype, op, root, comm, stream
            )
        )

    def ncclReduceScatter(
        self,
        sendbuff: buffer_type,
        recvbuff: buffer_type,
        count: int,
        datatype: int,
        op: int,
        comm: ncclComm_t,
        stream: cudaStream_t,
    ) -> None:
        # 向指定 Stream 异步提交归约切分核函数（注意 count 为本 rank 最终接收的分片元素个数 recvcount，即输入总元素数的 1 / world_size）。
        # `datatype` actually should be `ncclDataType_t`
        # and `op` should be `ncclRedOp_t`
        # both are aliases of `ctypes.c_int`
        # when we pass int to a function, it will be converted to `ctypes.c_int`
        # by ctypes automatically
        self.NCCL_CHECK(
            self._funcs["ncclReduceScatter"](
                sendbuff, recvbuff, count, datatype, op, comm, stream
            )
        )

    def ncclAllGather(
        self,
        sendbuff: buffer_type,
        recvbuff: buffer_type,
        count: int,
        datatype: int,
        comm: ncclComm_t,
        stream: cudaStream_t,
    ) -> None:
        # 向指定 Stream 异步提交全收集核函数（注意 count 为单卡发送的元素个数 sendcount，recvbuff 容量需为 count * world_size）。
        # `datatype` actually should be `ncclDataType_t`
        # which is an aliases of `ctypes.c_int`
        # when we pass int to a function, it will be converted to `ctypes.c_int`
        # by ctypes automatically
        self.NCCL_CHECK(
            self._funcs["ncclAllGather"](
                sendbuff, recvbuff, count, datatype, comm, stream
            )
        )

    def ncclSend(
        self,
        sendbuff: buffer_type,
        count: int,
        datatype: int,
        dest: int,
        comm: ncclComm_t,
        stream: cudaStream_t,
    ) -> None:
        # 向指定 Stream 异步提交发往组内局部目标序号 dest 的点对点发送操作。
        self.NCCL_CHECK(
            self._funcs["ncclSend"](sendbuff, count, datatype, dest, comm, stream)
        )

    def ncclRecv(
        self,
        recvbuff: buffer_type,
        count: int,
        datatype: int,
        src: int,
        comm: ncclComm_t,
        stream: cudaStream_t,
    ) -> None:
        # 向指定 Stream 异步提交从组内局部源序号 src 接收数据的点对点接收操作。
        self.NCCL_CHECK(
            self._funcs["ncclRecv"](recvbuff, count, datatype, src, comm, stream)
        )

    def ncclBroadcast(
        self,
        sendbuff: buffer_type,
        recvbuff: buffer_type,
        count: int,
        datatype: int,
        root: int,
        comm: ncclComm_t,
        stream: cudaStream_t,
    ) -> None:
        # 向指定 Stream 异步提交从组内局部源序号 root 向全组广播数据的核函数。
        self.NCCL_CHECK(
            self._funcs["ncclBroadcast"](
                sendbuff, recvbuff, count, datatype, root, comm, stream
            )
        )

    def ncclCommDestroy(self, comm: ncclComm_t) -> None:
        # 集体同步销毁通信器（要求全组所有进程同步调用，Python 析构乱序时易引发死锁，故常规拆组改用下方 ncclCommAbort）。
        self.NCCL_CHECK(self._funcs["ncclCommDestroy"](comm))

    def ncclCommAbort(self, comm: ncclComm_t) -> None:
        # 非集体立即中止并释放本地通信器占用的网络与显存资源，无需等待远端对端响应。
        self.NCCL_CHECK(self._funcs["ncclCommAbort"](comm))

    def ncclCommSuspend(self, comm: ncclComm_t, flags: int) -> None:
        # 集体挂起通信器并按 flags（如 0x01 释放动态显存缓冲）回收通道显存，用于 Sleep Mode。
        self.NCCL_CHECK(self._funcs["ncclCommSuspend"](comm, flags))

    def ncclCommResume(self, comm: ncclComm_t) -> None:
        # 集体唤醒已挂起的通信器，重新分配内部协议显存缓冲。
        self.NCCL_CHECK(self._funcs["ncclCommResume"](comm))

    def ncclGroupStart(self) -> None:
        # 开启当前线程的 NCCL 组批录制模式：在匹配的最外层 ncclGroupEnd 调用前，中间所有 NCCL 通信调用会被暂存合并为单次发射。
        self.NCCL_CHECK(self._funcs["ncclGroupStart"]())

    def ncclGroupEnd(self) -> None:
        # 结束组批录制模式：当嵌套深度归零时，一次性融合编译并向 GPU Stream 下发组内积攒的所有集体或点对点操作。
        self.NCCL_CHECK(self._funcs["ncclGroupEnd"]())

    def ncclCommWindowRegister(
        self, comm: ncclComm_t, buff: buffer_type, size: int, win_flags: int
    ) -> ncclWindow_t:
        # 集体调用：将由 ncclMemAlloc 分配的对称显存段 [buff, buff + size) 注册为跨卡硬件多播窗口（win_flags=1 代表对称集体通信窗口），返回窗口句柄。
        window = ncclWindow_t()
        self.NCCL_CHECK(
            self._funcs["ncclCommWindowRegister"](
                comm, buff, size, ctypes.byref(window), win_flags
            )
        )
        return window

    def ncclCommWindowDeregister(self, comm: ncclComm_t, window: ncclWindow_t) -> None:
        # 集体注销此前注册的对称显存窗口句柄。
        self.NCCL_CHECK(self._funcs["ncclCommWindowDeregister"](comm, window))


__all__ = [
    "NCCLLibrary",
    "ncclDataTypeEnum",
    "ncclRedOpTypeEnum",
    "ncclUniqueId",
    "ncclComm_t",
    "cudaStream_t",
    "buffer_type",
]
