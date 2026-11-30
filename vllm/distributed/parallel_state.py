# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2023 The vLLM team.
# Adapted from
# https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/parallel_state.py
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
"""vLLM distributed state.
It takes over the control of the distributed environment from PyTorch.
The typical workflow is:

- call `init_distributed_environment` to initialize the distributed environment.
- call `initialize_model_parallel` or `ensure_model_parallel_initialized` to
 initialize the model parallel groups.

- any code dealing with the distributed stuff

- call `destroy_model_parallel` to destroy the model parallel groups.
- call `destroy_distributed_environment` to destroy the distributed environment.

If you only need to use the distributed environment without model/pipeline
 parallelism, you can skip the model parallel initialization and destruction
 steps.
"""

import contextlib
import gc
import pickle
import weakref
from collections import deque, namedtuple
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import timedelta
from math import gcd
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, Any, Protocol
from unittest.mock import patch

import torch
import torch.distributed
import torch.distributed._functional_collectives as funcol
import torch.distributed._symmetric_memory
from torch.distributed import Backend, ProcessGroup, Store

import vllm.envs as envs
from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)
from vllm.distributed.utils import (
    StatelessProcessGroup,
    get_cached_tcp_store_client,
)
from vllm.logger import init_logger
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.utils.network_utils import get_distributed_init_method
from vllm.utils.system_utils import suppress_stdout
from vllm.utils.torch_utils import (
    direct_register_custom_op,
)

if TYPE_CHECKING:
    from vllm.distributed.stateless_coordinator import StatelessGroupCoordinator


@dataclass
class GraphCaptureContext:
    stream: torch.cuda.Stream


# 用于跨进程传递张量前的轻量级占位描述符，仅记录设备类型（如 "cuda" / "cpu"）、数据类型和形状，不含实际显存数据。
TensorMetadata = namedtuple("TensorMetadata", ["device", "dtype", "size"])


class Handle(Protocol):
    """Minimal async work handle used by P2P send/recv methods."""

    def is_completed(self) -> bool: ...

    def wait(self) -> None: ...


# 异步发送 Python 对象时使用的包装句柄，由 GroupCoordinator.isend_object 创建并返回。
# 它同时解决两个底层问题：一是在 Gloo 后台线程发完数据前强引用保留 CPU 序列化缓冲区，防止被 Python GC 提前回收；
# 二是通过 _waited 标志把单次有效的 Gloo Work.wait() 包装成幂等操作，避免多处重复等待引发永久阻塞。
class _RetainedHandle:
    """Handle that retains source tensors until all posted work completes.

    Used by ``isend_object`` to keep the serialized CPU tensors alive while
    gloo copies them in the background; ``wait`` drops the refs once drained.

    ``wait`` must be idempotent: gloo ``Work.wait()`` is single-shot for
    point-to-point operations — calling it a second time on an already
    completed send blocks forever (verified empirically). Both the worker's
    top-of-step drain of ``_pp_send_work`` and ``_reap_completed_isends``
    may wait the same entry's metadata handle, so the second caller must
    not re-wait the underlying works.
    """

    def __init__(self, works: list[Any], retained: tuple[torch.Tensor, ...]) -> None:
        # 保存底层 torch.distributed.isend 返回的 c10d Work 对象列表（通常依次为长度张量和字节流张量两个发送任务）。
        self._works = works
        # 强引用持有待发送的源 CPU 张量元组，阻止垃圾回收器在后台异步拷贝完成前释放底层内存。
        self._retained = retained
        # 标记是否已经执行过阻塞等待，保证 wait() 可被安全地多次调用。
        self._waited = False

    def is_completed(self) -> bool:
        return all(w.is_completed() for w in self._works)

    def wait(self) -> None:
        # 幂等保护：Gloo 点对点通信的 Work.wait() 只能调用一次，第二次调用会无限期挂起；若已等待过则直接返回。
        if self._waited:
            return
        for w in self._works:
            w.wait()
        self._waited = True
        # 底层发送确认完成后，清空源张量强引用，允许 Python 回收序列化占用的主机内存。
        self._retained = ()


def _split_tensor_dict(
    tensor_dict: dict[str, torch.Tensor | Any],
) -> tuple[list[tuple[str, Any]], list[torch.Tensor]]:
    """Split the tensor dictionary into two parts:
    1. A list of (key, value) pairs. If the value is a tensor, it is replaced
         by its metadata.
    2. A list of tensors.
    """
    # 将混合了 Python 普通对象与 torch.Tensor 的字典拆成“元数据列表”和“纯张量列表”两部分。
    # 主要由 GroupCoordinator 和 StatelessGroupCoordinator 的 broadcast_tensor_dict / isend_tensor_dict 调用。
    # 输入为待发送字典，输出为可 pickle 走 CPU 控制面发送的 metadata_list，以及走 NCCL/设备数据面直传的 tensor_list，
    # 从而避免把大体积 GPU 张量拉回主机内存做 pickle 序列化，同时让接收端能提前获知张量形状并预分配接收缓冲区。
    metadata_list: list[tuple[str, Any]] = []
    tensor_list: list[torch.Tensor] = []
    # Python dict 保持插入顺序，因此 metadata_list 中 TensorMetadata 出现的先后顺序与 tensor_list 严格一一对应。
    for key, value in tensor_dict.items():
        if isinstance(value, torch.Tensor):
            # Note: we cannot use `value.device` here,
            # because it contains not only the device type but also the device
            # index (e.g. "cuda:0"). We only need the device type.
            # receiving side will set the device index.
            # 只取设备类型字符串（如 "cuda" 或 "cpu"），必须剥离发送方本地的设备序号（如 ":0"）。
            # 因为在流水线并行等场景下，发送方可能在 cuda:0，而同机接收方绑定在 cuda:4；若保留 ":0"，
            # 接收方调用 torch.empty(..., device=value.device) 时会把显存错误分配到 cuda:0 上甚至触发设备越界。
            device = value.device.type
            metadata_list.append(
                (key, TensorMetadata(device, value.dtype, value.size()))
            )
            tensor_list.append(value)
        else:
            # 非张量对象（标量、字符串、配置对象等）原样保留在元数据列表中，直接随 CPU 通道序列化传输。
            metadata_list.append((key, value))
    return metadata_list, tensor_list


# 按并行组角色名称（如 "tp"、"pp"、"ep"）分别维护递增序号，确保同一进程多次创建同名组时不会发生命名冲突。
_group_name_counter: dict[str, int] = {}


def _get_unique_name(name: str) -> str:
    """Get a unique name for the group.
    Example:
    _get_unique_name("tp") -> "tp:0"
    _get_unique_name("tp") -> "tp:1"
    """
    # 为新创建的并行组分配当前进程内唯一的名称（格式为 "<角色名>:<递增编号>"）。
    # 由 GroupCoordinator.__init__ 和 StatelessGroupCoordinator.__init__ 在初始化开头调用。
    # 返回的字符串既用作全局注册表 _groups 的查找键，其冒号前的前缀（name）也会被下游设备通信器用来识别组角色。
    if name not in _group_name_counter:
        _group_name_counter[name] = 0
    newname = f"{name}:{_group_name_counter[name]}"
    _group_name_counter[name] += 1
    return newname


# 全局并行组注册表：以 unique_name（如 "tp:0"）为键，保存指向对应 GroupCoordinator 实例的弱引用。
_groups: dict[str, Callable[[], "GroupCoordinator | None"]] = {}


def _register_group(group: "GroupCoordinator") -> None:
    # 将新建的 GroupCoordinator 注册到模块级字典 _groups 中，由各 Coordinator 的 __init__ 调用。
    # 这里使用 weakref.ref 弱引用而非直接存对象强引用：当执行 destroy_model_parallel() 或弹性扩缩容替换旧组时，
    # 外部引用释放后垃圾回收器可正常销毁旧 GroupCoordinator，不会因全局字典持有强引用而导致进程组与显存泄漏。
    _groups[group.unique_name] = weakref.ref(group)


def _apply_to_device_comms(
    action: Callable[[DeviceCommunicatorBase], None],
) -> None:
    """Apply ``action`` to every group's device communicator.

    Walks the registered parallel groups and skips those without a device
    communicator (absent at ``world_size == 1``).
    """
    # 遍历当前进程中所有存活并行组的底层设备通信器（如 CudaCommunicator），依次对它们执行回调函数 action。
    # 由下方的休眠/唤醒函数（suspend_device_comms / resume_device_comms）以及进程快照准备/恢复函数调用。
    # 执行完后，所有活跃的多卡通信器都会同步完成对应的状态切换或显存回收动作。
    comms = []
    for group_ref in _groups.values():
        # 解引用弱引用：若历史创建的并行组已被销毁并被 GC 回收，group_ref() 返回 None，直接跳过。
        group = group_ref()
        if group is None:
            continue
        # world 组（use_device_communicator=False）以及单卡组（world_size == 1）没有实例化设备通信器，同样跳过。
        dc = group.device_communicator
        if dc is None:
            continue
        comms.append(dc)

    # 先收集到局部列表 comms 再遍历执行 action，避免 action 执行过程中若触发 GC 或组变动修改 _groups 引发迭代异常。
    for dc in comms:
        action(dc)


def suspend_device_comms() -> None:
    """Release device communicator memory (collective; comms must be idle)."""
    # 挂起当前进程所有设备通信器并释放其内部可回收的通信缓冲区显存（集体操作，调用前需确保 GPU 通信流已空闲）。
    # 由 GPUWorker.sleep() 在开启 enable_nccl_comm_suspend 时调用，底层触发 ncclCommSuspend 归还通道显存但保留通信拓扑。
    _apply_to_device_comms(lambda comm: comm.suspend())


def resume_device_comms() -> None:
    """Restore suspended device communicators (collective)."""
    # 唤醒此前被 suspend_device_comms() 挂起的所有设备通信器，重新分配底层通信缓冲区显存（集体操作）。
    # 由 GPUWorker.wake_up() 在引擎结束休眠恢复推理时调用，底层触发 ncclCommResume 恢复收发能力。
    _apply_to_device_comms(lambda comm: comm.resume())


def all_reduce(tensor: torch.Tensor, group_name: str) -> torch.Tensor:
    # 自定义算子 torch.ops.vllm.all_reduce 的真实运行时实现，对输入张量在指定并行组内执行非原地（out-of-place）归约求和。
    # 当 GroupCoordinator.all_reduce 开启 use_custom_op_call 时，通过 PyTorch C++ Dispatcher 路由到此函数。
    # 之所以通过字符串 group_name 中转，是因为 torch.compile (TorchDynamo) 无法直接追踪和序列化 GroupCoordinator 实例；
    # 算子返回归约后的新张量，原输入张量内容保持不变。
    assert group_name in _groups, f"Group {group_name} is not found."
    # 通过弱引用取出目标 GroupCoordinator；若该组已被销毁则弱引用返回 None，立即抛出异常防止访问失效通信资源。
    group = _groups[group_name]()
    if group is None:
        raise ValueError(f"Group {group_name} is destroyed.")
    return group._all_reduce_out_place(tensor)


def all_reduce_fake(tensor: torch.Tensor, group_name: str) -> torch.Tensor:
    # torch.ops.vllm.all_reduce 在 torch.compile 捕图阶段的 FakeTensor（Meta）形状推导函数。
    # 编译追踪时不发起真实跨卡通信，仅在 meta 设备上返回与输入同形状、同 dtype 的空张量供下游节点推导。
    return torch.empty_like(tensor)


def reduce_scatter(
    tensor: torch.Tensor, dim: int, world_size: int, group_name: str
) -> torch.Tensor:
    # 自定义算子 torch.ops.vllm.reduce_scatter 的真实运行时实现，沿 dim 维跨卡归约求和并切分返回当前卡对应的分片。
    # 由 GroupCoordinator.reduce_scatter 通过 PyTorch Dispatcher 触发，签名中的 world_size 仅供配套的 fake 函数直接计算形状，
    # 真实通信通过 group_name 反查存活的 GroupCoordinator 后转发给底层设备通信器执行。
    assert group_name in _groups, f"Group {group_name} is not found."
    group = _groups[group_name]()
    if group is None:
        raise ValueError(f"Group {group_name} is destroyed.")
    return group._reduce_scatter_out_place(tensor, dim)


def reduce_scatter_fake(
    tensor: torch.Tensor, dim: int, world_size: int, group_name: str
) -> torch.Tensor:
    # torch.ops.vllm.reduce_scatter 的 FakeTensor 形状推导函数，供 Dynamo / Inductor 在编译期计算输出张量元数据。
    # 沿切分维度 dim 将长度除以 world_size，其余维度、数据类型与所在设备与输入张量保持一致。
    new_shape = list(tensor.shape)
    new_shape[dim] = tensor.shape[dim] // world_size
    return torch.empty(new_shape, dtype=tensor.dtype, device=tensor.device)


def all_gather(
    tensor: torch.Tensor, dim: int, world_size: int, group_name: str
) -> torch.Tensor:
    # 自定义算子 torch.ops.vllm.all_gather 的真实运行时实现，收集组内所有卡的分片并沿 dim 维拼接成完整张量返回。
    # 由 GroupCoordinator.all_gather 通过 PyTorch Dispatcher 触发，反查 group_name 对应的通信组后执行非原地收集。
    assert group_name in _groups, f"Group {group_name} is not found."
    group = _groups[group_name]()
    if group is None:
        raise ValueError(f"Group {group_name} is destroyed.")
    return group._all_gather_out_place(tensor, dim)


def all_gather_fake(
    tensor: torch.Tensor, dim: int, world_size: int, group_name: str
) -> torch.Tensor:
    # torch.ops.vllm.all_gather 的 FakeTensor 形状推导函数，沿拼接维度 dim 将长度乘以 world_size 构造输出占位张量。
    new_shape = list(tensor.shape)
    new_shape[dim] = tensor.shape[dim] * world_size
    return torch.empty(new_shape, dtype=tensor.dtype, device=tensor.device)


def patched_fused_scaled_matmul_reduce_scatter_fake(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    reduce_op: str,
    orig_scatter_dim: int,
    scatter_dim_after_maybe_reshape: int,
    group_name: str,
    output_shape: list[int],
    bias: torch.Tensor | None = None,
    result_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_fast_accum: bool = False,
) -> torch.Tensor:
    # 对称显存融合算子 patched_fused_scaled_matmul_reduce_scatter 在编译期的 FakeTensor 形状推导函数。
    # 之所以包装一层，是因为旧版 PyTorch (< 2.9.1) 原生 fused_scaled_matmul_reduce_scatter 的 fake 实现存在维度错误：
    # 当输入 A 为三维及以上（如 [batch, seq, K]）时，原生 fake 实现在把矩阵乘结果还原回三维后，仍误传了展平后的二维切分维度
    # scatter_dim_after_maybe_reshape，导致编译推导报错；此处改为传入原始维度 orig_scatter_dim 修复该问题。
    # Copied from
    # https://github.com/pytorch/pytorch/blob/50c338c2da905062449e4d9ac807832d1b5cd90e/torch/distributed/_symmetric_memory/__init__.py#L1189
    # 校验激活缩放因子 A_scale：逐行缩放（numel > 1）时前导维度必须与 A 完全一致，随后展平前导维成二维以匹配 _scaled_mm 要求；
    # 否则必须是逐张量标量缩放（numel == 1）。
    if A_scale.numel() > 1:
        if A_scale.shape[:-1] != A.shape[:-1]:
            raise ValueError(
                "For row-wise scaling, the leading dims of A_scale "
                "must match the leading dims of A "
                f"(A shape: {A.shape}, A_scale shape: {A_scale.shape})"
            )
        A_scale = A_scale.flatten(0, -2).contiguous()
    elif A_scale.numel() != 1:
        raise ValueError(
            "Invalid A_scale shape "
            f"(A shape: {A.shape}, A_scale shape: {A_scale.shape})"
        )

    # 先将高维输入 A 的前导维展平为二维矩阵执行 FP8 缩放矩阵乘推导，再按 output_shape[:-1] 恢复回原始高维形状。
    C = torch._scaled_mm(
        A.flatten(0, -2).contiguous(),
        B,
        A_scale,
        B_scale,
        bias,
        result_scale,
        out_dtype,
        use_fast_accum,
    )
    C = C.view(*output_shape[:-1], B.shape[1])
    # 关键修复点：此时 C 已经恢复为未展平的原始维度（例如 3D），因此切分维度必须传 orig_scatter_dim。
    res = funcol.reduce_scatter_tensor(
        C,
        reduce_op,
        orig_scatter_dim,  # need original scatter dim for 3D+ output tensor here
        group_name,
    )
    res = funcol.wait_tensor(res)
    return res


def _platform_device_type() -> str:
    """Return the device-type string (e.g. ``"cuda"``, ``"xpu"``, ``"cpu"``)
    for the current platform, in the form expected by
    ``torch.distributed.init_process_group(backend=...)``.
    """
    # 查询当前运行平台对应的 PyTorch 设备类型前缀字符串，供 _device_backend_str 组装复合后端参数使用。
    # 注意 ROCm 在 PyTorch 中同样复用 "cuda" 设备命名空间，因此 is_cuda_alike() 统一返回 "cuda"。
    from vllm.platforms import current_platform

    if current_platform.is_cuda_alike():
        return "cuda"
    elif current_platform.is_xpu():
        return "xpu"
    elif current_platform.is_out_of_tree():
        return current_platform.device_name
    else:
        return "cpu"


def _device_backend_str(torch_distributed_backend: str | Backend) -> str:
    """Normalize ``torch_distributed_backend`` to the ``"<device>:<backend>"``
    format required by ``split_group``'s ``backend`` argument.

    Accepts either a bare backend name (e.g. ``"nccl"``) or an already-prefixed
    string (e.g. ``"cuda:nccl"``).
    """
    # 将通信后端名称规范化为 torch.distributed.split_group 要求的 "<设备类型>:<后端名>" 格式（例如把 "nccl" 转为 "cuda:nccl"）。
    # 由 _create_subgroups_split_group 调用；若调用方传入的字符串已经带有冒号前缀，则原样返回。
    backend_str = str(torch_distributed_backend)
    if ":" in backend_str:
        return backend_str
    return f"{_platform_device_type()}:{backend_str}"


def _create_subgroups_split_group(
    group_ranks: list[list[int]],
    group_name: str,
    torch_distributed_backend: str | Backend,
) -> tuple[ProcessGroup, ProcessGroup]:
    """Create the device + CPU subgroups for ``GroupCoordinator`` via
    ``torch.distributed.split_group``.

    ``split_group`` is collective on the parent group, so every parent rank
    must enter with the same ``split_ranks`` definition. Each rank receives
    the subgroup it belongs to.
    """
    # 当开启环境变量 VLLM_DISTRIBUTED_USE_SPLIT_GROUP 时，由 GroupCoordinator.__init__ 调用，一次性切分出当前进程所属的设备子组和 CPU 子组。
    # 相比旧路径对每个子组循环调用 new_group（复杂度随子组数量线性增长），split_group 在父进程组上只需做两次全局集体分裂（底层对应 ncclCommSplit），
    # 每个进程直接拿到自己所属的那一个子组句柄，大幅缩短大规模多卡集群的建组耗时。
    from vllm.distributed.utils import (
        get_cpu_distributed_timeout_or_none,
        get_distributed_timeout_or_none,
    )

    # 第一步：格式化设备后端（如 "cuda:nccl"），对默认父组做一次集体切分，生成负责 GPU 张量通信的 self_device_group。
    device_backend_str = _device_backend_str(torch_distributed_backend)
    self_device_group = torch.distributed.split_group(
        split_ranks=group_ranks,
        group_desc=f"{group_name}:device",
        backend=device_backend_str,
        timeout=get_distributed_timeout_or_none(),
    )
    # CPU subgroup: split_group requires the requested backend filter to
    # include the parent's default device type (= the device the parent PG
    # was bound to via ``device_id``), so a cpu-only filter is rejected.
    # Include the device backend in the filter; only the gloo backend is
    # actually used for CPU collectives on this group.
    # 第二步：切分负责主机控制面协调的 self_cpu_group。
    # 由于父进程组在初始化时绑定了默认加速器 device_id（如 cuda:0），PyTorch split_group 强制校验子组 backend 字符串必须包含父组的默认设备类型，
    # 单独传 "cpu:gloo" 会报错；因此这里一并拼入 device_backend_str 通过校验，实际后续在该组上只传递 CPU 张量，仅触发其中的 gloo 后端。
    self_cpu_group = torch.distributed.split_group(
        split_ranks=group_ranks,
        group_desc=f"{group_name}:cpu",
        backend=f"cpu:gloo,{device_backend_str}",
        timeout=get_cpu_distributed_timeout_or_none(),
    )
    return self_device_group, self_cpu_group


def patched_fused_scaled_matmul_reduce_scatter(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    reduce_op: str,
    orig_scatter_dim: int,
    scatter_dim_after_maybe_reshape: int,
    group_name: str,
    output_shape: list[int],
    bias: torch.Tensor | None = None,
    result_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_fast_accum: bool = False,
) -> torch.Tensor:
    # 自定义算子 torch.ops.vllm.patched_fused_scaled_matmul_reduce_scatter 的真实运行时入口。
    # 由编译期融合 Pass（collective_fusion.py 中的 ScaledMMReduceScatterPattern 等）替换原图中的“FP8 矩阵乘 + reduce_scatter”后调用，
    # 直接委托给 PyTorch 对称显存底层算子，利用多播显存实现分块 GEMM 计算与跨卡 ReduceScatter 通信流水重叠。
    return torch.ops.symm_mem.fused_scaled_matmul_reduce_scatter(
        A,
        B,
        A_scale,
        B_scale,
        reduce_op,
        orig_scatter_dim,
        scatter_dim_after_maybe_reshape,
        group_name,
        output_shape,
        bias,
        result_scale,
        out_dtype,
        use_fast_accum,
    )


# 在模块加载时，将集体通信函数与对应的 FakeTensor 推导函数注册到 PyTorch 的 "vllm" 算子命名空间（torch.ops.vllm.*）下，
# 使它们在 TorchDynamo 追踪期间作为不透明的图节点保留下来，既避免断图又支持后续 Inductor Pass 匹配融合。
direct_register_custom_op(
    op_name="all_reduce",
    op_func=all_reduce,
    fake_impl=all_reduce_fake,
)

direct_register_custom_op(
    op_name="reduce_scatter",
    op_func=reduce_scatter,
    fake_impl=reduce_scatter_fake,
)

direct_register_custom_op(
    op_name="all_gather",
    op_func=all_gather,
    fake_impl=all_gather_fake,
)

# TODO: Remove this once the pytorch fix
# (https://github.com/pytorch/pytorch/pull/165086) gets released,
# in either 2.9.1 or 2.10
direct_register_custom_op(
    op_name="patched_fused_scaled_matmul_reduce_scatter",
    op_func=patched_fused_scaled_matmul_reduce_scatter,
    fake_impl=patched_fused_scaled_matmul_reduce_scatter_fake,
)


class GroupCoordinator:
    """
    PyTorch ProcessGroup wrapper for a group of processes.
    PyTorch ProcessGroup is bound to one specific communication backend,
        e.g. NCCL, Gloo, MPI, etc.
    GroupCoordinator takes charge of all the communication operations among
        the processes in the group. It manages both CPU and device
        communication.
    """

    # available attributes:
    rank: int  # global rank
    ranks: list[int]  # global ranks in the group
    world_size: int  # size of the group
    # difference between `local_rank` and `rank_in_group`:
    # if we have a group of size 4 across two nodes:
    # Process | Node | Rank | Local Rank | Rank in Group
    #   0     |   0  |  0   |     0      |       0
    #   1     |   0  |  1   |     1      |       1
    #   2     |   1  |  2   |     0      |       2
    #   3     |   1  |  3   |     1      |       3
    local_rank: int  # local rank used to assign devices
    rank_in_group: int  # rank inside the group
    cpu_group: ProcessGroup  # group for CPU communication
    device_group: ProcessGroup  # group for device communication
    # device communicator (if use_device_communicator=True)
    device_communicator: DeviceCommunicatorBase | None
    mq_broadcaster: Any | None  # shared memory broadcaster

    def __init__(
        self,
        group_ranks: list[list[int]],
        local_rank: int,
        torch_distributed_backend: str | Backend,
        use_device_communicator: bool,  # whether to use device communicator
        use_message_queue_broadcaster: bool = False,
        group_name: str | None = None,
        use_all2all: bool = False,
    ):
        # 初始化一个并行进程组协调器，同时建立并管理该组对应的设备通信组（device_group）和主机控制面组（cpu_group）。
        # 由 init_world_group 和 init_model_parallel_group 在构建 TP/PP/DP/EP 等并行拓扑时调用。
        # group_ranks 是一个二维列表（例如 8 卡切 TP=2 时为 [[0,1], [2,3], [4,5], [6,7]]），所有全局进程以相同的 group_ranks
        # 集体进入本构造函数，执行完成后当前进程只会保留并绑定自己所在的那一个子组及配套设备通信器。
        group_name = group_name or "anonymous"
        # 生成带递增序号的进程内唯一组名（如 "tp:0"），并将当前实例以弱引用形式登记到全局字典 _groups 中，
        # 供后续 torch.ops.vllm.* 自定义算子按名字反查，以及休眠/快照流程统一遍历。
        self.unique_name = _get_unique_name(group_name)
        _register_group(self)

        self.rank = torch.distributed.get_rank()
        self.local_rank = local_rank
        self.device_index: int
        assert local_rank >= 0, (
            "local_rank must be provided when creating the world group"
        )
        self.device_index = local_rank

        self_device_group = None
        self_cpu_group = None

        # VLLM_DISTRIBUTED_USE_SPLIT_GROUP gates the new ``split_group``
        # codepath. Default (False) preserves the legacy ``new_group`` path.
        # 根据 VLLM_DISTRIBUTED_USE_SPLIT_GROUP 选择子进程组创建方式：
        # 新路径调用 _create_subgroups_split_group，利用底层 ncclCommSplit 用两次全局集体操作一次性切出所有互不相交的子组；
        # 默认旧路径则必须遍历 group_ranks 中的每一个子组列表，由全体进程逐个调用 torch.distributed.new_group，只保存包含自身 rank 的那一组。
        if envs.VLLM_DISTRIBUTED_USE_SPLIT_GROUP:
            self_device_group, self_cpu_group = _create_subgroups_split_group(
                group_ranks, group_name, torch_distributed_backend
            )
            for ranks in group_ranks:
                if self.rank in ranks:
                    self.ranks = ranks
                    self.world_size = len(ranks)
                    self.rank_in_group = ranks.index(self.rank)
                    break
        else:
            from vllm.distributed.utils import (
                get_cpu_distributed_timeout_or_none,
                get_distributed_timeout_or_none,
            )

            timeout = get_cpu_distributed_timeout_or_none()
            device_timeout = get_distributed_timeout_or_none()

            # 注意 new_group 在 PyTorch c10d 中是全局集体操作：即使当前进程不在 ranks 列表内，
            # 也必须参与每一次 new_group 调用，
            # 否则会导致全局同步序号错位或阻塞。只有当 self.rank in ranks 命中时，才把返回的组句柄赋给当前实例。
            for ranks in group_ranks:
                device_group = torch.distributed.new_group(
                    ranks,
                    backend=torch_distributed_backend,
                    timeout=device_timeout,
                )
                # a group with `gloo` backend, to allow direct coordination between
                # processes through the CPU.
                with suppress_stdout():
                    cpu_group = torch.distributed.new_group(
                        ranks, backend="gloo", timeout=timeout
                    )
                if self.rank in ranks:
                    self.ranks = ranks
                    self.world_size = len(ranks)
                    self.rank_in_group = ranks.index(self.rank)
                    self_device_group = device_group
                    self_cpu_group = cpu_group

        assert self_cpu_group is not None
        assert self_device_group is not None

        self.group_ranks = group_ranks
        self.torch_distributed_backend = torch_distributed_backend

        self.cpu_group = self_cpu_group
        self.device_group = self_device_group

        from vllm.platforms import current_platform

        if current_platform.is_cuda_alike():
            visible_device_index = (
                current_platform.logical_device_id_to_visible_device_id(
                    self.device_index
                )
            )
            self.device = torch.device(f"cuda:{visible_device_index}")
        elif current_platform.is_xpu():
            self.device = torch.device(f"xpu:{self.device_index}")
        elif current_platform.is_out_of_tree():
            self.device = torch.device(
                f"{current_platform.device_name}:{self.device_index}"
            )
        else:
            self.device = torch.device("cpu")

        self.use_device_communicator = use_device_communicator
        self.device_communicator = None
        # [CUDA-COMM-DEEPDIVE: STEP02-GROUP-COORDINATOR-INIT-AND-TOPOLOGY]
        # 明确结论：`CudaCommunicator` 并不是全局单例，而是与“多卡模型并行 `GroupCoordinator`”严格呈 1:1 绑定关系！
        # 调用上下文：在 Worker 启动阶段，`init_distributed_environment` 创建 `_WORLD` 组，`initialize_model_parallel` 依次创建
        # `_TP` (`"tp:0"`), `_ETP` (`"etp:0"`), `_ENGRAM_DP` (`"edp:0"`), `_DCP` (`"dcp:0"`), `_PCP` (`"pcp:0"`),
        # `_PP` (`"pp:0"`), `_DP` (`"dp:0"`), `_EP` (`"ep:0"`), `_EPLB` (`"eplb:0"`) 等组协调器。
        # 先把易混淆的对象粒度与创建/跳过账单一次算清：
        #   - 什么时候**不会**创建 `CudaCommunicator`（`self.device_communicator` 保持 `None`）？
        #     1) `_WORLD` 组与 `_INNER_DP_WORLD` 组：显式传入 `use_device_communicator=False`，在下方 `if` 直接拦住！
        #     2) 任何并行度为 1 的组（例如 `PP=1` 时的 `_PP` 组，`DP=1` 时的 `_DP` 组，单卡时的 `_TP` 组）：`self.world_size == 1`，
        #        在下方 `self.world_size > 1` 直接拦住！不分配任何额外 NCCL 通道显存或 IPC 缓冲区。
        #   - 什么时候**会**创建 `CudaCommunicator`？
        #     只要是 `init_model_parallel_group` 创建的模型并行组（默认 `use_device_communicator=True`）且该组跨卡数 `self.world_size > 1`，
        #     每个进程就会为自己所属的那个子组单独创建一个 `CudaCommunicator` 实例！
        #   - 传入 `CudaCommunicator` 的 5 个关键契约参数分别是什么？
        #     1) `cpu_group`：上方刚建好的 `Gloo` 后端进程组（走 Linux 主机 TCP Socket 控制面），专门给 `PyNcclCommunicator` 广播 128B `ncclUniqueId`、
        #        以及给 `CustomAllreduce` 广播 64B `cudaIpcMemHandle_t` 物理显存句柄用（绝不能用延迟初始化的 NCCL `device_group` 做控制面握手）；
        #     2) `device`：当前 Worker 绑定的 `torch.device("cuda:<visible_id>")`；
        #     3) `device_group`：上方刚建好的 PyTorch 原生 `ProcessGroupNCCL` 组，平时在 `CudaCommunicator` 中处于闲置待命状态，
        #        仅在 `VLLM_DISABLE_PYNCCL=1`、`FlashInferPcieIpcAllReduce`、`DeepEPV2All2AllManager`、ROCm `all_gather` 或继承未重写的 `gather` 时充当底层引擎；
        #     4) `unique_name`：带递增序号的组标识（如 `"tp:0"`、`"ep:0"`、`"pp:0"`），`CudaCommunicator` 靠精确切分前缀 `unique_name.split(":")[0]`
        #        来决定开启 TP 专属低延迟 AllReduce 插件（仅 `"tp"`）还是开启 MoE All2All 管理器（仅 `"ep"`）；
        #     5) `use_all2all`：仅在创建 MoE 模型的 `_EP` 组且 `parallel_config.use_all2all=True` 时为 `True`，其余所有组均为 `False`。
        if use_device_communicator and self.world_size > 1:
            device_comm_cls = resolve_obj_by_qualname(
                current_platform.get_device_communicator_cls()
            )
            self.device_communicator = device_comm_cls(
                cpu_group=self.cpu_group,
                device=self.device,
                device_group=self.device_group,
                unique_name=self.unique_name,
                use_all2all=use_all2all,
            )

        from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

        self.mq_broadcaster: MessageQueue | None = None
        if use_message_queue_broadcaster and self.world_size > 1:
            self.mq_broadcaster = MessageQueue.create_from_process_group(
                self.cpu_group, 1 << 22, 6
            )

        # TODO(#35915): Remove is_tpu() check once tpu_inference
        # overrides use_custom_op_collectives() to return True.
        self.use_custom_op_call = (
            current_platform.is_tpu() or current_platform.use_custom_op_collectives()
        )

        self.use_cpu_custom_send_recv = (
            current_platform.is_cpu()
            and self.device_communicator
            and getattr(self.device_communicator, "supports_tensor_dict", False)
        )

        # FIFO of in-flight ``isend_tensor_dict`` calls: one entry per call,
        # (handles, sent source tensors). Self-retention keeps the send
        # buffers alive for fire-and-forget callers that drop the returned
        # handles; entries are reaped lazily on the next ``isend_tensor_dict``
        # (see ``_reap_completed_isends``). Lazily created instead of plain
        # attribute init because some subclasses replicate ``__init__``
        # without calling ``super().__init__``.
        self._pending_isends: deque[tuple[list[Handle], list[torch.Tensor]]] = deque()

    def make_sibling_device_group(self, group_desc: str | None = None) -> ProcessGroup:
        """Create a new device-side ProcessGroup with the same per-rank membership
        as this coordinator's `device_group`, but backed by a distinct communicator.
        This is a collective call: every world rank must invoke it. Used where we
        want to issue ops that can run concurrently with ops on `device_group`.
        """
        from vllm.distributed.utils import get_distributed_timeout_or_none

        device_timeout = get_distributed_timeout_or_none()
        sibling: ProcessGroup | None = None
        for ranks in self.group_ranks:
            pg = torch.distributed.new_group(
                ranks,
                backend=self.torch_distributed_backend,
                group_desc=group_desc,
                timeout=device_timeout,
            )
            if self.rank in ranks:
                sibling = pg
        assert sibling is not None
        return sibling

    def create_mq_broadcaster(
        self, writer_rank=0, external_writer_handle=None, blocking=True
    ):
        from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

        return MessageQueue.create_from_process_group(
            self.cpu_group,
            1 << 22,
            6,
            writer_rank=writer_rank,
            external_writer_handle=external_writer_handle,
            blocking=blocking,
        )

    def create_single_reader_mq_broadcasters(
        self, reader_rank_in_group=0, blocking=False
    ):
        from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

        return MessageQueue.create_from_process_group_single_reader(
            self.cpu_group,
            1 << 22,
            6,
            reader_rank=self.ranks[reader_rank_in_group],
            blocking=blocking,
        )

    @property
    def first_rank(self):
        """Return the global rank of the first process in the group"""
        return self.ranks[0]

    @property
    def last_rank(self):
        """Return the global rank of the last process in the group"""
        return self.ranks[-1]

    @property
    def is_first_rank(self):
        """Return whether the caller is the first process in the group"""
        return self.rank == self.first_rank

    @property
    def is_last_rank(self):
        """Return whether the caller is the last process in the group"""
        return self.rank == self.last_rank

    @property
    def next_rank(self):
        """Return the global rank of the process that follows the caller"""
        rank_in_group = self.rank_in_group
        world_size = self.world_size
        return self.ranks[(rank_in_group + 1) % world_size]

    @property
    def prev_rank(self):
        """Return the global rank of the process that precedes the caller"""
        rank_in_group = self.rank_in_group
        world_size = self.world_size
        return self.ranks[(rank_in_group - 1) % world_size]

    @contextmanager
    def graph_capture(self, graph_capture_context: GraphCaptureContext | None = None):
        if graph_capture_context is None:
            stream = torch.cuda.Stream()
            graph_capture_context = GraphCaptureContext(stream)
        else:
            stream = graph_capture_context.stream

        # only cuda/rocm uses this function,
        # so we don't abstract it into the base class
        # [CUDA-COMM-DEEPDIVE: STEP13-CUDAGRAPH-CAPTURE-AND-IPC-PATCHING]（上游 GroupCoordinator 捕图协调入口）
        # 明确结论：为什么 `PyNcclCommunicator` 不需要专门套 `capture()` 上下文，而 `ca_comm` / `fi_pcie_ipc_ar_comm` / `aiter_ar_comm` 必须套？
        #   - 对于 `PyNcclCommunicator`：NCCL >= 2.9 原生支持 CUDA Stream Capture，调用 `ncclAllReduce(..., stream)` 时 CUDA Driver 自动拦截
        #     核函数发射并把 NCCL 内部通道指针录进 `cudaGraph_t` 拓扑节点，无需事后修补指针；
        #   - 对于基于 CUDA IPC 跨卡直读的 `CustomAllreduce` (`ca_comm`) 等：模型在 CUDA Graph Capture Stream 上新分配的中间激活张量 `inp`
        #     来自本卡私有的 CUDA Graph Memory Pool，捕图那一刻本卡根本不知道对端卡对应张量的虚拟地址！
        #     因此必须进入 `ca_comm.capture()`：捕图期间先把未注册的本卡 `inp` 记入待办列表并在 `d_rank_data_base_` 预留槽位地址录进图里，
        #     等 `with` 块退出（图录制刚结束、真正 `replay` 之前）在 `finally` 里调 `register_graph_buffers()` 通过 Gloo 交换全组 IPC 句柄，
        #     再把打开后的对端 P2P 虚拟地址 `cudaMemcpyHostToDevice` 填回预留槽位，从而实现零拷贝 CUDA Graph 重放！
        maybe_ca_context = nullcontext()
        maybe_fi_pcie_ipc_context: AbstractContextManager[Any] = nullcontext()
        maybe_aiter_ar_context = nullcontext()
        from vllm.distributed.device_communicators.cuda_communicator import (
            CudaCommunicator,
        )
        from vllm.distributed.device_communicators.xpu_communicator import (
            XpuCommunicator,
        )

        if self.device_communicator is not None:
            assert isinstance(
                self.device_communicator,
                (CudaCommunicator, XpuCommunicator),
            )
            ca_comm = self.device_communicator.ca_comm
            if ca_comm is not None:
                maybe_ca_context = ca_comm.capture()  # type: ignore
            if isinstance(self.device_communicator, CudaCommunicator):
                fi_pcie_ipc_ar_comm = self.device_communicator.fi_pcie_ipc_ar_comm
                if fi_pcie_ipc_ar_comm is not None:
                    maybe_fi_pcie_ipc_context = fi_pcie_ipc_ar_comm.capture()

            # Capture each group's own comm. A global lookup would double-capture
            aiter_ar_comm = getattr(self.device_communicator, "aiter_ar_comm", None)
            if aiter_ar_comm is not None:
                maybe_aiter_ar_context = aiter_ar_comm.capture()  # type: ignore

        # ensure all initialization operations complete before attempting to
        # capture the graph on another stream
        # 硬件流同步屏障：如果捕图专用流 `stream` 与当前默认计算流 `curr_stream` 不同，在 GPU 硬件层下发 `cudaEventRecord` + `cudaStreamWaitEvent`，
        # 强制捕图流在 GPU Command Processor 侧等待前序初始化算子排空后再开始捕图，但**不阻塞 CPU 主线程**。
        curr_stream = torch.cuda.current_stream()
        if curr_stream != stream:
            stream.wait_stream(curr_stream)

        with (
            torch.cuda.stream(stream),
            maybe_ca_context,
            maybe_fi_pcie_ipc_context,
            maybe_aiter_ar_context,
        ):
            yield graph_capture_context

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        """
        User-facing all-reduce function before we actually call the
        all-reduce operation.

        We need this because Dynamo does not support passing an arbitrary
        object (`self` in this case) to a custom op. We need to pass the
         group name as a string, and then look up the group coordinator from
         the group name, dispatch the all-reduce operation to the group
         coordinator.

        In addition, PyTorch custom ops do not support mutation or returning
        a new tensor in the same op. So we always make the all-reduce operation
        out-of-place.
        """
        # 模型层调用本组 AllReduce 的统一入口，由 communication_op.tensor_model_parallel_all_reduce 等触发。
        # 单卡时直接原样返回输入张量；多卡时按平台配置决定是经由自定义算子 torch.ops.vllm.all_reduce 包装（支持编译捕图），
        # 还是直接调用 _all_reduce_out_place 执行非原地跨卡求和。
        # Bypass the function if we are using only 1 GPU.
        if self.world_size == 1:
            return input_

        # 开启自定义算子路径时只把字符串 self.unique_name 传入图节点，运行时由模块顶层的 all_reduce 函数查 _groups 回调下方 _all_reduce_out_place。
        if self.use_custom_op_call:
            return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
        else:
            return self._all_reduce_out_place(input_)

    def _all_reduce_out_place(self, input_: torch.Tensor) -> torch.Tensor:
        # 实际将非原地 AllReduce 请求下发给本组持有的设备通信器（如 CudaCommunicator.all_reduce）。
        if self.device_communicator is None:
            raise ValueError("No device communicator found")
        return self.device_communicator.all_reduce(input_)

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # 模型层调用本组 AllGather 的统一入口，收集各卡张量并沿指定维度 dim 拼接后返回新张量。
        world_size = self.world_size
        # Bypass the function if we are using only 1 GPU.
        if world_size == 1:
            return input_
        assert -input_.dim() <= dim < input_.dim(), (
            f"Invalid dim ({dim}) for input tensor with shape {input_.size()}"
        )

        # 额外将 world_size 传入自定义算子，以便编译期的 all_gather_fake 无需查表即可直接计算输出维度大小。
        if self.use_custom_op_call:
            return torch.ops.vllm.all_gather(
                input_, dim, world_size, group_name=self.unique_name
            )
        else:
            return self._all_gather_out_place(input_, dim)

    def _all_gather_out_place(self, input_: torch.Tensor, dim: int) -> torch.Tensor:
        # 实际将非原地 AllGather 请求转发给底层设备通信器执行。
        if self.device_communicator is None:
            raise ValueError("No device communicator found")
        return self.device_communicator.all_gather(input_, dim)

    def all_gatherv(
        self,
        input_: torch.Tensor | list[torch.Tensor],
        dim: int = 0,
        sizes: list[int] | None = None,
    ):
        if self.device_communicator is None:
            raise ValueError("No device communicator found")
        return self.device_communicator.all_gatherv(input_, dim, sizes)

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # 模型层调用本组 ReduceScatter 的统一入口，跨卡求和后沿 dim 维切分并返回属于当前卡的分片。
        world_size = self.world_size
        # Bypass the function if we are using only 1 GPU.
        if world_size == 1:
            return input_
        assert -input_.dim() <= dim < input_.dim(), (
            f"Invalid dim ({dim}) for input tensor with shape {input_.size()}"
        )

        # 同样传入 world_size 供编译期 reduce_scatter_fake 直接整除推导分片形状，运行时回调下方 _reduce_scatter_out_place。
        if self.use_custom_op_call:
            return torch.ops.vllm.reduce_scatter(
                input_, dim, world_size, group_name=self.unique_name
            )
        else:
            return self._reduce_scatter_out_place(input_, dim)

    def reduce_scatterv(
        self, input_: torch.Tensor, dim: int = -1, sizes: list[int] | None = None
    ) -> torch.Tensor:
        if self.device_communicator is None:
            raise ValueError("No device communicator found")
        return self.device_communicator.reduce_scatterv(input_, dim, sizes)

    def _reduce_scatter_out_place(self, input_: torch.Tensor, dim: int) -> torch.Tensor:
        # 实际将非原地 ReduceScatter 请求转发给底层设备通信器执行。
        if self.device_communicator is None:
            raise ValueError("No device communicator found")
        return self.device_communicator.reduce_scatter(input_, dim)

    def gather(
        self, input_: torch.Tensor, dst: int = 0, dim: int = -1
    ) -> torch.Tensor | None:
        """
        NOTE: We assume that the input tensor is on the same device across
        all the ranks.
        NOTE: `dst` is the local rank of the destination rank.
        """
        world_size = self.world_size
        # Bypass the function if we are using only 1 GPU.
        if world_size == 1:
            return input_
        if self.device_communicator is None:
            raise ValueError("No device communicator found")
        return self.device_communicator.gather(input_, dst, dim)

    def broadcast(self, input_: torch.Tensor, src: int = 0):
        """Broadcast the input tensor.
        NOTE: `src` is the local rank of the source rank.
        """
        assert src < self.world_size, f"Invalid src rank ({src})"

        # Bypass the function if we are using only 1 GPU.
        if self.world_size == 1:
            return input_
        # Broadcast.
        torch.distributed.broadcast(
            input_, src=self.ranks[src], group=self.device_group
        )
        return input_

    def broadcast_object(self, obj: Any | None = None, src: int = 0):
        """Broadcast the input object.
        NOTE: `src` is the local rank of the source rank.
        """
        assert src < self.world_size, f"Invalid src rank ({src})"

        # Bypass the function if we are using only 1 GPU.
        if self.world_size == 1:
            return obj
        if self.mq_broadcaster is not None:
            assert src == 0, "Message queue broadcaster only supports src=0"
            return self.mq_broadcaster.broadcast_object(obj)
        if self.rank_in_group == src:
            torch.distributed.broadcast_object_list(
                [obj], src=self.ranks[src], group=self.cpu_group
            )
            return obj
        else:
            recv = [None]
            torch.distributed.broadcast_object_list(
                recv, src=self.ranks[src], group=self.cpu_group
            )
            return recv[0]

    def broadcast_object_list(
        self, obj_list: list[Any], src: int = 0, group: ProcessGroup | None = None
    ):
        """Broadcast the input object list.
        NOTE: `src` is the local rank of the source rank.
        """
        assert src < self.world_size, f"Invalid src rank ({src})"

        # Bypass the function if we are using only 1 GPU.
        if self.world_size == 1:
            return obj_list
        # Broadcast.
        torch.distributed.broadcast_object_list(
            obj_list, src=self.ranks[src], group=self.device_group
        )
        return obj_list

    def send_object(self, obj: Any, dst: int) -> None:
        """Send the input object list to the destination rank."""
        """NOTE: `dst` is the local rank of the destination rank."""

        assert dst < self.world_size, f"Invalid dst rank ({dst})"

        assert dst != self.rank_in_group, (
            "Invalid destination rank. Destination rank is the same "
            "as the current rank."
        )

        # Serialize object to tensor and get the size as well
        object_tensor = torch.frombuffer(pickle.dumps(obj), dtype=torch.uint8)

        size_tensor = torch.tensor(
            [object_tensor.numel()], dtype=torch.long, device="cpu"
        )

        # Send object size

        torch.distributed.send(size_tensor, dst=self.ranks[dst], group=self.cpu_group)

        # Send object
        torch.distributed.send(object_tensor, dst=self.ranks[dst], group=self.cpu_group)

        return None

    def recv_object(self, src: int) -> Any:
        """Receive the input object list from the source rank."""
        """NOTE: `src` is the local rank of the source rank."""

        assert src < self.world_size, f"Invalid src rank ({src})"

        assert src != self.rank_in_group, (
            "Invalid source rank. Source rank is the same as the current rank."
        )

        size_tensor = torch.empty(1, dtype=torch.long, device="cpu")

        # Receive object size
        rank_size = torch.distributed.recv(
            size_tensor, src=self.ranks[src], group=self.cpu_group
        )

        # Tensor to receive serialized objects into.
        object_tensor = torch.empty(  # type: ignore[call-overload]
            size_tensor.item(),  # type: ignore[arg-type]
            dtype=torch.uint8,
            device="cpu",
        )

        rank_object = torch.distributed.recv(
            object_tensor, src=self.ranks[src], group=self.cpu_group
        )

        assert rank_object == rank_size, (
            "Received object sender rank does not match the size sender rank."
        )

        obj = pickle.loads(object_tensor.numpy().tobytes())

        return obj

    def isend_object(self, obj: Any, dst: int) -> Handle:
        """Non-blocking ``send_object``: isend size + pickled object on the
        CPU group. Returns a handle that retains the serialized source
        tensors until ``wait`` drains both sends.
        """
        # 通过 CPU 控制面组（cpu_group）向组内局部排名为 dst 的进程异步发送任意 Python 对象。
        # 主要由下方 isend_tensor_dict 调用以先行发送张量元数据列表 metadata_list。
        # 函数立即返回包装了发送工作项和源内存引用的 _RetainedHandle，不会阻塞主线程等待网络发送完成。
        assert dst < self.world_size, f"Invalid dst rank ({dst})"
        assert dst != self.rank_in_group, (
            "Invalid destination rank. Destination rank is the same "
            "as the current rank."
        )

        # 将对象 pickle 序列化后零拷贝包装为 uint8 CPU 张量，并单独构造一个 1 元素 int64 张量记录其字节长度。
        object_tensor = torch.frombuffer(pickle.dumps(obj), dtype=torch.uint8)
        size_tensor = torch.tensor(
            [object_tensor.numel()], dtype=torch.long, device="cpu"
        )

        # 按“先发长度、再发字节流”的顺序在 Gloo 组上提交两个异步 isend，与对端同步 recv_object 的两次接收严格配对。
        # 注意 torch.distributed.isend 的 dst 参数要求传全局 rank（self.ranks[dst]）。
        retained = (size_tensor, object_tensor)
        works: list[Any] = []
        for tensor in retained:
            work = torch.distributed.isend(
                tensor, dst=self.ranks[dst], group=self.cpu_group
            )
            if work is not None:
                works.append(work)

        # 将临时创建的 size_tensor 和 object_tensor 一并交给 _RetainedHandle 强引用持有，防止函数返回后内存立即释放。
        return _RetainedHandle(works, retained)

    def broadcast_tensor_dict(
        self,
        tensor_dict: dict[str, torch.Tensor | Any] | None = None,
        src: int = 0,
        group: ProcessGroup | None = None,
        metadata_group: ProcessGroup | None = None,
    ) -> dict[str, torch.Tensor | Any] | None:
        """Broadcast the input tensor dictionary.
        NOTE: `src` is the local rank of the source rank.
        """
        # 将组内局部排名为 src 的进程持有的混合字典广播给本组所有其他进程，并返回完整字典。
        # 常用于 TP 组内由 rank 0 向其他 worker 广播输入张量与控制参数，或 PP 组广播采样结果。
        # 内部采用“控制面先广播元数据、数据面再并发异步广播各张量”的两阶段流程，兼顾灵活性与 GPU 高速互联带宽。
        # Bypass the function if we are using only 1 GPU.
        if not torch.distributed.is_initialized() or self.world_size == 1:
            return tensor_dict

        group = self.device_group
        metadata_group = self.cpu_group
        assert src < self.world_size, f"Invalid src rank ({src})"

        rank_in_group = self.rank_in_group
        if rank_in_group == src:
            # 源进程路径：先用 _split_tensor_dict 分离出轻量级元数据列表和待发张量列表，通过 CPU 通道（优先共享内存队列，否则 Gloo）广播元数据。
            metadata_list: list[tuple[Any, Any]] = []
            assert isinstance(tensor_dict, dict), (
                f"Expecting a dictionary, got {type(tensor_dict)}"
            )
            metadata_list, tensor_list = _split_tensor_dict(tensor_dict)
            # `metadata_list` lives in CPU memory.
            # `broadcast_object_list` has serialization & deserialization,
            # all happening on CPU. Therefore, we can use the CPU group.
            self.broadcast_object(metadata_list, src=src)
            async_handles = []
            for tensor in tensor_list:
                # 零元素空张量无需实际通信，接收端直接根据元数据形状构造空张量即可，避免底层通信库对零字节缓冲区报错。
                if tensor.numel() == 0:
                    # Skip broadcasting empty tensors.
                    continue
                # CPU 张量走 Gloo 组，GPU 张量走 NCCL 等设备组，均以 async_op=True 非阻塞批量提交以重叠多张量传输。
                if tensor.is_cpu:
                    # use metadata_group for CPU tensors
                    handle = torch.distributed.broadcast(
                        tensor, src=self.ranks[src], group=metadata_group, async_op=True
                    )
                else:
                    # use group for GPU tensors
                    handle = torch.distributed.broadcast(
                        tensor, src=self.ranks[src], group=group, async_op=True
                    )
                async_handles.append(handle)
            # 等待所有异步广播句柄完成后返回原字典。
            for async_handle in async_handles:
                async_handle.wait()

        else:
            # 非源进程路径：先阻塞接收源进程发来的 metadata_list，按顺序重建字典结构与空张量接收缓冲区。
            metadata_list = self.broadcast_object(None, src=src)
            tensor_dict = {}
            async_handles = []
            for key, value in metadata_list:
                if isinstance(value, TensorMetadata):
                    # value.device 仅含设备类型（如 "cuda"），torch.empty 会自动分配在当前进程绑定的默认本地 GPU 上。
                    tensor = torch.empty(
                        value.size, dtype=value.dtype, device=value.device
                    )
                    if tensor.numel() == 0:
                        # Skip broadcasting empty tensors.
                        tensor_dict[key] = tensor
                        continue
                    if tensor.is_cpu:
                        # use metadata_group for CPU tensors
                        handle = torch.distributed.broadcast(
                            tensor,
                            src=self.ranks[src],
                            group=metadata_group,
                            async_op=True,
                        )
                    else:
                        # use group for GPU tensors
                        handle = torch.distributed.broadcast(
                            tensor, src=self.ranks[src], group=group, async_op=True
                        )
                    async_handles.append(handle)
                    tensor_dict[key] = tensor
                else:
                    # 非张量条目已在 metadata_list 反序列化时直接拿到值，直接填入结果字典。
                    tensor_dict[key] = value
            for async_handle in async_handles:
                async_handle.wait()
        return tensor_dict

    def _should_use_all_gather(
        self,
        key: str,
        numel: int,
        all_gather_group: "GroupCoordinator | None",
        all_gather_tensors: dict[str, bool] | None,
    ) -> bool:
        # 判断跨 PP Stage 点对点收发某个张量时，是否开启“跨 Stage 切片单发 + 本 Stage 内 TP AllGather 拼回”的带宽优化。
        # 在 PP + TP 混合并行下，若某激活张量在同一个 Stage 的所有 TP 卡上是完全相同的副本（且元素总数能被 TP 大小整除），
        # 每张 TP 卡只需跨机发送 1/TP 分片，对端收到后再用机内高速 NVLink 做 AllGather 还原，可将跨机 P2P 流量降至 1/TP。
        if all_gather_group is None:
            return False
        use_all_gather = numel % all_gather_group.world_size == 0
        # 允许调用方按张量名显式覆盖默认策略（例如开启序列并行 SP 时，residual 本身已是各卡不同的切分状态，必须设为 False 禁止再次切分）。
        if all_gather_tensors is not None:
            use_all_gather = all_gather_tensors.get(key, use_all_gather)
        return use_all_gather

    def send_tensor_dict(
        self,
        tensor_dict: dict[str, torch.Tensor | Any],
        dst: int | None = None,
        all_gather_group: "GroupCoordinator | None" = None,
        all_gather_tensors: dict[str, bool] | None = None,
    ) -> dict[str, torch.Tensor | Any] | None:
        """Send the input tensor dictionary.
        NOTE: `dst` is the local rank of the source rank.

        all_gather_group: The group for the all-gather operation. If provided,
            an optimization is enabled where each rank in the group sends a
            slice of a tensor and the receiver reconstructs it using an
            all-gather, which can improve performance. This is typically the
            tensor-parallel group.
        all_gather_tensors: A dictionary to specify which tensors should use
            the all-gather optimization, which is only effective when
            `all_gather_group` is provided. By default, this optimization is
            on for any tensor whose size is divisible by the
            `all_gather_group`'s world size. However, it should be disabled
            for tensors that are not fully replicated across the group (e.g.,
            the residual tensor when sequence parallelism is enabled). This
            dictionary allows overriding the default behavior on a per-tensor
            basis.
        """
        # 同步阻塞地将混合张量字典发送给目标进程 dst（未指定时默认发给环上下游邻居）。
        # 内部直接复用异步接口 isend_tensor_dict 并发阻塞等待全部句柄完成，随后立即弹出刚刚入队的自持有记录，避免源张量延迟释放。
        # Bypass the function if we are using only 1 GPU.
        if not torch.distributed.is_initialized() or self.world_size == 1:
            return tensor_dict
        handles = self.isend_tensor_dict(
            tensor_dict,
            dst=dst,
            all_gather_group=all_gather_group,
            all_gather_tensors=all_gather_tensors,
        )
        for handle in handles:
            handle.wait()
        # The sync path waited every handle, so the self-retention entry
        # appended by ``isend_tensor_dict`` is already drained; drop it
        # instead of leaking the tensor refs until the next async send.
        pending = getattr(self, "_pending_isends", None)
        if pending and pending[-1][0] is handles:
            pending.pop()
        return None

    def _reap_completed_isends(self) -> None:
        """Lazily drop self-retained ``isend_tensor_dict`` entries that have
        completed, oldest first (FIFO).

        gloo ``Work.is_completed()`` is unreliable (it can report completion
        before the background copy of the source buffer finishes), so the
        metadata handle (``handles[0]``, a gloo-backed ``_RetainedHandle``) is
        never used as the completion gate. Instead we gate on the tensor-send
        handles (``handles[1:]``), which run on the device backend where
        ``is_completed()`` is reliable. Once all tensor sends are done the
        peer must already have posted the matching tensor recvs — and since
        the receiver ingests metadata before tensors, the gloo metadata send
        is then guaranteed complete, so ``wait()`` on it is ~instant and only
        serves to drop the retained refs.

        Metadata-only entries (``handles[1:]`` empty, e.g. an empty
        ``IntermediateTensors``) have no reliable completion signal; drop them
        best-effort without blocking on the gloo metadata wait.
        """
        # 按先进先出（FIFO）顺序惰性回收 _pending_isends 队列中已经传输完毕的异步发送记录，释放其强引用持有的源张量内存。
        # 在每次发起新的 isend_tensor_dict 前调用，确保队列长度有界且不会在发送中途释放仍在被后台读取的缓冲区。
        pending = getattr(self, "_pending_isends", None)
        if pending is None:
            # Subclasses that replicate __init__ without calling
            # super().__init__ may not have the attribute yet.
            self._pending_isends = pending = deque()
        while pending:
            handles, _ = pending[0]
            # handles[0] 是 Gloo 元数据句柄，handles[1:] 是设备端张量句柄。
            # 由于 Gloo 的 is_completed() 可能在源缓冲区尚未拷完时误报完成，这里专门以设备端 tensor_handles 作为完成判据：
            # 接收端必须先在 CPU 上收完 metadata 才能投递后续的张量 irecv，因此只要所有张量发送都已完成，前置的 metadata 发送必定早已结束。
            tensor_handles = handles[1:]
            if not tensor_handles:
                pending.popleft()
                continue
            if not all(h.is_completed() for h in tensor_handles):
                # The oldest send is still in flight; FIFO ordering means the
                # rest are no further along, so stop here.
                # 最早的一批发送尚未完成，同一对进程间的后续 P2P 发送按序排队不可能更早完成，直接终止本轮清理。
                break
            # 此时对 handles[0].wait() 不会发生实际网络阻塞，作用是触发 _RetainedHandle 清空内部 CPU 字节流张量引用。
            handles[0].wait()
            pending.popleft()

    def isend_tensor_dict(
        self,
        tensor_dict: dict[str, torch.Tensor | Any],
        dst: int | None = None,
        all_gather_group: "GroupCoordinator | None" = None,
        all_gather_tensors: dict[str, bool] | None = None,
    ) -> list[Handle]:
        """Send the input tensor dictionary asynchronously.

        The returned handles are additionally self-retained in
        ``self._pending_isends`` (together with the sent source tensors) and
        reaped lazily on subsequent calls, so fire-and-forget callers that
        drop the handles cannot free or overwrite the send buffers while the
        sends are still in flight. Callers that do keep the handles may
        ``wait()`` them as before; the retention entry is dropped on reap
        either way.
        """
        # 异步非阻塞地将混合张量字典发往目标进程 dst，典型调用方是 GPUWorker 在 PP 非末级 Stage 结束前向计算后发送 IntermediateTensors。
        # 函数返回 [元数据句柄, 张量1句柄, 张量2句柄, ...] 列表，并在内部 _pending_isends 队列中自动保留源张量引用直至传输完成。
        if self.world_size <= 1:
            return []

        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size
        assert dst < self.world_size, f"Invalid dst rank ({dst})"

        # 若在 CPU 平台上启用了基于 POSIX 共享内存的自定义直传通道，直接走同步快路径并返回空句柄列表。
        if self.use_cpu_custom_send_recv:
            if self.device_communicator is None:
                raise ValueError("No device communicator found")
            # custom device communicator path is synchronous
            self.device_communicator.send_tensor_dict(  # type: ignore
                tensor_dict, dst
            )
            return []

        all_gather_size = 1 if all_gather_group is None else all_gather_group.world_size
        all_gather_rank = (
            0 if all_gather_group is None else all_gather_group.rank_in_group
        )

        group = self.device_group
        metadata_group = self.cpu_group

        # 拆出元数据列表和纯张量列表，并提取与 tensor_list 顺序严格对应的张量键名列表。
        metadata_list, tensor_list = _split_tensor_dict(tensor_dict)

        tensor_keys = [k for k, v in tensor_dict.items() if isinstance(v, torch.Tensor)]
        assert len(tensor_keys) == len(tensor_list)

        # Reap completed sends before posting new ones, bounding the
        # self-retention FIFO.
        # 先清理历史已完成的发送项，再通过 CPU Gloo 组异步发出 metadata_list 作为 handles[0]。
        self._reap_completed_isends()
        handles: list[Handle] = [self.isend_object(metadata_list, dst=dst)]

        sent_tensors: list[torch.Tensor] = []
        for key, tensor in zip(tensor_keys, tensor_list):
            if tensor.numel() == 0:
                continue

            # 若满足跨 PP+TP 切片条件，将张量展平为 all_gather_size 份，当前卡只取出自己对应的第 all_gather_rank 份切片发送。
            if self._should_use_all_gather(
                key, tensor.numel(), all_gather_group, all_gather_tensors
            ):
                tensor = tensor.reshape(all_gather_size, -1)[all_gather_rank]

            comm_group = metadata_group if tensor.is_cpu else group
            handle = torch.distributed.isend(
                tensor, dst=self.ranks[dst], group=comm_group
            )
            # 对 CUDA 张量调用 record_stream，通知 PyTorch 显存缓存分配器：即使主计算流不再引用该张量，
            # 也必须等底层通信流完成读取后才能将该块显存复用于后续其他分配，防止异步发送途中数据被新算子踩踏。
            if tensor.is_cuda:
                tensor.record_stream(torch.cuda.current_stream(tensor.device))
            handles.append(handle)
            sent_tensors.append(tensor)

        # Self-retain for fire-and-forget callers: keep the handles and
        # the source tensors alive until the sends complete (reaped
        # lazily by ``_reap_completed_isends``). Without this, dropping
        # the returned handles would GC the ``_RetainedHandle``'s
        # serialized metadata buffers mid-send, and non-CUDA devices
        # have no ``record_stream`` equivalent protecting the tensor
        # sources.
        pending = getattr(self, "_pending_isends", None)
        if pending is None:
            self._pending_isends = pending = deque()
        pending.append((handles, sent_tensors))

        return handles

    def recv_tensor_dict(
        self,
        src: int | None = None,
        all_gather_group: "GroupCoordinator | None" = None,
        all_gather_tensors: dict[str, bool] | None = None,
    ) -> dict[str, torch.Tensor | Any] | None:
        """Recv the input tensor dictionary.
        NOTE: `src` is the local rank of the source rank.

        all_gather_group: The group for the all-gather operation. If provided,
            an optimization is enabled where each rank in the group sends a
            slice of a tensor and the receiver reconstructs it using an
            all-gather, which can improve performance. This is typically the
            tensor-parallel group.
        all_gather_tensors: A dictionary to specify which tensors should use
            the all-gather optimization, which is only effective when
            `all_gather_group` is provided. By default, this optimization is
            on for any tensor whose size is divisible by the
            `all_gather_group`'s world size. However, it should be disabled
            for tensors that are not fully replicated across the group (e.g.,
            the residual tensor when sequence parallelism is enabled). This
            dictionary allows overriding the default behavior on a per-tensor
            basis.
        """
        # 同步阻塞接收来自源进程 src 的混合张量字典：先调用 irecv_tensor_dict 投递所有接收请求，
        # 阻塞等待全部张量收齐后，依次运行 postprocess 回调（将切片还原为全量张量）并返回最终字典。
        # Bypass the function if we are using only 1 GPU.
        if not torch.distributed.is_initialized() or self.world_size == 1:
            return None
        tensor_dict, handles, postprocess = self.irecv_tensor_dict(
            src=src,
            all_gather_group=all_gather_group,
            all_gather_tensors=all_gather_tensors,
        )
        for handle in handles:
            handle.wait()
        for fn in postprocess:
            fn()
        return tensor_dict

    def irecv_tensor_dict(
        self,
        src: int | None = None,
        all_gather_group: "GroupCoordinator | None" = None,
        all_gather_tensors: dict[str, bool] | None = None,
    ) -> tuple[
        dict[str, torch.Tensor | Any] | None,
        list[Handle],
        list[Callable[[], None]],
    ]:
        # 从源进程 src（默认环上游邻居）异步接收混合张量字典，典型调用方是 GPUWorker 在 PP 非首级 Stage 步首接收上一 Stage 的激活。
        # 注意：这里第一步接收元数据 recv_object 是同步阻塞的（因为必须先知道形状才能分配显存），随后的所有张量 irecv 则是异步非阻塞投递的；
        # 返回 (预填充字典, 异步接收句柄列表, 接收完成后需执行的后处理闭包列表)，供 AsyncIntermediateTensors 延后到真正使用张量前再同步并拼回完整形状。
        if not torch.distributed.is_initialized() or self.world_size == 1:
            return None, [], []

        if src is None:
            src = (self.rank_in_group - 1) % self.world_size
        assert src < self.world_size, f"Invalid src rank ({src})"

        if self.use_cpu_custom_send_recv:
            if self.device_communicator is None:
                raise ValueError("No device communicator found")
            # custom device communicator path is synchronous
            sync_tensor_dict = self.device_communicator.recv_tensor_dict(  # type: ignore
                src
            )
            return sync_tensor_dict, [], []

        all_gather_size = 1 if all_gather_group is None else all_gather_group.world_size
        all_gather_rank = (
            0 if all_gather_group is None else all_gather_group.rank_in_group
        )

        group = self.device_group
        metadata_group = self.cpu_group

        # 先在 CPU Gloo 组上同步接收发送端 isend_object 发来的元数据列表。
        recv_metadata_list = self.recv_object(src=src)
        tensor_dict: dict[str, Any] = {}
        handles: list[Handle] = []
        postprocess: list[Callable[[], None]] = []

        for key, value in recv_metadata_list:
            if isinstance(value, TensorMetadata):
                # 按元数据在当前进程对应设备上预分配完整形状缓冲区；若为空张量直接存入字典，不发起底层 irecv。
                full_tensor = torch.empty(
                    value.size, dtype=value.dtype, device=value.device
                )
                if full_tensor.numel() == 0:
                    tensor_dict[key] = full_tensor
                    continue

                # 与发送端完全对称地判断是否走了跨 PP+TP 切片发送：若是，则只对当前卡对应的分片视图投递 irecv，
                # 并注册 _postprocess 闭包——等调用方 wait() 收完分片后，再在本地 TP 组内执行一次 all_gather 拼回 orig_shape。
                if self._should_use_all_gather(
                    key, full_tensor.numel(), all_gather_group, all_gather_tensors
                ):
                    orig_shape = full_tensor.shape
                    slice_tensor = full_tensor.reshape(all_gather_size, -1)[
                        all_gather_rank
                    ]
                    comm_group = metadata_group if slice_tensor.is_cpu else group
                    handle = torch.distributed.irecv(
                        slice_tensor, src=self.ranks[src], group=comm_group
                    )
                    handles.append(handle)

                    def _postprocess(
                        key: str = key,
                        slice_tensor: torch.Tensor = slice_tensor,
                        orig_shape: tuple[int, ...] = tuple(orig_shape),
                        all_gather_group=all_gather_group,
                    ) -> None:
                        assert all_gather_group is not None
                        tensor_dict[key] = all_gather_group.all_gather(
                            slice_tensor, dim=0
                        ).reshape(orig_shape)

                    postprocess.append(_postprocess)
                    tensor_dict[key] = slice_tensor
                else:
                    comm_group = metadata_group if full_tensor.is_cpu else group
                    handle = torch.distributed.irecv(
                        full_tensor, src=self.ranks[src], group=comm_group
                    )
                    handles.append(handle)
                    tensor_dict[key] = full_tensor
            else:
                tensor_dict[key] = value

        return tensor_dict, handles, postprocess

    def barrier(self):
        """Barrier synchronization among the group.
        NOTE: don't use `device_group` here! `barrier` in NCCL is
        terrible because it is internally a broadcast operation with
        secretly created GPU tensors. It is easy to mess up the current
        device. Use the CPU group instead.
        """
        torch.distributed.barrier(group=self.cpu_group)

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        """Sends a tensor to the destination rank in a blocking way"""
        """NOTE: `dst` is the local rank of the destination rank."""
        if self.device_communicator is None:
            raise ValueError("No device communicator found")
        self.device_communicator.send(tensor, dst)

    def recv(
        self, size: torch.Size, dtype: torch.dtype, src: int | None = None
    ) -> torch.Tensor:
        """Receives a tensor from the source rank."""
        """NOTE: `src` is the local rank of the source rank."""
        if self.device_communicator is None:
            raise ValueError("No device communicator found")
        return self.device_communicator.recv(size, dtype, src)

    def destroy(self):
        # Device communicators can own collective workspaces whose teardown
        # uses these process groups (for example FlashInfer PCIe IPC barriers).
        # Release them before destroying the groups they depend on.
        if self.device_communicator is not None:
            self.device_communicator.destroy()
        if hasattr(self, "device_group"):
            torch.distributed.destroy_process_group(self.device_group)
            del self.device_group
        if hasattr(self, "cpu_group"):
            torch.distributed.destroy_process_group(self.cpu_group)
            del self.cpu_group
        if self.mq_broadcaster is not None:
            self.mq_broadcaster = None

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
        if self.device_communicator is not None:
            return self.device_communicator.dispatch_router_logits(
                hidden_states,
                router_logits,
                is_sequence_parallel,
                extra_tensors,
            )
        else:
            return hidden_states, router_logits

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        if self.device_communicator is not None:
            return self.device_communicator.dispatch(
                hidden_states,
                topk_weights,
                topk_ids,
                is_sequence_parallel,
                extra_tensors,
            )
        else:
            return hidden_states, topk_weights, topk_ids

    def combine(
        self, hidden_states, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        if self.device_communicator is not None:
            return self.device_communicator.combine(hidden_states, is_sequence_parallel)
        else:
            return hidden_states


_WORLD: GroupCoordinator | None = None
_INNER_DP_WORLD: GroupCoordinator | None = None
_NODE_COUNT: int | None = None


def get_world_group() -> GroupCoordinator:
    assert _WORLD is not None, "world group is not initialized"
    return _WORLD


def get_inner_dp_world_group() -> GroupCoordinator:
    assert _INNER_DP_WORLD is not None, "inner dp world group is not initialized"
    return _INNER_DP_WORLD


def init_world_group(
    ranks: list[int], local_rank: int, backend: str
) -> GroupCoordinator:
    return GroupCoordinator(
        group_ranks=[ranks],
        local_rank=local_rank,
        torch_distributed_backend=backend,
        use_device_communicator=False,
        group_name="world",
    )


def init_model_parallel_group(
    group_ranks: list[list[int]],
    local_rank: int,
    backend: str,
    use_message_queue_broadcaster: bool = False,
    group_name: str | None = None,
    use_device_communicator: bool = True,
    use_all2all: bool = False,
) -> GroupCoordinator:
    return GroupCoordinator(
        group_ranks=group_ranks,
        local_rank=local_rank,
        torch_distributed_backend=backend,
        use_device_communicator=use_device_communicator,
        use_message_queue_broadcaster=use_message_queue_broadcaster,
        group_name=group_name,
        use_all2all=use_all2all,
    )


def _init_stateless_group(
    group_ranks: list[list[int]],
    group_name: str,
    host: str,
    backend: str,
    coord_store: Store,
    use_device_communicator: bool = True,
    use_all2all: bool = False,
) -> "StatelessGroupCoordinator":
    """Create a StatelessGroupCoordinator with the given parameters."""
    from vllm.distributed.stateless_coordinator import StatelessGroupCoordinator

    world = get_world_group()
    return StatelessGroupCoordinator(
        group_ranks=group_ranks,
        local_rank=world.local_rank,
        torch_distributed_backend=backend,
        use_device_communicator=use_device_communicator,
        group_name=group_name,
        host=host,
        coord_store=coord_store,
        global_rank=world.rank,
        global_world_size=world.world_size,
        use_all2all=use_all2all,
    )


def _replace_active_groups(
    *,
    world: GroupCoordinator | None,
    dp: GroupCoordinator | None,
    ep: GroupCoordinator | None,
    eplb: GroupCoordinator | None,
    node_count: int | None,
) -> tuple[GroupCoordinator | None, ...]:
    """Replace the active groups and return the groups they replaced.

    The caller must destroy the returned DP, EP, WORLD, and EPLB groups
    collectively and in that order. Pass all-``None`` to remove the active
    groups without replacement.
    """
    global _WORLD, _DP, _EP, _EPLB, _NODE_COUNT
    old_groups = _DP, _EP, _WORLD, _EPLB
    _WORLD = world
    _DP = dp
    _EP = ep
    _EPLB = eplb
    _NODE_COUNT = node_count
    return old_groups


_TP: GroupCoordinator | None = None


def get_tp_group() -> GroupCoordinator:
    assert _TP is not None, "tensor model parallel group is not initialized"
    return _TP


_ETP: GroupCoordinator | None = None


def get_etp_group() -> GroupCoordinator:
    """Return the Engram Tensor Parallel (ETP) group that shards one embedding table."""
    assert _ETP is not None, "Engram tensor-parallel group is not initialized"
    return _ETP


_ENGRAM_DP: GroupCoordinator | None = None


def get_engram_dp_group() -> GroupCoordinator | None:
    """Return the DP replicas that share one engram embedding table.

    None when every replica holds a full (TP-sharded) copy, which is the case
    for models without engram layers and for replicas that span nodes.
    """
    return _ENGRAM_DP


def get_engram_dp_size() -> int:
    """Number of DP replicas one engram embedding table is sharded over."""
    return _ENGRAM_DP.world_size if _ENGRAM_DP is not None else 1


_DCP: GroupCoordinator | None = None


def get_dcp_group() -> GroupCoordinator:
    assert _DCP is not None, "decode context model parallel group is not initialized"
    return _DCP


_PP: GroupCoordinator | None = None


def get_pp_group() -> GroupCoordinator:
    assert _PP is not None, "pipeline model parallel group is not initialized"
    return _PP


_DP: GroupCoordinator | None = None


def get_dp_group() -> GroupCoordinator:
    assert _DP is not None, "data parallel group is not initialized"
    return _DP


_EP: GroupCoordinator | None = None


def get_ep_group() -> GroupCoordinator:
    assert _EP is not None, (
        "expert parallel group is not initialized. "
        "EP group is only created for MoE models with num_experts > 0. "
        "This function should only be called for MoE models."
    )
    return _EP


_EPLB: GroupCoordinator | None = None


def get_eplb_group() -> GroupCoordinator:
    assert _EPLB is not None, (
        "EPLB group is not initialized. "
        "EPLB group is only created for MoE models when EPLB is enabled. "
        "Ensure parallel_config.enable_eplb is True."
    )
    return _EPLB


_PCP: GroupCoordinator | None = None


def get_pcp_group() -> GroupCoordinator:
    assert _PCP is not None, "prefill context parallel group is not initialized"
    return _PCP


@contextmanager
def graph_capture(
    device: torch.device,
    graph_capture_context: GraphCaptureContext | None = None,
):
    """
    `graph_capture` is a context manager which should surround the code that
    is capturing the CUDA graph. Its main purpose is to ensure that some
    operations will be run after the graph is captured, before the graph
    is replayed. It returns a `GraphCaptureContext` object which contains the
    necessary data for the graph capture. Currently, it only contains the
    stream that the graph capture is running on. This stream is set to the
    current CUDA stream when the context manager is entered and reset to the
    default stream when the context manager is exited. This is to ensure that
    the graph capture is running on a separate stream from the default stream,
    in order to explicitly distinguish the kernels to capture
    from other kernels possibly launched on background in the default stream.

    A caller may pass an explicit ``graph_capture_context`` to control the
    stream used (e.g. to capture on the default stream).
    """
    context = graph_capture_context or GraphCaptureContext(
        torch.cuda.Stream(device=device)
    )
    with (
        get_tp_group().graph_capture(context),
        get_pp_group().graph_capture(context),
        get_dp_group().graph_capture(context),
    ):
        yield context


logger = init_logger(__name__)

_ENABLE_CUSTOM_ALL_REDUCE = True


def set_custom_all_reduce(enable: bool):
    global _ENABLE_CUSTOM_ALL_REDUCE
    _ENABLE_CUSTOM_ALL_REDUCE = enable


def _init_process_group_for_split_group(
    *,
    backend: str,
    distributed_init_method: str,
    store: Store | None,
    world_size: int,
    rank: int,
    local_rank: int,
    timeout: timedelta | None,
) -> None:
    """Initialize the default PG with both CPU (gloo) and device (e.g. nccl)
    backends and an eager ``device_id`` binding so that subgroups can be
    created via ``split_group`` (which requires the parent communicator to
    be eagerly initialized). Falls back to ``gloo`` on CPU-only systems.
    """
    # 为 split_group 模式初始化默认的全局父进程组，由 init_distributed_environment 在开启 VLLM_DISTRIBUTED_USE_SPLIT_GROUP 时调用。
    # 与常规懒加载初始化相比，它多做两件事：一是同时挂载 "cpu:gloo,cuda:nccl" 双后端，使后续能从同一个父组切分出 CPU 组和 GPU 组；
    # 二是显式绑定当前进程的本地 GPU device_id，触发底层父 NCCL 通信器在 init_process_group 内立即完成建立（ncclCommSplit 不支持从尚未初始化的父通信器切分）。
    if torch.accelerator.is_available() and backend != "gloo":
        init_backend = "cpu:gloo,cuda:nccl"
        from vllm.platforms import current_platform

        visible_device_index = current_platform.logical_device_id_to_visible_device_id(
            local_rank
        )
        device_id: torch.device | None = torch.device(f"cuda:{visible_device_index}")
    else:
        init_backend = "gloo"
        device_id = None
    torch.distributed.init_process_group(
        backend=init_backend,
        init_method=distributed_init_method if store is None else None,
        store=store,
        world_size=world_size,
        rank=rank,
        timeout=timeout,
        device_id=device_id,
    )


def _validate_default_pg_for_split_group() -> None:
    """When an external launcher (e.g. ``torchrun``) initialized the default
    PG, ``GroupCoordinator`` cannot patch in additional backends or change
    the eager-init behavior — ``split_group`` only selects subsets of an
    existing parent. Validate that the parent has both ``device_id`` and a
    CPU (gloo) backend, and emit a descriptive error pointing at the exact
    init call to update otherwise.
    """
    # 校验默认全局进程组是否满足 _create_subgroups_split_group 的前置条件，由 init_distributed_environment 调用。
    # 当用户通过外部启动器或外层训练框架提前调用了 init_process_group 时，vLLM 不会重复初始化默认组，也无法向已存在的组事后补加后端；
    # 因此这里显式检查默认组是否已绑定 bound_device_id 且注册了 CPU 后端，若不满足则立即抛出带修复指引的错误。
    default_pg = torch.distributed.distributed_c10d._get_default_group()
    assert default_pg.bound_device_id is not None, (
        "External launcher initialized the default process group "
        "without device_id. vLLM requires the default PG to be device-"
        "bound for split_group. Pass device_id=torch.device(f'cuda:"
        "{local_rank}') to torch.distributed.init_process_group()."
    )
    try:
        default_pg._get_backend(torch.device("cpu"))
    except RuntimeError as e:
        raise RuntimeError(
            "External launcher initialized the default process group "
            "without a CPU (gloo) backend. vLLM requires both CPU and "
            "device backends. Pass backend='cpu:gloo,cuda:nccl' to "
            "torch.distributed.init_process_group()."
        ) from e


def _init_elastic_ep_world(
    config, local_rank: int, backend: str, rank: int, world_size: int
) -> None:
    from vllm.distributed.stateless_coordinator import StatelessGroupCoordinator

    global _WORLD, _NODE_COUNT
    assert _WORLD is None, "world group already initialized"
    parallel_config = config.parallel_config
    global_rank = parallel_config.data_parallel_rank * world_size + rank
    global_world_size = parallel_config.world_size_across_dp
    all_ranks = list(range(global_world_size))
    group_ranks = [all_ranks[i : i + 1] for i in range(global_world_size)]
    if global_rank in all_ranks:
        group_ranks = [all_ranks]
    coord_store = get_cached_tcp_store_client(
        parallel_config.data_parallel_master_ip, parallel_config._coord_store_port
    )
    world = StatelessGroupCoordinator(
        group_ranks=group_ranks,
        local_rank=local_rank,
        torch_distributed_backend=backend,
        use_device_communicator=False,
        group_name="world",
        host=parallel_config.data_parallel_master_ip,
        coord_store=coord_store,
        global_rank=global_rank,
        global_world_size=global_world_size,
    )
    assert parallel_config.nnodes_within_dp == 1, (
        "Elastic EP is not supported with multi-node TP/PP"
    )
    _NODE_COUNT = _node_count(world.tcp_store_group)
    _WORLD = world


def init_distributed_environment(
    world_size: int = -1,
    rank: int = -1,
    distributed_init_method: str = "env://",
    local_rank: int = -1,
    backend: str = "nccl",
    timeout: timedelta | None = None,
):
    logger.debug(
        "world_size=%d rank=%d local_rank=%d distributed_init_method=%s backend=%s",
        world_size,
        rank,
        local_rank,
        distributed_init_method,
        backend,
    )
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    enable_elastic_ep = config is not None and config.parallel_config.enable_elastic_ep
    if (
        config is not None
        and config.parallel_config.distributed_executor_backend != "external_launcher"
        and (
            config.parallel_config.nnodes > 1
            or config.parallel_config.data_parallel_size > 1
        )
        and not enable_elastic_ep
    ):
        parallel_config = config.parallel_config
        # adjust to take into account data parallelism
        # offset the rank by the data parallel rank
        rank = parallel_config.data_parallel_rank * world_size + rank
        # adjust the world size to take into account data parallelism
        world_size = parallel_config.world_size_across_dp

        # Use appropriate IP and port based on configuration
        if parallel_config.nnodes > 1:
            ip = parallel_config.master_addr
            port = parallel_config.master_port
            distributed_init_method = get_distributed_init_method(ip, port)
        else:
            ip = parallel_config.data_parallel_master_ip
            port = parallel_config.get_next_dp_init_port()
            distributed_init_method = get_distributed_init_method(ip, port)
            logger.debug(
                "Adjusting world_size=%d rank=%d distributed_init_method=%s for DP",
                world_size,
                rank,
                distributed_init_method,
            )
    if not torch.distributed.is_initialized():
        logger.info(
            "world_size=%d rank=%d local_rank=%d distributed_init_method=%s backend=%s",
            world_size,
            rank,
            local_rank,
            distributed_init_method,
            backend,
        )
        assert distributed_init_method is not None, (
            "distributed_init_method must be provided when initializing "
            "distributed environment"
        )
        if not torch.distributed.is_backend_available(backend):
            logger.warning(
                "Distributed backend %s is not available; falling back to gloo.",
                backend,
            )
            assert torch.distributed.is_gloo_available(), (
                "Fallback Gloo backend is not available."
            )
            backend = "gloo"
        store = None
        if distributed_init_method.startswith("file://"):
            store = torch.distributed.FileStore(
                distributed_init_method.removeprefix("file://"), world_size
            )
        if envs.VLLM_DISTRIBUTED_USE_SPLIT_GROUP:
            # split_group needs local_rank early to compute device_id for
            # the eager init. local_rank is not available in torch
            # ProcessGroup, see https://github.com/pytorch/pytorch/issues/122816
            if local_rank == -1:
                local_rank = (
                    int(envs.LOCAL_RANK)
                    if distributed_init_method == "env://"
                    else rank
                )
            _init_process_group_for_split_group(
                backend=backend,
                distributed_init_method=distributed_init_method,
                store=store,
                world_size=world_size,
                rank=rank,
                local_rank=local_rank,
                timeout=timeout,
            )
        else:
            # this backend is used for WORLD
            torch.distributed.init_process_group(
                backend=backend,
                init_method=distributed_init_method if store is None else None,
                store=store,
                world_size=world_size,
                rank=rank,
                timeout=timeout,
            )
        if enable_elastic_ep:
            tp_pp_cpu_group = torch.distributed.new_group(
                backend="gloo", timeout=timeout
            )
            if _node_count(tp_pp_cpu_group) > 1:
                # NOTE(yongji): StatelessGroupCoordinator uses data_parallel_master_ip
                # to initialize all DP/EP groups, hence all ranks within TP/PP group
                # must reside on the same node
                raise RuntimeError(
                    "Elastic EP is not yet supported with multi-node TP/PP"
                )

    if envs.VLLM_DISTRIBUTED_USE_SPLIT_GROUP and torch.accelerator.is_available():
        _validate_default_pg_for_split_group()

    # set the local rank
    # local_rank is not available in torch ProcessGroup,
    # see https://github.com/pytorch/pytorch/issues/122816
    if local_rank == -1:
        # local rank not set, this usually happens in single-node
        # setting, where we can use rank as local rank
        local_rank = envs.LOCAL_RANK if distributed_init_method == "env://" else rank

    global _WORLD, _NODE_COUNT, _INNER_DP_WORLD
    if enable_elastic_ep:
        _init_elastic_ep_world(config, local_rank, backend, rank, world_size)
        return
    if _WORLD is None:
        ranks = list(range(torch.distributed.get_world_size()))
        _WORLD = init_world_group(ranks, local_rank, backend)
        if config is not None and config.parallel_config.nnodes > 1:
            _NODE_COUNT = config.parallel_config.nnodes
        else:
            _NODE_COUNT = _node_count(_WORLD.cpu_group)
        logger.debug("Detected %d nodes in the distributed environment", _NODE_COUNT)
    else:
        assert _WORLD.world_size == torch.distributed.get_world_size(), (
            "world group already initialized with a different world size"
        )
    if config is not None and config.parallel_config.nnodes_within_dp > 1:
        if parallel_config.data_parallel_size > 1:
            world_size_inner_dp = parallel_config.world_size
            group_ranks = [
                [dp_rank * world_size_inner_dp + i for i in range(world_size_inner_dp)]
                for dp_rank in range(parallel_config.data_parallel_size)
            ]
            _INNER_DP_WORLD = init_model_parallel_group(
                group_ranks,
                get_world_group().local_rank,
                backend,
                use_message_queue_broadcaster=True,
                group_name="inner_dp_world",
                use_device_communicator=False,
            )
        else:
            _INNER_DP_WORLD = _WORLD


def _elastic_join_warmup_ctx() -> AbstractContextManager[Any]:
    """Defer communicator warm-up when joining a live elastic-EP cluster on ROCm.

    The existing ranks defer their matching warm-up in create_standby_groups(),
    so a joining worker must too or the warm-up collective has no peers. Both
    sides warm up at commit.
    """
    from vllm.distributed.device_communicators.pynccl import defer_comm_warmup_on_rocm

    if envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
        return defer_comm_warmup_on_rocm()
    return nullcontext()


def _engram_dp_shard_size(
    world_size: int,
    data_parallel_size: int,
    replica_size: int,
) -> int:
    """Size of DP shards aligned with complete replicas and node boundaries."""
    node_count = get_node_count()
    replicas_per_node, remainder = divmod(world_size, node_count * replica_size)
    if remainder:
        return 1
    # Shards must divide both the DP group and each node's replica count.
    shard_size = gcd(data_parallel_size, replicas_per_node)
    if shard_size == 1 or node_count == 1:
        return shard_size
    ranks_per_node = replicas_per_node * replica_size
    for start in range(0, world_size, ranks_per_node):
        same_node = in_the_same_node_as(get_world_group().cpu_group, start)
        node_ranks = [rank for rank, local in enumerate(same_node) if local]
        if node_ranks != list(range(start, start + ranks_per_node)):
            return 1
    return shard_size


def initialize_model_parallel(
    tensor_model_parallel_size: int = 1,
    pipeline_model_parallel_size: int = 1,
    prefill_context_model_parallel_size: int = 1,
    decode_context_model_parallel_size: int | None = 1,
    backend: str | None = None,
) -> None:
    """
    Initialize model parallel groups.

    Arguments:
        tensor_model_parallel_size: number of GPUs used for tensor model
            parallelism.
        pipeline_model_parallel_size: number of GPUs used for pipeline model
            parallelism.
        backend: name of torch distributed communication backend.

    Let's say we have a total of 8 GPUs denoted by g0 ... g7 and we
    use 2 GPUs to parallelize the model tensor, and 4 GPUs to parallelize
    the model pipeline. The present function will
    create 4 tensor model-parallel groups and 2 pipeline model-parallel groups:
        4 tensor model-parallel groups:
            [g0, g1], [g2, g3], [g4, g5], [g6, g7]
        2 pipeline model-parallel groups:
            [g0, g2, g4, g6], [g1, g3, g5, g7]
    Note that for efficiency, the caller should make sure adjacent ranks
    are on the same DGX box. For example if we are using 2 DGX-1 boxes
    with a total of 16 GPUs, rank 0 to 7 belong to the first box and
    ranks 8 to 15 belong to the second box.
    """
    # Get world size and rank. Ensure some consistencies.
    assert torch.distributed.is_initialized()

    from vllm.config import get_current_vllm_config

    config = get_current_vllm_config()
    data_parallel_size = config.parallel_config.data_parallel_size
    enable_elastic_ep = config.parallel_config.enable_elastic_ep
    parallel_config = config.parallel_config
    coord_store: Store | None = None
    if enable_elastic_ep:
        coord_store = get_cached_tcp_store_client(
            parallel_config.data_parallel_master_ip,
            parallel_config._coord_store_port,
        )
        # Use stateless world group for global information
        world_size = get_world_group().world_size
        rank = get_world_group().rank
        backend = backend or "nccl"
        tp_pp_pcp_size = (
            tensor_model_parallel_size
            * pipeline_model_parallel_size
            * prefill_context_model_parallel_size
        )
        local_all_ranks = torch.arange(tp_pp_pcp_size).reshape(
            pipeline_model_parallel_size,
            prefill_context_model_parallel_size,
            tensor_model_parallel_size,
        )
    else:
        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        backend = backend or torch.distributed.get_backend(
            get_world_group().device_group
        )

    # the layout order is: ExternalDP x DP x PP x PCP x TP
    # ExternalDP is the data parallel group that is not part of the model,
    # every dp rank can generate independently (in verl integration).
    # DP is the data parallel group that is part of the model,
    # all the ranks in the same DP group should generate simultaneously,
    # i.e. the `generate` call in the same DP group should be called together,
    # otherwise it will cause deadlock.
    # to get group_ranks for each dimension, transpose that dimension to the
    # last dimension, then reshape to 2D, then unbind the last dimension
    all_ranks = torch.arange(world_size).reshape(
        -1,
        data_parallel_size,
        pipeline_model_parallel_size,
        prefill_context_model_parallel_size,
        tensor_model_parallel_size,
    )  # noqa

    # Build the tensor model-parallel groups.
    global _TP
    assert _TP is None, "tensor model parallel group is already initialized"
    group_ranks = all_ranks.view(-1, tensor_model_parallel_size).unbind(0)
    group_ranks = [x.tolist() for x in group_ranks]
    if enable_elastic_ep:
        group_ranks = local_all_ranks.view(-1, tensor_model_parallel_size).unbind(0)
        group_ranks = [x.tolist() for x in group_ranks]
    # message queue broadcaster is only used in tensor model parallel group
    _TP = init_model_parallel_group(
        group_ranks,
        get_world_group().local_rank,
        backend,
        use_message_queue_broadcaster=True,
        group_name="tp",
    )

    global _ETP
    assert _ETP is None, "Engram tensor-parallel group is already initialized"
    engram_tensor_parallel_size = (
        config.engram_config.get_parallel_size(parallel_config)
        if config.engram_config is not None
        else tensor_model_parallel_size
    )
    if engram_tensor_parallel_size == tensor_model_parallel_size:
        _ETP = _TP
    else:
        group_ranks = (
            all_ranks.permute(0, 2, 3, 1, 4)
            .reshape(-1, engram_tensor_parallel_size)
            .unbind(0)
        )
        _ETP = init_model_parallel_group(
            [ranks.tolist() for ranks in group_ranks],
            get_world_group().local_rank,
            backend,
            group_name="etp",
        )

    # Build the node-local DP group used to shard or share an Engram table.
    global _ENGRAM_DP
    assert _ENGRAM_DP is None, "engram data parallel group is already initialized"
    engram_dp_size = 1
    engram_config = config.engram_config
    if (
        engram_config is not None
        and config.model_config is not None
        and config.model_config.architecture == "DeepseekV41ForCausalLM"
        and not enable_elastic_ep
    ):
        engram_dp_size = _engram_dp_shard_size(
            world_size,
            data_parallel_size,
            tensor_model_parallel_size
            * pipeline_model_parallel_size
            * prefill_context_model_parallel_size,
        )
    if engram_dp_size > 1:
        group_ranks = (
            all_ranks.permute(0, 2, 3, 4, 1).reshape(-1, engram_dp_size).unbind(0)
        )
        _ENGRAM_DP = init_model_parallel_group(
            [x.tolist() for x in group_ranks],
            get_world_group().local_rank,
            backend,
            group_name="edp",
        )
        logger.info_once(
            "Engram node-local DP group size: %d (TP=%d)",
            engram_dp_size,
            tensor_model_parallel_size,
        )

    # Build the DCP model-parallel groups.
    global _DCP
    assert _DCP is None, "decode context model parallel group is already initialized"
    dcp_size = decode_context_model_parallel_size or 1
    dcp_ranks = local_all_ranks if enable_elastic_ep else all_ranks
    if dcp_size > 1:
        # DCP spans PCP first, then TP for full TP x PCP groups.
        dcp_ranks = dcp_ranks.transpose(-1, -2)
    group_ranks = dcp_ranks.reshape(-1, dcp_size).unbind(0)
    group_ranks = [x.tolist() for x in group_ranks]
    _DCP = init_model_parallel_group(
        group_ranks,
        get_world_group().local_rank,
        backend,
        use_message_queue_broadcaster=True,
        group_name="dcp",
    )

    global _PCP
    assert _PCP is None, "prefill context parallel group is already initialized"
    group_ranks = (
        all_ranks.transpose(3, 4)
        .reshape(-1, prefill_context_model_parallel_size)
        .unbind(0)
    )
    group_ranks = [x.tolist() for x in group_ranks]
    if enable_elastic_ep:
        group_ranks = (
            local_all_ranks.transpose(1, 2)
            .reshape(-1, prefill_context_model_parallel_size)
            .unbind(0)
        )
        group_ranks = [x.tolist() for x in group_ranks]
    _PCP = init_model_parallel_group(
        group_ranks, get_world_group().local_rank, backend, group_name="pcp"
    )

    # Build the pipeline model-parallel groups.
    global _PP
    assert _PP is None, "pipeline model parallel group is already initialized"
    group_ranks = (
        all_ranks.transpose(2, 4).reshape(-1, pipeline_model_parallel_size).unbind(0)
    )
    group_ranks = [x.tolist() for x in group_ranks]
    if enable_elastic_ep:
        group_ranks = (
            local_all_ranks.transpose(0, 2)
            .reshape(-1, pipeline_model_parallel_size)
            .unbind(0)
        )
        group_ranks = [x.tolist() for x in group_ranks]
    _PP = init_model_parallel_group(
        group_ranks, get_world_group().local_rank, backend, group_name="pp"
    )

    global _DP
    assert _DP is None, "data parallel group is already initialized"
    group_ranks = all_ranks.transpose(1, 4).reshape(-1, data_parallel_size).unbind(0)
    group_ranks = [x.tolist() for x in group_ranks]
    if enable_elastic_ep:
        with _elastic_join_warmup_ctx():
            _DP = _init_stateless_group(
                group_ranks,
                "dp",
                parallel_config.data_parallel_master_ip,
                backend,
                coord_store=coord_store,
            )
    else:
        _DP = init_model_parallel_group(
            group_ranks, get_world_group().local_rank, backend, group_name="dp"
        )

    global _EP
    assert _EP is None, "expert parallel group is already initialized"
    # Don't create EP group for dense models.
    if config.model_config is None or config.model_config.is_moe:
        group_ranks = (
            all_ranks.transpose(1, 2)
            .reshape(
                -1,
                data_parallel_size
                * prefill_context_model_parallel_size
                * tensor_model_parallel_size,
            )
            .unbind(0)
        )
        group_ranks = [x.tolist() for x in group_ranks]
        use_all2all = parallel_config.use_all2all
        if enable_elastic_ep:
            with _elastic_join_warmup_ctx():
                _EP = _init_stateless_group(
                    group_ranks,
                    "ep",
                    parallel_config.data_parallel_master_ip,
                    backend,
                    coord_store=coord_store,
                    use_all2all=use_all2all,
                )
        else:
            _EP = init_model_parallel_group(
                group_ranks,
                get_world_group().local_rank,
                backend,
                group_name="ep",
                use_all2all=use_all2all,
            )

        # Create EPLB group with the same ranks as EP if EPLB is enabled.
        # This is a separate process group to isolate EPLB communications
        # from MoE forward pass collectives and prevent deadlocks when
        # using torch.distributed in execution with torch.distributed in EPLB.
        global _EPLB
        assert _EPLB is None, "EPLB group is already initialized"
        if config.parallel_config.enable_eplb:
            if enable_elastic_ep:
                with _elastic_join_warmup_ctx():
                    _EPLB = _init_stateless_group(
                        group_ranks,
                        "eplb",
                        parallel_config.data_parallel_master_ip,
                        backend,
                        coord_store=coord_store,
                    )
            else:
                _EPLB = init_model_parallel_group(
                    group_ranks,
                    get_world_group().local_rank,
                    backend,
                    group_name="eplb",
                )
    # If no EP group needed, _EP remains None
    # If no EPLB group needed, _EPLB remains None

    logger.info_once(
        "rank %s in world size %s is assigned as "
        "DP rank %s, PP rank %s, PCP rank %s, "
        "TP rank %s, ETP rank %s, EP rank %s, EPLB rank %s",
        rank,
        world_size,
        _DP.rank_in_group,
        _PP.rank_in_group,
        _PCP.rank_in_group,
        _TP.rank_in_group,
        _ETP.rank_in_group,
        _EP.rank_in_group if _EP is not None else "N/A",
        _EPLB.rank_in_group if _EPLB is not None else "N/A",
    )


def ensure_model_parallel_initialized(
    tensor_model_parallel_size: int,
    pipeline_model_parallel_size: int,
    prefill_context_model_parallel_size: int = 1,
    decode_context_model_parallel_size: int | None = 1,
    backend: str | None = None,
) -> None:
    """Helper to initialize model parallel groups if they are not initialized,
    or ensure tensor-parallel and pipeline-parallel sizes are equal to expected
    values if the model parallel groups are initialized.
    """
    world_group = get_world_group()
    if hasattr(world_group, "backend"):
        backend = backend or world_group.backend
    else:
        backend = backend or torch.distributed.get_backend(world_group.device_group)
    if not model_parallel_is_initialized():
        initialize_model_parallel(
            tensor_model_parallel_size,
            pipeline_model_parallel_size,
            prefill_context_model_parallel_size,
            decode_context_model_parallel_size,
            backend,
        )
        return

    assert get_tensor_model_parallel_world_size() == tensor_model_parallel_size, (
        "tensor parallel group already initialized, but of unexpected size. "
        f"got: {get_tensor_model_parallel_world_size()=} vs. "
        f"wanted: {tensor_model_parallel_size=}"
    )
    pp_world_size = get_pp_group().world_size
    assert pp_world_size == pipeline_model_parallel_size, (
        "pipeline parallel group already initialized, but of unexpected size. "
        f"got: {pp_world_size=} vs. "
        f"wanted: {pipeline_model_parallel_size=}"
    )
    pcp_world_size = get_pcp_group().world_size
    assert pcp_world_size == prefill_context_model_parallel_size, (
        "prefill context parallel group already initialized, but of unexpected size: "
        f"{pcp_world_size=} vs. "
        f"{prefill_context_model_parallel_size=}"
    )
    dcp_world_size = get_dcp_group().world_size
    dcp_model_parallel_size = decode_context_model_parallel_size or 1
    assert dcp_world_size == dcp_model_parallel_size, (
        "decode context parallel group already initialized, but of unexpected size: "
        f"{dcp_world_size=} vs. "
        f"{dcp_model_parallel_size=}"
    )


def checkpoint_prepare_distributed_state() -> None:
    """Prepare every device communicator for a process checkpoint."""
    # 在对 Worker 进程执行进程级快照（如 CRIU / cuda-checkpoint）前，通知所有存活组的设备通信器释放无法被快照冻结的跨卡映射句柄。
    # 由 GPUWorker.checkpoint_prepare() 调用；前后两次 synchronize() 确保卸载跨进程显存前所有在途通信已排空，卸载后设备状态已落定。
    torch.accelerator.synchronize()
    _apply_to_device_comms(lambda comm: comm.checkpoint_prepare())
    torch.accelerator.synchronize()


def checkpoint_restore_distributed_state() -> None:
    """Restore every device communicator after a process checkpoint."""
    # 从进程级快照恢复运行后，遍历所有存活组的设备通信器重新建立跨进程显存共享映射，由 GPUWorker.checkpoint_restore() 调用。
    torch.accelerator.synchronize()
    _apply_to_device_comms(lambda comm: comm.checkpoint_restore())
    torch.accelerator.synchronize()


def model_parallel_is_initialized():
    """Check if tensor and pipeline parallel groups are initialized."""
    return _TP is not None and _PP is not None


def get_tensor_model_parallel_world_size() -> int:
    """Return world size for the tensor model parallel group."""
    return get_tp_group().world_size


def get_tensor_model_parallel_rank() -> int:
    """Return my rank for the tensor model parallel group."""
    return get_tp_group().rank_in_group


def get_node_count() -> int:
    """Return the total number of nodes in the distributed environment."""
    assert _NODE_COUNT is not None, "distributed environment is not initialized"
    return _NODE_COUNT


def destroy_model_parallel():
    """Set the groups to none and destroy them."""
    global _TP, _ETP

    if _ETP and _ETP is not _TP:
        _ETP.destroy()
    _ETP = None

    if _TP:
        _TP.destroy()
    _TP = None

    global _ENGRAM_DP
    if _ENGRAM_DP:
        _ENGRAM_DP.destroy()
    _ENGRAM_DP = None

    global _DCP
    if _DCP:
        _DCP.destroy()
    _DCP = None

    global _PCP
    if _PCP:
        _PCP.destroy()
    _PCP = None

    global _PP
    if _PP:
        _PP.destroy()
    _PP = None

    global _DP
    if _DP:
        _DP.destroy()
    _DP = None

    global _EP
    if _EP:
        _EP.destroy()
    _EP = None

    global _EPLB
    if _EPLB:
        _EPLB.destroy()
    _EPLB = None


def destroy_distributed_environment():
    global _WORLD, _NODE_COUNT
    if _WORLD:
        _WORLD.destroy()
    _WORLD = None
    _NODE_COUNT = None
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def cleanup_dist_env_and_memory(shutdown_ray: bool = False):
    logger.debug(
        "[shutdown] Distributed: cleanup start shutdown_ray=%s",
        shutdown_ray,
    )
    # Reset environment variable cache
    envs.disable_envs_cache()

    # Reset rocm_aiter_ops class variables to match current os.environ.
    # These are class-level attributes that persist across tests and are
    # NOT restored by monkeypatch (which only restores os.environ).
    from vllm.platforms import current_platform

    if current_platform.is_rocm():
        from vllm._aiter_ops import rocm_aiter_ops

        rocm_aiter_ops.refresh_env_variables()

    # Ensure all objects are not frozen before cleanup
    gc.unfreeze()

    destroy_model_parallel()
    destroy_distributed_environment()
    if shutdown_ray:
        import ray  # Lazy import Ray

        ray.shutdown()
    gc.collect()
    from vllm.platforms import current_platform

    if not current_platform.is_cpu():
        from vllm.triton_utils import HAS_TRITON

        if HAS_TRITON:
            from vllm.v1.sample.ops.topk_topp_triton import reset_buffer_cache

            reset_buffer_cache()
        torch.accelerator.empty_cache()
        try:
            torch.accelerator.empty_host_cache()
        except AttributeError:
            logger.warning(
                "torch.accelerator.empty_host_cache() only available in Pytorch >=2.9"
            )

    logger.debug_once("[shutdown] Distributed: cleanup complete")


def in_the_same_node_as(
    pg: ProcessGroup | StatelessProcessGroup, source_rank: int = 0
) -> list[bool]:
    """
    This is a collective operation that returns if each rank is in the same node
    as the source rank. It tests if processes are attached to the same
    memory system (shared access to shared memory).
    """
    if isinstance(pg, ProcessGroup):
        assert torch.distributed.get_backend(pg) != torch.distributed.Backend.NCCL, (
            "in_the_same_node_as should be tested with a non-NCCL group."
        )
        # local rank inside the group
        rank = torch.distributed.get_rank(group=pg)
        world_size = torch.distributed.get_world_size(group=pg)

        # global ranks of the processes in the group
        ranks = torch.distributed.get_process_group_ranks(pg)
    else:
        rank = pg.rank
        world_size = pg.world_size
        ranks = list(range(world_size))

    # local tensor in each process to store the result
    is_in_the_same_node = torch.tensor(
        [0] * world_size, dtype=torch.int32, device="cpu"
    )

    magic_message = b"magic_message"
    shm = None

    try:
        with contextlib.suppress(OSError):
            if rank == source_rank:
                # create a shared memory segment
                shm = shared_memory.SharedMemory(create=True, size=128)
                assert shm.buf is not None, "Buffer was not created"
                shm.buf[: len(magic_message)] = magic_message
                if isinstance(pg, ProcessGroup):
                    torch.distributed.broadcast_object_list(
                        [shm.name], src=ranks[source_rank], group=pg
                    )
                else:
                    pg.broadcast_obj(shm.name, src=source_rank)
                is_in_the_same_node[rank] = 1
            else:
                # try to open the shared memory segment
                if isinstance(pg, ProcessGroup):
                    recv = [None]
                    torch.distributed.broadcast_object_list(
                        recv, src=ranks[source_rank], group=pg
                    )
                    name = recv[0]
                else:
                    name = pg.broadcast_obj(None, src=source_rank)
                # fix to https://stackoverflow.com/q/62748654/9191338
                # Python incorrectly tracks shared memory even if it is not
                # created by the process. The following patch is a workaround.
                with patch(
                    "multiprocessing.resource_tracker.register",
                    lambda *args, **kwargs: None,
                ):
                    shm = shared_memory.SharedMemory(name=name)
                assert shm.buf is not None, "Buffer was not opened"
                if shm.buf[: len(magic_message)] == magic_message:
                    is_in_the_same_node[rank] = 1
    except Exception as e:
        logger.error("Error ignored in is_in_the_same_node: %s", e)
    finally:
        if shm:
            shm.close()

    if isinstance(pg, ProcessGroup):
        torch.distributed.barrier(group=pg)
    else:
        pg.barrier()

    # clean up the shared memory segment
    with contextlib.suppress(OSError):
        if rank == source_rank and shm:
            shm.unlink()

    if isinstance(pg, ProcessGroup):
        torch.distributed.all_reduce(is_in_the_same_node, group=pg)
        aggregated_data = is_in_the_same_node
    else:
        aggregated_data = torch.zeros_like(is_in_the_same_node)
        for i in range(world_size):
            rank_data = pg.broadcast_obj(is_in_the_same_node, src=i)
            aggregated_data += rank_data

    return [x == 1 for x in aggregated_data.tolist()]


def is_global_first_rank() -> bool:
    """
    Check if the current process is the first rank globally across all
    parallelism strategies (PP, TP, DP, EP, etc.).

    Unlike group-specific checks like `get_tensor_model_parallel_rank() == 0`
    or `get_pp_group().is_first_rank`, this function checks the global rank
    across all parallelism dimensions.

    Returns:
        bool: True if this is the global first rank (rank 0), False otherwise.
              Returns True if distributed is not initialized (single process).
    """
    try:
        # If world group is available, use it for the most accurate check
        global _WORLD
        if _WORLD is not None:
            return _WORLD.is_first_rank

        # If torch distributed is not initialized, assume single process
        if not torch.distributed.is_initialized():
            return True

        # Fallback to torch's global rank
        return torch.distributed.get_rank() == 0

    except Exception:
        # If anything goes wrong, assume this is the first rank
        return True


def is_local_first_rank() -> bool:
    """
    Check if the current process is the first local rank (rank 0 on its node).
    """
    try:
        # prefer the initialized world group if available
        global _WORLD
        if _WORLD is not None:
            return _WORLD.local_rank == 0

        if not torch.distributed.is_initialized():
            return True

        # fallback to environment-provided local rank if available
        # note: envs.LOCAL_RANK is set when using env:// launchers (e.g., torchrun)
        try:
            return int(envs.LOCAL_RANK) == 0  # type: ignore[arg-type]
        except Exception:
            return torch.distributed.get_rank() == 0
    except Exception:
        return True


def _node_count(pg: ProcessGroup | StatelessProcessGroup) -> int:
    """
    Returns the total number of nodes in the process group.

    Args:
        pg: The process group to analyze

    Returns:
        int: The total number of nodes
    """
    if isinstance(pg, ProcessGroup):
        world_size = torch.distributed.get_world_size(group=pg)
    else:
        world_size = pg.world_size

    if world_size == 1:
        return 1

    # Build node assignment map
    node_assignment = [0] * world_size  # rank -> node_id
    next_node_id = 0

    for current_rank in range(world_size):
        if node_assignment[current_rank] != 0:
            continue  # Already assigned to a node

        # Assign current rank to a new node
        next_node_id += 1
        node_assignment[current_rank] = next_node_id

        # Find all ranks on the same node as current_rank
        same_node_flags = in_the_same_node_as(pg, current_rank)
        for other_rank, is_same_node in enumerate(same_node_flags):
            if is_same_node and node_assignment[other_rank] == 0:
                node_assignment[other_rank] = next_node_id

    return next_node_id
