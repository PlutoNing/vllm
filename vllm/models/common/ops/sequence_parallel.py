# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_reduce_scatter,
)


def _custom_collective(name: str, x: torch.Tensor) -> torch.Tensor | None:
    # [CUDA-COMM-DEEPDIVE: STEP18-CUSTOM-AG-RS-EXTENSION-AND-LAMPORT-MULTIMEM]（上游 Caller 入口）
    # 明确结论：这里是 `CudaCommunicator` 两个独有扩展接口 `custom_all_gather` 与 `custom_reduce_scatter` 在模型层的直接调用方！
    # 为什么不用基类接口而要用 `getattr(device_communicator, name, None)` 动态探测？
    # 因为父类 `DeviceCommunicatorBase`、兄弟类 `CpuCommunicator` / `XpuCommunicator` 根本没有定义这两个方法（返回 `None`），
    # 只有 `CudaCommunicator` 额外扩展了它们！若硬件拓扑/张量尺寸满足 `CustomAllreduce` 门禁（单机 NVLink IPC 直读或跨机 Blackwell MNNVL Lamport 多播），
    # 直接返回自定义算子输出的张量；若返回 `None`（不满足对齐/大小限制或非 CUDA 平台），下方 `sp_all_gather` / `sp_reduce_scatter`
    # 立即无缝回退到通用标准路径 `tensor_model_parallel_all_gather(x, 0)` / `tensor_model_parallel_reduce_scatter(x, 0)`！
    device_communicator = get_tp_group().device_communicator
    if device_communicator is None:
        return None
    collective = getattr(device_communicator, name, None)
    return None if collective is None else collective(x)


def sp_all_gather(x: torch.Tensor) -> torch.Tensor:
    output = _custom_collective("custom_all_gather", x)
    if output is not None:
        return output
    return tensor_model_parallel_all_gather(x, 0)


def sp_reduce_scatter(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2
    tp_size = get_tensor_model_parallel_world_size()
    sp_pad = (-x.shape[0]) % tp_size
    if sp_pad > 0:
        x = torch.nn.functional.pad(x, (0, 0, 0, sp_pad))
    output = _custom_collective("custom_reduce_scatter", x)
    if output is not None:
        return output
    return tensor_model_parallel_reduce_scatter(x, 0)


def sp_shard(x: torch.Tensor) -> torch.Tensor:
    tp_size = get_tensor_model_parallel_world_size()
    tp_rank = get_tensor_model_parallel_rank()
    sp_pad = (-x.shape[0]) % tp_size
    if sp_pad > 0:
        pad = (0, 0) * (x.ndim - 1) + (0, sp_pad)
        x = torch.nn.functional.pad(x, pad)
    chunk = x.shape[0] // tp_size
    return x[tp_rank * chunk : (tp_rank + 1) * chunk]


def sp_padding_mask(
    is_padding: torch.Tensor | None,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    num_tokens = hidden_states.shape[0]
    if is_padding is None:
        is_padding = hidden_states.new_zeros(num_tokens, dtype=torch.bool)
    assert is_padding.shape[0] == num_tokens

    tp_size = get_tensor_model_parallel_world_size()
    sp_pad = (-num_tokens) % tp_size
    if sp_pad > 0:
        is_padding = torch.nn.functional.pad(is_padding, (0, sp_pad), value=True)
    chunk = is_padding.shape[0] // tp_size
    tp_rank = get_tensor_model_parallel_rank()
    return is_padding[tp_rank * chunk : (tp_rank + 1) * chunk]
