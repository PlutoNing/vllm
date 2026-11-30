# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch
import torch.distributed

from .parallel_state import get_tp_group

""" 张量并行通信接口层，它本身不负责计算 QKV，也不直接执行 GPU 通信，而是给上层模型提供统一的通信 API。

① 模型计算层
Qwen2 / Llama / RowParallelLinear / ColumnParallelLinear
计算过程中发现需要跨 GPU 交换数据


② TP 通信 API 层
tensor_model_parallel_all_reduce / all_gather 等

③ GroupCoordinator
get_tp_group() 获取 TP 进程组，选择通信实现

④ DeviceCommunicator / CudaCommunicator
执行或转发具体集合通信操作

⑤ 底层通信后端
NCCL / RCCL / Gloo / 自定义 AllReduce 等"""


""" all_reduce	两张 GPU 的张量逐元素求和	两张 GPU 都得到完整求和结果 """
def tensor_model_parallel_all_reduce(input_: torch.Tensor) -> torch.Tensor:
    """All-reduce the input tensor across model parallel group."""
    # [CUDA-COMM-DEEPDIVE: STEP14-CALLER-TO-GROUP-COORDINATOR-ROUTING]（模型层顶层门面入口）
    # 明确结论：全仓库几乎所有模型层（`VocabParallelEmbedding`、`RowParallelLinear`、`FusedMoE` 等）
    # 做 TP 张量并行归约时，
    # 都不直接碰 `CudaCommunicator`，而是统一调这 4 个顶层函数，转发给全局 `_TP` (`GroupCoordinator`)：
    # 完整调用链：`RowParallelLinear.forward` -> `tensor_model_parallel_all_reduce(input_)`
    # -> `get_tp_group().all_reduce(input_)` -> 若开启 `torch.compile` 走 `torch.ops.vllm.all_reduce
    # (input_, "tp:0")`
    # -> `GroupCoordinator._all_reduce_out_place(input_)` -> `CudaCommunicator.all_reduce(input_)`
    # （见 `STEP15`）。
    return get_tp_group().all_reduce(input_)


""" all_gather	拼接两张 GPU 的张量	两张 GPU 都得到拼接结果 """
def tensor_model_parallel_all_gather(
    input_: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """All-gather the input tensor across model parallel group."""
    # 典型 Caller：
    # `ColumnParallelLinear(gather_output=True)`、`LogitsProcessor` 拼全词表 Logits（`dim=-1`）、
    # 以及多层 Sequence Parallelism 恢复完整 token 序列（`dim=0`） -> 最终路由至 `CudaCommunicator.all_gather(input_, dim)`（见 `STEP19`）。
    return get_tp_group().all_gather(input_, dim)


""" reduce_scatter	先求和，再把结果切开分发	每张 GPU 只得到一部分 """
def tensor_model_parallel_reduce_scatter(
    input_: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """Reduce-Scatter the input tensor across model parallel group."""
    # 典型 Caller：Sequence Parallelism 切分残差与激活值（`dim=0`） -> 最终路由至 `CudaCommunicator.reduce_scatter(input_, dim)`（见 `STEP20`）。
    return get_tp_group().reduce_scatter(input_, dim)


""" gather	收集张量到指定 GPU	只有目标 GPU 得到完整结果 """
def tensor_model_parallel_gather(
    input_: torch.Tensor, dst: int = 0, dim: int = -1
) -> torch.Tensor | None:
    """Gather the input tensor across model parallel group."""
    # 注意：`CudaCommunicator` **没有重写** `gather` 方法！因此该调用穿过 `GroupCoordinator.gather` 后，
    # 直接落到父类 `DeviceCommunicatorBase.gather` 执行 `torch.distributed.gather(..., group=self.device_group)`（见 `STEP05`）。
    return get_tp_group().gather(input_, dst, dim)


""" broadcast_tensor_dict	从一个 rank 广播字典及其中张量	其他 rank 获得广播数据 """
def broadcast_tensor_dict(
    tensor_dict: dict[Any, torch.Tensor | Any] | None = None, src: int = 0
):
    if not torch.distributed.is_initialized():
        return tensor_dict
    return get_tp_group().broadcast_tensor_dict(tensor_dict, src)

"""
硬件环境	可能的通信实现
NVIDIA 多 GPU	NCCL、自定义 CUDA AllReduce
AMD 多 GPU	RCCL、ROCm 自定义通信实现
CPU 多进程	Gloo 等 PyTorch 分布式通信后端
单 GPU，TP=1	通常无需实际跨设备通信

你提到的 CPU 共享内存也是一种可能的实现方式，但不能简单理解为 CPU 后端一定直接通过共享内存传递张量。

另外，即使两张 GPU 在同一台机器上，GPU 间通信也不一定经过 CPU 内存。具体可能使用 PCIe P2P、NVLink，或者在不支持直接访问时经过 Host Memory 中转。

这些由底层通信库、硬件拓扑和运行时配置决定。 """
