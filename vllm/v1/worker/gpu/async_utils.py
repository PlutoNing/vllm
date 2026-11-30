# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    LogprobsTensors,
    ModelRunnerOutput,
    PoolerOutput,
    RoutedExpertsTensors,
)
from vllm.v1.worker.gpu.sample.output import SamplerOutput, SamplingMaskTensors
from vllm.v1.worker.utils import raise_if_nan_logits

""" 
这个文件是 **GPU ModelRunner 的输出处理与性能计时工具模块**。

核心作用有两个：

1. 使用 GPU Event 统计每个推理 step 的耗时。
2. 把采样结果或 Pooling 结果从 GPU 异步搬到 CPU，避免阻塞下一轮推理。

## 所处层次

```text
Transformer 模型前向
  ↓
Logits / Hidden States
  ↓
Sampler 或 Pooler
  ↓
AsyncOutput / AsyncPoolingOutput   ← 本文件
  ├─ GPU → CPU 异步复制
  ├─ Logprobs / Token ID 整理
  ├─ NaN 检查
  └─ EP 通信故障检查
  ↓
ModelRunnerOutput
  ↓
Worker / EngineCore / Scheduler
  ↓
返回用户或进入下一轮调度
```

它不是 Attention、MoE 或采样算子，而是 **GPU 计算结果到 CPU 调度系统之间的桥梁**。

## 1. `StepTimingCollector`

负责统计一个或多个推理 step 的 GPU 时间。

它分别记录：

```text
forward_start → forward_end    模型前向耗时
drafter_start → drafter_end    投机解码 Drafter 耗时
```

使用的是：

```python
torch.cuda.Event(enable_timing=True)
```

不是 CPU 时间，因此可以更准确地统计 GPU 内核执行时间。

### 初始化与调用时机

一般由 `GPUModelRunner` 或投机解码相关运行器初始化一次：

```text
GPUModelRunner 初始化
→ 创建 StepTimingCollector
```

运行时，在需要采集性能数据时：

```python
with timing_collector.collect() as samples:
    # 执行若干推理 step
```

每个 step 前后分别调用：

```text
record_batch()
forward_start()
forward_end()
drafter_start()
drafter_end()
```

退出 `collect()` 时只做一次 GPU 同步，然后生成多个 `StepTimingSample`。

### 输入输出

输入信息：

- 是否使用完整 CUDA Graph
- 本轮 Token 数
- 请求数
- GPU Event 时间点

输出：

```text
StepTimingSample
├─ forward_ms
├─ drafter_ms
├─ num_target_tokens
├─ num_reqs
└─ full_cudagraph
```

这些数据一般用于性能分析、代价估计或投机解码策略选择。

## 2. `AsyncOutput`

这是普通生成模型的异步输出对象。

它处理：

- 采样 Token ID
- Logprobs
- Logits NaN 数量
- Sampling Mask
- Prompt Logprobs
- Token 路由到哪些 Expert 的信息
- 可选的 EP 通信故障状态

### 什么时候创建

通常每个推理 step 完成采样后创建一次：

```text
GPUModelRunner
→ 模型前向
→ Sampler 产生 SamplerOutput
→ 创建 AsyncOutput
```

创建时就立即在专门的复制流上发起 GPU 到 CPU 的传输。

### 双流执行方式

```text
主计算流 main_stream：
模型前向 → logits → sampling
                        ↓ GPU 事件依赖
复制流 copy_stream：
                  Token ID / Logprobs → CPU
```

关键逻辑：

```python
copy_stream.wait_stream(main_stream)
```

表示复制流等主流生成结果后再开始复制。这是 GPU 内部依赖，不会阻塞 CPU。

然后：

```python
self.copy_event.record(copy_stream)
```

记录复制完成事件。

此时主线程可以继续提交下一轮 GPU 计算。

### 为什么要保存 GPU Tensor 引用

异步复制尚未结束时，原始 GPU Tensor 不能被释放或复用。

因此对象保存：

```text
model_runner_output
sampler_output
num_sampled_tokens
routed_experts
```

直到复制完成。

### `get_output()` 做什么

真正需要结果时调用：

```python
self.copy_event.synchronize()
```

等待复制完成，然后：

1. 把 NumPy 数组转换为 Python 列表。
2. 删除 Padding 或未使用的采样 Token。
3. 填充 `ModelRunnerOutput`。
4. 整理 Logprobs 和 Sampling Mask。
5. 检查 Logits NaN。
6. 整理 Expert 路由记录。
7. 检查 EP 通信是否发生故障。

最终返回：

```text
ModelRunnerOutput
```

所以它是“先异步搬运，稍后按需等待并组装”。

## 3. EP 通信故障检查

如果 `check_ep_fault=True`，复制输出的同时还会调用：

```python
get_ep_all2all_manager().query_fault()
```

检查本轮 DeepEP/NixlEP 等通信是否超时。

如果检测到故障，`get_output()` 会进一步读取：

```python
query_active_mask()
```

得到各 EP Rank 的存活状态并抛出异常，交给上层容错机制处理。

## 4. `AsyncPoolingOutput`

用于 Embedding、Reward Model 或其他 Pooling 模型。

数据流：

```text
GPU Pooler Output
→ copy_stream 异步复制
→ CPU PoolerOutput
→ ModelRunnerOutput
```

它只复制已经完成的请求：

```text
finished_mask=True  → 复制结果
finished_mask=False → 返回 None
```

创建时发起异步复制，调用 `get_output()` 时等待并填充最终结果。

## 5. 辅助函数

### `async_copy_to_np()`

```python
x.to("cpu", non_blocking=True).numpy()
```

发起非阻塞 GPU 到 CPU 复制，并用 NumPy 接收结果。

### `stream()`

一个轻量级流切换上下文：

```text
进入：切到 copy_stream
退出：恢复 main_stream
```

它避免了标准流上下文中额外的设备查询开销。

## NVIDIA、ROCm 和 CPU

### NVIDIA

使用：

- CUDA Stream
- CUDA Event
- GPU Copy Engine
- NCCL/DeepEP/NIXL 故障查询

复制流可以和下一轮 CUDA 计算重叠。

### ROCm

PyTorch 在 ROCm 下仍暴露为 `torch.cuda.Stream/Event`，底层实际映射到：

- HIP Stream
- HIP Event
- SDMA 复制引擎

`blocking=True` 的 Event 可以让等待线程睡眠，减少占用 HIP 驱动锁，避免影响主线程提交下一轮 Decode。

### CPU

CPU ModelRunner 通常不使用这些类，因为：

- 没有 GPU Stream
- 不需要 D2H 复制
- 没有 CUDA/HIP Event

CPU 后端一般直接构造同步的 `ModelRunnerOutput`。

## 完整时序

```text
模型前向
→ Sampler 在主流生成 Token ID
→ 创建 AsyncOutput
→ 复制流等待主流
→ 异步将结果复制到 CPU
→ 主流继续下一轮模型计算
→ 后台输出线程调用 get_output()
→ 等待复制事件
→ 整理并返回 ModelRunnerOutput
```

一句话总结：

> 这个文件负责 GPU 推理的“收尾工作”：统计 step 耗时，并通过独立复制流把采样或 Pooling 结果异步搬到 CPU，让输出处理与下一轮 GPU 推理重叠。
"""
if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch


@dataclass(frozen=True)
class StepTimingSample:
    forward_ms: float
    drafter_ms: float
    num_target_tokens: int
    num_reqs: int
    full_cudagraph: bool


def _timing_event() -> torch.cuda.Event:
    return torch.cuda.Event(enable_timing=True)


@dataclass
class StepTimingEvents:
    forward_start: torch.cuda.Event = field(default_factory=_timing_event)
    forward_end: torch.cuda.Event = field(default_factory=_timing_event)
    drafter_start: torch.cuda.Event = field(default_factory=_timing_event)
    drafter_end: torch.cuda.Event = field(default_factory=_timing_event)


class StepTimingCollector:
    """Times the steps run inside ``collect``; record calls no-op outside it.

    Every step gets its own events, so the steps queue back-to-back and the
    block resolves them all behind one sync on the way out.
    """

    def __init__(self):
        self._collecting = False
        self._step: StepTimingEvents | None = None
        self._batch = (False, 0, 0)
        self._timed: list[tuple[StepTimingEvents, tuple[bool, int, int]]] = []

    @contextlib.contextmanager
    def collect(self) -> Iterator[list[StepTimingSample]]:
        """Time every step run in this block.

        The yielded list holds one sample per timed step once the block exits;
        it stays empty inside the block, where the timings are still on device.
        """
        samples: list[StepTimingSample] = []
        self._collecting = True
        try:
            yield samples
        finally:
            self._collecting = False
            timed, self._timed, self._step = self._timed, [], None
        if not timed:
            return
        # Same stream, issue order: once the last step is done, so are the rest.
        timed[-1][0].drafter_end.synchronize()
        samples.extend(
            StepTimingSample(
                events.forward_start.elapsed_time(events.forward_end),
                events.drafter_start.elapsed_time(events.drafter_end),
                num_target_tokens,
                num_reqs,
                full_cudagraph,
            )
            for events, (full_cudagraph, num_target_tokens, num_reqs) in timed
        )

    def record_batch(self, input_batch: "InputBatch", full_cudagraph: bool) -> None:
        """Costs from different execution modes must not share a cost curve."""
        self._batch = (full_cudagraph, input_batch.num_tokens, input_batch.num_reqs)

    def forward_start(self) -> None:
        if self._collecting:
            self._step = StepTimingEvents()
            self._step.forward_start.record()

    def forward_end(self) -> None:
        if self._step is not None:
            self._step.forward_end.record()

    def drafter_start(self) -> None:
        if self._step is not None:
            self._step.drafter_start.record()

    def drafter_end(self) -> None:
        """Ends the step: only steps that reach here have a draft cost."""
        if self._step is not None:
            self._step.drafter_end.record()
            self._timed.append((self._step, self._batch))
            self._step = None


class AsyncOutput(AsyncModelRunnerOutput):
    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        sampler_output: SamplerOutput,
        num_sampled_tokens: torch.Tensor,
        main_stream: torch.cuda.Stream,
        copy_stream: torch.cuda.Stream,
        check_ep_fault: bool = False,
        routed_experts: RoutedExpertsTensors | None = None,
    ):
        # NOTE(woosuk): We must retain references to the GPU tensors,
        # as the copy operations are performed on a different CUDA stream than
        # the one where the tensors were created.
        self.model_runner_output = model_runner_output
        self.sampler_output = sampler_output
        self.num_sampled_tokens = num_sampled_tokens
        self.routed_experts = routed_experts
        # Blocking (sleep) event to avoid busy-polling the CUDA driver lock.
        # [ROCM-TP2-QWEN2: STEP35-ASYNC-D2H-COPY-AND-GPU-POST-UPDATE]
        # 【双流解耦异步 D2H 搬运与 `blocking=True` 睡眠事件设计】
        # 看清硬件 SDMA 引擎与计算引擎的并发配合：
        #   1) `self.copy_event = torch.cuda.Event(blocking=True)`：在 ROCm 上对应 `hipEventCreateWithFlags(&ev, hipEventBlockingSync)`！
        #      对比默认忙轮询事件：后台线程 `WorkerAsyncOutputCopy` 调 `self.copy_event.synchronize()` 时若 GPU 还没拷完，
        #      线程会在内核 `/dev/kfd` 事件上睡眠让出 CPU 和 HIP 驱动锁，绝不阻塞主线程向 GPU 发射下一拍 Decode 内核！
        #   2) `copy_stream.wait_stream(main_stream)`：在 GPU 硬件队列插入流间依赖信号（不阻塞 CPU！），等主流 `gumbel_sample` 一写完，
        #      独立 SDMA 拷贝流 `output_copy_stream` 立刻将 8 字节 `sampled_token_ids` DMA 搬入主机页锁定内存（Pinned Host Memory），随后记录 `copy_event`！
        self.copy_event = torch.cuda.Event(blocking=True)
        self._has_fault: torch.Tensor | None = None

        with stream(copy_stream, main_stream):
            copy_stream.wait_stream(main_stream)

            self.sampled_token_ids = async_copy_to_np(sampler_output.sampled_token_ids)
            self.logprobs_tensors: LogprobsTensors | None = None
            if sampler_output.logprobs_tensors is not None:
                self.logprobs_tensors = (
                    sampler_output.logprobs_tensors.to_cpu_nonblocking()
                )
            self.num_nans: np.ndarray | None = None
            if sampler_output.num_nans is not None:
                self.num_nans = async_copy_to_np(sampler_output.num_nans)
            self.num_sampled_tokens_np = async_copy_to_np(num_sampled_tokens)
            self.sampling_mask_tensors: SamplingMaskTensors | None = None
            if sampler_output.sampling_mask_tensors is not None:
                self.sampling_mask_tensors = (
                    sampler_output.sampling_mask_tensors.to_cpu_nonblocking()
                )
            self.routed_experts_cpu: RoutedExpertsTensors | None = None
            if routed_experts is not None:
                self.routed_experts_cpu = routed_experts.to_cpu_nonblocking()
            self.prompt_logprobs_dict = {
                k: v.to_cpu_nonblocking() if v is not None else None
                for k, v in self.model_runner_output.prompt_logprobs_dict.items()
            }
            # 若当前 EP 后端支持容错（DeepEP LL / NixlEP），在异步拷贝流上调用 query_fault() 检查本步推理期间是否有远端节点发生 RDMA 超时，
            # 并将标量布尔结果非阻塞拷回 CPU，与采样结果 D2H 传输共用同一个 copy_event 同步。
            if check_ep_fault:
                has_fault = get_ep_all2all_manager().query_fault()
                self._has_fault = has_fault.to("cpu", non_blocking=True)
            self.copy_event.record(copy_stream)

    def get_output(self) -> ModelRunnerOutput:
        self.copy_event.synchronize()

        # NOTE(woosuk): The following code is to ensure compatibility with
        # the existing model runner.
        # Going forward, we should keep the data structures as NumPy arrays
        # rather than Python lists.
        sampled_token_ids: list[list[int]] = self.sampled_token_ids.tolist()
        num_sampled_tokens: list[int] = self.num_sampled_tokens_np.tolist()
        for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
            del token_ids[num_tokens:]
        self.model_runner_output.sampled_token_ids = sampled_token_ids

        if self.sampling_mask_tensors is not None:
            self.model_runner_output.sampling_masks = (
                self.sampling_mask_tensors.tolists()
            )

        if self.num_nans is not None:
            self.model_runner_output.num_nans_in_logits = dict(
                zip(self.model_runner_output.req_ids, self.num_nans.tolist())
            )
            if envs.VLLM_RAISE_ON_LOGIT_NANS:
                raise_if_nan_logits(self.model_runner_output.num_nans_in_logits)

        if self.logprobs_tensors is not None:
            self.model_runner_output.logprobs = self.logprobs_tensors.tolists()
        self.model_runner_output.prompt_logprobs_dict = self.prompt_logprobs_dict
        if self.routed_experts_cpu is not None:
            self.model_runner_output.routed_experts = self.routed_experts_cpu.tolists()

        # 若检测到本步 EP 通信出现新故障，进一步调用 query_active_mask() 读出全部 EP 节点的存活状态位图并抛出异常，交由上层容错哨兵隔离恢复。
        if self._has_fault is not None and self._has_fault.item():
            mask = get_ep_all2all_manager().query_active_mask()
            raise RuntimeError(
                "Fault detected in EP all2all communication: "
                "one or more ranks timed out during dispatch/combine. "
                f"Mask: {mask.cpu().tolist()}"
            )

        return self.model_runner_output


class AsyncPoolingOutput(AsyncModelRunnerOutput):
    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        pooler_output: PoolerOutput,
        finished_mask: list[bool],
        main_stream: torch.cuda.Stream,
        copy_stream: torch.cuda.Stream,
    ):
        self.model_runner_output = model_runner_output
        self.pooler_output = pooler_output
        # Blocking (sleep) event to avoid busy-polling the CUDA driver lock.
        self.copy_event = torch.cuda.Event(blocking=True)

        with stream(copy_stream, main_stream):
            copy_stream.wait_stream(main_stream)
            if isinstance(self.pooler_output, torch.Tensor) and all(finished_mask):
                self.pooler_output_cpu: PoolerOutput = self.pooler_output.to(
                    "cpu", non_blocking=True
                )
            else:
                outputs = (
                    self.pooler_output.unbind()
                    if isinstance(self.pooler_output, torch.Tensor)
                    else self.pooler_output
                )
                self.pooler_output_cpu = [
                    None
                    if output is None or not is_finished
                    else output.to("cpu", non_blocking=True)
                    for output, is_finished in zip(outputs, finished_mask, strict=True)
                ]
            self.copy_event.record(copy_stream)

    def get_output(self) -> ModelRunnerOutput:
        if isinstance(self.pooler_output_cpu, torch.Tensor):
            pooler_output = list(self.pooler_output_cpu.unbind(dim=0))
        else:
            pooler_output = self.pooler_output_cpu
        self.copy_event.synchronize()
        self.model_runner_output.pooler_output = pooler_output
        return self.model_runner_output


def async_copy_to_np(x: torch.Tensor) -> np.ndarray:
    return x.to("cpu", non_blocking=True).numpy()


@contextlib.contextmanager
def stream(to_stream: torch.cuda.Stream, from_stream: torch.cuda.Stream):
    """Lightweight version of torch.cuda.stream() context manager which
    avoids current_stream and device lookups.
    """
    try:
        torch.cuda.set_stream(to_stream)
        yield
    finally:
        torch.cuda.set_stream(from_stream)
