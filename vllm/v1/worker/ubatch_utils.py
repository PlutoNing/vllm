# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import torch

import vllm.envs as envs
from vllm.config import ParallelConfig
from vllm.distributed import get_ep_group
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import set_num_sms as deep_gemm_set_num_sms
from vllm.utils.import_utils import has_deep_gemm
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.backend import CommonAttentionMetadata

"""  vLLM 的 微批切分与双批重叠（DBO，Dual Batch Overlap）辅助模块。
所处层次

请求调度器
  ↓
GPU Model Runner
  ↓
微批切分 / DBO 调度       ← 本文件
  ├─ 为每个微批生成 Attention Metadata
  ├─ 划分 Token 和 Request 范围
  └─ 分配通信与计算使用的 SM/CU
        ↓
Attention / MoE / Expert GEMM
        ↓
CUDA / ROCm 内核
它处于推理运行时调度层：

高于 Attention、MoE、DeepGEMM 等具体算子
低于请求调度器
不负责模型数学计算
主要负责切批、元数据整理和 GPU 资源协调

"""

""" 
UBatchSlice 描述一个微批覆盖的范围：


request_slice：包含哪些请求
token_slice：包含哪些 Token
maybe_create_ubatch_slices() 根据每个请求的 Token 数，把整个批次切成多个微批。

例如：


原批次：1000 Token
微批 0：Token 0~499
微批 1：Token 500~999
一个请求可以被切到两个微批中，因此代码会维护准确的请求和 Token 对应关系。

它同时产生：

正常微批切片
包含 CUDA Graph / DP padding 的微批切片
"""


""" 
什么时候调用：每个推理 step 开始时：
check_ubatch_thresholds() 判断 Token 数是否达到切微批阈值。
maybe_create_ubatch_slices() 切分 Token 和请求。
split_attn_metadata() 为各微批生成 Attention 元数据。
运行时交错执行多个微批。
DBO 重叠区域通过 SMControlContextManager 控制通信和计算资源。
Prefill 和 Decode 使用不同阈值：
Prefill → dbo_prefill_token_threshold
Decode  → dbo_decode_token_threshold
Token 太少时不切分，直接作为一个批次运行。

主要输入输出
微批切分
输入：


是否启用微批
每个请求的 Token 数
Padding 后的 Token/请求数量
微批数量
输出：


每个微批的 request_slice 和 token_slice
Attention Metadata 切分
输入：


微批切片
完整批次的 CommonAttentionMetadata
输出：


每个微批对应的 CommonAttentionMetadata 列表
SM 控制
输入：


ParallelConfig
输出：SMControlContextManager
一句话总结
这个文件不执行 Attention 或 MoE 计算，而是把推理批次切成微批，并为微批准备 Attention 元数据和 GPU 资源分配，使通信与计算能够重叠。
"""

""" 
NVIDIA 后端
典型初始化链：GPUWorker
→ GPUModelRunner
→ 初始化 NCCL / EP Group
→ 创建 DeepEP All2AllManager
→ 创建 UBatchWrapper
→ 创建 SMControlContextManager
运行时：


GPUModelRunner 切两个微批
→ UBatchWrapper 使用两个执行线程
→ 进入 SMControlContext
→ 一部分 SM 跑 DeepEP 通信
→ 剩余 SM 跑 DeepGEMM / Expert 计算

它主要对 NVIDIA 的：DeepEP High Throughput
DeepGEMM
DP+EP MoE
有实际效果。
如果使用不支持 SM 限制的后端，set_comm_sms 或 set_compute_sms 就是空操作。


"""
@dataclass
class UBatchSlice:
    request_slice: slice
    token_slice: slice

    def is_empty(self) -> bool:
        return (
            self.request_slice.start == self.request_slice.stop
            or self.token_slice.start == self.token_slice.stop
        )

    @property
    def num_tokens(self) -> int:
        return self.token_slice.stop - self.token_slice.start


UBatchSlices: TypeAlias = list[UBatchSlice]


""" 
划分 GPU 的 SM/CU：SMControlContextManager 用于在 DBO 重叠期间分配 GPU 计算资源：


一部分 SM/CU → All-to-All 通信
剩余 SM/CU   → Expert GEMM / DeepGEMM
进入上下文时限制资源：


通信使用 comm_sms
计算使用 total_sms - comm_sms
退出时恢复全部 SM。

主要针对：

DeepEP High Throughput 通信
DeepGEMM 专家计算
NVIDIA 上是 SM
AMD ROCm 上对应 CU
ROCm 的特定 DeepEP HT 场景会把 comm_sms 设为 0，避免资源限制导致结果准确性问题。
"""
class SMControlContextManager:
    def __init__(
        self,
        comm_sms: int,
        set_comm_sms: Callable[[int], None],
        set_compute_sms: Callable[[int], None],
    ):
        """
        Context manager for controlling SM (Streaming Multiprocessor)
        allocation. Upon entering the context, it sets the number of SMs
        allocated for communication and computation to comm_sms and
        total_sms - comm_sms respectively. Upon exiting, it restores the
        allocation to use all available SMs (i.e. total_sms).

        Args:
            comm_sms (int): The number of SMs to allocate for communication.
                (The remainder will be used for computation.)
            set_comm_sms (Callable[[int], None]):
                A function that sets the number of SMs for communication.
            set_compute_sms (Callable[[int], None]):
                A function that sets the number of SMs for computation.
        """

        assert current_platform.is_cuda() or current_platform.is_rocm(), (
            "SM/CU control is supported on CUDA and ROCm platforms"
        )
        device = torch.accelerator.current_device_index()
        total_sms = num_compute_units(device)

        assert comm_sms < total_sms
        self.total_sms = total_sms
        self.compute_sms = total_sms - comm_sms
        self.comm_sms = comm_sms
        self.set_comm_sms = set_comm_sms
        self.set_compute_sms = set_compute_sms

    def __enter__(self):
        self.set_comm_sms(self.comm_sms)
        self.set_compute_sms(self.compute_sms)

    def __exit__(self, exc_type, exc_value, traceback):
        self.set_comm_sms(self.total_sms)
        self.set_compute_sms(self.total_sms)


""" 
初始化和调用链大致如下：


LLMEngine / EngineCore
  ↓
GPUWorker
  ↓
GPUModelRunner
  ├─ UBatchWrapper / UBatchContext
  ├─ SMControlContextManager
  └─ 每个 step 创建 UBatchSlice、AttentionMetadata
==========================================================================
SMControlContextManager
通常由下面一类对象创建：GPUWorker
  → GPUModelRunner
      → UBatchWrapper
          → create_sm_control_context()
大概发生在：
Worker 已完成分布式环境初始化
EP Group 和 All2AllManager 已经创建
模型加载或 ModelRunner 包装阶段
DBO 执行前

  """
def create_sm_control_context(
    parallel_config: ParallelConfig,
) -> SMControlContextManager:
    """Reserve SMs for communication kernels while microbatches overlap."""
    # 为双微批重叠（DBO）构建 GPU SM 硬件资源划分上下文：当微批 0 在通信流做 All-to-All 分发/合并的同时，微批 1 在计算流跑专家 GEMM，
    # 通过向 All2AllManager 查询并限制通信占用的 SM 数（comm_sms），将剩余 SM 划分给 DeepGEMM 计算，避免两路核函数争抢全部 SM 相互阻塞。
    comm_sms: int = envs.VLLM_DBO_COMM_SMS
    rocm_deepep_ht_dbo = (
        current_platform.is_rocm()
        and parallel_config.enable_dbo
        and parallel_config.all2all_backend == "deepep_high_throughput"
    )
    if rocm_deepep_ht_dbo:
        # On ROCm, reserving CUs for DeepEP HT communication under DBO
        # corrupts DP+EP generation accuracy. Keep the backend active, but
        # leave all CUs visible to the compute and communication kernels.
        comm_sms = 0

    set_comm_sms = lambda sms: None
    if parallel_config.enable_expert_parallel:
        # Currently only DeepEP highthroughput supports SM control so this
        # only affects that case.
        ep_group = get_ep_group()
        device_communicator = ep_group.device_communicator
        all2all_manager = None
        if device_communicator is not None:
            all2all_manager = device_communicator.all2all_manager

        # 查询当前 All2All 后端实际需要的最大 SM 数：
        # 若为纯 RDMA 低延迟后端（DeepEP LL / NixlEP），max_sms_used() 返回 0，comm_sms 被截断为 0，计算核函数可独占整张 GPU 的全部 SM；
        # 若为 DeepEP HT 等占用 SM 的后端，则在进入重叠区时调用 all2all_manager.set_num_sms 动态限制通信 SM 上限。
        if all2all_manager is not None:
            max_sms_used = all2all_manager.max_sms_used()
            if max_sms_used is not None:
                comm_sms = min(comm_sms, max_sms_used)

        if comm_sms > 0 and all2all_manager is not None:
            set_comm_sms = lambda sms: all2all_manager.set_num_sms(sms)

    # TODO(lucas): support other kernels besides DeepGEMM
    set_compute_sms = lambda sms: None
    if has_deep_gemm() and comm_sms > 0:
        set_compute_sms = lambda sms: deep_gemm_set_num_sms(sms)

    return SMControlContextManager(
        comm_sms=comm_sms,
        set_comm_sms=set_comm_sms,
        set_compute_sms=set_compute_sms,
    )


def is_last_ubatch_empty(
    orig_num_tokens: int, padded_num_tokens: int, num_ubatches: int
) -> bool:
    return (padded_num_tokens // num_ubatches) * (num_ubatches - 1) >= orig_num_tokens


def get_num_ubatches(parallel_config: ParallelConfig) -> int:
    """How many microbatches a step is split into; 1 when microbatching is off."""
    return parallel_config.num_ubatches if parallel_config.use_ubatching else 1


def check_ubatch_thresholds(
    config: ParallelConfig, num_tokens: int, uniform_decode: bool
) -> bool:
    if not config.use_ubatching:
        return False
    if uniform_decode:
        return num_tokens >= config.dbo_decode_token_threshold
    else:
        return num_tokens >= config.dbo_prefill_token_threshold


# This pads the last ubatch slice out to the total number of tokens
# (num_tokens + padding) since we do `create_ubatch_slices` before applying DP padding.
def _pad_out_ubatch_slices(
    ubatch_slices: UBatchSlices, num_total_tokens: int, num_reqs_padded: int
) -> UBatchSlices:
    last_slice = ubatch_slices[-1]
    padded_last_request_slice = slice(last_slice.request_slice.start, num_reqs_padded)
    padded_last_token_slice = slice(last_slice.token_slice.start, num_total_tokens)

    return ubatch_slices[:-1] + [
        UBatchSlice(padded_last_request_slice, padded_last_token_slice)
    ]


def maybe_create_ubatch_slices(
    should_ubatch: bool,
    num_scheduled_tokens: np.ndarray,
    num_tokens_padded: int,
    num_reqs_padded: int,
    num_ubatches: int,
    split_point: list[int] | int | None = None,
) -> tuple[UBatchSlices | None, UBatchSlices | None]:
    if not should_ubatch:
        return None, None

    if split_point is None:
        split_point = int(num_tokens_padded) // num_ubatches

    token_split_points = [split_point * i for i in range(1, num_ubatches)]

    # TODO(lucas): Refactor the gpu_model_runner.py so we can pass
    # in cu_num_tokens directly (i.e. query_start_loc)
    cu_num_tokens = np.zeros(len(num_scheduled_tokens) + 1, dtype=np.int32)
    np.cumsum(num_scheduled_tokens, dtype=np.int32, out=cu_num_tokens[1:])

    ubatch_slices = []
    start_token = 0

    # Add the end point to the split points to make iteration easier
    all_points = token_split_points + [cu_num_tokens[-1]]

    for end_token in all_points:
        token_slice = slice(start_token, end_token)

        # Determine request slices using exclusive stop semantics
        # Ubatch includes requests whose tokens overlap [start_token, end_token)

        # Start at the request that contains the start_token
        # or the request starting exactly at start_token (if on boundary)
        req_start = int(np.searchsorted(cu_num_tokens, start_token, side="right") - 1)

        # Stop at the request that starts at or after end_token
        req_stop = int(np.searchsorted(cu_num_tokens, end_token, side="left"))

        req_slice = slice(req_start, req_stop)
        ubatch_slices.append(UBatchSlice(req_slice, token_slice))

        start_token = end_token

    ubatch_slices_padded = _pad_out_ubatch_slices(
        ubatch_slices, num_tokens_padded, num_reqs_padded
    )

    assert sum(s.num_tokens for s in ubatch_slices_padded) == num_tokens_padded

    return ubatch_slices, ubatch_slices_padded


def slice_query_start_locs(
    query_start_loc: torch.Tensor,
    request_slice: slice,
) -> torch.Tensor:
    """
    Creates a new query_start_loc that corresponds to the requests in
    request_slice.

    Note: This function creates a new tensor to hold the new query_start_locs.
    This will break cudagraph compatibility.
    """
    return (
        query_start_loc[request_slice.start : request_slice.stop + 1]
        - query_start_loc[request_slice.start]
    )


def _make_metadata_with_slice(
    ubatch_slice: UBatchSlice, attn_metadata: CommonAttentionMetadata
) -> CommonAttentionMetadata:
    """
    This function creates a new CommonAttentionMetadata that corresponds to
    the requests included in ubatch_slice
    """

    assert not ubatch_slice.is_empty(), f"Ubatch slice {ubatch_slice} is empty"

    request_slice = ubatch_slice.request_slice
    token_slice = ubatch_slice.token_slice

    start_locs = attn_metadata.query_start_loc_cpu
    first_req = request_slice.start
    first_tok = token_slice.start
    last_req = request_slice.stop - 1
    last_tok = token_slice.stop - 1

    assert start_locs[first_req] <= first_tok < start_locs[first_req + 1], (
        "Token slice start outside of first request"
    )
    # NOTE: last token can be outside of the last request if we have CG padding.

    # If the request is split across ubatches, we have to adjust the metadata.
    # splits_first_request: The first request in this slice is the continuation of
    #                       a request that started in a previous slice.
    # splits_last_request:  The last request in this slice continues into the
    #                       next slice.
    splits_first_request = first_tok > start_locs[first_req]
    splits_last_request = last_tok < start_locs[last_req + 1] - 1

    query_start_loc_cpu = slice_query_start_locs(start_locs, request_slice)
    query_start_loc = slice_query_start_locs(
        attn_metadata.query_start_loc, request_slice
    )

    assert len(query_start_loc) >= 2, (
        f"query_start_loc must have at least 2 elements, got {len(query_start_loc)}"
    )

    if splits_first_request:
        tokens_skipped = first_tok - start_locs[first_req]
        query_start_loc[1:] -= tokens_skipped
        query_start_loc_cpu[1:] -= tokens_skipped
    seq_lens = attn_metadata.seq_lens[request_slice]
    seq_lens_cpu_upper_bound = (
        attn_metadata.seq_lens_cpu_upper_bound[request_slice]
        if attn_metadata.seq_lens_cpu_upper_bound is not None
        else None
    )
    if splits_last_request:
        # NOTE: We use start_locs (the original query_start_loc_cpu) to calculate
        # the tokens skipped because query_start_loc_cpu might have been modified
        # if splits_first_request is True.
        tokens_skipped = start_locs[last_req + 1] - token_slice.stop
        query_start_loc[-1] -= tokens_skipped
        query_start_loc_cpu[-1] -= tokens_skipped

        # Make sure we don't modify the seq_lens tensors
        #  (not cudagraph compatible)
        seq_lens = seq_lens.clone()
        seq_lens[-1] -= tokens_skipped
        if seq_lens_cpu_upper_bound is not None:
            seq_lens_cpu_upper_bound = seq_lens_cpu_upper_bound.clone()
            seq_lens_cpu_upper_bound[-1] -= tokens_skipped

    assert seq_lens_cpu_upper_bound is not None
    # Preserve the max_seq_len override set during CUDA-graph capture so
    # the attention backend selects the correct kernel for SWA layers.
    max_seq_len = max(int(seq_lens_cpu_upper_bound.max()), attn_metadata.max_seq_len)

    num_requests = request_slice.stop - request_slice.start
    num_actual_tokens = token_slice.stop - token_slice.start
    max_query_len = int(
        torch.max(torch.abs(query_start_loc_cpu[1:] - query_start_loc_cpu[:-1])).item()
    )

    # This is to account for the case where we are in a dummy
    # run and query_start_loc_cpu is full of 0s
    if max_query_len == 0:
        max_query_len = attn_metadata.max_query_len

    block_table_tensor = attn_metadata.block_table_tensor[request_slice]
    slot_mapping = attn_metadata.slot_mapping[token_slice]

    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc_cpu,
        seq_lens=seq_lens,
        num_reqs=num_requests,
        num_actual_tokens=num_actual_tokens,
        max_query_len=max_query_len,
        max_seq_len=max_seq_len,
        block_table_tensor=block_table_tensor,
        slot_mapping=slot_mapping,
        seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
    )


""" 
为每个微批重新生成 Attention 元数据
split_attn_metadata() 将整个批次的 Attention Metadata 拆成每个微批自己的 Metadata，包括：

query_start_loc
seq_lens
slot_mapping
block_table
最大 Query/Sequence 长度
如果某个请求被两个微批切开，还会调整它在每个微批中的起点、终点和长度。

输出效果：


一个完整 Attention Metadata
        ↓
多个微批 Attention Metadata
        ↓
每个微批单独执行 Attention
"""
def split_attn_metadata(
    ubatch_slices: list[UBatchSlice],
    common_attn_metadata: CommonAttentionMetadata,
) -> list[CommonAttentionMetadata]:
    """
    Creates a new CommonAttentionMetadata instance that corresponds to the
    requests for each UBatchSlice in ubatch_slices.

    Note: This function does not modify common_attn_metadata
    """
    results = []
    for ubatch_slice in ubatch_slices:
        results.append(_make_metadata_with_slice(ubatch_slice, common_attn_metadata))

    return results
