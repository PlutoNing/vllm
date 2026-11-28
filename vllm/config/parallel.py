# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import socket
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, overload

import regex as re
import torch
from pydantic import Field, field_validator, model_validator
from torch.distributed import ProcessGroup, ReduceOp, Store
from typing_extensions import Self

import vllm.envs as envs
from vllm.config.fault_tolerance import FaultToleranceConfig
from vllm.config.utils import config
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_ports_list

if TYPE_CHECKING:
    from ray.runtime_env import RuntimeEnv
    from ray.util.placement_group import PlacementGroup

    from vllm.config.fault_tolerance import FaultToleranceConfig
    from vllm.v1.executor import Executor
else:
    RuntimeEnv = Any
    PlacementGroup = Any
    Executor = Any

logger = init_logger(__name__)
_NUMACTL_CPUSET_PATTERN = re.compile(r"^\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*$")

ExpertPlacementStrategy = Literal["linear", "round_robin"]
DistributedExecutorBackend = Literal["ray", "mp", "uni", "external_launcher"]
DataParallelBackend = Literal["ray", "mp"]
EPLBPolicyOption = Literal["default"]
DCPCommBackend = Literal["ag_rs", "a2a"]
EPLBCommunicatorBackend = Literal["torch_nccl", "torch_gloo", "nixl", "pynccl"]
All2AllBackend = Literal[
    "naive",
    "pplx",
    "deepep_high_throughput",
    "deepep_low_latency",
    "deepep_v2",
    "mori_high_throughput",
    "mori_low_latency",
    "nixl_ep",
    "allgather_reducescatter",
    "flashinfer_all2allv",  # temporary alias for flashinfer_nvlink_two_sided
    "flashinfer_nvlink_two_sided",
    "flashinfer_nvlink_one_sided",
]


@config
class EPLBConfig:
    """Configuration for Expert Parallel Load Balancing (EP)."""

    window_size: int = Field(default=1000, gt=0)
    """Window size for expert load recording."""
    step_interval: int = Field(default=3000, gt=0)
    """
    Interval for rearranging experts in expert parallelism.

    Note that if this is greater than the EPLB window size, only the metrics
    of the last `lb_window_size` steps will be used for rearranging experts.
    """

    num_redundant_experts: int = Field(default=0, ge=0)
    """Number of redundant experts to use for expert parallelism."""

    log_balancedness: bool = False
    """
    Log the balancedness each step of expert parallelism.
    This is turned off by default since it will cause communication overhead.
    """
    log_balancedness_interval: int = Field(default=1, gt=0)
    """
    Interval for logging the balancedness.
    """
    use_async: bool = True
    """
    Whether to use non-blocking EPLB.
    """

    policy: EPLBPolicyOption = "default"
    """The policy type for expert parallel load balancing (EPLB)."""

    communicator: EPLBCommunicatorBackend | None = None
    """
    Backend for EPLB expert weight communication:
    - "torch_nccl": Use torch.distributed on the device process group
    - "torch_gloo": Use torch.distributed gloo with CPU staging
    - "nixl": Use NIXL with staged send/recv buffers
    - "pynccl": Use PyNccl send/recv
    - None: Auto-select backend (prefers "nixl", falls back to "torch_gloo")
    """

    @model_validator(mode="after")
    def _validate_eplb_config(self) -> Self:
        if self.use_async and self.policy != "default":
            raise ValueError("Async EPLB is only supported with the default policy.")
        if self.use_async and self.communicator in ("torch_nccl", "pynccl"):
            raise ValueError(
                f"{self.communicator} communicator is incompatible with "
                "async EPLB due to NCCL multi-stream conflicts. Use "
                "'torch_gloo' or 'nixl' instead, or leave communicator "
                "unset for automatic selection."
            )
        if self.log_balancedness and self.log_balancedness_interval <= 0:
            raise ValueError("log_balancedness_interval must be greater than 0.")
        return self


@config
class ParallelConfig:
    """Configuration for the distributed execution."""
    # =========================================================================
    # ParallelConfig 核心职责概述：
    # 统一管理 vLLM 的多维分布式并行拓扑、MoE 专家并行（EP）与动态负载均衡（EPLB）、
    # 双微批次计算通信重叠（DBO）、分布式进程执行后端（uni/mp/ray/external_launcher）、
    # 多节点通信寻址、宿主机 NUMA 亲和性绑定以及故障容错。
    #
    # 核心进程规模关系：
    # - 单个 DP 引擎实例内的 Worker 进程数：`world_size = PP * TP * PCP`
    #   （注：Decode Context Parallel `DCP` 直接复用 TP/PCP 进程组，不额外扩增进程数）。
    # - 全集群总 Worker 进程数：`world_size_across_dp = PP * TP * PCP * DP`。
    # - MoE 专家并行（EP）组规模：横跨 `TP * PCP * DP`，实现经典的“Attention 走 DP/TP，
    #   MoE 专家层通过 All-to-All 跨全卡共享分片”架构。
    # =========================================================================

    # -------------------- 1. 基础多维并行度 --------------------
    # [pipeline_parallel_size] 流水线并行度（PP，默认 1）。
    # 将模型各 Transformer 层按顺序纵向切分到 PP 个 Stage 上串行接力，适合跨节点或低带宽互联切分超大模型。
    pipeline_parallel_size: int = Field(default=1, ge=1)
    """Number of pipeline parallel groups."""
    # [tensor_parallel_size] 张量并行度（TP，默认 1）。
    # 将单层内的线性投影权重按列/行切分到 TP 张卡上协同计算，每层需执行 All-Reduce / Reduce-Scatter，
    # 对卡间互联延迟和带宽（NVLink 或同机 PCIe）敏感。
    tensor_parallel_size: int = Field(default=1, ge=1)
    """Number of tensor parallel groups."""
    # [prefill_context_parallel_size] Prefill 阶段上下文并行度（PCP，默认 1）。
    # 将超长输入序列在 Prefill 阶段沿序列维度切分给 PCP 个 Rank 并行计算；会乘入进程 world_size，但不增加持久化 KV Cache 分片数。
    prefill_context_parallel_size: int = Field(default=1, ge=1)
    """Number of ranks that split prefill sequence computation. PCP expands
    the process world size but does not increase the KV-cache shard count."""
    # [data_parallel_size] 数据并行度（DP，默认 1）。
    # 启动 DP 个拥有独立调度器和独立 Attention KV Cache 的引擎组并行处理不同请求；
    # 对 MoE 模型而言，MoE 专家权重会按 `TP * PCP * DP` 的乘积在全局做分片。
    data_parallel_size: int = Field(default=1, ge=1)
    """Number of data parallel groups. MoE layers will be sharded according to
    the product of the tensor, prefill-context, and data parallel sizes."""

    # -------------------- 2. 数据并行（DP）拓扑、通信与负载均衡模式 --------------------
    # [data_parallel_size_local] 当前物理节点上运行的本地 DP Rank 数量（默认 1）。
    # 多机 DP 下表示每台节点承载几个 DP 实例；设为 0 是 EngineArgs 层的内部哨兵值，代表外部显式指定了 DP。
    data_parallel_size_local: int = Field(default=1, ge=0)
    """Number of local data parallel groups. A value of 0 is a sentinel used by
    the engine-args layer to signal that data parallelism was specified
    externally (see `ParallelConfig.__post_init__`)."""
    # [data_parallel_rank] 当前引擎实例在全局 DP 组中的序号，有效范围 [0, data_parallel_size)。
    data_parallel_rank: int = Field(default=0, ge=0)
    """Rank of the data parallel group. The runtime check at
    ``__post_init__`` further bounds this by ``data_parallel_size``."""
    # [data_parallel_rank_local] 当前实例在本机内的局部 DP 序号（仅在外部 SPMD 启动模式下设置）。
    data_parallel_rank_local: int | None = None
    """Local rank of the data parallel group, set only in SPMD mode."""
    # [data_parallel_master_ip] DP 主节点 IP 地址，用于各 DP 实例握手建组与状态同步。
    data_parallel_master_ip: str = "127.0.0.1"
    """IP of the data parallel master."""
    # [data_parallel_rpc_port] DP 控制面消息传递使用的固定 RPC 端口（默认 29550，所有节点共享）。
    data_parallel_rpc_port: int = Field(default=29550, ge=1, le=65535)
    """Fixed port for data parallel messaging, shared by all nodes."""
    # [dp_sync_interval] 各 DP Rank 之间执行“是否还有未完成工作（finish-sync）”全局 All-Reduce 同步的步数间隔（默认 16）。
    # 避免每跑一步都做跨进程同步以降低控制面延迟，所有 DP Rank 必须保持相同配置。
    dp_sync_interval: int = Field(default=16, ge=1)
    """Steps between DP finish-sync all-reduces; must match across DP ranks."""
    # [data_parallel_master_port] DP 进程组初始化握手的默认起始主端口（默认 29500）。
    data_parallel_master_port: int = 29500
    """Port of the data parallel master."""
    # [data_parallel_backend] 拉起与管理数据并行进程的后端："mp"（多进程，默认）或 "ray"。
    data_parallel_backend: DataParallelBackend = "mp"
    """Backend to use for data parallel, either "mp" or "ray"."""
    # [data_parallel_external_lb] 外部负载均衡 DP 模式（External LB，默认 False）。
    # 面向 K8s 大规模宽专家并行（Wide-EP，“一 Pod 一 DP Rank”）在线部署：每个 DP Rank 独立运行自己的 API Server，
    # 由外部网关直接分发请求，vLLM 内部仅协调跨 Pod 的 MoE EP 通信与步调同步（仅用于 MoE 模型）。
    data_parallel_external_lb: bool = False
    """Whether to use "external" DP LB mode. Applies only to online serving
    and when data_parallel_size > 0. This is useful for a "one-pod-per-rank"
    wide-EP setup in Kubernetes. Supported only for MoE deployments; non-MoE
    models should use independent vLLM instances without --data-parallel-*
    arguments. Set implicitly when --data-parallel-rank is provided explicitly
    to vllm serve."""
    # [data_parallel_hybrid_lb] 混合负载均衡 DP 模式（Hybrid LB，默认 False）。
    # “一物理节点一 API Server”：外部网关在多台节点间做一级负载均衡，单节点内的 API Server 在本机的多个本地 DP Rank 间做二级负载均衡。
    data_parallel_hybrid_lb: bool = False
    """Whether to use "hybrid" DP LB mode. Applies only to online serving
    and when data_parallel_size > 0. Enables running an AsyncLLM
    and API server on a "per-node" basis where vLLM load balances
    between local data parallel ranks, but an external LB balances
    between vLLM nodes/replicas. Set explicitly in conjunction with
    --data-parallel-start-rank."""

    # -------------------- 3. MoE 专家并行（EP）、EPLB 与采样分片 --------------------
    # [is_moe_model] 标记当前部署模型是否为混合专家（MoE）架构（用于在配置校验阶段拦截非法组合）。
    is_moe_model: bool | None = None
    """Whether the deployed model is MoE (if known)."""
    # [enable_expert_parallel] 是否为 MoE 层启用专家并行（EP，默认 False）。
    # 开启后不再对每个专家的权重矩阵做 TP 细切分，而是让每个 Rank 持有完整的一部分专家，前向通过 All-to-All 分发与汇总 Token。
    enable_expert_parallel: bool = False
    """Use expert parallelism instead of tensor parallelism for MoE layers."""
    # [enable_batch_sharded_sampling] 是否启用跨 TP Rank 的批次分片采样（Batch-Sharded Sampling）。
    # 开启后每个 TP Rank 仅计算 1/TP 批次请求的词表 Logits 并采样，避免所有 TP 卡重复对全量 Batch 算大词表采样。
    enable_batch_sharded_sampling: bool | None = None
    """Use sharded sampling across tensor parallel ranks. Each rank samples
    a slice of the batch instead of every rank sampling all of it. Currently
    defaults to False if not set. Enabling it explicitly raises when the config
    cannot support it (`tensor_parallel_size` must be > 1, `max_num_seqs` at
    least `tensor_parallel_size`, and `max_logprobs` non-negative). Models opt in
    by implementing `compute_logits_local`."""
    # [enable_ep_weight_filter] 开启专家并行（EP）时，模型加载阶段直接跳过非本 Rank 负责的专家权重张量（默认 False）。
    # 每个 Rank 只从磁盘读取属于自己的专家分片，大幅减少 DeepSeek/Mixtral 等大 MoE 模型的磁盘 I/O 与冷启动加载时间。
    enable_ep_weight_filter: bool = False
    """Skip non-local expert weights during model loading when expert
    parallelism is active.  Each rank only reads its own expert shard from
    disk, which can drastically reduce storage I/O for MoE models with
    per-expert weight tensors (e.g. DeepSeek, Mixtral, Kimi-K2.5).  Has no
    effect on 3D fused-expert checkpoints (e.g. GPT-OSS) or non-MoE
    models."""
    # [enable_eplb] 是否启用专家并行动态负载均衡（Expert Parallel Load Balancing，默认 False）。
    # 运行时统计各专家命中热度，周期性利用冗余专家槽位动态复制热门专家、重排专家分布，缓解冷热专家负载倾斜。
    enable_eplb: bool = False
    """Enable expert parallelism load balancing for MoE layers."""
    # [eplb_config] EPLB 动态负载均衡详细子配置（统计窗口大小、重排步间隔、冗余专家数、异步迁移通信器等）。
    eplb_config: EPLBConfig = Field(default_factory=EPLBConfig)
    """Expert parallelism configuration."""
    # [expert_placement_strategy] MoE 专家在各 EP Rank 上的初始放置策略：
    # - "linear"（默认）：连续分块放置（如 4 专家 2 卡 -> 卡0:[0,1], 卡1:[2,3]）；
    # - "round_robin"：轮询交错放置（卡0:[0,2], 卡1:[1,3]），对分组专家路由且无冗余专家时有助于天然均摊负载。
    expert_placement_strategy: ExpertPlacementStrategy = "linear"
    """The expert placement strategy for MoE layers:

    - "linear": Experts are placed in a contiguous manner. For example, with 4
      experts and 2 ranks, rank 0 will have experts [0, 1] and rank 1 will have
      experts [2, 3].
    - "round_robin": Experts are placed in a round-robin manner. For example,
      with 4 experts and 2 ranks, rank 0 will have experts [0, 2] and rank 1
      will have experts [1, 3]. This strategy can help improve load balancing
      for grouped expert models with no redundant experts."""
    # [all2all_backend] MoE 专家并行中 Token 分发（Dispatch）与合并（Combine）的底层通信后端：
    # 默认 "allgather_reducescatter" 通用性最好；多机/RDMA/NVLink 场景可选 "deepep_high_throughput"（Prefill 高吞吐）、
    # "deepep_low_latency"（Decode 超低延迟）、AMD "mori_*"、"nixl_ep" 或 "flashinfer_nvlink_*"。
    all2all_backend: All2AllBackend = "allgather_reducescatter"
    """All2All backend for MoE expert parallel communication. Available options:

    - "allgather_reducescatter": All2all based on allgather and reducescatter
    - "deepep_high_throughput": Use deepep high-throughput kernels
    - "deepep_low_latency": Use deepep low-latency kernels
    - "mori_high_throughput": MoRI EP with InterNodeV1 for multi-node
    - "mori_low_latency": MoRI EP with InterNodeV1LL for multi-node
    - "nixl_ep": Use nixl-ep kernels
    - "flashinfer_nvlink_one_sided": Use flashinfer high-throughput a2a kernels
    - "flashinfer_nvlink_two_sided": Use flashinfer two-sided kernels for mnnvl"""

    # -------------------- 4. 通信优化、弹性扩缩容与双批重叠（DBO） --------------------
    # [max_parallel_loading_workers] 分批加载大模型权重时的最大并发加载线程/进程数（当前版本暂未生效，会被忽略）。
    max_parallel_loading_workers: int | None = Field(default=None, ge=1)
    """Maximum number of parallel loading workers when loading model
    sequentially in multiple batches. To avoid RAM OOM when using tensor
    parallel and large models."""

    # [disable_custom_all_reduce] 是否禁用 vLLM 自研的基于 CUDA IPC 显存直连 Custom All-Reduce 算子（默认 False）。
    # 设为 True 时强制回退到标准 NCCL（在不支持 P2P 的 PCIe 拓扑、旧架构显卡或开启严格 Batch Invariance 时使用）。
    disable_custom_all_reduce: bool = False
    """Disable the custom all-reduce kernel and fall back to NCCL."""

    # [enable_elastic_ep] 是否启用弹性专家并行（Elastic EP，默认 False），借助无状态 NCCL 通信组支持在线动态扩缩容 DP/EP 节点。
    enable_elastic_ep: bool = False
    """Enable elastic expert parallelism with stateless NCCL groups for DP/EP."""
    # [elastic_ep_max_dp_size] 启用弹性专家并行时预留支持的最大 DP 规模上限（须 >= 初始 data_parallel_size）。
    elastic_ep_max_dp_size: int = Field(default=None, ge=1)  # type: ignore[assignment]
    """Maximum data parallel size supported by elastic expert parallelism."""

    # [enable_dbo] 是否启用双微批次重叠（Dual Batch Overlap, DBO，默认 False）。
    # 将单步前向拆成 2 个微批次（Micro-batch）交替流水执行，用微批次 B 的计算掩盖微批次 A 的 All-to-All 通信耗时。
    enable_dbo: bool = False
    """Enable dual batch overlap for the model executor."""
    # [ubatch_size] 手动指定的微批次切分数量（默认 0 关闭；若开启 enable_dbo 则固定使用 2 个微批次）。
    ubatch_size: int = Field(default=0, ge=0)
    """Number of ubatch size."""

    # [dbo_decode_token_threshold] 纯 Decode 批次触发 DBO 微批次切分的最小总 Token 数阈值（默认 32）。
    # 批次太小时切分开销大于重叠收益，低于该阈值将直接单批次跑完。
    dbo_decode_token_threshold: int = Field(default=32, ge=0)
    """The threshold for dual batch overlap for batches only containing decodes.
    If the number of tokens in the request is greater than this threshold,
    microbatching will be used. Otherwise, the request will be processed in a
    single batch."""
    # [dbo_prefill_token_threshold] 包含 Prefill 请求的批次触发 DBO 微批次切分的最小总 Token 数阈值（默认 512）。
    dbo_prefill_token_threshold: int = Field(default=512, ge=0)  # TODO(lucas): tune
    """The threshold for dual batch overlap for batches that contain one or more
    prefills. If the number of tokens in the request is greater than this
    threshold, microbatching will be used. Otherwise, the request will be
    processed in a single batch."""

    # [disable_nccl_for_dp_synchronization] 强制 DP 状态同步改用 CPU Gloo 后端而非 GPU NCCL 执行 All-Reduce。
    # 开启异步调度（async_scheduling）时默认为 True，以免控制面同步阻塞或干扰 GPU 异步计算流。
    disable_nccl_for_dp_synchronization: bool | None = None
    """Forces the dp synchronization logic in vllm/v1/worker/dp_utils.py 
    to use Gloo instead of NCCL for its all reduce.

    Defaults to True when async scheduling is enabled, False otherwise.
    """

    # -------------------- 5. 执行器后端（Executor）、Worker 类与多节点配置 --------------------
    # [ray_workers_use_nsight] 使用 Ray 后端时是否为 Ray Worker 挂载 Nsight Systems 性能采集（默认 False）。
    ray_workers_use_nsight: bool = False
    """Whether to profile Ray workers with nsight, see https://docs.ray.io/en/latest/ray-observability/user-guides/profiling.html#profiling-nsight-profiler."""

    # [ray_runtime_env] 传递给 Ray 分布式 Worker 的运行时环境配置（依赖、环境变量等）。
    ray_runtime_env: RuntimeEnv | None = None
    """Ray runtime environment to pass to distributed workers."""

    # [placement_group] 外部预先创建并传入的 Ray PlacementGroup，用于精细控制多机多卡资源亲和放置。
    placement_group: PlacementGroup | None = None
    """ray distributed model workers placement group."""

    # [distributed_executor_backend] 模型执行器后端选择（决定 Executor.get_class 的具体实现类）：
    # - None（默认自动推导）：world_size == 1 时自动选 "uni"（UniProcExecutor，单进程直跑，如单卡或 CPU 后端）；
    #   world_size > 1 时若在 Ray PlacementGroup 中则选 "ray"，否则默认选 "mp"（MultiprocExecutor 多进程）；
    # - 也可显式指定 "uni"、"mp"、"ray"、"external_launcher"（由 torchrun/slurm 外部拉起）或自定义 Executor 子类。
    distributed_executor_backend: (
        str | DistributedExecutorBackend | type[Executor] | None
    ) = None
    """
    Backend to use for distributed model workers, either "ray" or "mp"
    (multiprocessing). If the product of pipeline_parallel_size and tensor_parallel_size
    is less than or equal to the number of GPUs available, "mp" will be used to
    keep processing on a single host. Otherwise, an error will be raised. To use "mp"
    you must also set nnodes, and to use "ray" you must manually set
    distributed_executor_backend to "ray".

    Note:
        [TPU](https://docs.vllm.ai/projects/tpu/en/latest/) platform only supports Ray
        for distributed inference.
    """

    # [worker_cls] Worker 实现类的全限定名；默认 "auto" 时由当前硬件平台自动匹配（如 GPUWorker / CPUWorker）。
    worker_cls: str = "auto"
    """The full name of the worker class to use. If "auto", the worker class
    will be determined based on the platform."""
    # [sd_worker_cls] 投机解码（Speculative Decoding）草稿模型使用的 Worker 类全限定名，默认 "auto"。
    sd_worker_cls: str = "auto"
    """The full name of the worker class to use for speculative decoding.
    If "auto", the worker class will be determined based on the platform."""
    # [worker_extension_cls] 动态混入（Mixin 动态继承）到 Worker 类上的扩展类全限定名。
    # 常用于 RLHF 训练框架（如 verl / OpenRLHF）无侵入地向 Worker 注入权重热更新等自定义方法，供 collective_rpc 调用。
    worker_extension_cls: str = ""
    """The full name of the worker extension class to use. The worker extension
    class is dynamically inherited by the worker class. This is used to inject
    new attributes and methods to the worker class for use in collective_rpc
    calls."""
    # [master_addr] 使用 "mp" 后端进行多节点（Multi-node）分布式推理时的主节点地址。
    master_addr: str = "127.0.0.1"
    """distributed master address for multi-node distributed 
    inference when distributed_executor_backend is mp."""
    # [master_port] 使用 "mp" 后端进行多节点分布式推理时的主节点通信端口（默认 29501）。
    master_port: int = 29501
    """distributed master port for multi-node distributed 
    inference when distributed_executor_backend is mp."""
    # [node_rank] 使用 "mp" 后端多节点推理时，当前物理机节点的序号（从 0 开始）。
    node_rank: int = Field(default=0, ge=0)
    """distributed node rank for multi-node distributed
    inference when distributed_executor_backend is mp."""
    # [nnodes] 使用 "mp" 后端多节点推理时参与协作的物理机总节点数（默认 1）。
    nnodes: int = Field(default=1, ge=1)
    """num of nodes for multi-node distributed
    inference when distributed_executor_backend is mp."""

    # -------------------- 6. 宿主机 NUMA 亲和性绑定、物理 GPU 映射与超时控制 --------------------
    # [numa_bind] 是否为每个 GPU Worker 子进程启用宿主机 NUMA 亲和性绑定（默认 False）。
    # 开启后默认自动探测每张 GPU 所属的 PCIe 本地 NUMA 节点，将 Worker 绑定到本地 CPU 核与内存，避免跨 Socket 访存退化。
    numa_bind: bool = False
    """Enable NUMA binding for GPU worker subprocesses.

    By default, workers are pinned to their GPU's NUMA-local CPUs and
    memory; on PCT-capable Xeons they also auto-bind to the SKU's
    PCT priority cores.
    """
    # [numa_bind_nodes] 显式指定每张可见 GPU 绑定的 NUMA 节点编号列表（如 4 卡双路设为 [0, 0, 1, 1]）。
    # 底层传给 `numactl --membind` 与 `--cpunodebind`；不设但开启 numa_bind=True 时会自动按拓扑探测。
    numa_bind_nodes: list[int] | None = None
    """NUMA node to bind each GPU worker to.

    Specify one NUMA node per visible GPU, for example `[0, 0, 1, 1]`
    for a 4-GPU system with GPUs 0-1 on NUMA node 0 and GPUs 2-3 on
    NUMA node 1. If unset and `numa_bind=True`, vLLM auto-detects the
    GPU-to-NUMA topology. The values are passed to `numactl --membind`
    and `--cpunodebind`, so they must be valid `numactl` NUMA node indices.
    """
    # [numa_bind_cpus] 显式指定每个 GPU Worker 绑定的物理 CPU 核列表（如 ["0-3", "4-7"]）。
    # 设置后底层改用 `numactl --physcpubind` 精确绑核，适合隔离核或高频核调优实验。
    numa_bind_cpus: list[str] | None = None
    """Optional CPU lists to bind each GPU worker to.

    Specify one CPU list per visible GPU, for example
    `["0-3", "4-7", "8-11", "12-15"]`. When set, vLLM uses
    `numactl --physcpubind` instead of `--cpunodebind`. This is useful
    for custom policies such as binding to PCT or other high-frequency cores.
    Each entry must use `numactl --physcpubind` CPU-list syntax, for example
    `"0-3"` or `"0,2,4-7"`.
    """
    # [assigned_physical_gpu_ids] vLLM 局部逻辑 GPU ID 到机器物理 GPU ID 的显式映射（如 [2, 3]）。
    # 仅在 NVML 拓扑探测、RDMA 网卡亲和、P2P 检查与最终 CUDA 设备绑定边界处使用；None 表示按可见设备顺序一一对应。
    assigned_physical_gpu_ids: list[int] | None = None
    """Mapping from vLLM-local logical GPU IDs to physical GPU IDs.

    For example, ``[2, 3]`` means logical GPU 0 maps to physical GPU 2,
    and logical GPU 1 maps to physical GPU 3. Physical IDs are used only
    at platform/topology boundaries such as NVML, NIC affinity, P2P
    checks, and final CUDA device selection when needed. When None,
    logical IDs map to visible device IDs in order."""

    # [distributed_timeout_seconds] 设备端分布式通信组（如 NCCL init_process_group）超时秒数。
    # 默认 None 使用 PyTorch 默认值（NCCL 为 600 秒）；多机慢速网络下载权重时可调大防超时。
    distributed_timeout_seconds: int | None = None
    """Timeout in seconds for distributed operations (e.g., init_process_group).
    If set, this value is passed to torch.distributed.init_process_group as the
    timeout parameter. If None, PyTorch's default timeout is used (600s for NCCL).
    Increase this for multi-node setups where model downloads may be slow."""

    # [cpu_distributed_timeout_seconds] CPU 通信组（Gloo）超时秒数；默认 None 使用 PyTorch 默认值（1800 秒）。
    cpu_distributed_timeout_seconds: int | None = None
    """Timeout (in seconds) for cpu communication groups. If None, PyTorch's
    default timeout is used (1800s for gloo)."""

    # [world_size] 在 __post_init__ 中自动计算的进程组总大小：`PP * TP * PCP`（external_launcher 下还会乘上 DP）。
    world_size: int = Field(init=False)
    """world_size is TPxPP, it affects the number of workers we create."""

    # [rank] 当前进程在分布式环境中的全局 Rank 编号（默认 0）。
    rank: int = 0
    """Global rank in distributed setup."""

    # [_data_parallel_master_port_list] 内部私有字段：自动探测预留的一组空闲端口列表，防止多处初始化 DP 进程组时端口冲突。
    _data_parallel_master_port_list: list[int] = Field(default_factory=list)
    """List of open port auto-queried for data parallel messaging.
    Set to be private as it's not intended to be configured by users.
    """

    # [_coord_store_port] 协调 TCPStore 的端口号（由 API Server 设置，供各 Worker 在运行时动态交换自选通信端口）。
    _coord_store_port: int = 0
    """Port of the coordination TCPStore. Can be set by the API server; workers
    connect as clients to exchange self-picked group ports at runtime."""

    # -------------------- 7. Decode 上下文并行（DCP）配置 --------------------
    # [decode_context_parallel_size] Decode 阶段上下文并行度（DCP，默认 1）。
    # 在超长上下文 Decode 时将 KV Cache 沿序列维度切分到多个 Rank 上并行算 Attention，分摊显存与访存带宽；
    # DCP 直接复用已有 TP（或 PCP）进程组，不会额外增加进程 world_size。
    decode_context_parallel_size: int = Field(default=1, ge=1)
    """Number of ranks that shard the decode KV cache. DCP does not expand
    the process world size. Without PCP, DCP reuses TP ranks. With PCP, DCP
    either spans the PCP axis or the full TP x PCP block."""

    # [dcp_kv_cache_interleave_size] 旧版 DCP KV Cache 交错存储粒度参数（已被 cp_kv_cache_interleave_size 取代，过渡期保留）。
    dcp_kv_cache_interleave_size: int = 1
    """
    Interleave size of kv_cache storage while using DCP.
    dcp_kv_cache_interleave_size has been replaced by cp_kv_cache_interleave_size,
    and will be deprecated when PCP is fully supported.

    """
    # [dcp_comm_backend] DCP 跨卡部分注意力输出归约通信后端：
    # - "ag_rs"（模型默认）：AllGather + ReduceScatter；
    # - "a2a"：通过 All-to-All 交换局部输出与 LSE（对数和指数）再用 Triton 算子合并，MLA 模型每层可将 NCCL 调用从 3 次减至 2 次。
    dcp_comm_backend: DCPCommBackend | None = None
    """Communication backend for Decode Context Parallel (DCP).
    - "ag_rs": AllGather + ReduceScatter (existing behavior)
    - "a2a": All-to-All exchange of partial outputs + LSE, then
      combine with Triton kernel. Reduces NCCL calls from 3 to 2
      per layer for MLA models.

    `None` selects the model default, which is "ag_rs" unless the model
    overrides it via [`set_dcp_defaults`][vllm.config.ParallelConfig.set_dcp_defaults].
    """

    # [dcp_q_replicate] 在 MLA + DCP 场景下，是否在每个 DCP 组内复制一份小体积的 Query 投影权重：
    # 用各卡少量冗余投影计算换取省掉每步 Decode 的 Query All-Gather 集合通信开销。
    dcp_q_replicate: bool | None = None
    """Replicate the MLA query projection within each DCP group so decode can skip the
    query all-gather.

    With DCP the KV cache is sharded across the group, so the standard MLA decode path
    all-gathers the query every step. Replicating the (small) query projection at load
    time lets each rank materialize the full group-local head set and skip that 
    collective, at the cost of computing the projection redundantly on every rank 
    in the group.
    """

    # [cp_kv_cache_interleave_size] 开启上下文并行（DCP）时 KV Cache 跨 Rank 交错存放的 Token 粒度（默认 1）：
    # - 1：Token 级轮询交错（第 i 个 Token 存在 rank `i % dcp_size`）；
    # - block_size：Block 级对齐（写满前一个 Rank 的整块后再写下一个 Rank）；必须能整除 block_size。
    cp_kv_cache_interleave_size: int = 1
    """Interleave size of kv_cache storage while using DCP.
    Store interleave_size tokens on dcp_rank i, then store next
    interleave_size tokens on dcp_rank i+1.
    Interleave_size=1: token-level alignment, where token `i` is stored on
        dcp_rank `i % dcp_world_size`.
    Interleave_size=block_size: block-level alignment, where tokens are
        first populated to the preceding ranks. Tokens are then stored
        in (rank i+1, block j) only after (rank i, block j) is fully occupied.
    Block_size should be greater than or equal to cp_kv_cache_interleave_size.
    Block_size should be divisible by cp_kv_cache_interleave_size.

    When --cp-kv-cache-interleave-size is omitted (None), the interleave size
    is resolved automatically based on NIXL transfer requirements.
    Explicit settings take priority.
    """

    # [_allow_auto_resolve_cp_interleave_size] 内部标志：当用户未显式传参时，是否允许 NIXL 传输层自动推导最优交错粒度。
    _allow_auto_resolve_cp_interleave_size: bool = True
    """Whether NIXL may select the interleave size automatically."""

    # -------------------- 8. 内部进程索引与故障容错（Fault Tolerance） --------------------
    # [data_parallel_index] 内部派生字段：值等于 data_parallel_rank，但不参与通信组构建（稠密模型下不被重置）。
    data_parallel_index: int = Field(init=False)
    """Equal to the data parallel rank but not used for torch process groups
    and not overridden for dense models."""

    # [_api_process_count] 在线服务多 API Server 进程水平扩展（--api-server-count）内部字段：API 进程总数。
    _api_process_count: int = Field(default=1, gt=0)
    """
    The number of API processes initialized.

    Note:
        This is an internal config that is only valid for and
        should only be set by API server scale-out.
    """

    # [_api_process_rank] 内部字段：当前 API Server 进程的序号（在后端 EngineCore 子进程中设为 -1）。
    _api_process_rank: int = Field(default=0, ge=-1)
    """
    The rank of this API process, or `-1` for engine core processes
    under API server scale-out.

    Note:
        This is an internal config that is only valid for and
        should only be set by API server scale-out.
    """

    # [enable_fault_tolerance] 是否启用故障容错恢复（默认 False），如某个 DP EngineCore 异常崩溃时自动缩容隔离故障副本。
    enable_fault_tolerance: bool = False
    """Enable fault tolerance for detailed error recovery,
    such as scaling down fault DPEngineCore.
    """

    # [fault_tolerance_config] 故障检测与恢复的详细子配置对象。
    fault_tolerance_config: FaultToleranceConfig = Field(
        default_factory=FaultToleranceConfig
    )
    """The configurations for fault tolerance."""

    @field_validator(
        "disable_nccl_for_dp_synchronization", "elastic_ep_max_dp_size", mode="wrap"
    )
    @classmethod
    def _skip_none_validation(cls, value: Any, handler: Callable) -> Any:
        """Skip validation if the value is `None` when initialisation is delayed."""
        return None if value is None else handler(value)

    @field_validator("numa_bind_nodes")
    @classmethod
    def _validate_numa_bind_nodes(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("numa_bind_nodes must not be empty.")
        if any(node < 0 for node in value):
            raise ValueError("numa_bind_nodes must contain non-negative integers.")
        return value

    @field_validator("numa_bind_cpus")
    @classmethod
    def _validate_numa_bind_cpus(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("numa_bind_cpus must not be empty.")

        for cpuset in value:
            if not cpuset:
                raise ValueError("numa_bind_cpus entries must not be empty.")
            if not _NUMACTL_CPUSET_PATTERN.fullmatch(cpuset):
                raise ValueError(
                    "numa_bind_cpus entries must use numactl CPU list syntax, "
                    "for example '0-3' or '0,2,4-7'."
                )
            for part in cpuset.split(","):
                if "-" not in part:
                    continue
                start_str, end_str = part.split("-", 1)
                if int(start_str) > int(end_str):
                    raise ValueError(
                        f"numa_bind_cpus ranges must be ascending, but got '{cpuset}'."
                    )
        return value

    @model_validator(mode="after")
    def _validate_parallel_config(self) -> Self:
        if self._api_process_rank >= self._api_process_count:
            raise ValueError(
                "Invalid value of `_api_process_rank`. "
                f"Expected to be `-1` or `[0, {self._api_process_count})`, "
                f"but found: {self._api_process_rank}"
            )

        if self.enable_fault_tolerance and self._api_process_count > 1:
            raise ValueError(
                "Fault tolerance requires a single API server process "
                f"(--api-server-count=1), but got {self._api_process_count}. "
                "The FT system assumes one AsyncMPClient manages all engines."
            )

        if self.all2all_backend in ["pplx", "naive"]:
            logger.warning(
                "The '%s' all2all backend has been removed. "
                "Falling back to 'allgather_reducescatter'.",
                self.all2all_backend,
            )
            self.all2all_backend = "allgather_reducescatter"

        if self.data_parallel_size_local > self.data_parallel_size:
            raise ValueError(
                f"data_parallel_size_local ({self.data_parallel_size_local}) "
                f"must be <= data_parallel_size ({self.data_parallel_size})"
            )

        if self.data_parallel_size <= 1 and self.data_parallel_external_lb:
            raise ValueError(
                "data_parallel_external_lb can only be set when data_parallel_size > 1"
            )

        if not self.numa_bind and (
            self.numa_bind_nodes is not None or self.numa_bind_cpus is not None
        ):
            raise ValueError(
                "numa_bind_nodes and numa_bind_cpus require numa_bind=True."
            )

        if self.enable_eplb:
            if not current_platform.is_cuda_alike():
                raise ValueError(
                    "Expert parallelism load balancing is only supported on "
                    "CUDA devices or ROCm devices now."
                )
            if not self.enable_expert_parallel:
                raise ValueError("enable_expert_parallel must be True to use EPLB.")
            # The EP group spans the TP x PCP x DP ranks. EPLB therefore needs
            # TP, PCP, or DP > 1.
            if (
                self.tensor_parallel_size
                * self.prefill_context_parallel_size
                * self.data_parallel_size
                <= 1
            ):
                raise ValueError(
                    "EPLB requires tensor, prefill-context, or data parallelism, "
                    f"but got TP={self.tensor_parallel_size}, "
                    f"PCP={self.prefill_context_parallel_size}, "
                    f"DP={self.data_parallel_size}."
                )
        else:
            if self.eplb_config.num_redundant_experts != 0:
                raise ValueError(
                    "num_redundant_experts is set to "
                    f"{self.eplb_config.num_redundant_experts} but EPLB is not "
                    "enabled. Either enable EPLB or unset "
                    "num_redundant_experts."
                )

        tp = self.tensor_parallel_size
        pcp = self.prefill_context_parallel_size
        dcp = self.decode_context_parallel_size
        if pcp == 1:
            # DCP reuses the TP ranks when PCP is disabled.
            if tp % dcp != 0:
                raise ValueError(f"tp_size={tp} must be divisible by dcp_size={dcp}.")
        elif dcp not in (1, pcp, tp * pcp):
            raise ValueError(
                "When PCP is enabled, DCP must be disabled, span the PCP "
                "axis, or span the full TP x PCP axis. "
                f"Got TP={tp}, PCP={pcp}, DCP={dcp}; valid DCP sizes are "
                f"{sorted({1, pcp, tp * pcp})}."
            )

        return self

    def set_dcp_defaults(
        self,
        comm_backend: DCPCommBackend = "ag_rs",
        q_replicate: bool = False,
    ) -> None:
        """Fill in the DCP options the user left unset.

        Models can set their preferred DCP settings by calling this from their
        `verify_and_update_config` hook.
        """
        if self.dcp_comm_backend is None:
            self.dcp_comm_backend = comm_backend
        if self.dcp_q_replicate is None:
            self.dcp_q_replicate = q_replicate

    @property
    def world_size_across_dp(self) -> int:
        """Process world size across TP, PCP, PP, and DP."""
        return self.world_size * self.data_parallel_size

    @property
    def use_ubatching(self) -> bool:
        return self.enable_dbo or self.ubatch_size > 1

    @property
    def num_ubatches(self) -> int:
        return 2 if self.enable_dbo else self.ubatch_size

    @property
    def local_engines_only(self) -> bool:
        """
        Client manages local+remote EngineCores in pure internal LB case.
        Client manages local EngineCores in hybrid and external LB case.
        """
        return self.data_parallel_external_lb or self.data_parallel_hybrid_lb

    def get_next_dp_init_port(self) -> int:
        """
        We might need to initialize process groups in multiple
        processes that is related to data parallelism,
        e.g. both in the worker and in the engine, which
        can live in different processes. To avoid port conflicts, we
        pop a new port from the prepared port list each time we need to
        initialize a new process group related to data parallelism.
        """
        if self._data_parallel_master_port_list:
            answer = self._data_parallel_master_port_list.pop()
        else:
            answer = self.data_parallel_master_port
            self.data_parallel_master_port += 1

        return answer

    def _pick_stateless_dp_port(self) -> tuple[int, socket.socket | None]:
        """Return ``(port, listen_socket)`` for DP group init.

        With a coord store, rank 0 binds a socket and publishes the port;
        others read it.  Without one, pops a pre-allocated port and
        returns ``listen_socket=None``.
        """
        if not self._coord_store_port:
            return self.get_next_dp_init_port(), None

        from vllm.distributed.utils import get_cached_tcp_store_client

        store = get_cached_tcp_store_client(
            self.data_parallel_master_ip, self._coord_store_port
        )

        key = "dp_master_port"
        if self.data_parallel_rank == 0:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind((self.data_parallel_master_ip, 0))
            s.listen()
            port = s.getsockname()[1]
            store.set(key, str(port).encode())
            return port, s
        else:
            return int(store.get(key).decode()), None

    @overload
    def stateless_init_dp_group(
        self, return_store: Literal[False] = ...
    ) -> ProcessGroup: ...
    @overload
    def stateless_init_dp_group(
        self, return_store: Literal[True] = ...
    ) -> tuple[ProcessGroup, Store]: ...
    def stateless_init_dp_group(
        self, return_store: bool = False
    ) -> ProcessGroup | tuple[ProcessGroup, Store]:
        # NOTE: In high-concurrency scenarios multiple processes
        # can pick the same (currently free) port through a race
        # condition when calling `get_open_port()`. When the first
        # process binds the port the others will subsequently fail
        # with `torch.distributed.DistNetworkError: EADDRINUSE`.
        # To make the initialization more robust we retry a few times
        # with a fresh port whenever this specific error is observed.
        from torch.distributed import DistNetworkError

        from vllm.distributed.utils import (
            stateless_init_torch_distributed_process_group,
        )

        max_retries = 5
        last_exc: Exception | None = None
        for _ in range(max_retries):
            try:
                port, listen_socket = self._pick_stateless_dp_port()
                # use gloo since the engine process might not have cuda device
                return stateless_init_torch_distributed_process_group(
                    self.data_parallel_master_ip,
                    port,
                    self.data_parallel_rank,
                    self.data_parallel_size,
                    backend="gloo",
                    return_store=return_store,
                    listen_socket=listen_socket,
                )
            except DistNetworkError as e:
                # We only want to retry when the root cause is EADDRINUSE.
                if "EADDRINUSE" in str(e):
                    logger.warning("Address already in use. Retrying with a new port.")
                    last_exc = e
                    continue  # try again with a new port
                raise e

        # If we get here all retries have failed.
        assert last_exc is not None
        raise last_exc

    # The all_reduce at the end of attention (during o_proj) means that
    # inputs are replicated across each rank of the tensor parallel group.
    # If using expert-parallelism, replicated tokens results in useless
    # duplicate computation and communication.
    #
    # In this case, ensure the input to the experts is sequence parallel
    # to avoid the excess work.
    #
    @property
    def use_sequence_parallel_moe(self) -> bool:
        return (
            self.all2all_backend
            in (
                "allgather_reducescatter",
                "deepep_high_throughput",
                "deepep_low_latency",
                "flashinfer_nvlink_one_sided",
                "mori_high_throughput",
                "mori_low_latency",
                "nixl_ep",
            )
            and self.enable_expert_parallel
            and self.tensor_parallel_size > 1
            and self.data_parallel_size > 1
        )

    @property
    def use_all2all(self) -> bool:
        return (
            self.data_parallel_size > 1
            or self.use_sequence_parallel_moe
            or (self.enable_expert_parallel and self.prefill_context_parallel_size > 1)
        )

    @property
    def use_batched_dp_moe(self) -> bool:
        return (
            self.all2all_backend
            in (
                "deepep_low_latency",
                "nixl_ep",
            )
            and self.enable_expert_parallel
            and self.data_parallel_size > 1
        )

    @property
    def node_rank_within_dp(self) -> int:
        return self.node_rank % self.nnodes_within_dp

    @property
    def nnodes_within_dp(self) -> int:
        if self.nnodes == 1:
            return 1
        data_parallel_node_size = (
            self.data_parallel_size // self.data_parallel_size_local
        )
        return self.nnodes // data_parallel_node_size

    @property
    def local_world_size(self) -> int:
        return self.world_size // self.nnodes_within_dp

    @staticmethod
    def has_unfinished_dp(dp_group: ProcessGroup, has_unfinished: bool) -> bool:
        tensor = torch.tensor([has_unfinished], dtype=torch.int32, device="cpu")
        # dp rank 0: has_unfinished_seqs=True
        # dp rank 1: has_unfinished_seqs=False
        # aggregated: has_unfinished_seqs=True
        # so this is an OR operation, i.e. MAX in integers
        torch.distributed.all_reduce(tensor, op=ReduceOp.MAX, group=dp_group)
        aggregated_has_unfinished = bool(tensor.item())
        return aggregated_has_unfinished

    @staticmethod
    def sync_dp_state(
        dp_group: ProcessGroup, has_unfinished: bool, pending_pause: bool
    ) -> tuple[bool, bool]:
        """Combined all-reduce for DP state synchronization.

        Uses a single SUM all-reduce on a 2-element tensor:
          [0] = 1 if this rank has unfinished work, else 0.
                SUM > 0 ≡ logical OR across ranks → any rank has work.
          [1] = 1 if this rank has a pending pause request, else 0.
                SUM == dp_size ≡ all ranks reached pause consensus.

        has_unfinished_global is true if any rank has unfinished work,
        or if some ranks are waiting for a pause consensus.

        Returns:
            (has_unfinished_global, pause_consensus)
        """
        tensor = torch.tensor(
            [int(has_unfinished), int(pending_pause)], dtype=torch.int32, device="cpu"
        )
        torch.distributed.all_reduce(tensor, op=ReduceOp.SUM, group=dp_group)
        dp_size = dp_group.size()
        pause_count = tensor[1].item()
        has_unfinished_global = tensor[0].item() > 0 or pause_count % dp_size != 0
        return has_unfinished_global, pause_count == dp_size

    @staticmethod
    def sync_kv_cache_memory_size(dp_group: ProcessGroup, kv_cache_memory: int) -> int:
        if kv_cache_memory == -1:
            kv_cache_memory = torch.iinfo(torch.int64).max
        tensor = torch.tensor([kv_cache_memory], dtype=torch.int64, device="cpu")
        # we cannot use broadcast for stateless dp group since it depends
        # on global rank
        torch.distributed.all_reduce(tensor, op=ReduceOp.MIN, group=dp_group)
        return tensor.item()

    def compute_hash(self):
        """
        Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.

        This hash is also used for DP worker configuration validation
        to prevent hangs from mismatched collective communication patterns.
        """
        ignored_factors = {
            # Derived/runtime topology, networking, or launch details
            "data_parallel_rank",
            "data_parallel_rank_local",
            "data_parallel_size_local",
            "data_parallel_index",
            "data_parallel_backend",
            "data_parallel_external_lb",
            "data_parallel_hybrid_lb",
            "data_parallel_master_ip",
            "data_parallel_master_port",
            "_data_parallel_master_port_list",
            "_coord_store_port",
            "data_parallel_rpc_port",
            "rank",
            "master_addr",
            "master_port",
            "node_rank",
            "nnodes",
            "max_parallel_loading_workers",
            "disable_custom_all_reduce",
            "ray_workers_use_nsight",
            "ray_runtime_env",
            "placement_group",
            "distributed_executor_backend",
            "worker_cls",
            "sd_worker_cls",
            "worker_extension_cls",
            "_api_process_count",
            "_api_process_rank",
            # NUMA binding is per-rank host-side memory locality; it does
            # not affect collective-communication semantics. When numa_bind
            # is enabled with auto-detection, each DP rank stores its own
            # NUMA node in numa_bind_nodes (see vllm/utils/numa_utils.py
            # `_get_numa_node`), which would otherwise diverge the DP hash.
            "numa_bind",
            "numa_bind_nodes",
            "numa_bind_cpus",
            "assigned_physical_gpu_ids",
        }

        from vllm.config.utils import get_hash_factors, hash_factors

        factors = get_hash_factors(self, ignored_factors)
        return hash_factors(factors)

    def __post_init__(self) -> None:
        # Continue with the rest of the initialization
        self.world_size = (
            self.pipeline_parallel_size
            * self.tensor_parallel_size
            * self.prefill_context_parallel_size
        )

        if self.distributed_executor_backend == "external_launcher":
            logger.info("Using external launcher for distributed inference.")
            self.world_size *= self.data_parallel_size

        if self.enable_elastic_ep:
            if not self.enable_eplb:
                raise ValueError("Elastic EP is only supported with enable_eplb=True.")
            if self.pipeline_parallel_size > 1:
                raise ValueError(
                    "Elastic EP is not supported with pipeline parallelism "
                    f"(pipeline_parallel_size={self.pipeline_parallel_size})."
                )
            if self.data_parallel_external_lb or self.data_parallel_hybrid_lb:
                raise NotImplementedError(
                    "Elastic EP is not compatible with data_parallel_external_lb "
                    "or data_parallel_hybrid_lb. Elastic EP relies on a single API "
                    "server and core client to coordinate scale up/down."
                )
            if self.eplb_config.use_async:
                from vllm.distributed.nixl_utils import is_nixl_available

                if not is_nixl_available():
                    raise ValueError(
                        "Elastic EP with async EPLB requires the NIXL "
                        "package. Either install NIXL or set "
                        "--eplb-config.use_async=false."
                    )

        if self.data_parallel_size > 1 or self.data_parallel_size_local == 0:
            # Data parallel was specified in the engine args.
            if self.distributed_executor_backend == "external_launcher":
                # For external launcher,
                # we need to set the data parallel rank automatically
                self.data_parallel_rank = int(os.environ["RANK"]) // (
                    self.world_size // self.data_parallel_size
                )
                logger.info(
                    "Set data_parallel_rank to %d automatically.",
                    self.data_parallel_rank,
                )
            if not self.enable_elastic_ep:
                if not self._data_parallel_master_port_list:
                    self._data_parallel_master_port_list = get_open_ports_list(5)
                self.data_parallel_master_port = (
                    self._data_parallel_master_port_list.pop()
                )

            if not (0 <= self.data_parallel_rank < self.data_parallel_size):
                raise ValueError(
                    f"data_parallel_rank ({self.data_parallel_rank})"
                    f" must be in the range [0, {self.data_parallel_size})"
                )
        else:
            # Otherwise fall back to env vars (e.g. for offline SPMD case).
            self.data_parallel_size = envs.VLLM_DP_SIZE
            self.data_parallel_rank = envs.VLLM_DP_RANK
            self.data_parallel_rank_local = envs.VLLM_DP_RANK_LOCAL
            self.data_parallel_master_ip = envs.VLLM_DP_MASTER_IP
            self.data_parallel_master_port = envs.VLLM_DP_MASTER_PORT

            if self.data_parallel_size > 1 and self.is_moe_model is False:
                raise ValueError(
                    "Offline data parallel mode is not supported/useful"
                    " for dense models."
                )

        max_dp_size = self.elastic_ep_max_dp_size
        self.elastic_ep_max_dp_size = (
            max_dp_size
            if self.enable_elastic_ep and max_dp_size is not None
            else self.data_parallel_size
        )
        if self.elastic_ep_max_dp_size < self.data_parallel_size:
            raise ValueError(
                "--elastic-ep-max-dp-size must be greater than or equal to "
                f"the initial data_parallel_size ({self.data_parallel_size})."
            )

        self.data_parallel_index = self.data_parallel_rank

        if self.distributed_executor_backend == "external_launcher":
            os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
            logger.info("Disabling V1 multiprocessing for external launcher.")

        if self.distributed_executor_backend is None and self.world_size_across_dp > 1:
            # We use multiprocessing by default if world_size fits on the
            # current node and we aren't in a ray placement group.

            from vllm.v1.executor import ray_utils

            backend: DistributedExecutorBackend = "mp"
            ray_found = ray_utils.ray_is_available()
            if current_platform.is_tpu() and envs.VLLM_XLA_USE_SPMD:
                backend = "uni"
            elif current_platform.is_cuda() and self.nnodes > 1:
                backend = "mp"
            elif (
                current_platform.is_cuda()
                and current_platform.device_count() < self.world_size
            ):
                gpu_count = current_platform.device_count()
                raise ValueError(
                    f"World size ({self.world_size}) is larger than the number of "
                    f"available GPUs ({gpu_count}) in this node. If this is "
                    "intentional and you are using:\n"
                    "- ray, set '--distributed-executor-backend ray'.\n"
                    "- multiprocessing, set '--nnodes' appropriately."
                )
            elif self.data_parallel_backend == "ray":
                logger.info(
                    "Using ray distributed inference because "
                    "data_parallel_backend is ray"
                )
                backend = "ray"
            elif ray_found:
                if self.placement_group:
                    backend = "ray"
                else:
                    from ray import is_initialized as ray_is_initialized

                    if ray_is_initialized():
                        from ray.util import get_current_placement_group

                        if get_current_placement_group():
                            backend = "ray"
            self.distributed_executor_backend = backend
            logger.debug("Defaulting to use %s for distributed inference", backend)

        if self.distributed_executor_backend is None and self.world_size == 1:
            self.distributed_executor_backend = "uni"

        if self.max_parallel_loading_workers is not None:
            logger.warning(
                "max_parallel_loading_workers is currently "
                "not supported and will be ignored."
            )
        allowed_backends = ("mp", "uni", "external_launcher")
        if (
            self.distributed_executor_backend not in allowed_backends
            and self.nnodes > 1
        ):
            raise ValueError(
                "nnodes > 1 can only be set when distributed executor "
                "backend is mp, uni or external_launcher."
            )

        if self.enable_eplb and self.eplb_config.communicator is None:
            # Prefer NIXL when available: zero-copy RDMA reads, compatible
            # with both async EPLB and elastic EP.
            # Fallbacks: pynccl for elastic EP (stateless groups need it),
            # torch_gloo for static EP.  torch_nccl is avoided because NCCL
            # is incompatible with async EPLB (multi-stream conflicts) and
            # batched isend/irecv hangs under high load.
            # See https://github.com/pytorch/pytorch/issues/174288
            from vllm.distributed.nixl_utils import is_nixl_available

            if is_nixl_available():
                self.eplb_config.communicator = "nixl"
            elif self.enable_elastic_ep:
                self.eplb_config.communicator = "pynccl"
            else:
                self.eplb_config.communicator = "torch_gloo"

    @property
    def use_ray(self) -> bool:
        return self.distributed_executor_backend == "ray" or (
            isinstance(self.distributed_executor_backend, type)
            and getattr(self.distributed_executor_backend, "uses_ray", False)
        )

    @model_validator(mode="after")
    def _verify_args(self) -> Self:
        # Lazy import to avoid circular import
        from vllm.v1.executor import Executor

        # Enable batch invariance settings if requested
        if envs.VLLM_BATCH_INVARIANT:
            self.disable_custom_all_reduce = True

        if (
            self.distributed_executor_backend is not None
            and not isinstance(self.distributed_executor_backend, str)
            and not (
                isinstance(self.distributed_executor_backend, type)
                and issubclass(self.distributed_executor_backend, Executor)
            )
        ):
            raise ValueError(
                "Unrecognized distributed executor backend "
                f"{self.distributed_executor_backend}. Supported "
                "values are 'ray', 'mp' 'uni', 'external_launcher', "
                " custom Executor subclass or its import path."
            )
        if self.use_ray:
            from vllm.v1.executor import ray_utils

            ray_utils.assert_ray_available()

        if not current_platform.use_custom_allreduce():
            self.disable_custom_all_reduce = True
            logger.debug(
                "Disabled the custom all-reduce kernel because it is not "
                "supported on current platform."
            )
        if self.ray_workers_use_nsight and not self.use_ray:
            raise ValueError(
                "Unable to use nsight profiling unless workers run with Ray."
            )

        # A batch below one token per microbatch cannot be split, so the
        # thresholds have to keep it out rather than the split having to cope.
        if self.use_ubatching and (
            min(self.dbo_decode_token_threshold, self.dbo_prefill_token_threshold)
            < self.num_ubatches
        ):
            raise ValueError(
                "dbo_decode_token_threshold and dbo_prefill_token_threshold must "
                f"be at least the number of microbatches ({self.num_ubatches})."
            )

        return self

    def reconfigure_for_independent_dp_rank(self) -> None:
        """Reconfigure for a single independent non-MoE DP rank."""
        # Capture these before changing DP fields.
        nnodes = self.nnodes_within_dp
        node_rank = self.node_rank_within_dp
        self.data_parallel_size = 1
        self.data_parallel_size_local = 1
        self.data_parallel_rank = 0
        self.nnodes = nnodes
        self.node_rank = node_rank
