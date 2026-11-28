# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from dataclasses import InitVar
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from pydantic import Field, field_validator
from typing_extensions import Self

from vllm.config.utils import config
from vllm.logger import init_logger
from vllm.utils.hashing import safe_hash
from vllm.utils.import_utils import resolve_obj_by_qualname

if TYPE_CHECKING:
    from vllm.v1.core.sched.interface import SchedulerInterface

logger = init_logger(__name__)

RunnerType = Literal["generate", "pooling", "draft"]
SchedulerPolicy = Literal["fcfs", "priority"]


@config
class SchedulerConfig:
    """Scheduler configuration."""
    # =========================================================================
    # SchedulerConfig 核心职责概述（对比 V0 与 V1 统一调度架构）：
    # 控制 vLLM V1 调度器（Scheduler / AsyncScheduler）的准入控制、批处理 Token 预算、
    # Chunked Prefill 行为、排队过载保护、多模态 Encoder 预算以及流式返回频率。
    #
    # 与 V0 (0.6.x) 的本质变化：
    # 1. 废除 Prefill 与 Decode 阶段隔离：V1 每步只有一个统一的 Token 预算（max_num_batched_tokens），
    #    先为 Running 队列中已有请求分配待计算的 Token（可能是 Decode 的 1 个 Token，也可能是
    #    未完成的 Prefill Chunk），再用剩余预算从 Waiting 队列拉取新请求做 Chunked Prefill。
    # 2. 原生支持异步流水线调度（AsyncScheduler）：在 GPU 跑第 t 步前向时，CPU 并发提前完成
    #    第 t+1 步的调度与元数据拼装，消除每步之间的 Host 侧调度空洞（GPU Bubble）。
    # =========================================================================

    # [max_model_len] 初始化仅参变量（InitVar，不持久化保存在本对象中，真值存于 ModelConfig）。
    # 仅在 __post_init__ 中用于校验 max_num_batched_tokens 与 long_prefill_token_threshold 是否越界。
    max_model_len: InitVar[int]
    """Maximum length of a sequence (including prompt and generated text).

    Note: This is stored in the ModelConfig, and is used only here to
    provide fallbacks and validate other attributes."""

    # [is_encoder_decoder] 初始化仅参变量（InitVar，真值存于 ModelConfig）。
    # 若模型为 Encoder-Decoder 架构，__post_init__ 会自动关闭其不支持的 Chunked Prefill。
    is_encoder_decoder: InitVar[bool]
    """True if the model is an encoder-decoder model.

    Note: This is stored in the ModelConfig, and is used only here to
    disable chunked prefill and prefix caching for encoder-decoder models.
    """

    # 供单元测试直接实例化时使用的默认常量；实际生产入口由 EngineArgs.create_engine_config 按平台动态设定
    DEFAULT_MAX_NUM_BATCHED_TOKENS: ClassVar[int] = 2048
    DEFAULT_MAX_NUM_BATCHED_TOKENS_FOR_BATCHED_DP: ClassVar[int] = 256
    DEFAULT_MAX_NUM_SEQS: ClassVar[int] = 128

    # [runner_type] 模型运行器任务类型："generate"（自回归文本生成）、"pooling"（向量嵌入/重排/分类）
    # 或 "draft"（投机解码草稿模型）。
    runner_type: RunnerType = "generate"
    """The runner type to launch for the model."""

    # [max_num_batched_tokens] 单次引擎步进（Step）允许拼入同一个前向 Batch 的最大总 Token 数上限。
    # - 它是 V1 统一调度的核心预算阀门，同时决定峰值激活显存、LoRA 静态缓冲区尺寸与编译图索引位宽（参与 compute_hash）。
    # - 调大可提高长文本 Prefill 吞吐，但会增加单步耗时（推高 Decode 的步间延迟 ITL）及激活显存；调小则优先保障低 ITL。
    max_num_batched_tokens: int = Field(default=DEFAULT_MAX_NUM_BATCHED_TOKENS, ge=1)
    """Maximum number of tokens that can be processed in a single iteration.

    The default value here is mainly for convenience when testing.
    In real usage, this should be set in `EngineArgs.create_engine_config`.
    """

    # [max_num_scheduled_tokens] 调度器单步最多允许签发（Issue）调度的 Token 数。
    # 通常等于 max_num_batched_tokens；但在投机解码等执行器会向 Batch 额外追加候选 Token 的场景下，
    # 该值会设得小于 max_num_batched_tokens，预留出追加空间以防突破模型单步最大容量。
    max_num_scheduled_tokens: int | None = Field(default=None, ge=0)
    """Maximum number of tokens that the scheduler may issue in a single iteration.
    
    This is usually equal to max_num_batched_tokens, but can be smaller in cases
    when the model might append tokens into the batch (such as speculative decoding).
    Defaults to max_num_batched_tokens."""

    # [max_num_seqs] 单个 DP Rank 在单次迭代中最多同时处于 Running 状态的并发序列（请求）数上限。
    # 决定 Worker 侧按请求维度预分配的静态张量（如采样参数表、block_table 行数）大小，参与 compute_hash。
    max_num_seqs: int = Field(default=DEFAULT_MAX_NUM_SEQS, ge=1)
    """Maximum number of sequences to be processed in a single iteration.

    The default value here is mainly for convenience when testing.
    In real usage, this should be set in `EngineArgs.create_engine_config`.
    """

    # [long_prefill_token_threshold] Chunked Prefill 下的“长 Prompt 判定阈值”（Token 数）。
    # 默认 0 表示不限制；设为正整数时，对长度超过阈值的长 Prompt 限制其单步可占用的预填充预算，
    # 防止单条超长请求吃光整步 Token 预算而阻塞排在后面的短 Prompt 请求（优化短请求 TTFT）。
    long_prefill_token_threshold: int = Field(default=0, ge=0)
    """For chunked prefill, a request is considered long if the prompt is
    longer than this number of tokens. 0 disables the cap (default)."""

    # [max_num_queued_reqs] 在线服务（API Server 进程侧）跨所有 DP Rank 统计的在途请求总数上限（Waiting + Running）。
    # 默认 None 不限制；超限时直接向客户端快速返回 HTTP 503 拒绝新请求，作为防止队列无限堆积的全局过载保护阀。
    max_num_queued_reqs: int | None = Field(default=None, ge=0)
    """Maximum number of requests that can be in-flight (waiting or running)
    at the same time, or None for no limit. When the limit is reached, new
    requests are rejected with HTTP 503 so the client can retry on another
    instance. This bounds vLLM's otherwise unbounded request queue and is
    primarily a coarse capacity valve.

    Unlike ``max_num_seqs``, which applies per data-parallel rank, this
    limit is enforced in the API server process and counts in-flight
    requests across all DP ranks it routes to. Size it as roughly
    ``data_parallel_size * max_num_seqs`` plus the desired queue depth if
    it should not bind before per-rank admission does."""

    # [max_num_queued_tokens] 在线服务（API Server 侧）当前所有处于 Prefill 阶段请求的 Prompt Token 总积压上限。
    # 默认 None 不限制；用于首字延迟（TTFT）SLA/QoS 保护：可按 `目标TTFT * 集群总Prefill吞吐` 设置，
    # 一旦 Prefill 积压量超出延迟目标即返回 HTTP 503 让上游网关切流到空闲实例。
    max_num_queued_tokens: int | None = Field(default=None, ge=0)
    """Maximum total prompt tokens of requests currently in the prefill
    phase, or None for no limit. When the limit is reached, new requests
    are rejected with HTTP 503.

    This is a TTFT QoS mechanism: by setting it to
    ``target_TTFT * prefill_throughput`` you reject requests when the
    prefill backlog would exceed the latency target.  In a disaggregated
    prefill-decode setup this maps directly to the prefill pool's
    capacity.

    Like ``max_num_queued_reqs``, this limit is enforced in the API
    server process and covers the prefill backlog across all DP ranks it
    routes to, so ``prefill_throughput`` in the formula above is the
    aggregate throughput of the deployment.

    Note: the count is conservative.  A partially prefilled request
    still contributes its full ``prompt_len`` until it transitions out
    of the prefill phase, because the scheduler's per-iteration
    ``num_computed_tokens`` progress is not propagated to the API
    server process during prefill (``EngineCoreOutput`` is only
    emitted once the request starts producing tokens).  Similarly,
    prefix-cache hits (``num_cached_tokens``) are only known to the
    OutputProcessor after prefill completes.  This overestimates the
    real backlog, causing earlier rejection than strictly necessary
    — the safe direction for QoS.  The impact is limited to long
    prompts under chunked prefill; short prompts that prefill in a
    single iteration are unaffected."""

    # [enable_chunked_prefill] 是否启用分块预填充（Chunked Prefill），V1 默认开启（True）。
    # 开启后长 Prompt 会按每步剩余的 max_num_batched_tokens 切分成多个小块逐步计算，并与正在 Decode
    # 的老请求同批混合执行，既消除了长 Prefill 阻塞 Decode 的延迟毛刺，又严格封顶了峰值激活显存。
    enable_chunked_prefill: bool = True
    """If True, prefill requests can be chunked based
    on the remaining `max_num_batched_tokens`.

    The default value here is mainly for convenience when testing.
    In real usage, this should be set in `EngineArgs.create_engine_config`.
    """

    # [is_multimodal_model] 当前模型是否为多模态模型；若是，调度器会启用多模态 Encoder 计算预算与特征缓存管理。
    is_multimodal_model: bool = False
    """True if the model is multimodal."""

    # TODO (ywang96): Make this configurable.
    # [max_num_encoder_input_tokens] V1 多模态视觉/音频 Encoder 单步最大输入 Token 计算预算。
    # 内部自动初始化为 max_num_batched_tokens（若单张多模态输入的最大嵌入长度更大，后续会自动上调）。
    max_num_encoder_input_tokens: int = Field(init=False)
    """Multimodal encoder compute budget, only used in V1.

    NOTE: This is not currently configurable. It will be overridden by
    max_num_batched_tokens in case max multimodal embedding size is larger."""

    # TODO (ywang96): Make this configurable.
    # [encoder_cache_size] V1 Worker 侧多模态 Encoder 输出特征缓存（EncoderCacheManager）容量（Token 数）。
    # 用于在 Chunked Prefill 跨多步处理同一多模态请求时暂存 ViT 输出特征，避免重复执行视觉编码。
    encoder_cache_size: int = Field(init=False)
    """Multimodal encoder cache size, only used in V1.

    NOTE: This is not currently configurable. It will be overridden by
    max_num_batched_tokens in case max multimodal embedding size is larger."""

    # [policy] 请求调度排序策略：
    # - "fcfs"（默认）：先来先服务，按请求到达时间顺序调度（抢占时后到者先被踢出）；
    # - "priority"：按请求携带的 priority 数值优先级调度（数值越小优先级越高，同优先级按到达时间排）。
    policy: SchedulerPolicy = "fcfs"
    """The scheduling policy to use:

    - "fcfs" means first come first served, i.e. requests are handled in order 
      of arrival.
    - "priority" means requests are handled based on given priority (lower
      value means earlier handling) and time of arrival deciding any ties)."""

    # [disable_chunked_mm_input] 开启 Chunked Prefill 时，是否禁止将同一个多模态媒体项（如同一张图
    # 对应的连续图像占位 Token IIIIIIIIII）拆散到两个迭代步里。设为 True 时保证整张图在同一步完整调度。
    disable_chunked_mm_input: bool = False
    """If set to true and chunked prefill is enabled, we do not want to
    partially schedule a multimodal item. Only used in V1
    This ensures that if a request has a mixed prompt
    (like text tokens TTTT followed by image tokens IIIIIIIIII) where only
    some image tokens can be scheduled (like TTTTIIIII, leaving IIIII),
    it will be scheduled as TTTT in one step and IIIIIIIIII in the next."""

    # scheduler class or path. "vllm.v1.core.sched.scheduler.Scheduler"
    # (default) or "mod.custom_class".
    # [scheduler_cls] 自定义调度器类或模块路径字符串。默认 None 时由 get_scheduler_cls() 自动决定：
    # 若 async_scheduling=True 则使用 AsyncScheduler，否则使用标准同步 Scheduler。
    scheduler_cls: str | type[object] | None = None
    """The scheduler class to use. "vllm.v1.core.sched.scheduler.Scheduler" is
    the default scheduler. Can be a class directly or the path to a class of
    form "mod.custom_class"."""

    # [disable_hybrid_kv_cache_manager] 是否禁用混合 KV Cache 管理器。
    # 对同时含 Full Attention 与 Sliding Window / Mamba 层的混合模型，V1 默认按层组差异化回收与分配块以省显存；
    # 设为 True 则退化为所有层统一分配相同大小的 KV Cache；None 表示由系统根据环境自动决定。
    disable_hybrid_kv_cache_manager: bool | None = None
    """If set to True, KV cache manager will allocate the same size of KV cache
    for all attention layers even if there are multiple type of attention layers
    like full attention and sliding window attention.
    If set to None, the default value will be determined based on the environment
    and starting configuration.
    """

    # [scheduler_reserve_full_isl] 准入新请求进入 Running 队列前，是否要求当前可用 KV Cache 能放得下该请求的
    # 完整输入序列长度（Full Input Sequence Length, ISL），而非仅仅够放第一个 Chunk。
    # 默认 True，可防止 Chunked Prefill 盲目放行过多长请求导致后续 Chunk 显存耗尽并引发频繁抢占抖动。
    scheduler_reserve_full_isl: bool = True
    """If True, the scheduler checks whether the full input sequence length
    fits in the KV cache before admitting a new request, rather than only
    checking the first chunk. Prevents over-admission and KV cache thrashing
    with chunked prefill."""

    # [watermark] KV Cache 空闲水位线比例，范围 [0.0, 1.0)，默认 0.0（关闭）。
    # 准入新请求或恢复被抢占请求时，强制保留 `watermark * 总块数` 的空闲缓冲块给已在跑的请求后续吐词用，减少抢占。
    watermark: float = Field(default=0.0, ge=0.0, lt=1.0)
    """Fraction of total KV cache blocks to keep free (the watermark) when
    admitting waiting or preempted requests into the running queue. This headroom
    helps avoid frequent KV cache eviction and the resulting repeated preemption
    of requests when GPU memory is scarce. Must be in the range [0.0, 1.0); 0.0
    (the default) disables the watermark."""

    # [prefill_schedule_interval] 数据并行（DP）场景下的新 Prefill 请求准入步数间隔（默认 1 表示每步都可准入）。
    # 设为 N > 1 时，所有 DP Rank 对齐每 N 步才集中准入一次 Prefill，其余步纯跑快速 Decode，改善跨 DP 步耗时均衡。
    prefill_schedule_interval: int = Field(default=1, ge=1)
    """For data-parallel deployments, only admit new prefill requests
    once every N engine steps, aligned across DP ranks, to better balance
    per-step forward-pass times."""

    # [async_scheduling] 是否启用异步流水线调度（AsyncScheduler）。
    # 开启后 CPU 在等待 GPU 执行当前步前向的同时提前调度下一步，显著消除 GPU 算子间的 Host 空闲气泡；设为 False 则强制同步调度。
    async_scheduling: bool | None = None
    """If set to False, disable async scheduling. Async scheduling helps to
    avoid gaps in GPU utilization, leading to better latency and throughput.
    """

    # [stream_interval] 流式输出（Streaming）的返回间隔（每累积多少个新生成 Token 推送一次）。
    # 默认 1（逐 Token 实时流式推送，交互最顺滑）；调大（如 10）可合并多次 Detokenize 与 IPC 通信，降低 Host 开销并提高吞吐。
    stream_interval: int = Field(default=1, ge=1)
    """The interval (or buffer size) for streaming in terms of token length.
    A smaller value (1) makes streaming smoother by sending each token immediately,
    while a larger value (e.g., 10) reduces host overhead and may increase throughput
    by batching multiple tokens before sending."""

    @staticmethod
    def default_factory(**kwargs):
        """
        Factory method to create `SchedulerConfig` with default values for `InitVar`s.
        """
        if "max_model_len" not in kwargs:
            kwargs["max_model_len"] = 8192
        if "is_encoder_decoder" not in kwargs:
            kwargs["is_encoder_decoder"] = False
        return SchedulerConfig(**kwargs)

    def get_scheduler_cls(self) -> type["SchedulerInterface"]:
        if self.scheduler_cls is None:
            if self.async_scheduling:
                from vllm.v1.core.sched.async_scheduler import AsyncScheduler

                return AsyncScheduler
            from vllm.v1.core.sched.scheduler import Scheduler

            return Scheduler

        # The first half of this warning can be removed once the Scheduler interface is
        # finalized and we can maintain support for scheduler classes that implement it
        logger.warning_once(
            "Using custom scheduler class %s. This scheduler interface is not public "
            "and compatibility may not be maintained. If you have subclassed Scheduler "
            "instead of AsyncScheduler, you will see degraded performance due to async "
            "scheduling being disabled.",
            self.scheduler_cls,  # type: ignore[arg-type]
        )
        if not isinstance(self.scheduler_cls, str):
            return cast(type["SchedulerInterface"], self.scheduler_cls)
        return resolve_obj_by_qualname(self.scheduler_cls)

    def compute_hash(self) -> str:
        """
        WARNING: Whenever a new field is added to this config,
        ensure that it is included in the factors list if
        it affects the computation graph.

        Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.
        """
        factors: list[Any] = []

        # max_num_batched_tokens need to be included in the hash due
        # to two reasons:
        # 1. LoRA creates static buffers based on max_num_batched_tokens.
        #   The tensor sizes and strides get captured in the torch.compile
        #   graph explicitly.
        # 2. Inductor decides whether using 32-bit or 64-bit indexing integer
        #   based on the data sizes. `max_num_batched_tokens` has an
        #   impact on that. For more details, please check
        #   https://github.com/vllm-project/vllm/issues/29585
        factors.append(self.max_num_batched_tokens)

        # PLE and other model components allocate static per-request buffers.
        # Their shapes are captured in compiled graphs.
        factors.append(self.max_num_seqs)

        hash_str = safe_hash(str(factors).encode(), usedforsecurity=False).hexdigest()
        return hash_str

    @field_validator("scheduler_cls", "async_scheduling", mode="wrap")
    @classmethod
    def _skip_none_validation(cls, value: Any, handler: Callable) -> Any:
        """Skip validation if the value is `None` when initialisation is delayed."""
        return None if value is None else handler(value)

    def __post_init__(self, max_model_len: int, is_encoder_decoder: bool) -> None:
        if is_encoder_decoder:
            # Chunked prefill should be disabled for encoder-decoder models.
            self.disable_chunked_mm_input = True
            self.enable_chunked_prefill = False
            self.long_prefill_token_threshold = 0
            logger.info(
                "Encoder-decoder models do not support chunked prefill nor"
                " prefix caching; disabling both."
            )

        self.max_num_encoder_input_tokens = self.max_num_batched_tokens
        self.encoder_cache_size = self.max_num_batched_tokens

        if self.enable_chunked_prefill:
            logger.info_once(
                "Chunked prefill is enabled with max_num_batched_tokens=%d.",
                self.max_num_batched_tokens,
            )

        self.verify_max_model_len(max_model_len)

    def verify_max_model_len(self, max_model_len: int) -> Self:
        if (
            self.max_num_batched_tokens < max_model_len
            and not self.enable_chunked_prefill
        ):
            raise ValueError(
                f"max_num_batched_tokens ({self.max_num_batched_tokens}) is "
                f"smaller than max_model_len ({max_model_len}). "
                "This effectively limits the maximum sequence length to "
                "max_num_batched_tokens and makes vLLM reject longer "
                "sequences. Please increase max_num_batched_tokens or "
                "decrease max_model_len."
            )

        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError(
                f"max_num_batched_tokens ({self.max_num_batched_tokens}) must "
                "be greater than or equal to max_num_seqs "
                f"({self.max_num_seqs})."
            )

        if self.max_num_batched_tokens > self.max_num_seqs * max_model_len:
            logger.warning(
                "max_num_batched_tokens (%d) exceeds max_num_seqs "
                "* max_model_len (%d). This may lead to unexpected behavior.",
                self.max_num_batched_tokens,
                self.max_num_seqs * max_model_len,
            )

        if self.long_prefill_token_threshold > max_model_len:
            raise ValueError(
                "long_prefill_token_threshold "
                f"({self.long_prefill_token_threshold}) cannot be greater "
                f"than the max_model_len ({max_model_len})."
            )

        return self
