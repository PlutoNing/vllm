# vLLM 版本特性与核心类名演进索引（v0.6.1.post1 -> v0.30.0）

> 基于本地 Git 仓库真实 Tag 树扫描提取（聚焦引擎、调度、KV Cache、Worker、分布式/PD 分离、投机解码、编译优化与 CPU 后端；略去常规单模型适配与细碎 Bugfix）。

## 阶段锚点速览
- **`v0.6.2 ~ v0.10.0`**：V0 与 V1 双轨并存；V1 核心调度、BlockPool、多进程 ZMQ、MLA、PD 分离连接器逐步成型。
- **`v0.11.0 ~ v0.15.0`**：彻底移除 V0 引擎；引入 GPU Model Runner V2、Hybrid KV Cache、配置系统模块化、MoE 路由重构。
- **`v0.16.0 ~ v0.21.0`**：编译 Pass 体系化、RL 权重同步、弹性 EP、通用可插拔 CPU KV Offload、RayExecutorV2、3FS/Mooncake 存储连接器。
- **`v0.22.0 ~ v0.30.0`**：合入 Rust 前端（`vllm-rs`）、CPU Model Runner V2、多级分层 KV Offload（FS/Obj/P2P/KVCR）、插件化 Speculator、容错看门狗与准入控制。

---

## v0.6.2 ~ v0.6.6 (2024-12-26)
- **新增 (Added)**
  - V1 引擎多进程核心与客户端：`AsyncLLM` (`vllm/v1/engine/async_llm.py`)、`EngineCore` / `EngineCoreProc` (`vllm/v1/engine/core.py`)、`EngineCoreClient` / `InprocClient` / `SyncMPClient` / `AsyncMPClient` (`vllm/v1/engine/core_client.py`)
  - V1 初代统一调度器与 KV 管理：`Scheduler` / `SchedulerOutput` / `NewRequestData` (`vllm/v1/core/scheduler.py`)、`KVCacheManager` (`vllm/v1/core/kv_cache_manager.py`)、`FreeKVCacheBlockQueue` / `KVCacheBlock` (`vllm/v1/core/kv_cache_utils.py`)、`EncoderCacheManager` (`vllm/v1/core/encoder_cache_manager.py`)
  - V1 Worker 与执行器：`Worker` (`vllm/v1/worker/gpu_worker.py`)、`GPUModelRunner` (`vllm/v1/worker/gpu_model_runner.py`)、`InputBatch` / `CachedRequestState` (`vllm/v1/worker/gpu_input_batch.py`)、`Executor` (`vllm/v1/executor/abstract.py`)、`MultiprocExecutor` / `WorkerProc` (`vllm/v1/executor/multiproc_executor.py`)
  - `torch.compile` 与 Inductor Pass 框架：`CompilationConfig` / `CompilationLevel` (`vllm/config.py`)、`VllmInductorPass` (`vllm/compilation/vllm_inductor_pass.py`)、`PostGradPassManager` (`vllm/compilation/pass_manager.py`)、`AlwaysHitShapeEnv` (`vllm/compilation/backends.py`)
  - 独立 Beam Search 模块：`BeamSearchSequence` / `BeamSearchInstance` / `BeamSearchOutput` (`vllm/beam_search.py`)、`BeamSearchParams` (`vllm/sampling_params.py`)
  - V0 统一块管理器：`SelfAttnBlockSpaceManager` (`vllm/core/block_manager.py`)、`PlaceholderBlockSpaceManager` (`vllm/core/placeholder_block_space_manager.py`)
  - Mooncake PD 分离传输支持：`MooncakePipe` (`vllm/distributed/kv_transfer/kv_pipe/mooncake_pipe.py`)
- **删除 (Removed)**
  - 旧 V0 V1/V2 拆分块管理器：`BlockSpaceManagerV1` / `CachedBlockAllocator` / `UncachedBlockAllocator` (`vllm/core/block_manager_v1.py`)、`BlockSpaceManagerV2` (`vllm/core/block_manager_v2.py`)、`PhysicalTokenBlock` (`vllm/block.py`)
  - 旧 OpenAI RPC 服务：`AsyncEngineRPCClient` / `AsyncEngineRPCServer` (`vllm/entrypoints/openai/rpc/`)
  - 旧独立 Embedding Runner：`EmbeddingModelBlockSpaceManager` (`vllm/core/embedding_model_block_manager.py`)、`EmbeddingModelRunner` (`vllm/worker/embedding_model_runner.py`)

---

## v0.7.0 (2025-01-26)
- **新增 (Added)**
  - 透明休眠/唤醒机制 (Sleep Mode) 与 CUDA 虚拟显存分配器：`CuMemAllocator` / `AllocationData` (`vllm/device_allocator/cumem.py`)
  - V1 输出处理器与统计：`OutputProcessor` / `OutputProcessorOutput` / `RequestState` (`vllm/v1/engine/output_processor.py`)、`IterationStats` (`vllm/v1/metrics/stats.py`)
  - V1 KV Cache 规格接口：`KVCacheConfig` / `FullAttentionSpec` (`vllm/v1/kv_cache_interface.py`)
  - 统一设备无关分布式执行器：`UniProcExecutor` (`vllm/executor/uniproc_executor.py`)、`MultiprocessingDistributedExecutor` (`vllm/executor/mp_distributed_executor.py`)、`RayDistributedExecutor` (`vllm/executor/ray_distributed_executor.py`)、`ExecutorWithExternalLauncher` (`vllm/v1/executor/abstract.py`)
  - Prefix Cache 主动重置接口：`RPCResetPrefixCacheRequest` (`vllm/engine/multiprocessing/__init__.py`)
  - CPU LoRA Punica 包装：`PunicaWrapperCPU` (`vllm/lora/punica_wrapper/punica_cpu.py`)
- **删除 (Removed)**
  - 按硬件重复拆分的 14 套 V0 Executor 类：`GPUExecutor` / `GPUExecutorAsync`、`CPUExecutor` / `CPUExecutorAsync`、`MultiprocessingGPUExecutor`、`RayGPUExecutor`、`TPUExecutor`、`HPUExecutor`、`XPUExecutor`、`NeuronExecutor`、`OpenVINOExecutor` (`vllm/executor/*_executor.py`)

---

## v0.8.0 (2025-03-18)
- **新增 (Added)**
  - V1 独立引用计数块池：`BlockPool` (`vllm/v1/core/block_pool.py`)、`CachedRequestData` (`vllm/v1/core/scheduler_output.py`)、`PrefixCachingMetrics` (`vllm/v1/core/kv_cache_utils.py`)
  - V1 可插拔调度器支持与并行采样/Logprobs：`ParentRequest` (`vllm/v1/engine/parallel_sampling.py`)、`LogprobsProcessor` (`vllm/v1/engine/logprobs.py`)、`MMInputCacheServer` (`vllm/v1/engine/mm_input_cache.py`)
  - V1 MLA (Multi-head Latent Attention) 后端：`MLACommonBackend` / `MLACommonImpl` (`vllm/v1/attention/backends/mla/common.py`)、`FlashMLABackend` / `FlashMLAImpl` (`vllm/v1/attention/backends/mla/flashmla.py`)、`TritonMLABackend` (`vllm/v1/attention/backends/mla/triton_mla.py`)
  - V1 N-gram 投机解码与 LoRA Mixin：`NgramProposer` (`vllm/v1/spec_decode/ngram_proposer.py`)、`LoRAModelRunnerMixin` (`vllm/v1/worker/lora_model_runner_mixin.py`)
  - 编译器适配接口：`CompilerInterface` / `InductorAdaptor` / `EagerAdaptor` (`vllm/compilation/compiler_interface.py`)、`CompilerManager` (`vllm/compilation/backends.py`)
  - 统一设备通信器基类：`DeviceCommunicatorBase` / `CudaCommunicator` / `CpuCommunicator` (`vllm/distributed/device_communicators/`)
  - LMCache 连接器与新版 CLI 子命令框架：`LMCacheConnector` (`vllm/distributed/kv_transfer/kv_connector/lmcache_connector.py`)、`CLISubcommand` / `BenchmarkServingSubcommand` (`vllm/entrypoints/cli/`)
- **删除 (Removed)**
  - 旧多模态跨进程 Mapper：`MMInputMapperClient` / `MMInputMapperServer` (`vllm/v1/engine/mm_input_mapper.py`)
  - 旧 V1 调度输出结构：`ResumedRequestData` / `RunningRequestData` (`vllm/v1/core/scheduler.py`)

---

## v0.9.0 (2025-05-27)
- **新增 (Added)**
  - V1 调度器子包化与接口抽象：`Scheduler` (`vllm/v1/core/sched/scheduler.py`)、`SchedulerInterface` (`vllm/v1/core/sched/interface.py`)
  - V1 分类型 KV Cache 管理器（支持滑动窗口等多类型缓存）：`SingleTypeKVCacheManager` / `FullAttentionManager` / `SlidingWindowManager` (`vllm/v1/core/single_type_kv_cache_manager.py`)、`MultiGroupBlockTable` (`vllm/v1/worker/block_table.py`)
  - V1 数据并行 (DP) 引擎核心：`DPEngineCoreProc` (`vllm/v1/engine/core.py`)、`DPAsyncMPClient` (`vllm/v1/engine/core_client.py`)
  - V1 EAGLE / Medusa / DeepSeek-MTP 投机解码：`EagleProposer` (`vllm/v1/spec_decode/eagle.py`)、`MedusaProposer` (`vllm/v1/spec_decode/medusa.py`)、`SpecDecodeMetadata` (`vllm/v1/spec_decode/metadata.py`)
  - V1 Triton Unified Attention 后端：`TritonAttentionBackend` / `TritonAttentionImpl` (`vllm/v1/attention/backends/triton_attn.py`)、`CommonAttentionMetadata` (`vllm/v1/attention/backends/utils.py`)
  - V1 PD 分离连接器体系与 NIXL 支持：`KVConnectorBase_V1` / `KVConnectorMetadata` / `KVConnectorRole` (`vllm/distributed/kv_transfer/kv_connector/v1/base.py`)、`NixlConnector` (`vllm/distributed/kv_transfer/kv_connector/v1/nixl_connector.py`)、`LMCacheConnectorV1` (`vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py`)
  - Piecewise 分段编译与异步 TP 融合 Pass：`AbstractPiecewiseBackend` (`vllm/compilation/base_piecewise_backend.py`)、`CUDAPiecewiseBackend` (`vllm/compilation/cuda_piecewise_backend.py`)、`AsyncTPPass` / `AllGatherGEMMPattern` (`vllm/compilation/collective_fusion.py`)、`ActivationQuantFusionPass` (`vllm/compilation/activation_quant_fusion.py`)
  - 快速增量反分词器：`FastIncrementalDetokenizer` (`vllm/v1/engine/detokenizer.py`)
- **变更与废弃 (Changed)**
  - 废弃 `--device` CLI/Engine 参数（改由编译平台自动推断）
- **删除 (Removed)**
  - OpenVINO 后端全套代码：`OpenVinoPlatform` / `OpenVINOWorker` / `OpenVINOModelRunner` / `OpenVINOCacheEngine` (`vllm/worker/openvino_*.py`, `vllm/platforms/openvino.py`)
  - 旧 TokenizerGroup / RayTokenizerGroupPool：`BaseTokenizerGroup` / `RayTokenizerGroupPool` (`vllm/transformers_utils/tokenizer_group/`)

---

## v0.10.0 (2025-07-23)
- **新增 (Added)**
  - V1 异步调度器与优先级队列：`AsyncScheduler` (`vllm/v1/core/sched/async_scheduler.py`)、`RequestQueue` / `FCFSRequestQueue` / `PriorityRequestQueue` / `SchedulingPolicy` (`vllm/v1/core/sched/request_queue.py`)
  - Hybrid 混合架构 KV Cache 协调器（支持 Mamba + Attention 混排）：`KVCacheCoordinator` / `HybridKVCacheCoordinator` / `UnitaryKVCacheCoordinator` (`vllm/v1/core/kv_cache_coordinator.py`)、`MambaManager` / `ChunkedLocalAttentionManager` (`vllm/v1/core/single_type_kv_cache_manager.py`)
  - V1 CPU Worker 与 Runner（含共享内存 PP）：`CPUWorker` (`vllm/v1/worker/cpu_worker.py`)、`CPUModelRunner` (`vllm/v1/worker/cpu_model_runner.py`)
  - DP 负载均衡协调器：`DPCoordinator` / `CoordinatorProc` (`vllm/v1/engine/coordinator.py`)、`DPLBAsyncMPClient` (`vllm/v1/engine/core_client.py`)
  - 专家并行动态负载均衡 (EPLB)：`EplbState` (`vllm/distributed/eplb/eplb_state.py`)、`rebalance_execute` (`vllm/distributed/eplb/rebalance_execute.py`)
  - P2P NCCL KV 传输连接器：`P2pNcclConnector` / `P2pNcclEngine` (`vllm/distributed/kv_transfer/kv_connector/v1/p2p/`)
  - V1 FlexAttention / Mamba2 / CutlassMLA 后端：`FlexAttentionBackend` (`vllm/v1/attention/backends/flex_attention.py`)、`Mamba2AttentionBackend` (`vllm/v1/attention/backends/mamba_attn.py`)、`CutlassMLABackend` (`vllm/v1/attention/backends/mla/cutlass_mla.py`)
  - OpenAI Responses API 与在线权重重载 RPC：`OpenAIServingResponses` (`vllm/entrypoints/openai/serving_responses.py`)、`reload_weights` RPC
- **删除 (Removed)**
  - V0 CPU Worker / HPU Worker 全家桶：`CPUCacheEngine` / `CPUModelRunnerBase` (`vllm/worker/cpu_*.py`)、`HPUWorker` / `HPUModelRunner` / `HpuPlatform` (`vllm/worker/hpu_*.py`, `vllm/platforms/hpu.py`)
  - V0 投机解码全套 Worker：`TP1DraftModelRunner` / `MedusaWorker` / `NGramWorker` / `MLPSpeculatorWorker` / `BatchExpansionTop1Scorer` (`vllm/spec_decode/`)
  - Prompt Adapter 与 BlockSparse Attention：`vllm/prompt_adapter/`、`BlocksparseFlashAttentionBackend` (`vllm/attention/backends/blocksparse_attn.py`)

---

## v0.11.0 (2025-10-10)
- **新增 (Added)**
  - 配置系统全面拆包模块化：`vllm/config/`（`CacheConfig`、`CompilationConfig`、`DeviceConfig`、`KVEventsConfig`、`KVTransferConfig` 等独立子模块）
  - V1 KV Cache Offloading 初代框架：`OffloadingSpec` (`vllm/v1/kv_offload/spec.py`)、`CPUBackend` (`vllm/v1/kv_offload/backends/cpu.py`)、`KVConnectorModelRunnerMixin` (`vllm/v1/worker/kv_connector_model_runner_mixin.py`)
  - Dual-Batch Overlap (DBO 微批重叠执行)：`UBatchWrapper` / `SMControlContextManager` (`vllm/v1/worker/gpu_ubatch_wrapper.py`)、`UBatchContext` (`vllm/v1/worker/ubatching.py`)
  - V1 Gated DeltaNet / Linear / Mamba1 / Sparse MLA 注意力后端：`GDNAttentionBackend` (`vllm/v1/attention/backends/gdn_attn.py`)、`LinearAttentionBackend` (`vllm/v1/attention/backends/linear_attn.py`)、`Mamba1AttentionBackend` (`vllm/v1/attention/backends/mamba1_attn.py`)、`FlashMLASparseBackend` (`vllm/v1/attention/backends/mla/flashmla_sparse.py`)、`DeepseekV32IndexerBackend` (`vllm/v1/attention/backends/mla/indexer.py`)
  - 静态图包装基类：`AbstractStaticGraphWrapper` / `CUDAGraphWrapper` (`vllm/compilation/cuda_graph.py`)
  - NCCL Symmetric Memory AllReduce 支持
- **删除 (Removed) —— 【里程碑：彻底删除 V0 核心引擎】**
  - V0 引擎与异步包装：`AsyncLLMEngine` / `AsyncStream` (`vllm/engine/async_llm_engine.py`)、V0 `LLMEngine` 调度循环
  - V0 调度器与块分配器全套代码：`Scheduler` / `SchedulerOutputs` / `ScheduledSequenceGroup` (`vllm/core/scheduler.py`)、`SelfAttnBlockSpaceManager` / `BlockAllocator` / `PrefixCachingBlockAllocator` / `CpuGpuBlockAllocator` / `LRUEvictor` (`vllm/core/`)
  - V0 Worker 与缓存引擎：`CacheEngine` (`vllm/worker/cache_engine.py`)、`CUDAGraphRunner` (`vllm/worker/model_runner.py`)
  - V0 Attention 后端目录（包括 `xformers.py`、`flash_attn.py` 等旧 V0 后端）与 `vllm/adapter_commons/`

---

## v0.12.0 (2025-12-02)
- **新增 (Added)**
  - **GPU Model Runner V2 架构**（基于 Triton 模块化状态管理）：`GPUModelRunner` (`vllm/v1/worker/gpu/model_runner.py`)、`BlockTables` (`vllm/v1/worker/gpu/block_table.py`)、`InputBuffers` / `UvaBuffer` (`vllm/v1/worker/gpu/input_batch.py`, `states.py`)、`CudaGraphManager` (`vllm/v1/worker/gpu/cudagraph_utils.py`)、`AsyncOutput` (`vllm/v1/worker/gpu/async_utils.py`)、`EagleSpeculator` (`vllm/v1/worker/gpu/spec_decode/eagle.py`)
  - 原生 C++ CPU Attention V1 后端：`CPUAttentionBackend` / `CPUAttentionBackendImpl` (`vllm/v1/attention/backends/cpu_attn.py`)
  - Attention 后端枚举注册中心：`AttentionBackendEnum` (`vllm/attention/backends/registry.py`)
  - ARC 自适应替换缓存卸载管理器：`ARCOffloadingManager` (`vllm/v1/kv_offload/arc_manager.py`)
  - KV Cache 驻留指标采集与 Suffix 投机解码：`KVCacheMetricsCollector` (`vllm/v1/core/kv_cache_metrics.py`)、`SuffixDecodingProposer` (`vllm/v1/spec_decode/suffix_decoding.py`)
  - Encoder Cache 跨实例传输 Mixin：`ECConnectorModelRunnerMixin` (`vllm/v1/worker/ec_connector_model_runner_mixin.py`)
  - Anthropic Messages API 兼容入口与自动参数寻优压测：`AnthropicServingMessages` (`vllm/entrypoints/anthropic/`)、`BenchmarkSweepSubcommand` (`vllm/benchmarks/sweep/`)
  - QK-Norm + RoPE 编译融合 Pass：`QKNormRoPEFusionPass` (`vllm/compilation/qk_norm_rope_fusion.py`)
- **删除 (Removed)**
  - 旧顶层 `vllm/executor/` 目录：`ExecutorBase` / `DistributedExecutorBase`（全面归一至 `vllm/v1/executor/`）
  - V1 残留的 `XFormersAttentionBackend` (`vllm/v1/attention/backends/xformers.py`) 与 CPU 旧 `TorchSDPABackend`
  - 旧 `GuidedDecodingParams`（统一至 `StructuredOutputsParams`）与旧 `vllm/engine/metrics.py`

---

## v0.13.0 (2025-12-18)
- **新增 (Added)**
  - Mooncake V1 KV 连接器与 KV 事件聚合：`MooncakeConnector` / `MooncakeConnectorScheduler` / `MooncakeConnectorWorker` (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake_connector.py`)、`KVEventAggregator` / `KVConnectorKVEvents` (`vllm/distributed/kv_events.py`)
  - Encoder-Decoder 专属缓存管理器：`EncoderDecoderCacheManager` (`vllm/v1/core/encoder_cache_manager.py`)
  - 统一显存工作区管理与配置拆分：`WorkspaceManager` (`vllm/v1/worker/workspace.py`)、`AttentionConfig` (`vllm/config/attention.py`)、`ProfilerConfig` (`vllm/config/profiler.py`)
  - EPLB 策略抽象接口：`AbstractEplbPolicy` / `DefaultEplbPolicy` (`vllm/distributed/eplb/policy/`)
  - 启动耗时基准测试：`BenchmarkStartupSubcommand` (`vllm/entrypoints/cli/benchmark/startup.py`)
- **删除 (Removed)**
  - V0 时代遗留的 KV Pipe 与 Lookup Buffer 目录：`KVPipeBase` / `PyNcclPipe` / `MooncakePipe` (`vllm/distributed/kv_transfer/kv_pipe/`)、`KVLookupBufferBase` / `SimpleBuffer` (`vllm/distributed/kv_transfer/kv_lookup_buffer/`)、`SharedStorageConnector`

---

## v0.14.0 (2026-01-16)
- **新增 (Added)**
  - Ray Actor 化 EngineCore（支持 DP + MoE）：`EngineCoreActor` / `DPMoEEngineCoreActor` (`vllm/v1/engine/core.py`)
  - Attention Sink KV Cache 管理器与异构 K/V 维度后端：`SinkFullAttentionManager` (`vllm/v1/core/single_type_kv_cache_manager.py`)、`FlashAttentionDiffKVBackend` (`vllm/v1/attention/backends/flash_attn_diffkv.py`)
  - GPU Model Runner V2 的 UVA 缓冲池与结构化输出 Worker：`UvaBufferPool` / `UvaBackedTensor` / `StagedWriteTensor` (`vllm/v1/worker/gpu/buffer_utils.py`)、`StructuredOutputsWorker` (`vllm/v1/worker/gpu/structured_outputs.py`)
  - MoRIIO RDMA KV 传输连接器：`MoRIIOConnector` / `MoRIIOConnectorScheduler` / `MoRIIOConnectorWorker` (`vllm/distributed/kv_transfer/kv_connector/v1/moriio/`)
  - gRPC 服务端入口与组件级性能剖析指标：`vllm/entrypoints/grpc_server.py`、`DebugPerfStats` / `AttentionMetrics` / `FfnMetrics` (`vllm/v1/metrics/perf.py`)
- **删除 (Removed)**
  - 旧 `vllm/attention/` 下遗留子目录（全面迁入 `vllm/v1/attention/` 与 `vllm/model_executor/layers/attention/`）
  - 内置 `torch_xla` 版 TPU 后端（迁出至独立 `tpu-inference` 插件）：`TpuPlatform` / `TPUWorker` / `TPUModelRunner` / `PallasAttentionBackend`
  - 旧单体 `Pooler` 类群（重构拆分为 `seqwise` / `tokwise` 分层 Pooler）

---

## v0.15.0 (2026-01-28)
- **新增 (Added)**
  - 会话级流式输入 (Session-based Streaming Input)：`StreamingInput` / `InputStreamError` (`vllm/v1/engine/async_llm.py`)、`StreamingUpdate` (`vllm/v1/engine/output_processor.py`)
  - MoE Router 面向对象解耦体系：`BaseRouter` / `FusedTopKRouter` / `FusedTopKBiasRouter` / `GroupedTopKRouter` / `CustomRoutingRouter` (`vllm/model_executor/layers/fused_moe/router/`)
  - Model Runner V2 模块补齐（KVConnector / LoRA / Encoder / PromptLogprobs）：`ActiveKVConnector` (`vllm/v1/worker/gpu/kv_connector.py`)、`LoraState` (`vllm/v1/worker/gpu/lora_utils.py`)、`EncoderRunner` (`vllm/v1/worker/gpu/mm/encoder_runner.py`)、`PromptLogprobsWorker` (`vllm/v1/worker/gpu/sample/prompt_logprob.py`)
  - 独立 Draft Model 投机解码器：`DraftModelProposer` (`vllm/v1/spec_decode/draft_model.py`)
  - MCP (Model Context Protocol) 工具服务与渲染器分层：`vllm/entrypoints/mcp/`、`HfRenderer` / `DeepseekV32Renderer` (`vllm/renderers/`)
  - Mamba 混合模型对齐模式 Prefix Caching 支持
- **删除 (Removed)**
  - 旧单体 OpenAI Serving 文件群（`serving_chat.py`、`serving_completion.py`、`protocol.py` 重构拆分为 `vllm/entrypoints/openai/{chat_completion,completion,models,responses}/` 子包）
  - 冷门量化方案清理：`DeepSpeedFPConfig`、`HQQMarlinConfig`、`RTNConfig`、`AutoRoundConfig`

---

## v0.16.0 (2026-02-24)
- **新增 (Added)**
  - 编译优化 Pass 目录全面重组（vLLM IR 基础）：`vllm/compilation/passes/{fusion,utility}/`、`SplitCoalescingPass` (`vllm/compilation/passes/utility/split_coalescing.py`)、`KernelConfig` (`vllm/config/kernel.py`)
  - RL 训练原生权重同步框架（NCCL 后端）：`WeightTransferEngine` / `WeightTransferEngineFactory` (`vllm/distributed/weight_transfer/base.py`, `factory.py`)、`NCCLWeightTransferEngine` (`vllm/distributed/weight_transfer/nccl_engine.py`)、`WeightTransferConfig` (`vllm/config/weight_transfer.py`)
  - Mooncake Bootstrap 服务与重构版连接器：`MooncakeBootstrapServer` (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_utils.py`)
  - Helion 内核注册与配置管理器：`HelionKernelWrapper` / `ConfiguredHelionKernel` (`vllm/kernels/helion/register.py`)、`ConfigManager` (`vllm/kernels/helion/config_manager.py`)
  - 统一并行草稿生成 (Unified Parallel Drafting)：`DraftTokensHandler` (`vllm/v1/worker/gpu/spec_decode/utils.py`)
  - HuggingFace Hub LoRA 动态解析插件：`HfHubResolver` (`vllm/plugins/lora_resolvers/hf_hub_resolver.py`)
- **删除 (Removed)**
  - Intel IPEX 旧量化与算子绑定：`vllm/_ipex_ops.py`、`IPEXConfig` / `IPEXAWQLinearMethod` / `IPEXGPTQLinearMethod` (`vllm/model_executor/layers/quantization/ipex_quant.py`)
  - BitBLAS 与 GPTQMarlin24 量化模块：`BitBLASConfig`、`GPTQBitBLASConfig`、`GPTQMarlin24Config`

---

## v0.17.0 (2026-03-06)
- **新增 (Added)**
  - 弹性专家并行扩缩容 (Elastic EP)：`ElasticEPScalingExecutor` (`vllm/distributed/elastic_ep/elastic_execute.py`)、`ElasticEPScalingState` (`vllm/distributed/elastic_ep/elastic_state.py`)、`ElasticScalingCache` (`vllm/v1/engine/core_client.py`)
  - RL 权重同步 CUDA IPC 引擎：`IPCWeightTransferEngine` (`vllm/distributed/weight_transfer/ipc_engine.py`)
  - 引擎无损暂停/恢复状态与分层卸载配置：`PauseState` (`vllm/v1/core/sched/interface.py`)、`OffloadConfig` / `UVAOffloadConfig` / `PrefetchOffloadConfig` (`vllm/config/offload.py`)、`BaseOffloader` (`vllm/model_executor/offloader/base.py`)
  - Model Runner V2 模型状态机抽象与 Pooling Runner：`ModelState` / `DefaultModelState` (`vllm/v1/worker/gpu/model_states/`)、`PoolingRunner` (`vllm/v1/worker/gpu/pool/pooling_runner.py`)、`EncoderCache` (`vllm/v1/worker/gpu/mm/encoder_cache.py`)
  - 隐状态提取投机器与稀疏 FlashInfer MLA：`ExtractHiddenStatesProposer` (`vllm/v1/spec_decode/extract_hidden_states.py`)、`ExampleHiddenStatesConnector` (`vllm/distributed/kv_transfer/kv_connector/v1/example_hidden_states_connector.py`)、`FlashInferMLASparseBackend` (`vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py`)
  - FlashAttention-4 集成、FlashInfer AllReduce (`FlashInferAllReduce`) 与 RoPE+KVCache 编译融合 (`RopeKVCacheFusionPass`)
- **删除 (Removed)**
  - PPLX All2All 后端：`PPLXAll2AllManager` / `PplxPrepareAndFinalize`
  - 旧混合精度线性层内核目录 `vllm/model_executor/layers/quantization/kernels/mixed_precision/`（迁移重组至 `vllm/model_executor/kernels/linear/`）

---

## v0.18.0 (2026-03-19)
- **新增 (Added)**
  - AMD Zen CPU 专属优化平台（ZenDNN/zentorch）：`ZenCpuPlatform` (`vllm/platforms/zen_cpu.py`)
  - GPU 原生 N-gram 投机采样器：`NgramProposerGPU` / `NgramGPUKernel` (`vllm/v1/spec_decode/ngram_proposer_gpu.py`)
  - 复用频次门控 KV 卸载与 FlexKV 连接器：`FilterReusedOffloadingManager` (`vllm/v1/kv_offload/reuse_manager.py`)、`FlexKVConnectorV1` (`vllm/distributed/kv_transfer/kv_connector/v1/flexkv_connector.py`)、`KVConnectorWorkerMetadata` (`vllm/distributed/kv_transfer/kv_connector/v1/base.py`)
  - FlashInfer NVLink 单边/双边与 NIXL EP All2All：`FlashInferNVLinkOneSidedManager` / `FlashInferNVLinkTwoSidedManager` / `NixlEPAll2AllManager` (`vllm/distributed/device_communicators/all2all.py`)
  - ColBERT 晚期交互检索 Runner 与 InstantTensor 加载器：`LateInteractionRunner` (`vllm/v1/worker/gpu/pool/late_interaction_runner.py`)、`LateInteractionParams` (`vllm/pooling_params.py`)
  - XPU Model Runner V2：`XPUModelRunnerV2` (`vllm/v1/worker/xpu_model_runner.py`)
- **删除 (Removed)**
  - 旧 `FlashInferAllToAllManager` 与 `shm_broadcast` 中的 `SpinTimer` / `SpinSleepTimer`（替换为 `SpinCondition` + `spinloop` C++ 扩展）

---

## v0.19.0 (2026-04-02)
- **新增 (Added)**
  - 通用可插拔 CPU KV Cache Offloading 架构：`CPUOffloadingManager` (`vllm/v1/kv_offload/cpu/manager.py`)、`CachePolicy` / `ARCCachePolicy` / `LRUCachePolicy` (`vllm/v1/kv_offload/cpu/policies/`)、`SimpleCPUOffloadConnector` (`vllm/distributed/kv_transfer/kv_connector/v1/simple_cpu_offload_connector.py`)、`CanonicalKVCaches` (`vllm/v1/kv_offload/spec.py`)
  - 多模态 ViT Encoder 完整 CUDA Graph 管理器：`EncoderCudaGraphManager` / `EncoderCudaGraphConfig` (`vllm/v1/worker/encoder_cudagraph.py`, `encoder_cudagraph_defs.py`)
  - 引擎跨进程零拷贝张量 IPC：`TensorIpcSender` / `TensorIpcReceiver` / `TensorIpcData` (`vllm/v1/engine/tensor_ipc.py`)
  - Model Runner V2 的 EPLB 控制器与思考链预算配置：`EPLBController` (`vllm/v1/worker/gpu/eplb_utils.py`)、`ReasoningConfig` (`vllm/config/reasoning.py`)
  - 零气泡（Zero-bubble）异步调度 + 投机解码协同支持
- **删除 (Removed)**
  - 旧版 CPU Offload Backend 抽象层：`CPUBackend` (`vllm/v1/kv_offload/backends/cpu.py`)、`ARCOffloadingManager` (`vllm/v1/kv_offload/arc_manager.py`)、`LRUOffloadingManager` (`vllm/v1/kv_offload/lru_manager.py`)
  - 旧输入数据结构 `vllm/inputs/data.py` 与 `parse.py`（替换为 `TokensInput` / `EmbedsInput` / `MultiModalInput` in `vllm/inputs/engine.py`）
  - PTPC FP8 量化：`PTPCFp8Config`

---

## v0.20.0 (2026-04-27)
- **新增 (Added)**
  - **RayExecutorV2 执行器重构**：`RayExecutorV2` / `RayWorkerProc` / `RayWorkerHandle` (`vllm/v1/executor/ray_executor_v2.py`)
  - DeepSeek 3FS (HF3FS) 分布式文件系统 KV 连接器：`HF3FSKVConnector` / `Hf3fsClient` / `Hf3fsMetadataServer` (`vllm/distributed/kv_transfer/kv_connector/v1/hf3fs/`)
  - 跨进程共享内存卸载区：`SharedOffloadRegion` (`vllm/v1/kv_offload/cpu/shared_offload_region.py`)
  - TurboQuant 低比特 KV 注意力后端：`TurboQuantAttentionBackend` / `TurboQuantAttentionImpl` (`vllm/v1/attention/backends/turboquant_attn.py`)
  - DFlash 投机解码器：`DFlashProposer` (`vllm/v1/spec_decode/dflash.py`)、`SpecDecodeBaseProposer` (`vllm/v1/spec_decode/llm_base_proposer.py`)
  - DeepSeek 稀疏滑动窗口注意力后端：`DeepseekSparseSWABackend` (`vllm/v1/attention/backends/mla/sparse_swa.py`)
- **删除 (Removed)**
  - 旧 Ray 执行器：`RayDistributedExecutor` (`vllm/v1/executor/ray_distributed_executor.py`)
  - 旧 MoE 类清理（统一至 Modular/Oracle Experts 体系）：`SharedFusedMoE`、`ZeroExpertFusedMoE`、`DefaultMoERunner`
  - 旧 Naive All2All 通信管理器：`NaiveAll2AllManager`、Petit 量化 (`PetitNvFp4Config`) 及旧 `/score` Pooling 路由

---

## v0.21.0 (2026-05-14)
- **新增 (Added)**
  - MLA Prefill 后端解耦注册体系：`MLAPrefillBackend` (`vllm/v1/attention/backends/mla/prefill/base.py`)、`FlashAttnPrefillBackend`、`FlashInferPrefillBackend`、`TrtllmRaggedPrefillBackend`、`TokenspeedMLAPrefillBackend` (`vllm/v1/attention/backends/mla/prefill/`)、`TokenspeedMLABackend` (`vllm/v1/attention/backends/mla/tokenspeed_mla.py`)
  - Mooncake 分布式存储 KV 连接器：`MooncakeStoreConnector` / `MooncakeStoreScheduler` / `MooncakeStoreWorker` (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/`)
  - Model Runner V2 的 Mamba Hybrid 状态机与分阶段 EAGLE CUDA Graph：`MambaHybridModelState` (`vllm/v1/worker/gpu/model_states/mamba_hybrid.py`)、`PrefillEagleCudaGraphManager` / `DecodeEagleCudaGraphManager` (`vllm/v1/worker/gpu/spec_decode/eagle/cudagraph.py`)
  - Gemma4 MTP 投机解码与 CPU Gated DeltaNet 支持：`Gemma4Proposer` (`vllm/v1/spec_decode/gemma4.py`)
  - 显式权重热更新起止 HTTP 接口（`/start_weight_update`、`/finish_weight_update`）
- **删除 (Removed)**
  - 树状注意力后端：`TreeAttentionBackend` / `TreeAttentionImpl` (`vllm/v1/attention/backends/tree_attn.py`)
  - MLA 中的 cuDNN Prefill 路径：`CudnnPrefillMetadata`

---

## v0.22.0 (2026-05-29)
- **新增 (Added)**
  - **Rust 高性能服务前端与解析器 (`vllm-rs`)**：`rust/` 工作区（编译产出 `vllm/vllm-rs` 二进制与 `vllm._rust_tool_parser` PyO3 扩展）
  - **多级存储分层 KV Offloading 框架 (CPU -> 文件系统二级缓存)**：`TieringOffloadingManager` / `CPUPrimaryTierOffloadingManager` (`vllm/v1/kv_offload/tiering/manager.py`)、`SecondaryTierManager` (`vllm/v1/kv_offload/tiering/base.py`)、`FileSystemTierManager` / `DualQueueThreadPool` (`vllm/v1/kv_offload/tiering/fs/`) + GIL 释放文件 I/O 扩展 `vllm.fs_io_C` (`csrc/fs_io.cpp`)
  - Mooncake Store 全局协调器：`MooncakeStoreCoordinator` / `ExternalCachedBlockPool` (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/coordinator.py`)
  - 可中断 CUDA Graph 捕获包装与 MLA RoPE+KV 拼接融合：`BreakableCUDAGraphWrapper` (`vllm/compilation/breakable_cudagraph.py`)、`MLARoPEKVCacheCatFusionPass` (`vllm/compilation/passes/fusion/mla_rope_kvcache_cat_fusion.py`)
  - 在线/离线混合式 Beam Search 重构：`BeamSearchOnlineMixin` / `BeamSearchOfflineMixin` (`vllm/entrypoints/generate/beam_search/`)
- **删除 (Removed)**
  - 顶层单体 `vllm/beam_search.py`
  - 旧独立 GPTQ / GPTQMarlin 量化实现：`GPTQConfig` / `GPTQLinearMethod` (`vllm/model_executor/layers/quantization/gptq.py`)、`GPTQMarlinConfig` / `GPTQMarlinLinearMethod` (`gptq_marlin.py`，统一合并至 `compressed_tensors` 与统一 Linear Kernel 层)

---

## v0.23.0 (2026-06-14)
- **新增 (Added)**
  - **CPU Model Runner V2 模块化架构**：`CPUModelRunner` (`vllm/v1/worker/cpu/model_runner.py`)、`vllm/v1/worker/cpu/buffer_utils.py`、`vllm/v1/worker/cpu/shm.py`
  - Model Runner V2 统一 Speculator 插件体系：`BaseSpeculator` / `DraftModelSpeculator` (`vllm/v1/worker/gpu/spec_decode/speculator.py`)、`AutoRegressiveSpeculator` (`autoregressive/speculator.py`)、`MTPSpeculator` (`mtp/speculator.py`)、`Gemma4Speculator` (`gemma4/speculator.py`)
  - 对象存储 (S3/Object Store) 二级 KV 卸载管理：`ObjectStoreSecondaryTierManager` / `ObjStoreConfig` (`vllm/v1/kv_offload/tiering/obj/`)
  - 可插拔 `KVCacheSpec` 与投机分组协调：`SpecGroup` (`vllm/v1/core/kv_cache_coordinator.py`)
  - CPU Int4 MoE 专家内核与 XPU 虚拟显存分配器：`CPUExpertsInt4` (`vllm/model_executor/layers/fused_moe/experts/cpu_int4_moe.py`)、`XpuMemAllocator` (`vllm/device_allocator/xpumem.py`)
- **删除 (Removed)**
  - CPU 旧 AWQ 线性层方法：`CPUAWQConfig` / `CPUAWQLinearMethod` (`vllm/model_executor/layers/quantization/cpu_wna16.py`)
  - 旧 SageMaker 路由入口：`vllm/entrypoints/sagemaker/`

---

## v0.24.0 (2026-06-28)
- **新增 (Added)**
  - NIXL Pull / Push 双模式连接器拆分：`NixlBaseConnector` / `NixlPullConnector` / `NixlPushConnector` (`vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py`)、`NixlPullConnectorScheduler` / `NixlPushConnectorScheduler`
  - 分层 KV Offload 异步查找管理器：`AsyncLookupManager` (`vllm/v1/kv_offload/tiering/async_lookup.py`)、`FsAsyncLookupManager`、`ObjAsyncLookupManager`
  - Triton DiffKV 注意力与 SM120 稀疏 MLA 后端：`TritonAttentionDiffKVBackend` (`vllm/v1/attention/backends/triton_attn_diffkv.py`)、`FlashInferMLASparseSM120Backend` (`vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py`)
  - Model Runner V2 的 DFlash 投机器与 Encoder-Decoder 状态机：`DFlashSpeculator` / `DFlashCudaGraphManager` (`vllm/v1/worker/gpu/spec_decode/dflash/`)、`EncoderDecoderModelState` (`vllm/v1/worker/gpu/model_states/encoder_decoder.py`)
  - DeepEP V2 All2All 管理器：`DeepEPV2All2AllManager` (`vllm/distributed/device_communicators/all2all.py`)
- **删除 (Removed)**
  - 旧版单体 `NixlConnector` 与旧版 `P2pNcclConnector` (`vllm/distributed/kv_transfer/kv_connector/v1/p2p/`)
  - 内置 GGUF 与旧 AWQ 实现（GGUF 迁出为外部插件 `vllm-gguf-plugin`）：`GGUFConfig` / `GGUFModelLoader` (`gguf.py`, `gguf_loader.py`)、`AWQConfig` / `AWQMarlinConfig` (`awq.py`, `awq_marlin.py`)

---

## v0.25.0 (2026-07-11)
- **新增 (Added)**
  - **P2P 跨节点二级 KV Cache 分层共享**：`P2PSecondaryTierManager` (`vllm/v1/kv_offload/tiering/p2p/manager.py`)、`P2PSession` (`session/session.py`)、`ZmqTransport` (`control/zmq.py`)、`NixlTransport` (`data/nixl.py`)
  - DSpark 投机解码器与异构词表通用投机映射 (TLI)：`DSparkSpeculator` (`vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`)、`VocabMapping` (`vllm/v1/spec_decode/vocab_mapping.py`)
  - RSWA 缓存管理器与多模态 Token 剪枝状态：`RSWAManager` (`vllm/v1/core/single_type_kv_cache_manager.py`)、`MultiModalPruner` (`vllm/v1/worker/gpu/model_states/mm_pruning.py`)
  - SM90 HPC 注意力与稀疏 FlashAttention MLA：`HpcAttentionBackend` (`vllm/v1/attention/backends/hpc_attn.py`)、`FlashAttnMLASparseBackend` (`vllm/v1/attention/backends/mla/flashattn_mla_sparse.py`)
  - 稀疏 NCCL 权重同步引擎与可插拔 Sleep Mode 后端抽象：`SparseNCCLTrainerWeightTransferEngine` (`vllm/distributed/weight_transfer/sparse_nccl_engine.py`)
  - 无需开启 DP 的独立 Sequence Parallelism 支持
- **删除 (Removed)**
  - 旧顶层 `vllm/entrypoints/api_server.py` 及 Python 侧旧 `disagg` / `render` 路由目录
  - `LoRALRUCache` (`vllm/lora/model_manager.py`)

---

## v0.26.0 (2026-07-26)
- **新增 (Added)**
  - Virtual-batch Prefill Context Parallelism (PCP 上下文并行)：`PCPManager` / `RankSegment` (`vllm/v1/worker/gpu/pcp_manager.py`)
  - 多模态 CPU Encoder Cache 共享连接器：`ECCPUConnector` / `ECSharedRegion` / `ECCPUScheduler` / `EmbeddingCache` / `ECCPUWorker` (`vllm/distributed/ec_transfer/ec_connector/cpu/`)
  - RL 训练侧权重同步客户端 SDK：`TrainerWeightTransferEngine` / `VLLMWeightSyncClient` (`vllm/distributed/weight_transfer/base.py`)、`HTTPVLLMWeightSyncClient` / `RayVLLMWeightSyncClient` (`clients.py`)
  - QK-Norm + RoPE + KV Cache 写入三合一编译融合 Pass：`QkNormRopeKvCacheFusionPass` (`vllm/compilation/passes/fusion/qk_norm_rope_kvcache_fusion.py`)
  - 独立 KV Cache 组异构 Attention 后端选择支持
  - Rust 版基准压测工具 `vllm-bench` 合入 `rust/src/bench/`
- **删除 (Removed)**
  - 内置 `vllm/model_executor/layers/fla/` 目录（迁移至 `vllm/third_party/`）与旧 `LateInteractionRunner`

---

## v0.27.0 (2026-08-10)
- **新增 (Added)**
  - GPU Worker 容错哨兵进程与容错配置：`WorkerSentinel` (`vllm/v1/worker/sentinel/gpu_worker_sentinel.py`)、`FaultToleranceConfig` (`vllm/config/fault_tolerance.py`)
  - 多模块多层 MTP 投机器：`MultiModuleMTPSpeculator` (`vllm/v1/worker/gpu/spec_decode/multi_module_mtp/speculator.py`)
  - 并行策略无关的规范化 KV 页映射（支持异构 TP 卸载复用）：`CanonicalPageMapping` / `CopyRun` (`vllm/v1/kv_offload/base.py`)、`ByteRegion` (`vllm/distributed/kv_transfer/kv_connector/v1/offloading/canonical_mapping.py`)
  - 残差加法 + RMSNorm 编译融合 Pass：`AddRMSNormFusionPass` / `RMSNormReshapeFusionPass` (`vllm/compilation/passes/fusion/add_rms_fusion.py`)
  - Encoder-only 模型状态机与 Cohere Chat v2 兼容入口：`EncoderOnlyModelState` (`vllm/v1/worker/gpu/model_states/encoder_only.py`)、`vllm/entrypoints/cohere/`
- **变更 (Changed)**
  - `FusedMoE` 重命名为工厂类 `FusedMoEFactory` (`vllm/model_executor/layers/fused_moe/layer.py`)

---

## v0.28.0 (2026-08-24)
- **新增 (Added)**
  - 投机解码自适应验证与 DFlash2 投机器：`AdaptiveVerificationManager` (`vllm/v1/worker/gpu/spec_decode/adaptive_verification.py`)、`DFlash2Speculator` (`vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py`)
  - V1 原生 CPU MLA 注意力后端：`CPUMLABackend` / `CPUMLAImpl` (`vllm/v1/attention/backends/mla/cpu_mla.py`)
  - Model Runner V2 的 Encoder Cache 连接器与 Thinking 预算采样状态：`ActiveECConnector` / `ECConnector` (`vllm/v1/worker/gpu/ec_connector.py`)、`ThinkingBudgetState` (`vllm/v1/worker/gpu/sample/thinking_budget.py`)
  - Decode Context Parallelism (DCP) 通信管理：`MLADCPManager` / `DCPCombine` (`vllm/v1/attention/ops/dcp_utils.py`)
  - 按 CPU 架构拆分的非量化 MoE 专家实现：`CPUUnquantizedExperts` / `X86CPUUnquantizedExperts` / `ArmCPUUnquantizedExperts` / `PowerCPUUnquantizedExperts` (`vllm/model_executor/layers/fused_moe/experts/cpu_moe.py`)
  - JIT 内核启动预热基础设施与预编译 `triton-cpu` 协同支持
- **删除 (Removed)**
  - 内置 BitsAndBytes 量化与加载器：`BitsAndBytesConfig` / `BitsAndBytesLinearMethod` / `BitsAndBytesModelLoader` (`bitsandbytes.py`, `bitsandbytes_loader.py`)
  - 旧版单体 CPU MoE 类：`CPUFusedMOE` / `SGLFusedMOE` (`vllm/model_executor/layers/fused_moe/cpu_fused_moe.py`)

---

## v0.29.0 (2026-09-08)
- **新增 (Added)**
  - 调度队列容量上限保护（`max_num_queued_reqs` / `max_num_queued_tokens`）：`QueueOverflowError` / `MaxQueuedTokensError` (`vllm/exceptions.py`)
  - 环形缓冲区 KV Cache 管理器与 KVConnector 块状态：`CircularBufferManager` (`vllm/v1/core/single_type_kv_cache_manager.py`)、`KVConnectorBlockState` (`vllm/v1/core/sched/output.py`)
  - Intel AMX CPU MLA 后端与 CPU SDPA MLA Prefill：`AMXMLABackend` / `AMXMLAImpl` (`vllm/v1/attention/backends/mla/amx_mla.py`)、`CPUSDPAMLAPrefillBackend` (`vllm/v1/attention/backends/mla/prefill/cpu_sdpa.py`)
  - 独立多模态编码器 Model Runner：`MMEncoderModelRunner` (`vllm/v1/worker/mm_encoder_model_runner.py`)
  - 分片 RDT (Sharded RDT) 权重传输引擎：`ShardedRDTWeightTransferEngine` / `ShardedRDTTrainerWeightTransferEngine` / `RdtRouter` (`vllm/distributed/weight_transfer/sharded_rdt_*.py`)
  - RecoverSSM 状态恢复与短卷积注意力后端：`RecoverSSMState` (`vllm/v1/worker/gpu/model_states/recoverssm.py`)、`PleShortConvAttentionBackend` (`vllm/v1/attention/backends/short_conv_attn.py`)
  - 统一 API Server 启动器目录：`vllm/entrypoints/launchers/`
- **删除 (Removed)**
  - 旧输入预处理器与旧启动器：`InputPreprocessor` (`vllm/inputs/preprocess.py`)、`vllm/entrypoints/launcher.py`、`DPSupervisor` (`vllm/entrypoints/openai/dp_supervisor.py`)

---

## v0.30.0 (2026-09-21)
- **新增 (Added)**
  - 跨进程共享准入控制统计缓冲：`AdmissionCounterBuffer` / `SharedAdmissionStats` (`vllm/v1/engine/admission_control.py`)
  - HiSparse 分层冷热稀疏 KV 管理器与传输连接器：`HiSparseHotManager` / `HiSparseResidentManager` / `HiSparseSourceManager` / `KpoolTailManager` (`vllm/v1/core/single_type_kv_cache_manager.py`)、`HiSparseConnector` (`vllm/distributed/kv_transfer/kv_connector/v1/hisparse/connector.py`)、`HiSparseMLAIndexGroup` (`vllm/v1/attention/backends/mla/index_group.py`)
  - 组合式混合路由注意力后端（多模态双向前缀 + 自回归解码分流）：`CompositeAttentionRouting` / `MMPrefixAttentionRouting` (`vllm/v1/attention/backends/composite.py`)、`TritonFlashInferBackend` (`triton_flashinfer.py`)、`TritonFlashAttentionBackend` (`triton_flash_attn.py`)
  - Model Runner V2 微批重叠运行器与在线投机接受率估计：`UBatchRunner` / `UBatchState` (`vllm/v1/worker/gpu/ubatch_utils.py`)、`OnlineAcceptanceEstimator` (`vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py`)
  - KVCR 二级存储分层适配器：`KVCRSecondaryTierManager` (`vllm/v1/kv_offload/tiering/kvcr/manager.py`)
  - B12x PagedAttention 后端、SM90 稀疏 FlashInfer MLA 与 PCIe IPC AllReduce：`B12xPagedAttentionBackend` (`vllm/v1/attention/backends/b12x.py`)、`FlashInferMLASparseSM90Backend` (`vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm90.py`)、`FlashInferPCIeIPCAllReduce` (`vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py`)
  - 请求级采样水印支持：`vllm/v1/worker/gpu/sample/watermark.py`
- **删除 (Removed)**
  - 遗留 TPU 输入批文件：`vllm/v1/worker/tpu_input_batch.py`
  - 旧 ModelOpt 独立线性层方法类群：`ModelOptFp8LinearMethod` / `ModelOptMxFp8LinearMethod` / `ModelOptNvFp4LinearMethod`（统一收敛至通用量化内核派发层）
