# Execution Trace Summary: `prefill-decode`

## 1. 运行配置元数据
- **Case**: `prefill-decode`
- **Total Recorded Events**: `22087` (truncated=False)
- **Wall Time**: `32.16s`
- **Metadata**: `{'vllm': '0.10.2+pascal', 'attn_backend': 'TRITON_ATTN_VLLM_V1', 'gpu_ids': '0', 'llm_kwargs': {'model': '/data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct', 'dtype': 'half', 'enforce_eager': 'True', 'block_size': '16', 'max_model_len': '256', 'max_num_seqs': '4', 'max_num_batched_tokens': '256', 'gpu_memory_utilization': '0.5', 'num_gpu_blocks_override': '32', 'enable_prefix_caching': 'True'}}`
- **Workload Output**: `['prompt_len=20, generated_tokens=[198, 102349, 1447, 71703, 25, 220, 422, 271, 33975, 25, 220, 87752, 105196, 101888, 99655, 103960]']`

## 2. 按首次触发顺序经过的源码文件清单（阅读路线图）
1. `vllm/entrypoints/llm.py`
2. `vllm/config/compilation.py`
3. `vllm/utils/__init__.py`
4. `vllm/engine/arg_utils.py`
5. `vllm/plugins/__init__.py`
6. `vllm/plugins/lora_resolvers/filesystem_resolver.py`
7. `vllm/transformers_utils/config.py`
8. `vllm/logging_utils/formatter.py`
9. `vllm/entrypoints/utils.py`
10. `vllm/engine/llm_engine.py`
11. `vllm/platforms/interface.py`
12. `vllm/config/__init__.py`
13. `vllm/transformers_utils/utils.py`
14. `vllm/transformers_utils/runai_utils.py`
15. `vllm/model_executor/models/registry.py`
16. `vllm/envs.py`
17. `vllm/platforms/cuda.py`
18. `vllm/third_party/pynvml.py`
19. `vllm/config/cache.py`
20. `vllm/ray/lazy_utils.py`
21. `vllm/config/parallel.py`
22. `vllm/transformers_utils/configs/speculators/algos.py`
23. `vllm/config/scheduler.py`
24. `vllm/config/load.py`
25. `vllm/tracing.py`
26. `vllm/v1/engine/llm_engine.py`
27. `vllm/v1/executor/abstract.py`
28. `vllm/transformers_utils/tokenizer_group.py`
29. `vllm/transformers_utils/tokenizer.py`
30. `vllm/v1/engine/processor.py`
31. `vllm/multimodal/cache.py`
32. `vllm/multimodal/registry.py`
33. `vllm/inputs/preprocess.py`
34. `vllm/v1/engine/output_processor.py`
35. `vllm/v1/metrics/stats.py`
36. `vllm/v1/engine/core_client.py`
37. `vllm/v1/engine/core.py`
38. `vllm/executor/executor_base.py`
39. `vllm/executor/uniproc_executor.py`
40. `vllm/worker/worker_base.py`
41. `vllm/model_executor/custom_op.py`
42. `vllm/model_executor/layers/quantization/utils/w8a8_utils.py`
43. `vllm/_custom_ops.py`
44. `vllm/model_executor/layers/fused_moe/routing_simulator.py`
45. `vllm/scalar_type.py`
46. `vllm/model_executor/layers/fused_moe/rocm_aiter_fused_moe.py`
47. `vllm/model_executor/model_loader/weight_utils.py`
48. `vllm/compilation/decorators.py`
49. `vllm/attention/utils/fa_utils.py`
50. `vllm/vllm_flash_attn/flash_attn_interface.py`
51. `vllm/lora/layers/utils.py`
52. `vllm/v1/worker/gpu_worker.py`
53. `vllm/v1/worker/worker_base.py`
54. `vllm/distributed/parallel_state.py`
55. `vllm/distributed/kv_transfer/kv_transfer_state.py`
56. `vllm/model_executor/utils.py`
57. `vllm/v1/worker/gpu_model_runner.py`
58. `vllm/model_executor/models/utils.py`
59. `vllm/v1/sample/sampler.py`
60. `vllm/v1/sample/ops/topk_topp_sampler.py`
61. `vllm/logger.py`
62. `vllm/v1/sample/logits_processor/__init__.py`
63. `vllm/v1/sample/logits_processor/state.py`
64. `vllm/v1/sample/logits_processor/builtin.py`
65. `vllm/v1/worker/gpu_input_batch.py`
66. `vllm/v1/worker/block_table.py`
67. `vllm/v1/utils.py`
68. `vllm/v1/cudagraph_dispatcher.py`
69. `vllm/usage/usage_lib.py`
70. `vllm/model_executor/model_loader/utils.py`
71. `vllm/model_executor/model_loader/__init__.py`
72. `vllm/model_executor/model_loader/default_loader.py`
73. `vllm/model_executor/model_loader/base_loader.py`
74. `vllm/model_executor/models/qwen2.py`
75. `vllm/model_executor/layers/vocab_parallel_embedding.py`
76. `vllm/model_executor/layers/quantization/base_config.py`
77. `vllm/distributed/utils.py`
78. `vllm/model_executor/layers/linear.py`
79. `vllm/model_executor/layers/rotary_embedding/__init__.py`
80. `vllm/model_executor/layers/rotary_embedding/base.py`
81. `vllm/attention/layer.py`
82. `vllm/attention/selector.py`
83. `vllm/v1/attention/backends/triton_attn.py`
84. `vllm/model_executor/layers/activation.py`
85. `vllm/model_executor/layers/layernorm.py`
86. `vllm/connections.py`
87. `vllm/model_executor/layers/logits_processor.py`
88. `vllm/model_executor/models/interfaces.py`
89. `vllm/v1/core/kv_cache_utils.py`
90. `vllm/v1/kv_cache_interface.py`
91. `vllm/attention/backends/abstract.py`
92. `vllm/v1/attention/backends/utils.py`
93. `vllm/v1/worker/utils.py`
94. `vllm/v1/structured_output/__init__.py`
95. `vllm/v1/core/sched/scheduler.py`
96. `vllm/distributed/kv_events.py`
97. `vllm/v1/core/sched/request_queue.py`
98. `vllm/v1/core/encoder_cache_manager.py`
99. `vllm/v1/core/kv_cache_manager.py`
100. `vllm/v1/core/kv_cache_coordinator.py`
101. `vllm/v1/core/block_pool.py`
102. `vllm/v1/core/single_type_kv_cache_manager.py`
103. `vllm/v1/core/sched/interface.py`
104. `vllm/model_executor/models/interfaces_base.py`
105. `vllm/plugins/io_processors/__init__.py`
106. `vllm/sampling_params.py`
107. `vllm/inputs/parse.py`
108. `vllm/inputs/data.py`
109. `vllm/v1/engine/logprobs.py`
110. `vllm/v1/engine/detokenizer.py`
111. `vllm/v1/request.py`
112. `vllm/v1/core/sched/output.py`
113. `vllm/forward_context.py`
114. `vllm/v1/worker/kv_connector_model_runner_mixin.py`
115. `vllm/distributed/communication_op.py`
116. `vllm/model_executor/layers/utils.py`
117. `vllm/attention/ops/triton_unified_attention.py`
118. `vllm/v1/core/sched/utils.py`
119. `vllm/v1/engine/__init__.py`
120. `vllm/outputs.py`

## 3. 按首次触发顺序参与的核心具体类清单
`LLM`, `PassConfig`, `CompilationConfig`, `EngineArgs`, `NewLineFormatter`, `LLMEngine`, `NvmlCudaPlatform`, `DeviceConfig`, `ModelConfig`, `HFConfigParser`, `LazyLoader`, `_ModelRegistry`, `_LazyRegisteredModel`, `is_encoder_decoder.<locals>`, `with_nvml_context.<locals>`, `convertStrBytes.<locals>`, `CacheConfig`, `ParallelConfig`, `register_speculator.<locals>`, `SchedulerConfig`, `LoadConfig`, `DecodingConfig`, `ObservabilityConfig`, `VllmConfig`, `CUDAGraphMode`, `Executor`, `TokenizerGroup`, `LRUCache`, `Processor`, `MultiModalRegistry`, `InputPreprocessor`, `OutputProcessor`, `LoRARequestStates`, `EngineCoreClient`, `InprocClient`, `EngineCore`, `UniProcExecutor`, `WorkerWrapperBase`, `CustomOp`, `DeviceCapability`, `DistributionBasedRouting`, `ScalarType`, `LazyDict`, `PlaceholderModule`, `_PlaceholderModuleAttr`, `LlamaModel`, `Worker`, `MemorySnapshot`, `GroupCoordinator`, `GPUModelRunner`, `Sampler`, `TopKTopPSampler`, `LogitsProcessors`, `MinTokensLogitsProcessor`, `LogitBiasLogitsProcessor`, `MinPLogitsProcessor`, `InputBatch`, `MultiGroupBlockTable`, `BlockTable`, `BatchUpdateBuilder`, `CpuGpuBuffer`, `CudagraphDispatcher`, `Qwen2Model`, `UsageMessage`, `DeviceMemoryProfiler`, `DefaultModelLoader`, `Qwen2ForCausalLM`, `VocabParallelEmbedding`, `VocabParallelEmbeddingShardIndices`, `UnquantizedEmbeddingMethod`, `Qwen2DecoderLayer`, `Qwen2Attention`, `QKVParallelLinear`, `UnquantizedLinearMethod`, `RowParallelLinear`, `RotaryEmbedding`, `Attention`, `TritonAttentionBackend`, `TritonAttentionImpl`, `Qwen2MLP`, `MergedColumnParallelLinear`, `SiluAndMul`, `RMSNorm`, `HTTPConnection`, `LogitsProcessor`, `AutoWeightsLoader`, `FullAttentionSpec`, `TritonAttentionMetadataBuilder`, `AttentionBackend`, `StructuredOutputManager`, `Scheduler`, `EventPublisherFactory`, `NullEventPublisher`, `EncoderCacheManager`, `KVCacheManager`, `UnitaryKVCacheCoordinator`, `BlockPool`, `FreeKVCacheBlockQueue`, `FullAttentionManager`, `Counter`, `SamplingParams`, `Processor._validate_multi_modal_uuids.<locals>`, `CachedQwen2TokenizerFast`, `RequestState`, `LogprobsProcessor`, `IncrementalDetokenizer`, `FastIncrementalDetokenizer`, `Request`, `ConstantList`, `get_request_block_hasher.<locals>`, `FCFSRequestQueue`, `KVCacheBlock`, `KVCacheBlocks`, `NewRequestData`, `CachedRequestState`, `ForwardContext`, `KVConnectorModelRunnerMixin`, `RequestStatus`, `EngineCoreOutputs`, `RequestOutput`, `EngineCoreOutput`

## 4. 调用频次 Top 35 方法统计
| 排名 | 类.方法 | 调用次数 | 累计包含耗时 (ms) |
|---:|:---|---:|---:|
| 1 | `NvmlCudaPlatform.is_tpu` | 517 | 5.28 |
| 2 | `NvmlCudaPlatform.is_cpu` | 425 | 3.79 |
| 3 | `NvmlCudaPlatform.is_rocm` | 373 | 4.05 |
| 4 | `AutoWeightsLoader._load_module` | 342 | 1018.04 |
| 5 | `DefaultModelLoader.get_all_weights` | 291 | 99.20 |
| 6 | `vllm/model_executor/model_loader/weight_utils.py:safetensors_weights_iterator` | 291 | 64.20 |
| 7 | `AutoWeightsLoader._can_skip` | 291 | 11.56 |
| 8 | `vllm/model_executor/utils.py:set_weight_attrs` | 218 | 25.26 |
| 9 | `vllm/model_executor/model_loader/utils.py:device_loading_context` | 194 | 12.76 |
| 10 | `NvmlCudaPlatform.is_xpu` | 174 | 1.24 |
| 11 | `CustomOp.default_on` | 172 | 4.25 |
| 12 | `NvmlCudaPlatform.is_out_of_tree` | 172 | 1.20 |
| 13 | `AutoWeightsLoader._get_qualname` | 171 | 1.50 |
| 14 | `RowParallelLinear.__init__` | 144 | 136.62 |
| 15 | `QKVParallelLinear.weight_loader` | 144 | 35.79 |
| 16 | `vllm/model_executor/layers/utils.py:dispatch_unquantized_gemm` | 144 | 11.22 |
| 17 | `vllm/model_executor/layers/utils.py:default_unquantized_gemm` | 144 | 17.84 |
| 18 | `UnquantizedLinearMethod.apply` | 128 | 36.69 |
| 19 | `RMSNorm.__init__` | 98 | 62.32 |
| 20 | `vllm/model_executor/model_loader/weight_utils.py:maybe_remap_kv_scale_name` | 98 | 1.78 |
| 21 | `FullAttentionSpec.page_size_bytes` | 98 | 6.60 |
| 22 | `vllm/utils/__init__.py:get_dtype_size` | 98 | 2.66 |
| 23 | `QKVParallelLinear.__init__` | 96 | 145.70 |
| 24 | `UnquantizedLinearMethod.create_weights` | 96 | 64.57 |
| 25 | `MergedColumnParallelLinear.__init__` | 96 | 130.47 |
| 26 | `UnquantizedLinearMethod.process_weights_after_loading` | 96 | 4.52 |
| 27 | `vllm/v1/utils.py:record_function_or_nullcontext` | 96 | 4.83 |
| 28 | `RMSNorm.forward` | 80 | 23.78 |
| 29 | `RMSNorm.forward_cuda` | 80 | 18.91 |
| 30 | `InputBatch.num_reqs` | 66 | 0.59 |
| 31 | `InputBatch.req_ids` | 64 | 1.18 |
| 32 | `CpuGpuBuffer.copy_to_gpu` | 64 | 3.02 |
| 33 | `RowParallelLinear.forward` | 64 | 22.81 |
| 34 | `vllm/model_executor/layers/layernorm.py:fused_add_rms_norm` | 64 | 8.37 |
| 35 | `vllm/_custom_ops.py:fused_add_rms_norm` | 64 | 3.97 |
