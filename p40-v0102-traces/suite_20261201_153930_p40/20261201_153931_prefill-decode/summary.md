# Execution Trace Summary: `prefill-decode`

## 1. 运行配置元数据
- **Case**: `prefill-decode`
- **Total Recorded Events**: `10961` (truncated=False)
- **Wall Time**: `31.99s`
- **Metadata**: `{'vllm': '0.10.2+pascal', 'attn_backend': 'TRITON_ATTN_VLLM_V1', 'gpu_ids': '0', 'llm_kwargs': {'model': '/data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct', 'dtype': 'half', 'enforce_eager': 'True', 'block_size': '16', 'max_model_len': '256', 'max_num_seqs': '4', 'max_num_batched_tokens': '256', 'gpu_memory_utilization': '0.5', 'num_gpu_blocks_override': '32', 'enable_prefix_caching': 'True'}}`
- **Workload Output**: `['prompt_len=20, generated_tokens=[198, 102349, 1447, 71703, 25, 220, 422, 271, 33975, 25, 220, 87752, 105196, 101888, 99655, 103960]']`

## 2. 按首次触发顺序经过的源码文件清单（阅读路线图）
1. `vllm/entrypoints/llm.py`
2. `vllm/config/compilation.py`
3. `vllm/engine/arg_utils.py`
4. `vllm/entrypoints/utils.py`
5. `vllm/engine/llm_engine.py`
6. `vllm/config/__init__.py`
7. `vllm/model_executor/models/registry.py`
8. `vllm/config/cache.py`
9. `vllm/config/parallel.py`
10. `vllm/config/scheduler.py`
11. `vllm/config/load.py`
12. `vllm/v1/engine/llm_engine.py`
13. `vllm/v1/executor/abstract.py`
14. `vllm/transformers_utils/tokenizer_group.py`
15. `vllm/transformers_utils/tokenizer.py`
16. `vllm/v1/engine/processor.py`
17. `vllm/multimodal/cache.py`
18. `vllm/multimodal/registry.py`
19. `vllm/inputs/preprocess.py`
20. `vllm/v1/engine/output_processor.py`
21. `vllm/v1/engine/core_client.py`
22. `vllm/v1/engine/core.py`
23. `vllm/executor/executor_base.py`
24. `vllm/executor/uniproc_executor.py`
25. `vllm/worker/worker_base.py`
26. `vllm/attention/utils/fa_utils.py`
27. `vllm/v1/worker/gpu_worker.py`
28. `vllm/v1/worker/worker_base.py`
29. `vllm/distributed/parallel_state.py`
30. `vllm/distributed/kv_transfer/kv_transfer_state.py`
31. `vllm/v1/worker/gpu_model_runner.py`
32. `vllm/model_executor/models/utils.py`
33. `vllm/v1/sample/sampler.py`
34. `vllm/v1/sample/ops/topk_topp_sampler.py`
35. `vllm/v1/sample/logits_processor/__init__.py`
36. `vllm/v1/sample/logits_processor/state.py`
37. `vllm/v1/sample/logits_processor/builtin.py`
38. `vllm/v1/worker/gpu_input_batch.py`
39. `vllm/v1/worker/block_table.py`
40. `vllm/model_executor/models/qwen2.py`
41. `vllm/distributed/utils.py`
42. `vllm/model_executor/layers/linear.py`
43. `vllm/attention/layer.py`
44. `vllm/attention/selector.py`
45. `vllm/v1/attention/backends/triton_attn.py`
46. `vllm/model_executor/layers/logits_processor.py`
47. `vllm/model_executor/models/interfaces.py`
48. `vllm/v1/core/kv_cache_utils.py`
49. `vllm/v1/kv_cache_interface.py`
50. `vllm/attention/backends/abstract.py`
51. `vllm/v1/attention/backends/utils.py`
52. `vllm/v1/worker/utils.py`
53. `vllm/v1/core/sched/scheduler.py`
54. `vllm/distributed/kv_events.py`
55. `vllm/v1/core/sched/request_queue.py`
56. `vllm/v1/core/encoder_cache_manager.py`
57. `vllm/v1/core/kv_cache_manager.py`
58. `vllm/v1/core/kv_cache_coordinator.py`
59. `vllm/v1/core/block_pool.py`
60. `vllm/v1/core/single_type_kv_cache_manager.py`
61. `vllm/v1/core/sched/interface.py`
62. `vllm/model_executor/models/interfaces_base.py`
63. `vllm/inputs/parse.py`
64. `vllm/inputs/data.py`
65. `vllm/v1/engine/logprobs.py`
66. `vllm/v1/engine/detokenizer.py`
67. `vllm/v1/request.py`
68. `vllm/v1/core/sched/output.py`
69. `vllm/v1/worker/kv_connector_model_runner_mixin.py`
70. `vllm/distributed/communication_op.py`
71. `vllm/attention/ops/triton_unified_attention.py`
72. `vllm/v1/core/sched/utils.py`
73. `vllm/v1/engine/__init__.py`

## 3. 按首次触发顺序参与的核心具体类清单
`LLM`, `PassConfig`, `CompilationConfig`, `EngineArgs`, `LLMEngine`, `DeviceConfig`, `ModelConfig`, `_ModelRegistry`, `_LazyRegisteredModel`, `CacheConfig`, `ParallelConfig`, `SchedulerConfig`, `LoadConfig`, `DecodingConfig`, `ObservabilityConfig`, `VllmConfig`, `CUDAGraphMode`, `Executor`, `TokenizerGroup`, `Processor`, `MultiModalRegistry`, `InputPreprocessor`, `OutputProcessor`, `EngineCoreClient`, `InprocClient`, `EngineCore`, `UniProcExecutor`, `WorkerWrapperBase`, `Worker`, `GroupCoordinator`, `GPUModelRunner`, `Sampler`, `TopKTopPSampler`, `LogitsProcessors`, `MinTokensLogitsProcessor`, `LogitBiasLogitsProcessor`, `MinPLogitsProcessor`, `InputBatch`, `MultiGroupBlockTable`, `BlockTable`, `BatchUpdateBuilder`, `Qwen2ForCausalLM`, `Qwen2Model`, `Qwen2DecoderLayer`, `Qwen2Attention`, `QKVParallelLinear`, `UnquantizedLinearMethod`, `RowParallelLinear`, `Attention`, `TritonAttentionBackend`, `TritonAttentionImpl`, `Qwen2MLP`, `MergedColumnParallelLinear`, `LogitsProcessor`, `AutoWeightsLoader`, `FullAttentionSpec`, `TritonAttentionMetadataBuilder`, `AttentionBackend`, `Scheduler`, `EventPublisherFactory`, `NullEventPublisher`, `EncoderCacheManager`, `KVCacheManager`, `UnitaryKVCacheCoordinator`, `BlockPool`, `FreeKVCacheBlockQueue`, `FullAttentionManager`, `Processor._validate_multi_modal_uuids.<locals>`, `CachedQwen2TokenizerFast`, `RequestState`, `LogprobsProcessor`, `IncrementalDetokenizer`, `FastIncrementalDetokenizer`, `Request`, `get_request_block_hasher.<locals>`, `FCFSRequestQueue`, `KVCacheBlock`, `KVCacheBlocks`, `NewRequestData`, `CachedRequestState`, `KVConnectorModelRunnerMixin`, `RequestStatus`, `EngineCoreOutputs`, `EngineCoreOutput`

## 4. 调用频次 Top 35 方法统计
| 排名 | 类.方法 | 调用次数 | 累计包含耗时 (ms) |
|---:|:---|---:|---:|
| 1 | `AutoWeightsLoader._load_module` | 342 | 876.85 |
| 2 | `AutoWeightsLoader._can_skip` | 291 | 12.86 |
| 3 | `AutoWeightsLoader._get_qualname` | 171 | 1.41 |
| 4 | `QKVParallelLinear.weight_loader` | 144 | 34.55 |
| 5 | `UnquantizedLinearMethod.apply` | 128 | 15.55 |
| 6 | `FullAttentionSpec.page_size_bytes` | 98 | 3.22 |
| 7 | `UnquantizedLinearMethod.create_weights` | 96 | 43.65 |
| 8 | `RowParallelLinear.__init__` | 96 | 83.68 |
| 9 | `UnquantizedLinearMethod.process_weights_after_loading` | 96 | 1.49 |
| 10 | `QKVParallelLinear.__init__` | 72 | 99.78 |
| 11 | `MergedColumnParallelLinear.__init__` | 72 | 93.42 |
| 12 | `InputBatch.num_reqs` | 66 | 0.53 |
| 13 | `InputBatch.req_ids` | 64 | 0.99 |
| 14 | `RowParallelLinear.forward` | 64 | 14.21 |
| 15 | `Request.num_tokens` | 51 | 0.43 |
| 16 | `GroupCoordinator.is_last_rank` | 50 | 2.26 |
| 17 | `GroupCoordinator.last_rank` | 50 | 0.36 |
| 18 | `GroupCoordinator.is_first_rank` | 49 | 2.23 |
| 19 | `GroupCoordinator.first_rank` | 49 | 0.37 |
| 20 | `RowParallelLinear.update_param_tp_status` | 48 | 4.12 |
| 21 | `RowParallelLinear.weight_loader` | 48 | 59.04 |
| 22 | `MergedColumnParallelLinear.weight_loader` | 48 | 90.37 |
| 23 | `FastIncrementalDetokenizer._protected_step` | 36 | 0.77 |
| 24 | `vllm/v1/sample/logits_processor/builtin.py:process_dict_updates` | 32 | 0.66 |
| 25 | `Qwen2DecoderLayer.forward` | 32 | 2826.49 |
| 26 | `Qwen2Attention.forward` | 32 | 2786.67 |
| 27 | `QKVParallelLinear.forward` | 32 | 8.55 |
| 28 | `Attention.forward` | 32 | 2754.17 |
| 29 | `vllm/attention/layer.py:unified_attention_with_output` | 32 | 2747.58 |
| 30 | `vllm/attention/layer.py:wait_for_kv_layer_from_connector` | 32 | 0.51 |
| 31 | `TritonAttentionImpl.forward` | 32 | 2738.97 |
| 32 | `vllm/attention/ops/triton_unified_attention.py:unified_attention` | 32 | 2729.91 |
| 33 | `vllm/attention/layer.py:maybe_save_kv_layer_to_connector` | 32 | 0.88 |
| 34 | `Qwen2MLP.forward` | 32 | 23.74 |
| 35 | `MergedColumnParallelLinear.forward` | 32 | 6.78 |
