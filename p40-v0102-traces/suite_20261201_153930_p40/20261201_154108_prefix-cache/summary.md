# Execution Trace Summary: `prefix-cache`

## 1. 运行配置元数据
- **Case**: `prefix-cache`
- **Total Recorded Events**: `3989` (truncated=False)
- **Wall Time**: `19.89s`
- **Metadata**: `{'vllm': '0.10.2+pascal', 'attn_backend': 'TRITON_ATTN_VLLM_V1', 'gpu_ids': '0', 'llm_kwargs': {'model': '/data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct', 'dtype': 'half', 'enforce_eager': 'True', 'block_size': '16', 'max_model_len': '256', 'max_num_seqs': '4', 'max_num_batched_tokens': '256', 'gpu_memory_utilization': '0.5', 'num_gpu_blocks_override': '32', 'enable_prefix_caching': 'True'}}`
- **Workload Output**: `['round1 out=[279, 220, 16, 24]', 'round2 out=[66, 220, 200, 200]']`

## 2. 按首次触发顺序经过的源码文件清单（阅读路线图）
1. `vllm/v1/engine/core.py`
2. `vllm/v1/executor/abstract.py`
3. `vllm/executor/uniproc_executor.py`
4. `vllm/v1/worker/gpu_worker.py`
5. `vllm/v1/worker/gpu_model_runner.py`
6. `vllm/v1/core/kv_cache_utils.py`
7. `vllm/v1/kv_cache_interface.py`
8. `vllm/worker/worker_base.py`
9. `vllm/attention/layer.py`
10. `vllm/attention/backends/abstract.py`
11. `vllm/v1/attention/backends/triton_attn.py`
12. `vllm/v1/attention/backends/utils.py`
13. `vllm/v1/worker/utils.py`
14. `vllm/model_executor/models/utils.py`
15. `vllm/distributed/kv_transfer/kv_transfer_state.py`
16. `vllm/entrypoints/llm.py`
17. `vllm/entrypoints/utils.py`
18. `vllm/v1/engine/llm_engine.py`
19. `vllm/v1/engine/processor.py`
20. `vllm/v1/engine/output_processor.py`
21. `vllm/v1/engine/logprobs.py`
22. `vllm/v1/engine/detokenizer.py`
23. `vllm/v1/engine/core_client.py`
24. `vllm/v1/request.py`
25. `vllm/v1/core/sched/scheduler.py`
26. `vllm/v1/core/sched/request_queue.py`
27. `vllm/v1/core/sched/interface.py`
28. `vllm/v1/core/kv_cache_manager.py`
29. `vllm/v1/core/kv_cache_coordinator.py`
30. `vllm/v1/core/single_type_kv_cache_manager.py`
31. `vllm/v1/core/block_pool.py`
32. `vllm/v1/core/sched/output.py`
33. `vllm/v1/core/encoder_cache_manager.py`
34. `vllm/distributed/parallel_state.py`
35. `vllm/v1/worker/gpu_input_batch.py`
36. `vllm/v1/sample/logits_processor/state.py`
37. `vllm/v1/worker/block_table.py`
38. `vllm/v1/sample/logits_processor/builtin.py`
39. `vllm/v1/worker/kv_connector_model_runner_mixin.py`
40. `vllm/model_executor/models/qwen2.py`
41. `vllm/distributed/communication_op.py`
42. `vllm/model_executor/layers/linear.py`
43. `vllm/attention/ops/triton_unified_attention.py`
44. `vllm/model_executor/layers/logits_processor.py`
45. `vllm/v1/sample/sampler.py`
46. `vllm/v1/core/sched/utils.py`
47. `vllm/v1/engine/__init__.py`

## 3. 按首次触发顺序参与的核心具体类清单
`EngineCore`, `UniProcExecutor`, `Worker`, `GPUModelRunner`, `FullAttentionSpec`, `WorkerWrapperBase`, `Attention`, `TritonAttentionBackend`, `TritonAttentionMetadataBuilder`, `AttentionBackend`, `LLM`, `LLMEngine`, `Processor`, `Processor._validate_multi_modal_uuids.<locals>`, `OutputProcessor`, `RequestState`, `LogprobsProcessor`, `IncrementalDetokenizer`, `FastIncrementalDetokenizer`, `InprocClient`, `Request`, `get_request_block_hasher.<locals>`, `Scheduler`, `FCFSRequestQueue`, `KVCacheManager`, `UnitaryKVCacheCoordinator`, `FullAttentionManager`, `BlockPool`, `FreeKVCacheBlockQueue`, `KVCacheBlock`, `KVCacheBlocks`, `NewRequestData`, `EncoderCacheManager`, `GroupCoordinator`, `InputBatch`, `BatchUpdateBuilder`, `CachedRequestState`, `MultiGroupBlockTable`, `BlockTable`, `LogitsProcessors`, `MinPLogitsProcessor`, `MinTokensLogitsProcessor`, `LogitBiasLogitsProcessor`, `KVConnectorModelRunnerMixin`, `Qwen2ForCausalLM`, `Qwen2Model`, `Qwen2DecoderLayer`, `Qwen2Attention`, `QKVParallelLinear`, `UnquantizedLinearMethod`, `TritonAttentionImpl`, `RowParallelLinear`, `Qwen2MLP`, `MergedColumnParallelLinear`, `LogitsProcessor`, `Sampler`, `RequestStatus`, `EngineCoreOutput`

## 4. 调用频次 Top 35 方法统计
| 排名 | 类.方法 | 调用次数 | 累计包含耗时 (ms) |
|---:|:---|---:|---:|
| 1 | `FullAttentionSpec.page_size_bytes` | 98 | 3.05 |
| 2 | `UnquantizedLinearMethod.apply` | 64 | 8.41 |
| 3 | `vllm/distributed/parallel_state.py:get_pp_group` | 48 | 0.42 |
| 4 | `vllm/distributed/kv_transfer/kv_transfer_state.py:has_kv_transfer_group` | 41 | 0.35 |
| 5 | `InputBatch.num_reqs` | 33 | 0.25 |
| 6 | `InputBatch.req_ids` | 32 | 0.47 |
| 7 | `RowParallelLinear.forward` | 32 | 6.12 |
| 8 | `Request.num_tokens` | 30 | 0.27 |
| 9 | `FullAttentionSpec.max_memory_usage_bytes` | 25 | 2.39 |
| 10 | `TritonAttentionBackend.full_cls_name` | 24 | 0.15 |
| 11 | `TritonAttentionBackend.get_kv_cache_shape` | 24 | 0.21 |
| 12 | `AttentionBackend.get_kv_cache_stride_order` | 24 | 0.18 |
| 13 | `vllm/model_executor/models/utils.py:extract_layer_index` | 24 | 0.41 |
| 14 | `GroupCoordinator.is_first_rank` | 24 | 0.87 |
| 15 | `GroupCoordinator.first_rank` | 24 | 0.15 |
| 16 | `GroupCoordinator.is_last_rank` | 24 | 0.93 |
| 17 | `GroupCoordinator.last_rank` | 24 | 0.17 |
| 18 | `FastIncrementalDetokenizer._protected_step` | 16 | 0.28 |
| 19 | `vllm/v1/sample/logits_processor/builtin.py:process_dict_updates` | 16 | 0.54 |
| 20 | `vllm/distributed/parallel_state.py:get_tp_group` | 16 | 0.12 |
| 21 | `Qwen2DecoderLayer.forward` | 16 | 2800.50 |
| 22 | `Qwen2Attention.forward` | 16 | 2779.88 |
| 23 | `QKVParallelLinear.forward` | 16 | 4.79 |
| 24 | `Attention.forward` | 16 | 2763.17 |
| 25 | `vllm/attention/layer.py:unified_attention_with_output` | 16 | 2759.59 |
| 26 | `vllm/attention/layer.py:wait_for_kv_layer_from_connector` | 16 | 0.62 |
| 27 | `TritonAttentionImpl.forward` | 16 | 2754.57 |
| 28 | `vllm/attention/ops/triton_unified_attention.py:unified_attention` | 16 | 2747.87 |
| 29 | `vllm/attention/layer.py:maybe_save_kv_layer_to_connector` | 16 | 0.69 |
| 30 | `Qwen2MLP.forward` | 16 | 11.48 |
| 31 | `MergedColumnParallelLinear.forward` | 16 | 2.90 |
| 32 | `CachedRequestState.num_tokens` | 12 | 0.12 |
| 33 | `UniProcExecutor.collective_rpc` | 11 | 3263.05 |
| 34 | `get_request_block_hasher.<locals>.request_block_hasher` | 10 | 2.76 |
| 35 | `LLMEngine.has_unfinished_requests` | 10 | 0.91 |
