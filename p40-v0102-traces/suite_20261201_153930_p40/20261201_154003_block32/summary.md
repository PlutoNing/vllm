# Execution Trace Summary: `block32`

## 1. 运行配置元数据
- **Case**: `block32`
- **Total Recorded Events**: `12677` (truncated=False)
- **Wall Time**: `24.00s`
- **Metadata**: `{'vllm': '0.10.2+pascal', 'attn_backend': 'TRITON_ATTN_VLLM_V1', 'gpu_ids': '0', 'llm_kwargs': {'model': '/data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct', 'dtype': 'half', 'enforce_eager': 'True', 'block_size': '32', 'max_model_len': '256', 'max_num_seqs': '4', 'max_num_batched_tokens': '256', 'gpu_memory_utilization': '0.5', 'num_gpu_blocks_override': '24', 'enable_prefix_caching': 'True'}}`
- **Workload Output**: `['prompt_len=36, generated_tokens=[222, 126, 225, 126, 225, 126, 225, 126, 225, 126, 225, 126, 225, 126, 225, 126, 225, 126, 225, 126, 225, 126, 225, 126, 225, 126, 225, 126, 225, 126, 225, 126]']`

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
| 1 | `UnquantizedLinearMethod.apply` | 256 | 29.53 |
| 2 | `vllm/distributed/parallel_state.py:get_pp_group` | 192 | 1.64 |
| 3 | `vllm/distributed/kv_transfer/kv_transfer_state.py:has_kv_transfer_group` | 161 | 1.58 |
| 4 | `InputBatch.num_reqs` | 129 | 0.94 |
| 5 | `InputBatch.req_ids` | 128 | 1.82 |
| 6 | `RowParallelLinear.forward` | 128 | 24.23 |
| 7 | `Request.num_tokens` | 99 | 0.74 |
| 8 | `FullAttentionSpec.page_size_bytes` | 98 | 2.92 |
| 9 | `GroupCoordinator.is_first_rank` | 96 | 2.79 |
| 10 | `GroupCoordinator.first_rank` | 96 | 0.61 |
| 11 | `GroupCoordinator.is_last_rank` | 96 | 2.92 |
| 12 | `GroupCoordinator.last_rank` | 96 | 0.59 |
| 13 | `FastIncrementalDetokenizer._protected_step` | 68 | 1.38 |
| 14 | `vllm/v1/sample/logits_processor/builtin.py:process_dict_updates` | 64 | 0.83 |
| 15 | `vllm/distributed/parallel_state.py:get_tp_group` | 64 | 0.46 |
| 16 | `Qwen2DecoderLayer.forward` | 64 | 5948.73 |
| 17 | `Qwen2Attention.forward` | 64 | 5876.79 |
| 18 | `QKVParallelLinear.forward` | 64 | 14.01 |
| 19 | `Attention.forward` | 64 | 5820.23 |
| 20 | `vllm/attention/layer.py:unified_attention_with_output` | 64 | 5807.83 |
| 21 | `vllm/attention/layer.py:wait_for_kv_layer_from_connector` | 64 | 2.23 |
| 22 | `TritonAttentionImpl.forward` | 64 | 5791.61 |
| 23 | `vllm/attention/ops/triton_unified_attention.py:unified_attention` | 64 | 5774.79 |
| 24 | `vllm/attention/layer.py:maybe_save_kv_layer_to_connector` | 64 | 2.43 |
| 25 | `Qwen2MLP.forward` | 64 | 42.18 |
| 26 | `MergedColumnParallelLinear.forward` | 64 | 11.67 |
| 27 | `UniProcExecutor.collective_rpc` | 35 | 7460.80 |
| 28 | `BlockPool.get_num_free_blocks` | 34 | 0.22 |
| 29 | `CachedRequestState.num_tokens` | 34 | 0.29 |
| 30 | `get_request_block_hasher.<locals>.request_block_hasher` | 33 | 3.26 |
| 31 | `LLMEngine.has_unfinished_requests` | 33 | 1.59 |
| 32 | `OutputProcessor.has_unfinished_requests` | 33 | 0.24 |
| 33 | `LLMEngine.step` | 32 | 7495.98 |
| 34 | `InprocClient.get_output` | 32 | 7479.88 |
| 35 | `EngineCore.step` | 32 | 7478.26 |
