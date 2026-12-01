# Execution Trace Summary: `preempt`

## 1. 运行配置元数据
- **Case**: `preempt`
- **Total Recorded Events**: `21934` (truncated=False)
- **Wall Time**: `21.91s`
- **Metadata**: `{'vllm': '0.10.2+pascal', 'attn_backend': 'TRITON_ATTN_VLLM_V1', 'gpu_ids': '0', 'llm_kwargs': {'model': '/data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct', 'dtype': 'half', 'enforce_eager': 'True', 'block_size': '16', 'max_model_len': '256', 'max_num_seqs': '4', 'max_num_batched_tokens': '256', 'gpu_memory_utilization': '0.5', 'num_gpu_blocks_override': '12', 'enable_prefix_caching': 'True'}}`
- **Workload Output**: `['req[0] out_len=36', 'req[1] out_len=36', 'req[2] out_len=36']`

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
| 1 | `Request.num_tokens` | 347 | 2.55 |
| 2 | `UnquantizedLinearMethod.apply` | 344 | 47.72 |
| 3 | `vllm/distributed/parallel_state.py:get_pp_group` | 258 | 2.28 |
| 4 | `vllm/distributed/kv_transfer/kv_transfer_state.py:has_kv_transfer_group` | 216 | 1.75 |
| 5 | `InputBatch.num_reqs` | 177 | 1.32 |
| 6 | `InputBatch.req_ids` | 172 | 2.41 |
| 7 | `RowParallelLinear.forward` | 172 | 34.52 |
| 8 | `GroupCoordinator.is_first_rank` | 129 | 3.62 |
| 9 | `GroupCoordinator.first_rank` | 129 | 0.77 |
| 10 | `GroupCoordinator.is_last_rank` | 129 | 3.95 |
| 11 | `GroupCoordinator.last_rank` | 129 | 0.78 |
| 12 | `BlockPool.get_num_free_blocks` | 124 | 0.79 |
| 13 | `FastIncrementalDetokenizer._protected_step` | 120 | 1.99 |
| 14 | `CachedRequestState.num_tokens` | 116 | 0.85 |
| 15 | `KVCacheManager.allocate_slots` | 115 | 64.24 |
| 16 | `UnitaryKVCacheCoordinator.remove_skipped_blocks` | 115 | 3.82 |
| 17 | `FullAttentionManager.remove_skipped_blocks` | 115 | 0.77 |
| 18 | `UnitaryKVCacheCoordinator.get_num_blocks_to_allocate` | 115 | 7.38 |
| 19 | `FullAttentionManager.get_num_blocks_to_allocate` | 115 | 2.34 |
| 20 | `get_request_block_hasher.<locals>.request_block_hasher` | 111 | 6.87 |
| 21 | `BlockPool.touch` | 108 | 1.20 |
| 22 | `UnitaryKVCacheCoordinator.save_new_computed_blocks` | 108 | 4.23 |
| 23 | `FullAttentionManager.save_new_computed_blocks` | 108 | 0.94 |
| 24 | `UnitaryKVCacheCoordinator.allocate_new_blocks` | 108 | 8.99 |
| 25 | `FullAttentionManager.allocate_new_blocks` | 108 | 3.97 |
| 26 | `UnitaryKVCacheCoordinator.cache_blocks` | 108 | 11.66 |
| 27 | `FullAttentionManager.cache_blocks` | 108 | 8.31 |
| 28 | `BlockPool.cache_full_blocks` | 108 | 2.38 |
| 29 | `KVCacheBlocks.get_block_ids` | 108 | 1.79 |
| 30 | `Scheduler._update_request_with_output` | 108 | 20.87 |
| 31 | `Request.append_output_token_ids` | 108 | 8.73 |
| 32 | `vllm/v1/core/sched/utils.py:check_stop` | 108 | 6.18 |
| 33 | `Request.num_output_tokens` | 108 | 0.67 |
| 34 | `Request.get_finished_reason` | 108 | 3.75 |
| 35 | `RequestStatus.get_finished_reason` | 108 | 0.89 |
