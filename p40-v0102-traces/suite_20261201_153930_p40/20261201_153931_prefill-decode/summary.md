# Execution Trace Summary: `prefill-decode`

## 1. 运行配置元数据
- **Case**: `prefill-decode`
- **Total Recorded Events**: `6741` (truncated=False)
- **Wall Time**: `22.58s`
- **Metadata**: `{'vllm': '0.10.2+pascal', 'attn_backend': 'TRITON_ATTN_VLLM_V1', 'gpu_ids': '0', 'llm_kwargs': {'model': '/data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct', 'dtype': 'half', 'enforce_eager': 'True', 'block_size': '16', 'max_model_len': '256', 'max_num_seqs': '4', 'max_num_batched_tokens': '256', 'gpu_memory_utilization': '0.5', 'num_gpu_blocks_override': '32', 'enable_prefix_caching': 'True'}}`
- **Workload Output**: `['prompt_len=20, generated_tokens=[198, 102349, 1447, 71703, 25, 220, 422, 271, 33975, 25, 220, 87752, 105196, 101888, 99655, 103960]']`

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
| 1 | `UnquantizedLinearMethod.apply` | 128 | 15.09 |
| 2 | `FullAttentionSpec.page_size_bytes` | 98 | 2.91 |
| 3 | `vllm/distributed/parallel_state.py:get_pp_group` | 96 | 0.84 |
| 4 | `vllm/distributed/kv_transfer/kv_transfer_state.py:has_kv_transfer_group` | 81 | 0.71 |
| 5 | `InputBatch.num_reqs` | 65 | 0.52 |
| 6 | `InputBatch.req_ids` | 64 | 0.91 |
| 7 | `RowParallelLinear.forward` | 64 | 12.11 |
| 8 | `Request.num_tokens` | 51 | 0.39 |
| 9 | `GroupCoordinator.is_first_rank` | 48 | 1.55 |
| 10 | `GroupCoordinator.first_rank` | 48 | 0.36 |
| 11 | `GroupCoordinator.is_last_rank` | 48 | 1.58 |
| 12 | `GroupCoordinator.last_rank` | 48 | 0.31 |
| 13 | `FastIncrementalDetokenizer._protected_step` | 36 | 0.69 |
| 14 | `vllm/v1/sample/logits_processor/builtin.py:process_dict_updates` | 32 | 0.59 |
| 15 | `vllm/distributed/parallel_state.py:get_tp_group` | 32 | 0.31 |
| 16 | `Qwen2DecoderLayer.forward` | 32 | 5359.68 |
| 17 | `Qwen2Attention.forward` | 32 | 5322.94 |
| 18 | `QKVParallelLinear.forward` | 32 | 7.71 |
| 19 | `Attention.forward` | 32 | 5293.11 |
| 20 | `vllm/attention/layer.py:unified_attention_with_output` | 32 | 5286.81 |
| 21 | `vllm/attention/layer.py:wait_for_kv_layer_from_connector` | 32 | 1.05 |
| 22 | `TritonAttentionImpl.forward` | 32 | 5278.14 |
| 23 | `vllm/attention/ops/triton_unified_attention.py:unified_attention` | 32 | 5268.06 |
| 24 | `vllm/attention/layer.py:maybe_save_kv_layer_to_connector` | 32 | 1.24 |
| 25 | `Qwen2MLP.forward` | 32 | 21.05 |
| 26 | `MergedColumnParallelLinear.forward` | 32 | 5.77 |
| 27 | `FullAttentionSpec.max_memory_usage_bytes` | 25 | 2.36 |
| 28 | `TritonAttentionBackend.full_cls_name` | 24 | 0.15 |
| 29 | `TritonAttentionBackend.get_kv_cache_shape` | 24 | 0.20 |
| 30 | `AttentionBackend.get_kv_cache_stride_order` | 24 | 0.18 |
| 31 | `vllm/model_executor/models/utils.py:extract_layer_index` | 24 | 0.43 |
| 32 | `UniProcExecutor.collective_rpc` | 19 | 6168.70 |
| 33 | `BlockPool.get_num_free_blocks` | 18 | 0.13 |
| 34 | `CachedRequestState.num_tokens` | 18 | 0.16 |
| 35 | `get_request_block_hasher.<locals>.request_block_hasher` | 17 | 2.64 |
