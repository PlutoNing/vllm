# Execution Trace Summary: `shared-storage-connector`

## 1. 运行配置元数据
- **Case**: `shared-storage-connector`
- **Total Recorded Events**: `3677` (truncated=False)
- **Wall Time**: `19.63s`
- **Metadata**: `{'vllm': '0.10.2+pascal', 'attn_backend': 'TRITON_ATTN_VLLM_V1', 'gpu_ids': '0', 'llm_kwargs': {'model': '/data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct', 'dtype': 'half', 'enforce_eager': 'True', 'block_size': '16', 'max_model_len': '256', 'max_num_seqs': '4', 'max_num_batched_tokens': '256', 'gpu_memory_utilization': '0.5', 'num_gpu_blocks_override': '32', 'enable_prefix_caching': 'False', 'kv_transfer_config': "KVTransferConfig(kv_connector='SharedStorageConnector', engine_id='0d8c137d-98c1-4daa-a8f5-61666b478bf7', kv_buffer_device='cuda', kv_buffer_size=1000000000.0, kv_role='kv_both', kv_rank=None, kv_parallel_size=1, kv_ip='127.0.0.1', kv_port=14579, kv_connector_extra_config={'shared_storage_path': '/tmp/vllm_p40_shared_storage_kv'}, kv_connector_module_path=None)"}}`
- **Workload Output**: `['round1_disk_save out=[274, 264, 274]', 'round2_disk_load out=[84, 263, 198]']`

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
16. `vllm/distributed/kv_transfer/kv_connector/v1/base.py`
17. `vllm/entrypoints/llm.py`
18. `vllm/entrypoints/utils.py`
19. `vllm/v1/engine/llm_engine.py`
20. `vllm/v1/engine/processor.py`
21. `vllm/v1/engine/output_processor.py`
22. `vllm/v1/engine/logprobs.py`
23. `vllm/v1/engine/detokenizer.py`
24. `vllm/v1/engine/core_client.py`
25. `vllm/v1/request.py`
26. `vllm/v1/core/sched/scheduler.py`
27. `vllm/v1/core/sched/request_queue.py`
28. `vllm/v1/core/sched/interface.py`
29. `vllm/v1/core/kv_cache_manager.py`
30. `vllm/distributed/kv_transfer/kv_connector/v1/shared_storage_connector.py`
31. `vllm/v1/core/kv_cache_coordinator.py`
32. `vllm/v1/core/single_type_kv_cache_manager.py`
33. `vllm/v1/core/block_pool.py`
34. `vllm/v1/core/sched/output.py`
35. `vllm/v1/core/encoder_cache_manager.py`
36. `vllm/distributed/parallel_state.py`
37. `vllm/v1/worker/gpu_input_batch.py`
38. `vllm/v1/sample/logits_processor/state.py`
39. `vllm/v1/worker/block_table.py`
40. `vllm/v1/sample/logits_processor/builtin.py`
41. `vllm/v1/worker/kv_connector_model_runner_mixin.py`
42. `vllm/model_executor/models/qwen2.py`
43. `vllm/distributed/communication_op.py`
44. `vllm/model_executor/layers/linear.py`
45. `vllm/attention/ops/triton_unified_attention.py`
46. `vllm/model_executor/layers/logits_processor.py`
47. `vllm/v1/sample/sampler.py`
48. `vllm/v1/core/sched/utils.py`
49. `vllm/v1/engine/__init__.py`

## 3. 按首次触发顺序参与的核心具体类清单
`EngineCore`, `UniProcExecutor`, `Worker`, `GPUModelRunner`, `FullAttentionSpec`, `WorkerWrapperBase`, `Attention`, `TritonAttentionBackend`, `TritonAttentionMetadataBuilder`, `AttentionBackend`, `SharedStorageConnector`, `LLM`, `LLMEngine`, `Processor`, `Processor._validate_multi_modal_uuids.<locals>`, `OutputProcessor`, `RequestState`, `LogprobsProcessor`, `IncrementalDetokenizer`, `FastIncrementalDetokenizer`, `InprocClient`, `Request`, `get_request_block_hasher.<locals>`, `Scheduler`, `FCFSRequestQueue`, `KVCacheManager`, `KVCacheCoordinatorNoPrefixCache`, `FullAttentionManager`, `BlockPool`, `FreeKVCacheBlockQueue`, `KVCacheBlocks`, `NewRequestData`, `EncoderCacheManager`, `SharedStorageConnectorMetadata`, `ReqMeta`, `GroupCoordinator`, `InputBatch`, `BatchUpdateBuilder`, `CachedRequestState`, `MultiGroupBlockTable`, `BlockTable`, `LogitsProcessors`, `MinPLogitsProcessor`, `MinTokensLogitsProcessor`, `LogitBiasLogitsProcessor`, `KVConnectorModelRunnerMixin`, `Qwen2ForCausalLM`, `Qwen2Model`, `Qwen2DecoderLayer`, `Qwen2Attention`, `QKVParallelLinear`, `UnquantizedLinearMethod`, `TritonAttentionImpl`, `SharedStorageConnector.save_kv_layer.<locals>`, `RowParallelLinear`, `Qwen2MLP`, `MergedColumnParallelLinear`, `LogitsProcessor`, `Sampler`, `RequestStatus`, `EngineCoreOutput`, `SharedStorageConnector.start_load_kv.<locals>`

## 4. 调用频次 Top 35 方法统计
| 排名 | 类.方法 | 调用次数 | 累计包含耗时 (ms) |
|---:|:---|---:|---:|
| 1 | `FullAttentionSpec.page_size_bytes` | 98 | 2.89 |
| 2 | `UnquantizedLinearMethod.apply` | 48 | 6.81 |
| 3 | `vllm/distributed/parallel_state.py:get_pp_group` | 36 | 0.33 |
| 4 | `vllm/distributed/kv_transfer/kv_transfer_state.py:has_kv_transfer_group` | 31 | 0.26 |
| 5 | `vllm/distributed/kv_transfer/kv_transfer_state.py:get_kv_transfer_group` | 31 | 0.21 |
| 6 | `SharedStorageConnector._generate_foldername_debug` | 29 | 3.46 |
| 7 | `SharedStorageConnector._generate_filename_debug` | 26 | 5.07 |
| 8 | `FullAttentionSpec.max_memory_usage_bytes` | 25 | 2.47 |
| 9 | `InputBatch.num_reqs` | 25 | 0.20 |
| 10 | `TritonAttentionBackend.full_cls_name` | 24 | 0.14 |
| 11 | `TritonAttentionBackend.get_kv_cache_shape` | 24 | 0.17 |
| 12 | `AttentionBackend.get_kv_cache_stride_order` | 24 | 0.19 |
| 13 | `vllm/model_executor/models/utils.py:extract_layer_index` | 24 | 0.40 |
| 14 | `InputBatch.req_ids` | 24 | 0.35 |
| 15 | `vllm/distributed/kv_transfer/kv_transfer_state.py:is_v1_kv_transfer_group` | 24 | 0.42 |
| 16 | `RowParallelLinear.forward` | 24 | 4.85 |
| 17 | `SharedStorageConnector.start_load_kv.<locals>.inject_kv_into_layer` | 24 | 3.86 |
| 18 | `GroupCoordinator.is_first_rank` | 18 | 0.74 |
| 19 | `GroupCoordinator.first_rank` | 18 | 0.13 |
| 20 | `GroupCoordinator.is_last_rank` | 18 | 0.75 |
| 21 | `GroupCoordinator.last_rank` | 18 | 0.11 |
| 22 | `SharedStorageConnector._get_connector_metadata` | 18 | 0.14 |
| 23 | `Request.num_tokens` | 16 | 0.14 |
| 24 | `FastIncrementalDetokenizer._protected_step` | 14 | 0.25 |
| 25 | `vllm/v1/sample/logits_processor/builtin.py:process_dict_updates` | 12 | 0.48 |
| 26 | `KVConnectorModelRunnerMixin._get_kv_connector_output` | 12 | 24.25 |
| 27 | `vllm/distributed/parallel_state.py:get_tp_group` | 12 | 0.09 |
| 28 | `Qwen2DecoderLayer.forward` | 12 | 2809.98 |
| 29 | `Qwen2Attention.forward` | 12 | 2793.79 |
| 30 | `QKVParallelLinear.forward` | 12 | 3.87 |
| 31 | `Attention.forward` | 12 | 2780.23 |
| 32 | `vllm/attention/layer.py:unified_attention_with_output` | 12 | 2777.55 |
| 33 | `vllm/attention/layer.py:wait_for_kv_layer_from_connector` | 12 | 2.09 |
| 34 | `SharedStorageConnector.wait_for_layer_load` | 12 | 0.10 |
| 35 | `TritonAttentionImpl.forward` | 12 | 2753.28 |
