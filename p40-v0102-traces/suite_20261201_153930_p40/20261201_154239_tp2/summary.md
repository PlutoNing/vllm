# Execution Trace Summary: `tp2`

## 1. 运行配置元数据
- **Case**: `tp2`
- **Total Recorded Events**: `250001` (truncated=True)
- **Wall Time**: `36.30s`
- **Metadata**: `{'vllm': '0.10.2+pascal', 'attn_backend': 'TRITON_ATTN_VLLM_V1', 'gpu_ids': '0,1', 'llm_kwargs': {'model': '/data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct', 'dtype': 'half', 'enforce_eager': 'True', 'block_size': '16', 'max_model_len': '256', 'max_num_seqs': '4', 'max_num_batched_tokens': '256', 'gpu_memory_utilization': '0.5', 'num_gpu_blocks_override': '32', 'enable_prefix_caching': 'True', 'tensor_parallel_size': '2', 'distributed_executor_backend': 'mp', 'disable_custom_all_reduce': 'True'}}`
- **Workload Output**: `['prompt_len=20, generated_tokens=[198, 102349, 1447, 71703, 25, 220, 422, 271, 33975, 25, 220, 87752, 105196, 101888, 99655, 103960]']`

## 2. 按首次触发顺序经过的源码文件清单（阅读路线图）
1. `vllm/v1/engine/core.py`
2. `vllm/v1/executor/abstract.py`
3. `vllm/v1/executor/multiproc_executor.py`
4. `vllm/distributed/device_communicators/shm_broadcast.py`
5. `vllm/distributed/utils.py`
6. `vllm/v1/core/kv_cache_utils.py`
7. `vllm/v1/kv_cache_interface.py`
8. `vllm/entrypoints/llm.py`
9. `vllm/entrypoints/utils.py`
10. `vllm/v1/engine/llm_engine.py`
11. `vllm/v1/engine/processor.py`
12. `vllm/v1/engine/output_processor.py`
13. `vllm/v1/engine/logprobs.py`
14. `vllm/v1/engine/detokenizer.py`
15. `vllm/v1/engine/core_client.py`
16. `vllm/v1/request.py`
17. `vllm/v1/core/sched/scheduler.py`
18. `vllm/v1/core/sched/request_queue.py`
19. `vllm/v1/core/sched/interface.py`
20. `vllm/v1/core/kv_cache_manager.py`
21. `vllm/v1/core/kv_cache_coordinator.py`
22. `vllm/v1/core/single_type_kv_cache_manager.py`
23. `vllm/v1/core/block_pool.py`
24. `vllm/v1/core/sched/output.py`
25. `vllm/v1/core/encoder_cache_manager.py`
26. `vllm/v1/core/sched/utils.py`

## 3. 按首次触发顺序参与的核心具体类清单
`EngineCore`, `MultiprocExecutor`, `MessageQueue`, `ShmRingBuffer`, `MultiprocExecutor.collective_rpc.<locals>`, `SpinTimer`, `FullAttentionSpec`, `LLM`, `LLMEngine`, `Processor`, `Processor._validate_multi_modal_uuids.<locals>`, `OutputProcessor`, `RequestState`, `LogprobsProcessor`, `IncrementalDetokenizer`, `FastIncrementalDetokenizer`, `InprocClient`, `Request`, `get_request_block_hasher.<locals>`, `Scheduler`, `FCFSRequestQueue`, `KVCacheManager`, `UnitaryKVCacheCoordinator`, `FullAttentionManager`, `BlockPool`, `FreeKVCacheBlockQueue`, `KVCacheBlock`, `KVCacheBlocks`, `NewRequestData`, `EncoderCacheManager`, `RequestStatus`

## 4. 调用频次 Top 35 方法统计
| 排名 | 类.方法 | 调用次数 | 累计包含耗时 (ms) |
|---:|:---|---:|---:|
| 1 | `ShmRingBuffer.get_metadata` | 62289 | 533.94 |
| 2 | `SpinTimer.spin` | 31133 | 735.30 |
| 3 | `vllm/distributed/utils.py:sched_yield` | 31133 | 244.52 |
| 4 | `FullAttentionSpec.page_size_bytes` | 100 | 2.97 |
| 5 | `FullAttentionSpec.max_memory_usage_bytes` | 50 | 4.06 |
| 6 | `ShmRingBuffer.get_data` | 24 | 0.25 |
| 7 | `FastIncrementalDetokenizer._protected_step` | 21 | 0.38 |
| 8 | `MessageQueue.acquire_read` | 15 | 1011.27 |
| 9 | `MessageQueue.acquire_write` | 10 | 1.80 |
| 10 | `MultiprocExecutor.collective_rpc.<locals>.get_response` | 8 | 1013.57 |
| 11 | `MessageQueue.dequeue` | 8 | 1012.83 |
| 12 | `FullAttentionSpec.merge_window_sizes` | 8 | 0.08 |
| 13 | `SpinTimer.record_activity` | 7 | 0.06 |
| 14 | `Request.num_tokens` | 7 | 0.09 |
| 15 | `MultiprocExecutor.collective_rpc` | 5 | 1018.25 |
| 16 | `MessageQueue.enqueue` | 5 | 3.49 |
| 17 | `KVCacheBlock.block_hash` | 5 | 0.08 |
| 18 | `vllm/v1/core/kv_cache_utils.py:max_memory_usage_bytes` | 4 | 8.24 |
| 19 | `FullAttentionSpec.merge` | 4 | 3.88 |
| 20 | `FastIncrementalDetokenizer.__init__` | 3 | 2.03 |
| 21 | `BlockPool.get_num_free_blocks` | 3 | 0.04 |
| 22 | `vllm/v1/core/kv_cache_utils.py:get_kv_cache_config` | 2 | 27.48 |
| 23 | `vllm/v1/core/kv_cache_utils.py:check_enough_kv_cache_memory` | 2 | 8.35 |
| 24 | `vllm/v1/core/kv_cache_utils.py:is_kv_cache_type_attention_free` | 2 | 0.02 |
| 25 | `vllm/v1/core/kv_cache_utils.py:is_kv_cache_type_uniform` | 2 | 2.63 |
| 26 | `vllm/v1/core/kv_cache_utils.py:_get_kv_cache_config_uniform_type` | 2 | 14.43 |
| 27 | `vllm/v1/core/kv_cache_utils.py:get_uniform_page_size` | 2 | 1.98 |
| 28 | `vllm/v1/core/kv_cache_utils.py:get_num_blocks` | 2 | 6.54 |
| 29 | `vllm/v1/core/kv_cache_utils.py:create_kv_cache_group_specs` | 2 | 1.94 |
| 30 | `vllm/v1/core/kv_cache_utils.py:get_max_concurrency_for_kv_cache_config` | 2 | 0.70 |
| 31 | `get_request_block_hasher.<locals>.request_block_hasher` | 2 | 1.89 |
| 32 | `LLMEngine.has_unfinished_requests` | 2 | 0.35 |
| 33 | `OutputProcessor.has_unfinished_requests` | 2 | 0.03 |
| 34 | `LLMEngine.step` | 2 | 530.03 |
| 35 | `InprocClient.get_output` | 2 | 526.79 |
