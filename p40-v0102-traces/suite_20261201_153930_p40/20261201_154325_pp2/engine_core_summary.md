# Execution Trace Summary: `pp2 [EngineCoreProc]`

## 1. 运行配置元数据
- **Case**: `pp2`
- **Total Recorded Events**: `250001` (truncated=True)
- **Wall Time**: `34.26s`
- **Metadata**: `{'pid': 41847}`
- **Workload Output**: `['Spawned EngineCoreProc trace']`

## 2. 按首次触发顺序经过的源码文件清单（阅读路线图）
1. `vllm/v1/engine/core.py`
2. `vllm/v1/executor/abstract.py`
3. `vllm/v1/executor/multiproc_executor.py`
4. `vllm/distributed/device_communicators/shm_broadcast.py`
5. `vllm/distributed/utils.py`
6. `vllm/v1/core/kv_cache_utils.py`
7. `vllm/v1/kv_cache_interface.py`
8. `vllm/v1/core/sched/interface.py`
9. `vllm/v1/core/sched/scheduler.py`
10. `vllm/v1/engine/__init__.py`
11. `vllm/executor/executor_base.py`
12. `vllm/v1/core/sched/request_queue.py`
13. `vllm/v1/core/kv_cache_manager.py`
14. `vllm/v1/request.py`
15. `vllm/v1/core/kv_cache_coordinator.py`
16. `vllm/v1/core/single_type_kv_cache_manager.py`
17. `vllm/v1/core/block_pool.py`
18. `vllm/v1/core/sched/output.py`
19. `vllm/v1/core/encoder_cache_manager.py`

## 3. 按首次触发顺序参与的核心具体类清单
`EngineCoreProc`, `MultiprocExecutor`, `MessageQueue`, `ShmRingBuffer`, `MultiprocExecutor.collective_rpc.<locals>`, `SpinTimer`, `FullAttentionSpec`, `Scheduler`, `UtilityResult`, `FCFSRequestQueue`, `KVCacheManager`, `Request`, `UnitaryKVCacheCoordinator`, `FullAttentionManager`, `BlockPool`, `FreeKVCacheBlockQueue`, `KVCacheBlock`, `KVCacheBlocks`, `NewRequestData`, `EncoderCacheManager`

## 4. 调用频次 Top 35 方法统计
| 排名 | 类.方法 | 调用次数 | 累计包含耗时 (ms) |
|---:|:---|---:|---:|
| 1 | `ShmRingBuffer.get_metadata` | 62306 | 529.44 |
| 2 | `SpinTimer.spin` | 31136 | 757.46 |
| 3 | `vllm/distributed/utils.py:sched_yield` | 31136 | 251.08 |
| 4 | `FullAttentionSpec.page_size_bytes` | 52 | 1.83 |
| 5 | `ShmRingBuffer.get_data` | 32 | 0.37 |
| 6 | `FullAttentionSpec.max_memory_usage_bytes` | 26 | 2.56 |
| 7 | `MessageQueue.acquire_read` | 21 | 1908.00 |
| 8 | `KVCacheBlock.block_hash` | 15 | 0.50 |
| 9 | `MessageQueue.acquire_write` | 12 | 2.03 |
| 10 | `MultiprocExecutor.collective_rpc.<locals>.get_response` | 11 | 1910.87 |
| 11 | `MessageQueue.dequeue` | 11 | 1909.89 |
| 12 | `SpinTimer.record_activity` | 10 | 0.07 |
| 13 | `Request.num_tokens` | 9 | 0.24 |
| 14 | `FullAttentionSpec.merge_window_sizes` | 8 | 0.08 |
| 15 | `Scheduler.has_unfinished_requests` | 8 | 0.92 |
| 16 | `Scheduler.get_num_unfinished_requests` | 8 | 0.27 |
| 17 | `Scheduler.has_requests` | 7 | 1.94 |
| 18 | `MultiprocExecutor.collective_rpc` | 6 | 70.16 |
| 19 | `MessageQueue.enqueue` | 6 | 3.88 |
| 20 | `vllm/v1/core/kv_cache_utils.py:make_block_hash_with_group_id` | 6 | 0.19 |
| 21 | `BlockPool.get_num_free_blocks` | 6 | 0.13 |
| 22 | `BlockPool._maybe_evict_cached_block` | 6 | 0.72 |
| 23 | `EngineCoreProc._handle_client_request` | 5 | 6.68 |
| 24 | `vllm/v1/core/kv_cache_utils.py:max_memory_usage_bytes` | 4 | 5.10 |
| 25 | `FullAttentionSpec.merge` | 4 | 2.47 |
| 26 | `Scheduler.has_finished_requests` | 3 | 0.05 |
| 27 | `EngineCoreProc.add_request` | 3 | 1.32 |
| 28 | `Scheduler.add_request` | 3 | 0.68 |
| 29 | `FCFSRequestQueue.add_request` | 3 | 0.12 |
| 30 | `FCFSRequestQueue.peek_request` | 3 | 0.12 |
| 31 | `KVCacheManager.get_computed_blocks` | 3 | 2.83 |
| 32 | `UnitaryKVCacheCoordinator.find_longest_cache_hit` | 3 | 1.77 |
| 33 | `FullAttentionManager.find_longest_cache_hit` | 3 | 1.14 |
| 34 | `BlockPool.get_cached_block` | 3 | 0.54 |
| 35 | `KVCacheManager.allocate_slots` | 3 | 10.13 |
