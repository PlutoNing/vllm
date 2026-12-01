# Execution Trace Summary: `pp2 [Worker rank=1]`

## 1. 运行配置元数据
- **Case**: `pp2`
- **Total Recorded Events**: `5521` (truncated=False)
- **Wall Time**: `24.76s`
- **Metadata**: `{'rank': 1, 'pid': 41902}`
- **Workload Output**: `['Worker rank=1 RPC trace']`

## 2. 按首次触发顺序经过的源码文件清单（阅读路线图）
1. `vllm/v1/worker/gpu_worker.py`
2. `vllm/v1/worker/gpu_model_runner.py`
3. `vllm/worker/worker_base.py`
4. `vllm/attention/layer.py`
5. `vllm/attention/backends/abstract.py`
6. `vllm/v1/attention/backends/triton_attn.py`
7. `vllm/v1/attention/backends/utils.py`
8. `vllm/v1/kv_cache_interface.py`
9. `vllm/v1/worker/utils.py`
10. `vllm/model_executor/models/utils.py`
11. `vllm/distributed/kv_transfer/kv_transfer_state.py`
12. `vllm/distributed/parallel_state.py`
13. `vllm/v1/worker/gpu_input_batch.py`
14. `vllm/v1/sample/logits_processor/state.py`
15. `vllm/v1/worker/block_table.py`
16. `vllm/v1/sample/logits_processor/builtin.py`
17. `vllm/v1/worker/kv_connector_model_runner_mixin.py`
18. `vllm/model_executor/models/qwen2.py`
19. `vllm/model_executor/layers/linear.py`
20. `vllm/attention/ops/triton_unified_attention.py`
21. `vllm/model_executor/layers/logits_processor.py`
22. `vllm/distributed/communication_op.py`
23. `vllm/v1/sample/sampler.py`

## 3. 按首次触发顺序参与的核心具体类清单
`Worker`, `GPUModelRunner`, `WorkerWrapperBase`, `Attention`, `TritonAttentionBackend`, `TritonAttentionMetadataBuilder`, `FullAttentionSpec`, `AttentionBackend`, `GroupCoordinator`, `InputBatch`, `BatchUpdateBuilder`, `CachedRequestState`, `MultiGroupBlockTable`, `BlockTable`, `LogitsProcessors`, `MinPLogitsProcessor`, `MinTokensLogitsProcessor`, `LogitBiasLogitsProcessor`, `KVConnectorModelRunnerMixin`, `Qwen2ForCausalLM`, `Qwen2Model`, `Qwen2DecoderLayer`, `Qwen2Attention`, `QKVParallelLinear`, `UnquantizedLinearMethod`, `TritonAttentionImpl`, `RowParallelLinear`, `Qwen2MLP`, `MergedColumnParallelLinear`, `LogitsProcessor`, `Sampler`

## 4. 调用频次 Top 35 方法统计
| 排名 | 类.方法 | 调用次数 | 累计包含耗时 (ms) |
|---:|:---|---:|---:|
| 1 | `UnquantizedLinearMethod.apply` | 128 | 15.68 |
| 2 | `vllm/distributed/parallel_state.py:get_pp_group` | 114 | 1.01 |
| 3 | `InputBatch.num_reqs` | 92 | 0.71 |
| 4 | `vllm/distributed/kv_transfer/kv_transfer_state.py:has_kv_transfer_group` | 83 | 0.67 |
| 5 | `CachedRequestState.num_tokens` | 72 | 0.50 |
| 6 | `InputBatch.req_ids` | 64 | 0.87 |
| 7 | `RowParallelLinear.forward` | 64 | 12.21 |
| 8 | `InputBatch.no_penalties` | 51 | 0.40 |
| 9 | `GroupCoordinator.is_last_rank` | 50 | 1.67 |
| 10 | `GroupCoordinator.last_rank` | 50 | 0.34 |
| 11 | `GroupCoordinator.is_first_rank` | 48 | 1.60 |
| 12 | `GroupCoordinator.first_rank` | 48 | 0.31 |
| 13 | `GroupCoordinator.all_gather` | 48 | 0.72 |
| 14 | `BatchUpdateBuilder._ensure_removed_sorted` | 40 | 0.29 |
| 15 | `vllm/v1/sample/logits_processor/builtin.py:process_dict_updates` | 36 | 1.86 |
| 16 | `InputBatch.all_greedy` | 34 | 0.21 |
| 17 | `InputBatch.no_top_p` | 34 | 0.20 |
| 18 | `InputBatch.no_top_k` | 34 | 0.21 |
| 19 | `vllm/distributed/parallel_state.py:get_tp_group` | 32 | 0.21 |
| 20 | `Qwen2DecoderLayer.forward` | 32 | 2732.75 |
| 21 | `Qwen2Attention.forward` | 32 | 2696.95 |
| 22 | `QKVParallelLinear.forward` | 32 | 8.06 |
| 23 | `Attention.forward` | 32 | 2666.99 |
| 24 | `vllm/attention/layer.py:unified_attention_with_output` | 32 | 2660.50 |
| 25 | `vllm/attention/layer.py:wait_for_kv_layer_from_connector` | 32 | 1.09 |
| 26 | `TritonAttentionImpl.forward` | 32 | 2651.95 |
| 27 | `vllm/attention/ops/triton_unified_attention.py:unified_attention` | 32 | 2641.12 |
| 28 | `vllm/attention/layer.py:maybe_save_kv_layer_to_connector` | 32 | 1.16 |
| 29 | `Qwen2MLP.forward` | 32 | 21.19 |
| 30 | `MergedColumnParallelLinear.forward` | 32 | 5.65 |
| 31 | `BatchUpdateBuilder.has_removed` | 31 | 0.21 |
| 32 | `InputBatch.remove_request` | 27 | 1.64 |
| 33 | `FullAttentionSpec.page_size_bytes` | 24 | 0.93 |
| 34 | `InputBatch.add_request` | 24 | 9.61 |
| 35 | `InputBatch._register_add_request` | 24 | 2.64 |
