# Execution Trace Summary: `pp2 [Worker rank=0]`

## 1. 运行配置元数据
- **Case**: `pp2`
- **Total Recorded Events**: `4939` (truncated=False)
- **Wall Time**: `24.76s`
- **Metadata**: `{'rank': 0, 'pid': 41901}`
- **Workload Output**: `['Worker rank=0 RPC trace']`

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
19. `vllm/distributed/communication_op.py`
20. `vllm/model_executor/layers/linear.py`
21. `vllm/attention/ops/triton_unified_attention.py`

## 3. 按首次触发顺序参与的核心具体类清单
`Worker`, `GPUModelRunner`, `WorkerWrapperBase`, `Attention`, `TritonAttentionBackend`, `TritonAttentionMetadataBuilder`, `FullAttentionSpec`, `AttentionBackend`, `GroupCoordinator`, `InputBatch`, `BatchUpdateBuilder`, `CachedRequestState`, `MultiGroupBlockTable`, `BlockTable`, `LogitsProcessors`, `MinPLogitsProcessor`, `MinTokensLogitsProcessor`, `LogitBiasLogitsProcessor`, `KVConnectorModelRunnerMixin`, `Qwen2ForCausalLM`, `Qwen2Model`, `Qwen2DecoderLayer`, `Qwen2Attention`, `QKVParallelLinear`, `UnquantizedLinearMethod`, `TritonAttentionImpl`, `RowParallelLinear`, `Qwen2MLP`, `MergedColumnParallelLinear`

## 4. 调用频次 Top 35 方法统计
| 排名 | 类.方法 | 调用次数 | 累计包含耗时 (ms) |
|---:|:---|---:|---:|
| 1 | `vllm/distributed/parallel_state.py:get_pp_group` | 130 | 1.14 |
| 2 | `UnquantizedLinearMethod.apply` | 128 | 44.78 |
| 3 | `InputBatch.num_reqs` | 92 | 0.69 |
| 4 | `vllm/distributed/kv_transfer/kv_transfer_state.py:has_kv_transfer_group` | 83 | 0.73 |
| 5 | `CachedRequestState.num_tokens` | 69 | 0.45 |
| 6 | `GroupCoordinator.is_last_rank` | 66 | 2.09 |
| 7 | `GroupCoordinator.last_rank` | 66 | 0.44 |
| 8 | `RowParallelLinear.forward` | 64 | 12.32 |
| 9 | `InputBatch.no_penalties` | 51 | 0.43 |
| 10 | `GroupCoordinator.is_first_rank` | 48 | 1.63 |
| 11 | `GroupCoordinator.first_rank` | 48 | 0.32 |
| 12 | `BatchUpdateBuilder._ensure_removed_sorted` | 40 | 0.28 |
| 13 | `vllm/v1/sample/logits_processor/builtin.py:process_dict_updates` | 36 | 1.80 |
| 14 | `InputBatch.all_greedy` | 34 | 0.22 |
| 15 | `InputBatch.no_top_p` | 34 | 0.20 |
| 16 | `InputBatch.no_top_k` | 34 | 0.19 |
| 17 | `vllm/distributed/parallel_state.py:get_tp_group` | 32 | 0.22 |
| 18 | `Qwen2DecoderLayer.forward` | 32 | 2760.46 |
| 19 | `Qwen2Attention.forward` | 32 | 2722.55 |
| 20 | `QKVParallelLinear.forward` | 32 | 36.90 |
| 21 | `Attention.forward` | 32 | 2663.45 |
| 22 | `vllm/attention/layer.py:unified_attention_with_output` | 32 | 2657.00 |
| 23 | `vllm/attention/layer.py:wait_for_kv_layer_from_connector` | 32 | 1.13 |
| 24 | `TritonAttentionImpl.forward` | 32 | 2648.28 |
| 25 | `vllm/attention/ops/triton_unified_attention.py:unified_attention` | 32 | 2636.84 |
| 26 | `vllm/attention/layer.py:maybe_save_kv_layer_to_connector` | 32 | 1.21 |
| 27 | `Qwen2MLP.forward` | 32 | 22.03 |
| 28 | `MergedColumnParallelLinear.forward` | 32 | 6.21 |
| 29 | `BatchUpdateBuilder.has_removed` | 31 | 0.21 |
| 30 | `InputBatch.remove_request` | 27 | 1.66 |
| 31 | `FullAttentionSpec.page_size_bytes` | 24 | 0.99 |
| 32 | `InputBatch.add_request` | 24 | 9.56 |
| 33 | `InputBatch._register_add_request` | 24 | 2.62 |
| 34 | `BatchUpdateBuilder.pop_removed` | 24 | 1.29 |
| 35 | `MultiGroupBlockTable.add_row` | 24 | 2.24 |
