# Execution Trace Summary: `tp2 [Worker rank=1]`

## 1. 运行配置元数据
- **Case**: `tp2`
- **Total Recorded Events**: `6167` (truncated=False)
- **Wall Time**: `16.69s`
- **Metadata**: `{'rank': 1, 'pid': 41541}`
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
19. `vllm/distributed/communication_op.py`
20. `vllm/distributed/device_communicators/cuda_communicator.py`
21. `vllm/distributed/device_communicators/pynccl.py`
22. `vllm/distributed/device_communicators/pynccl_wrapper.py`
23. `vllm/model_executor/layers/linear.py`
24. `vllm/attention/ops/triton_unified_attention.py`
25. `vllm/model_executor/layers/logits_processor.py`
26. `vllm/distributed/device_communicators/base_device_communicator.py`
27. `vllm/v1/sample/sampler.py`

## 3. 按首次触发顺序参与的核心具体类清单
`Worker`, `GPUModelRunner`, `WorkerWrapperBase`, `Attention`, `TritonAttentionBackend`, `TritonAttentionMetadataBuilder`, `FullAttentionSpec`, `AttentionBackend`, `GroupCoordinator`, `InputBatch`, `BatchUpdateBuilder`, `CachedRequestState`, `MultiGroupBlockTable`, `BlockTable`, `LogitsProcessors`, `MinPLogitsProcessor`, `MinTokensLogitsProcessor`, `LogitBiasLogitsProcessor`, `KVConnectorModelRunnerMixin`, `Qwen2ForCausalLM`, `Qwen2Model`, `CudaCommunicator`, `PyNcclCommunicator`, `ncclDataTypeEnum`, `ncclRedOpTypeEnum`, `NCCLLibrary`, `Qwen2DecoderLayer`, `Qwen2Attention`, `QKVParallelLinear`, `UnquantizedLinearMethod`, `TritonAttentionImpl`, `RowParallelLinear`, `Qwen2MLP`, `MergedColumnParallelLinear`, `LogitsProcessor`, `Sampler`

## 4. 调用频次 Top 35 方法统计
| 排名 | 类.方法 | 调用次数 | 累计包含耗时 (ms) |
|---:|:---|---:|---:|
| 1 | `UnquantizedLinearMethod.apply` | 128 | 15.44 |
| 2 | `vllm/distributed/parallel_state.py:get_pp_group` | 96 | 0.88 |
| 3 | `vllm/distributed/parallel_state.py:get_tp_group` | 96 | 0.92 |
| 4 | `vllm/distributed/kv_transfer/kv_transfer_state.py:has_kv_transfer_group` | 81 | 0.65 |
| 5 | `vllm/distributed/communication_op.py:tensor_model_parallel_all_reduce` | 80 | 47.20 |
| 6 | `GroupCoordinator.all_reduce` | 80 | 40.90 |
| 7 | `vllm/distributed/parallel_state.py:all_reduce` | 80 | 33.91 |
| 8 | `GroupCoordinator._all_reduce_out_place` | 80 | 30.51 |
| 9 | `CudaCommunicator.all_reduce` | 80 | 27.16 |
| 10 | `PyNcclCommunicator.all_reduce` | 80 | 22.45 |
| 11 | `ncclDataTypeEnum.from_torch` | 80 | 0.85 |
| 12 | `ncclRedOpTypeEnum.from_torch` | 80 | 1.34 |
| 13 | `NCCLLibrary.ncclAllReduce` | 80 | 7.20 |
| 14 | `NCCLLibrary.NCCL_CHECK` | 80 | 0.83 |
| 15 | `InputBatch.num_reqs` | 65 | 0.48 |
| 16 | `InputBatch.req_ids` | 64 | 0.92 |
| 17 | `RowParallelLinear.forward` | 64 | 47.93 |
| 18 | `FullAttentionSpec.page_size_bytes` | 48 | 1.50 |
| 19 | `GroupCoordinator.is_first_rank` | 48 | 1.64 |
| 20 | `GroupCoordinator.first_rank` | 48 | 0.35 |
| 21 | `GroupCoordinator.is_last_rank` | 48 | 1.54 |
| 22 | `GroupCoordinator.last_rank` | 48 | 0.30 |
| 23 | `vllm/v1/sample/logits_processor/builtin.py:process_dict_updates` | 32 | 0.63 |
| 24 | `Qwen2DecoderLayer.forward` | 32 | 598.11 |
| 25 | `Qwen2Attention.forward` | 32 | 543.92 |
| 26 | `QKVParallelLinear.forward` | 32 | 7.83 |
| 27 | `Attention.forward` | 32 | 495.80 |
| 28 | `vllm/attention/layer.py:unified_attention_with_output` | 32 | 489.54 |
| 29 | `vllm/attention/layer.py:wait_for_kv_layer_from_connector` | 32 | 1.08 |
| 30 | `TritonAttentionImpl.forward` | 32 | 480.95 |
| 31 | `vllm/attention/ops/triton_unified_attention.py:unified_attention` | 32 | 470.11 |
| 32 | `vllm/attention/layer.py:maybe_save_kv_layer_to_connector` | 32 | 1.16 |
| 33 | `Qwen2MLP.forward` | 32 | 39.06 |
| 34 | `MergedColumnParallelLinear.forward` | 32 | 5.90 |
| 35 | `TritonAttentionBackend.full_cls_name` | 24 | 0.18 |
