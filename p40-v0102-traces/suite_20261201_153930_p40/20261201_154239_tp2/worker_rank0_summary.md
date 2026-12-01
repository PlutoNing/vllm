# Execution Trace Summary: `tp2 [Worker rank=0]`

## 1. 运行配置元数据
- **Case**: `tp2`
- **Total Recorded Events**: `6167` (truncated=False)
- **Wall Time**: `16.70s`
- **Metadata**: `{'rank': 0, 'pid': 41540}`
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
| 2 | `vllm/distributed/parallel_state.py:get_pp_group` | 96 | 0.87 |
| 3 | `vllm/distributed/parallel_state.py:get_tp_group` | 96 | 0.90 |
| 4 | `vllm/distributed/kv_transfer/kv_transfer_state.py:has_kv_transfer_group` | 81 | 0.65 |
| 5 | `vllm/distributed/communication_op.py:tensor_model_parallel_all_reduce` | 80 | 47.01 |
| 6 | `GroupCoordinator.all_reduce` | 80 | 40.91 |
| 7 | `vllm/distributed/parallel_state.py:all_reduce` | 80 | 33.99 |
| 8 | `GroupCoordinator._all_reduce_out_place` | 80 | 30.65 |
| 9 | `CudaCommunicator.all_reduce` | 80 | 27.39 |
| 10 | `PyNcclCommunicator.all_reduce` | 80 | 22.64 |
| 11 | `ncclDataTypeEnum.from_torch` | 80 | 0.89 |
| 12 | `ncclRedOpTypeEnum.from_torch` | 80 | 1.30 |
| 13 | `NCCLLibrary.ncclAllReduce` | 80 | 7.29 |
| 14 | `NCCLLibrary.NCCL_CHECK` | 80 | 0.85 |
| 15 | `InputBatch.num_reqs` | 65 | 0.50 |
| 16 | `InputBatch.req_ids` | 64 | 0.92 |
| 17 | `RowParallelLinear.forward` | 64 | 47.83 |
| 18 | `FullAttentionSpec.page_size_bytes` | 48 | 1.59 |
| 19 | `GroupCoordinator.is_first_rank` | 48 | 1.61 |
| 20 | `GroupCoordinator.first_rank` | 48 | 0.31 |
| 21 | `GroupCoordinator.is_last_rank` | 48 | 1.58 |
| 22 | `GroupCoordinator.last_rank` | 48 | 0.30 |
| 23 | `vllm/v1/sample/logits_processor/builtin.py:process_dict_updates` | 32 | 0.63 |
| 24 | `Qwen2DecoderLayer.forward` | 32 | 598.56 |
| 25 | `Qwen2Attention.forward` | 32 | 544.42 |
| 26 | `QKVParallelLinear.forward` | 32 | 8.03 |
| 27 | `Attention.forward` | 32 | 496.42 |
| 28 | `vllm/attention/layer.py:unified_attention_with_output` | 32 | 490.17 |
| 29 | `vllm/attention/layer.py:wait_for_kv_layer_from_connector` | 32 | 1.08 |
| 30 | `TritonAttentionImpl.forward` | 32 | 481.64 |
| 31 | `vllm/attention/ops/triton_unified_attention.py:unified_attention` | 32 | 470.85 |
| 32 | `vllm/attention/layer.py:maybe_save_kv_layer_to_connector` | 32 | 1.16 |
| 33 | `Qwen2MLP.forward` | 32 | 38.88 |
| 34 | `MergedColumnParallelLinear.forward` | 32 | 5.86 |
| 35 | `TritonAttentionBackend.full_cls_name` | 24 | 0.18 |
