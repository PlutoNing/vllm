# Execution Trace Summary: `pp2`

## 1. 运行配置元数据
- **Case**: `pp2`
- **Total Recorded Events**: `750` (truncated=False)
- **Wall Time**: `52.56s`
- **Metadata**: `{'vllm': '0.10.2+pascal', 'attn_backend': 'TRITON_ATTN_VLLM_V1', 'gpu_ids': '0,1', 'llm_kwargs': {'model': '/data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct', 'dtype': 'half', 'enforce_eager': 'True', 'block_size': '16', 'max_model_len': '256', 'max_num_seqs': '4', 'max_num_batched_tokens': '256', 'gpu_memory_utilization': '0.5', 'num_gpu_blocks_override': '32', 'enable_prefix_caching': 'True', 'pipeline_parallel_size': '2', 'distributed_executor_backend': 'mp'}}`
- **Workload Output**: `['req[0] out=[252, 271, 27473, 419, 311, 6364, 271, 785]', 'req[1] out=[218, 219, 218, 219, 218, 219, 218, 219]', 'req[2] out=[220, 16, 15, 15, 15, 15, 15, 15]']`

## 2. 按首次触发顺序经过的源码文件清单（阅读路线图）
1. `vllm/entrypoints/llm.py`
2. `vllm/entrypoints/utils.py`
3. `vllm/v1/engine/llm_engine.py`
4. `vllm/v1/engine/processor.py`
5. `vllm/v1/engine/output_processor.py`
6. `vllm/v1/engine/logprobs.py`
7. `vllm/v1/engine/detokenizer.py`
8. `vllm/v1/engine/core_client.py`
9. `vllm/v1/engine/__init__.py`

## 3. 按首次触发顺序参与的核心具体类清单
`LLM`, `LLMEngine`, `Processor`, `Processor._validate_multi_modal_uuids.<locals>`, `OutputProcessor`, `RequestState`, `LogprobsProcessor`, `IncrementalDetokenizer`, `FastIncrementalDetokenizer`, `SyncMPClient`, `EngineCoreOutput`

## 4. 调用频次 Top 35 方法统计
| 排名 | 类.方法 | 调用次数 | 累计包含耗时 (ms) |
|---:|:---|---:|---:|
| 1 | `FastIncrementalDetokenizer._protected_step` | 52 | 0.88 |
| 2 | `OutputProcessor._update_stats_from_output` | 24 | 0.20 |
| 3 | `FastIncrementalDetokenizer.update` | 24 | 2.05 |
| 4 | `FastIncrementalDetokenizer.decode_next` | 24 | 1.09 |
| 5 | `LogprobsProcessor.update_from_output` | 24 | 0.16 |
| 6 | `RequestState.make_request_output` | 24 | 2.38 |
| 7 | `LLMEngine.has_unfinished_requests` | 17 | 1.17 |
| 8 | `OutputProcessor.has_unfinished_requests` | 17 | 0.14 |
| 9 | `LLMEngine.step` | 16 | 6167.06 |
| 10 | `SyncMPClient.get_output` | 16 | 6154.16 |
| 11 | `OutputProcessor.process_outputs` | 16 | 9.87 |
| 12 | `SyncMPClient.abort_requests` | 16 | 0.15 |
| 13 | `FastIncrementalDetokenizer.__init__` | 9 | 2.64 |
| 14 | `vllm/entrypoints/utils.py:_validate_truncation_size` | 3 | 0.06 |
| 15 | `LLM._add_request` | 3 | 25.22 |
| 16 | `LLMEngine.add_request` | 3 | 24.71 |
| 17 | `Processor.process_inputs` | 3 | 15.53 |
| 18 | `Processor._validate_lora` | 3 | 0.03 |
| 19 | `Processor._validate_params` | 3 | 1.82 |
| 20 | `Processor._validate_logprobs` | 3 | 0.03 |
| 21 | `Processor._validate_sampling_params` | 3 | 0.76 |
| 22 | `Processor._validate_structured_output` | 3 | 0.03 |
| 23 | `Processor._validate_logit_bias` | 3 | 0.03 |
| 24 | `Processor._validate_supported_sampling_params` | 3 | 0.03 |
| 25 | `Processor._validate_multi_modal_uuids` | 3 | 2.40 |
| 26 | `Processor._validate_multi_modal_uuids.<locals>._validate_single_prompt` | 3 | 0.05 |
| 27 | `Processor._validate_model_inputs` | 3 | 1.34 |
| 28 | `Processor._validate_model_input` | 3 | 0.65 |
| 29 | `OutputProcessor.add_request` | 3 | 5.28 |
| 30 | `RequestState.from_new_request` | 3 | 4.25 |
| 31 | `LogprobsProcessor.from_new_request` | 3 | 0.06 |
| 32 | `IncrementalDetokenizer.from_new_request` | 3 | 2.65 |
| 33 | `RequestState.__init__` | 3 | 0.04 |
| 34 | `SyncMPClient.add_request` | 3 | 2.63 |
| 35 | `SyncMPClient._send_input` | 3 | 2.21 |
