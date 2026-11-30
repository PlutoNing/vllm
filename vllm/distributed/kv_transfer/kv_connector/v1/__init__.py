# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
    supports_hma,
)
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (  # noqa: E501
    DecodeBenchConnector,
)

__all__ = [
    "KVConnectorRole",
    "KVConnectorBase_V1",
    "supports_hma",
    "SupportsHMA",
    "DecodeBenchConnector",
]
""" 
已完成 `vllm/distributed/kv_transfer/kv_connector` 重点模块及其直接相关的上下游调用链（含 `vllm/v1/simple_kv_offload/`、`vllm/v1/kv_offload/cpu/gpu_worker.py` 及 Worker/Attention 生命周期钩子）的详细中文就地注释，并通过 `python3 -W error -m py_compile` 编译检查与 AST 等价性校验（零报错、零警告，原有代码逻辑完全未变）。

---

### 1. 修改的文件与主要函数职责列表

#### 通用协议、注册中心与多卡/PD 分离公共层
- `vllm/distributed/kv_transfer/__init__.py`、`kv_transfer_state.py`：Worker 进程全局连接器单例管理、`ensure_kv_transfer_initialized`（含跨 TP/PP 广播统一 `engine_id` 与 DCP 块交错对齐）。
- `vllm/distributed/kv_transfer/kv_connector/base.py`、`v1/base.py`：定义 `KVConnectorBase_V1` 双角色（`SCHEDULER` 控制面 vs `WORKER` 数据面）完整接口契约、`SupportsHMA` 混合分配器协议、`KVConnectorWorkerMetadata` 跨卡聚合接口与 `requires_kv_delivery` 可靠交付开关。
- `vllm/distributed/kv_transfer/kv_connector/factory.py`：`KVConnectorFactory` 惰性模块注册表、外部插件签名校验、HMA 兼容性门禁与双角色分离实例化。
- `vllm/distributed/kv_transfer/kv_connector/utils.py`：`KVOutputAggregator`（多卡 TP/PP 跨步倒计数汇总 `finished_sending` / `finished_recving` 及 Worker 元数据）、异构 PD 分离块大小与布局转换 `kv_postprocess_*`、异构 TP/PP/DCP/MLA 拓扑配对中心 `TransferTopology`。
- `vllm/v1/worker/kv_connector_model_runner_mixin.py`、`vllm/model_executor/layers/attention/kv_transfer_utils.py`：Worker 单步前后编排（按 `has_sync_kv_loads` 切换前向前后提交 `start_load_kv`、投机解码延迟 `finalize_kv_connector`）及注意力算子逐层装饰器 `maybe_transfer_kv_layer`。

#### 示例连接器（同步模式参考基线）
- `vllm/distributed/kv_transfer/kv_connector/v1/example_connector.py`：`ReqMeta.make_meta`（`slot_mapping` 物理槽位展开与块向下对齐）、`ExampleConnector`（同步前向内加载 `start_load_kv`、逐层退出写出 `save_kv_layer`、区分 MLA 展平与 MHA/GQA 块偏移索引、抢占恢复重加载）。

#### 简单 CPU/Disk 卸载连接器及底层 DMA 引擎（重点）
- `vllm/distributed/kv_transfer/kv_connector/v1/simple_cpu_offload_connector.py`：`SimpleCPUOffloadConnector`（多卡容量切分、前缀缓存门禁、双端方法转发）。
- `vllm/v1/simple_kv_offload/metadata.py`：`SimpleCPUOffloadMetadata`（按单调 `event_idx` 扁平化批量块列表）与 `SimpleCPUOffloadWorkerMetadata`（跨卡累加完成事件数）。
- `vllm/v1/simple_kv_offload/manager.py`：`SimpleCPUOffloadScheduler`（镜像 CPU `KVCacheCoordinator` + `BlockPool`、异步传输期双端 `touch` / `free_blocks` 引用计数锁、Eager 确认计算边界扫描 vs Lazy 空闲队列游标按需换出、多卡凑齐 `world_size` 后正式插入哈希表）。
- `vllm/v1/simple_kv_offload/worker.py`、`copy_backend.py`、`cuda_mem_ops.py`、`disk_backend.py`：物理存储视图归一化、原地 `cudaHostRegister` 锁页防 2 幂次膨胀、最低优先级双 CUDA Stream + `_store_compute_done` 跨流写后读屏障、后台线程驱动 `cuMemcpyBatchAsync` / `hipMemcpyBatchAsync`（区分 `STREAM` 与 `ANY` 源访问序）、非阻塞高水位轮询及 `O_DIRECT` + `preadv`/`pwritev` 4KB 对齐乒乓磁盘流水。

#### 原生完整分层卸载连接器（`offloading/`，重点）
- `vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py`、`offloading/common.py`、`offloading/config.py`：`OffloadingConnector`、粗粒度 `blocks_per_chunk` 换算、单机 MLA `replicated_layout` 共享内存去重与 `canonical_layout` 跨并行度可移植认证。
- `vllm/distributed/kv_transfer/kv_connector/v1/offloading/canonical_mapping.py`：`derive_canonical_mappings`（将 TP/DCP/PCP/MLA/GQA 局部页静态推导为拓扑无关规范页 `CopyRun` 序列、冗余副本轮换写者选举 `num_writers` 及启动期 `_verify_tiling` 拼图完备性校验）。
- `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`：`OffloadingConnectorScheduler`（全注意力 + 滑动窗口 + Mamba + EAGLE 多组不动点迭代收敛查找、无锁惰性块重分配栅栏 `_block_id_to_pending_jobs` -> `jobs_to_flush`、CoW 细粒度半块移交及 `_stale_job_threshold` 缓存重置隔离）。
- `vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py`、`vllm/v1/kv_offload/cpu/gpu_worker.py`：`OffloadingConnectorWorker`（跨步延迟保存 `prepare_store_kv`、抢占同步 `handle_preemptions`）与 `CPUOffloadingWorker` / `SingleDirectionOffloadingHandler`（DMA vs Triton UVA 自适应路由、子块跳过展开、流/事件/锁页描述符池化）。
- `vllm/distributed/kv_transfer/kv_connector/v1/offloading/events.py`、`metrics.py`：自描述逐块事件展开追踪器 `OffloadingEventsTracker` 与跨进程自描述统计/Prometheus 暴露器。

---

### 2. 简洁的函数调用关系图

```text
[EngineCore 调度器进程 (role=SCHEDULER)]
  Scheduler.schedule()
    ├─ 1. connector.get_num_new_matched_tokens(req, local_hit) ──> 返回 (ext_tokens, is_async)
    ├─ 2. kv_cache_manager.allocate_slots(...) 分配接收物理块 (is_async=True 时请求挂起为 WAITING_FOR_REMOTE_KVS)
    ├─ 3. connector.update_state_after_alloc(req, blocks, ext_tokens) ──> 锁定块 / 创建 Load 作业
    ├─ 4. (请求完成时) connector.request_finished[_all_groups] ──> PD Prefill 延迟释放块 / Offload 排队尾块
    └─ 5. connector.build_connector_meta(sched_output) ──> 打包 Load / Store / Flush 元数据广播给全体 Worker
                                  │
                                  ▼ (ShmRingBuffer 广播至所有 TP×PP Worker)
[GPUWorker 执行进程 (role=WORKER, 每卡独立实例)]
  GPUModelRunner.execute_model() + KVConnectorModelRunnerMixin
    ├─ 1. connector.handle_preemptions(meta) ──> 覆写块前阻塞同步 jobs_to_flush / need_flush 在途保存
    ├─ 2. connector.bind_connector_metadata(meta)
    ├─ 3. (若 has_sync_kv_loads) connector.start_load_kv()          [如 ExampleConnector]
    ├─ 4. Model Forward ──> maybe_transfer_kv_layer 装饰器逐层调用:
    │        ├─ connector.wait_for_layer_load(layer)                [逐层流水线加载等待]
    │        ├─ Attention Kernel (写入新 K/V)
    │        └─ connector.save_kv_layer(layer, kv_cache, attn_meta) [如 PD 流式推送 / ExampleConnector]
    ├─ 5. (若纯异步加载) connector.start_load_kv() ──> 在 GPU 跑前向的同时由 CPU 组装提交 H2D DMA / 上一步延迟 Store
    ├─ 6. connector.wait_for_save() ──> 记录 _store_compute_done 事件并提交异步 D2H DMA [SimpleCPUOffload]
    └─ 7. connector.get_transfer_results() + build_connector_worker_meta() ──> 非阻塞 query() 事件水位线
                                  │
                                  ▼ (Executor KVOutputAggregator 跨全组 world_size 倒计数聚合)
[回到 EngineCore 调度器进程]
  Scheduler.update_from_output()
    ├─ finished_recving 凑齐 ──> 唤醒挂起请求进入 RUNNING 队列
    ├─ finished_sending 凑齐 ──> 释放 PD Prefill 端延迟保留的 GPU 物理块
    └─ connector.update_connector_output(agg_out) ──> Store 凑齐 world_size 确认后插入外部哈希表并解锁引用计数
```

---

### 3. 特别值得关注的底层设计原因与边界实现细节

1. **两套卸载连接器对“在途异步 D2H 保存源块防覆写”的两种截然不同的系统方案**：
   - `SimpleCPUOffloadConnector` 采用**主动引用计数钉住（Eager Pinning）**：选中源 GPU 块时立即调用 `gpu_block_pool.touch()` 将其 `ref_cnt + 1`，哪怕请求当步结束该块也不会进入空闲队列，直到全部 `world_size` 张卡完成 DMA 后才调用 `free_blocks()` 归还；实现直观、常规路径无需冲刷，但在大批量换出期间会暂时占用一部分 GPU 可分配余量。
   - `OffloadingConnector` 采用**乐观无锁惰性栅栏（Optimistic Lazy Fencing）**：保存期间完全不增加源 GPU 块的 `ref_cnt`，允许已完成请求的块或滑出滑动窗口的块立即回到空闲队列供分配器自由重用；同时维护 `_block_id_to_pending_jobs` 监控表——只有当某块在拷完前**真正被新请求分配走**（落入 `_current_batch_allocated_block_ids`）时，才把对应 `job_id` 塞入 `jobs_to_flush`，由 Worker 在 `handle_preemptions` 覆写前做精确点对点 `event.synchronize()`。さらに Worker 侧还将 `store_jobs` 推迟到下一步开头提交（`prepare_store_kv`），避开与步末采样 token 拷回争抢 PCIe 总线。
2. **异步加载提交时机后置隐藏主机开销（`start_after_forward`）**：在 `KVConnectorModelRunnerMixin._get_kv_connector_output` 中，只要本步没有同步阻塞加载（`not scheduler_output.has_sync_kv_loads`，CPU 卸载与异步 PD Decode 均满足），`start_load_kv` 会被刻意推迟到主模型全部前向算子压入 CUDA Stream **之后**再调用，使拼装成百上千条 DMA/RDMA 地址描述符的数毫秒 CPU 开销完全与当前步正在运行的请求 GPU 计算重叠。
3. **绕开 2 幂次内存膨胀的原地锁页与 `srcAccessOrder` 硬件内存序区分**：
   - `SimpleCPUOffloadWorker._init_cpu_mode` 不使用 `torch.zeros(..., pin_memory=True)`（PyTorch `CUDACachingHostAllocator` 会将 70 GB 向上对齐为 128 GB 耗尽主机内存），而是先分配普通 CPU 内存再调 `cudaHostRegister` 精确按字节原地锁定物理页。
   - 批量拷贝 `cuMemcpyBatchAsync` 在 Store（GPU $\rightarrow$ CPU）方向必须设置 `CU_MEMCPY_SRC_ACCESS_ORDER_STREAM` 配合跨流 `_store_compute_done` 事件等待，防止硬件 Copy Engine 提前预取计算流尚未写完的 GPU 显存；而在 Load（CPU $\rightarrow$ GPU）方向源端是已被锁住不变的静态主机内存，改设 `CU_MEMCPY_SRC_ACCESS_ORDER_ANY` 允许驱动乱序提前预取主机页提升吞吐（同时在 `CPUOffloadingWorker` 中 Load 流仍需 `wait_stream(compute)`，防止前序步遗留的异步块清零算子滞后把刚拷入的 KV 擦除）。
4. **多卡并行与异构 PD 分离下的冗余消除与规范页拼图**：
   - 在 `OffloadingConnector` 开启 `canonical_layout` 时，当遇到 MLA（全 TP 复制）或 GQA 头复制（`tp_size > total_kv_heads`）时，`canonical_mapping.py` 通过 `cpu_page_id % num_writers == writer_index` 让持有相同副本的多张卡按全局一致的 CPU 页号轮流写出不同块，写带宽成倍放大且无写冲突；同时非写角色的副本卡在 `replicated_layout` 下仍立即回报 `completed_jobs[job_id] = 1`，保证 Scheduler 的 `pending_count` 统一按 `world_size` 准确归零。
   - 在 PD 分离（`utils.py` `TransferTopology` 与 `kv_postprocess_*`）中，当 Prefill 与 Decode 采用不同 TP 度、DCP 序列切分或不同 `block_size` / `HND`-`NHD` 布局时，通过带符号 `tp_ratio` 确定一对多或多对一拉取源，并在接收端原地执行张量维度置换完成对齐。"""