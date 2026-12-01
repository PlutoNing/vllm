# P40 vLLM 基线压测与多维观测全量归档及 `scx_layered` 优化方案

> 数据来源：`p40-ai-base-obs-lite.tar.gz`（2026-11-26 ~ 2026-11-27 实机采集，共 6 组纯净基线 `base-*` + 6 组全量观测 `obs-*`）  
> 软硬件基线：4× Tesla P40 (Pascal SM61, 24 GiB, 全 PHB 无 NVLink) · KVM Guest 24 vCPU (`Xeon E5-2680 v4 @ 2.40GHz`) · Linux `6.6.119-50.12.scxnobt.tl4.x86_64` (`sched_ext=disabled` 默认 EEVDF/CFS 基线) · Driver `575.64.05` · `vllm-pascal 0.6.1.post1` (`--enforce-eager`, FP16, XFormers) · 模型 `TinyLlama-1.1B-Chat-v1.0` (`--seed 42 --ignore-eos`)  
> 文档定位：**本文档完整固化所有基线原始指标、微观线程画像、GPU 空洞归因与后续 `scx_layered` 迭代矩阵，后续实验直接以本文数据为唯一对照基准。**

---

## 1. 目标机 CPU / L3 Cache / NUMA 与 GPU 硬件拓扑基线

在设计“L3 隔离与物理核独占”前，先把目标机的真实拓扑固化如下：

### 表 1：CPU、Cache、NUMA 与 GPU 拓扑映射表

| 拓扑层级 | 规格 / 数量 | 详细映射关系 | 调度与局部性约束 |
| --- | --- | --- | --- |
| **逻辑 CPU 总数** | 24 vCPU (`0..23`) | 2 Sockets × 6 Cores/Socket × 2 Threads/Core (SMT=2) | 默认 `exclusive: false` 时两个活跃线程可能落入同一物理核争抢 ALU 与 L1/L2 |
| **虚拟 NUMA 0 / `LLC 0`** | 12 vCPU (6 物理核)，32 GiB RAM，**16 MiB L3** | 逻辑核 `0..11`；物理核与超线程配对：Core0 `(0,1)`、Core1 `(2,3)`、Core2 `(4,5)`、Core3 `(6,7)`、Core4 `(8,9)`、Core5 `(10,11)` | 同 `LLC 0` 内共享 16 MiB L3，跨到 `LLC 1` 的 NUMA distance 为 `20`（本节点 `10`） |
| **虚拟 NUMA 1 / `LLC 1`** | 12 vCPU (6 物理核)，32 GiB RAM，**16 MiB L3** | 逻辑核 `12..23`；物理核与超线程配对：Core6 `(12,13)`、Core7 `(14,15)`、Core8 `(16,17)`、Core9 `(18,19)`、Core10 `(20,21)`、Core11 `(22,23)` | 跨 `LLC 0 ↔ LLC 1` 的共享内存轮询（如 TP `ShmRingBuffer`、ZMQ IPC）会产生跨节点缓存一致性开销 |
| **L1 / L2 Cache** | L1d 32 KiB/vCPU，L2 **4 MiB/物理核** (共 12 实例) | 每个物理核（一对 SMT sibling）共享一个 L2 实例 | 若同一物理核的 sibling 空闲，单线程可独占全部 L1/L2 容量与前端带宽 |
| **GPU 0 ~ GPU 3** | 4× Tesla P40 (24 GiB) | 卡间拓扑全为 `PHB`（走 PCIe Host Bridge，无 NVLink）；`CPU Affinity = 0-23`，`GPU NUMA ID = N/A` | 卡间 NCCL 通信必须走 PCIe/Host 内存；不能启用 `--enable-gpu-affinitize` |

---

## 2. 纯净基线压测总表（`base-*`，无 Profiler 扰动）

正式性能对比**只以本节 `base-*` 数据为准**。所有 Case 均固定 `max_model_len=2048`、`max_num_seqs=8`、`--seed 42`、`--ignore-eos`（混合请求期望输入约 305 tokens、输出约 72 tokens）。其中“稳态均值 TPS”剔除了前 20s 队列爬升期与末尾 `offered=0` 排空期，更能反映持续满载能力。

### 表 2：六个纯净基线 Case 吞吐与延迟指标全表

| Case 目录名 | 部署模式与 GPU | 目标 QPS / Inflight | 压测时长 (实测) | 请求统计 (`offered / sub / ok / drop`) | 成功率 | 总吞吐 `in / out` (tok/s) | **稳态窗口 `out` 吞吐均值 (min~max)** | 相对单卡输出加速比 | `TTFT` P50 / P95 / P99 (ms) | `TPOT` P50 / P95 / P99 (ms) | `E2E` P50 / P95 / P99 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`base-tps-single`** | 单卡单副本 (`GPU 0`) | `3.0` / `32` | 180s (194.8s) | `543 / 406 / 406 / 137` | 74.8% | `621.9 / 148.2` | **`148.6`** (`101.9~216.9`) | **1.00×** | `10126.3 / 13361.7 / 15006.1` | `47.3 / 80.4 / 98.3` | `13227.5 / 20465.7 / 23175.3` |
| **`base-tps-tp2`** | 双卡 `TP=2` (`GPU 0,1`, NCCL) | `3.0` / `32` | 180s (193.9s) | `543 / 472 / 472 / 71` | 86.9% | `718.5 / 175.3` | **`178.6`** (`134.0~217.8`) | **1.18×** (稳态 1.20×) | `7746.7 / 10844.9 / 11574.7` | `41.9 / 59.0 / 77.7` | `10339.5 / 16237.6 / 19092.0` |
| **`base-tps-replicas2`** | 双卡双副本 (`GPU 0,1`) | `3.0` / `32` (同流) | 180s (184.8s) | `543 / 543 / 543 / 0` | **100.0%** | `866.2 / 207.9` | **`217.0`** (`152.8~324.8`) | **1.40×** (未打满) | **`182.3 / 1530.8 / 3364.8`** | **`35.8 / 64.9 / 90.8`** | **`2499.4 / 8708.8 / 12368.9`** |
| **`base-tps-replicas2-sat`** | 双卡双副本 (`GPU 0,1`) | `5.0` / `64` (满载) | 180s (197.5s) | `826 / 797 / 797 / 29` | 96.5% | `1231.4 / 289.8` | **`301.0`** (`235.0~366.4`) | **1.96× (稳态 2.03×)** | `8731.9 / 14210.0 / 15412.8` | `48.4 / 80.2 / 99.3` | `11925.4 / 19246.8 / 24274.8` |
| **`base-ttft-single`** | 单卡单副本 (`GPU 0`) | `0.2` / `2` (稀疏) | 240s (240.0s) | `45 / 42 / 42 / 3` | 93.3% | `53.5 / 13.4` | `12.5` (稀疏非饱和) | — | **`114.0 / 754.7 / 972.8`** | **`20.4 / 27.4 / 36.6`** | **`1552.3 / 4562.8 / 5609.0`** |
| **`base-ttft-tp2`** | 双卡 `TP=2` (`GPU 0,1`, NCCL) | `0.2` / `2` (稀疏) | 240s (240.0s) | `45 / 41 / 41 / 4` | 91.1% | `53.3 / 13.3` | `12.5` (稀疏非饱和) | — | **`97.0 / 495.3 / 646.7`** | `28.1 / 30.4 / 37.0` | `1888.0 / 5567.8 / 6585.6` |

**纯基线关键结论：**
1. **高负载吞吐对比**：单卡极限稳态约 **`148.6 out tok/s`**（约 `2.08 req/s`）。双卡 `TP=2` 用了两张卡却只拿到 **`178.6 out tok/s`**（仅比单卡高 **20%**，单卡等效效率跌至 60%）；而双卡双副本（`replicas2-sat`）稳态达到 **`301.0 out tok/s`**（完美的 **2.03× 线性扩展**），且在同总流量 `3.0 QPS` 下双副本 **0 丢包、P50 TTFT 从 7.7s~10.1s 暴降至 `182.3 ms`**。
2. **稀疏请求延迟对比（`0.2 QPS`，零排队）**：`TP=2` 在计算密集的 Prefill 阶段受益于双卡分摊，使 `TTFT` P50/P95/P99 从 `114.0 / 754.7 / 972.8 ms` 降至 **`97.0 / 495.3 / 646.7 ms`（长 Prompt 首字快约 34%）**；但进入单序列 Decode 后，`TPOT` P50 从单卡的 **`20.4 ms` 恶化至 `28.1 ms`（慢了 37.7%）**，导致总请求耗时 `E2E` P50 反而比单卡更慢（`1888 ms` vs `1552 ms`）。

---

## 3. 观测轮扰动校验与 GPU 时间线空洞 / Kernel 剖析

### 3.1 观测轮与基线轮对比（验证两轮分离纪律的必要性）

### 表 3：`obs-*` 观测轮整体表现与采样扰动记录表

| 观测目录名 | 对应纯基线 `out tok/s` | 观测轮全程 `out tok/s` | `py-spy --native` 30s 期间窗口表现 | `nsys start/stop` 20s/30s 独立窗口表现 | 结论与实验纪律校验 |
| --- | --- | --- | --- | --- | --- |
| `obs-tps-single` | `148.2` | `118.2` | 窗口跌至 `13.6~50.5 tok/s`，`TPOT` 飙至 `238 ms` | 恢复至 `150~188 tok/s` 正常稳态 | `py-spy --native` DWARF 栈回溯每秒暂停目标线程 99 次，严重拖慢喂卡；**错峰顺序采集**确保了前 30s `pidstat/schedstat` 和后 20s `nsys` 均处于真实稳态 |
| `obs-tps-tp2` | `175.3` | `110.5` | 窗口跌至 `10.5~17.6 tok/s`，`TPOT` 飙至 `499 ms` | 恢复至 `162~187 tok/s` 正常稳态 | 同上；且 `VLLM_WORKER_MULTIPROC_METHOD=spawn` 成功让 GPU 0 与 GPU 1 同时进入 `.nsys-rep` |
| `obs-tps-replicas2` | `207.9` | `178.1` | 窗口跌至 `40.9~87.5 tok/s` | 恢复至 `210~328 tok/s` 正常稳态 | 同上 |
| `obs-tps-replicas2-sat` | `289.8` | `220.4` | 窗口跌至 `55.5~89.9 tok/s` | 恢复至 `275~335 tok/s` 正常稳态 | 同上 |
| `obs-ttft-single` | `TTFT 114/755/973ms` | `TTFT 166/1056/1118ms` | 命中第 2~3 窗口，`TPOT` 升至 `115 ms` | 其余窗口 `TPOT 21~26 ms` | 正式 `TTFT/TPS` 数字一律只看 `base-*` |
| `obs-ttft-tp2` | `TTFT 97/495/647ms` | `TTFT 127/773/1221ms` | 命中第 3 窗口，`TPOT` P95 `541 ms` | 其余窗口 `TPOT 30~38 ms` | 同上 |

> 附注：所有 `obs-*` 启动日志首行提示 `WARNING: Device-side CUDA Event completion trace is currently enabled... disable with --cuda-event-trace=false`，后续重采 `nsys` 时可在 `nsys launch` 增加 `--cuda-event-trace=false` 进一步降低 CUPTI 注入开销。

---

### 3.2 Nsight Systems GPU 时间线繁忙率、空洞（Idle Gap）与 Kernel 构成

### 表 4：GPU 繁忙率、请求内空洞分布与关键 CUDA / NCCL 耗时表（`gpu-gaps.txt` + `stats-sum.txt`）

| 观测目录名 | 物理卡 | 窗口时长 (ms) | GPU 活跃时间 / **繁忙率** | 请求内空洞 `0.1~100ms` 次数 (累计耗时) | 大空洞 `1~100ms` 次数 (累计耗时) | 请求内空洞 `P50 / P95 / P99 / Max` (µs) | `cudaLaunchKernel` 调用数 (总 CPU 耗时 / 中位耗时) | Top GPU Kernel 构成占比 (`cuda_gpu_kern_sum`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`obs-tps-single`** | GPU 0 | `20070.8` | `17963.2 ms` (**`89.5%`**) | `3,722` (**`1509.4 ms`**) | `406` (**`920.7 ms`**) | `173.7 / 2329.1 / 2460.8 / 3070.6` | `151,404` (`1.94 s` / `13.5 µs`) | `fmha` 38.2%、`sgemm_128x32` 19.0%、`sgemm_64x64` 16.6%、`hgemm` 16.2%、`paged_attn_v2` 4.5% |
| **`obs-tps-tp2`** | **GPU 0 (Rank 0)** | `19583.0` | `14009.6 ms` (**`71.5%`**) | **`16,571`** (**`3252.5 ms`**) | `351` (`807.0 ms`) | `132.9 / 421.3 / 2314.6 / 4012.5` | 双进程合计 `281,525` (`3.80 s` / `14.6 µs`) | `fmha` 27.3%、`sgemm_128x32` 26.0%、**`ncclAllReduce_RING_LL` 22.5% (`5.75 s`)**、`hgemm` 12.2%、`paged_attn_v2` 6.1% |
| **`obs-tps-tp2`** | **GPU 1 (Rank 1)** | `19580.6` | `11604.9 ms` (**`59.3%`**) | **`24,132`** (**`5342.0 ms`**) | `345` (**`2031.8 ms`**) | `131.0 / 179.0 / 5681.5 / 10981.7` | (计入上方双进程合计) | 与上表合并统计；逐行 trace 显示 **GPU 0 的 `ncclAllReduce` 单次长达 `590~1043 µs`，而 GPU 1 仅 `25~28 µs`** |
| **`obs-tps-replicas2`** | GPU 0+1 合并注1 | `20057.5` | 双卡累计 kernel `41.45 s` (**单卡约 `90%+`**) | 合并后 `509` (`146.6 ms`) | `32` (`58.7 ms`) | `168.7 / 1342.2 / 2264.0 / 2528.5` | 双副本合计 `302,020` (`3.75 s` / `13.1 µs`) | `fmha` 36.5%、`sgemm_128x32` 19.8%、`sgemm_64x64` 17.3%、`hgemm` 14.6%、`paged_attn_v2` 6.2%（**0% NCCL**） |
| **`obs-tps-replicas2-sat`** | GPU 0+1 合并注1 | `19988.2` | 双卡累计 kernel `42.04 s` (**单卡约 `91%+`**) | 合并后 `432` (`109.6 ms`) | `20` (`33.4 ms`) | `165.9 / 967.5 / 2045.0 / 2302.9` | 双副本合计 `298,182` (`3.87 s` / `13.8 µs`) | `fmha` 38.1%、`sgemm_128x32` 19.1%、`sgemm_64x64` 16.7%、`hgemm` 14.8%、`paged_attn_v2` 5.8%（**0% NCCL**） |
| **`obs-ttft-single`** | GPU 0注2 | `30026.7` | 仅录得 MemOps `12.4 ms` | — | — | — | `153,001` (`1.38 s` / `9.4 µs`) | 该轮 `stop` 时 CUPTI 未刷出 kernel 表，但 API 表完整记录了 `153,001` 次 `cudaLaunchKernel`（中位 `9.4 µs`） |
| **`obs-ttft-tp2`** | **GPU 0 (Rank 0)** | `29202.9` | `10704.2 ms` (`36.7%`, 含空闲期) | **`20,837`** (**`3261.7 ms`**) | `422` (`519.0 ms`) | `115.4 / 356.8 / 1159.6 / 4715.6` | 双进程合计 `284,985` (`4.04 s` / `14.8 µs`) | **`ncclAllReduce_RING_LL` 高达 47.9% (`7.57 s`)**、`sgemm_128x32` 16.3%、`gemv2T` 15.3%、`fmha` 6.7% |
| **`obs-ttft-tp2`** | **GPU 1 (Rank 1)** | `29200.7` | `5125.1 ms` (**仅 `17.6%`**) | **`42,458`** (**`7263.8 ms`**) | `430` (**`1789.7 ms`**) | `126.3 / 167.9 / 1066.0 / 8258.9` | (计入上方双进程合计) | 逐行 trace 显示 **GPU 0 每次 `ncclAllReduce` 忙等 `760~961 µs`，GPU 1 仅 `84~91 µs`** |

- *注 1（`replicas` 设备号说明）*：双副本模式下两个子进程分别带 `CUDA_VISIBLE_DEVICES=0` 和 `CUDA_VISIBLE_DEVICES=1` 启动，CUPTI 在各自进程内均记录局部 `deviceId=0`；从 `cuda_gpu_kern_sum` 总 kernel 时间（20s 窗口内合计 `41.45 s ~ 42.04 s`，恰好是 `obs-tps-single` `21.08 s` 的 2.00 倍）可知每张物理卡各自的真实繁忙率均约为 **`90%` 左右**，同样存在约 10% 的单核喂卡空洞。
- *注 2（`obs-ttft-single` 说明）*：该次会话 `CUPTI_ACTIVITY_KIND_KERNEL` 未落盘，仅落盘了 MemOps 与完整 `cuda_api_sum` / `osrt_sum`。

---

## 4. 线程级内核调度画像、`py-spy` 热点栈与 `OSRT` 阻塞归因

### 4.1 关键进程与线程调度指标总表（30s 稳态窗口）

> **极其关键的发现**：PyTorch 初始化时会将主线程 `comm` 改为 **`pt_main_thread`**，且后续派生的 `uvloop_0`（真正的 Engine + GPU Worker 核心喂卡线程）以及十余个内部辅助线程全部继承了 **`pt_main_thread`** 这个内核线程名！因此仅靠 `CommPrefix` 无法把核心喂卡线程与同进程的睡眠辅助线程区分开。

### 表 5：各 Case 核心线程 CPU 占用、就绪等待、切换频率与 L3/核心落位表

| Case | 进程角色 (`PID`) | 关键线程身份 (`TID` / Python 名) | 内核 `COMM` | 30s `ON_CPU` (ms) | 平均 `%CPU` | 30s `RQ_WAIT` (ms) / 单次均值 | 主动切换 `cswch/s` | 被动抢占 `nvcswch/s` | 30s 内落位 CPU 核 (频次) | 所属虚拟 L3 (`LLC`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`obs-tps-single`** | **Engine+Worker (`24609`)** | **`24750` (`uvloop_0` 喂卡主循环)** | `pt_main_thread` | **`29,103.2`** | **`96.9%`** | `0.5 ms` / `0.4 µs` | `41.4` | `0.87` (26次) | `CPU 6` (30/30) | **`LLC 0`** |
| `obs-tps-single` | Engine+Worker (`24609`) | `24609` (`MainThread` RPC 监听) | `pt_main_thread` | `935.0` | `3.1%` | `0.0 ms` / `0.1 µs` | `21.5` | `0.00` | `CPU 22`(21), `12`(9) | **`LLC 1` (跨 LLC!)** |
| `obs-tps-single` | API Frontend (`24564`) | `24564` (`MainThread` HTTP/Tokenizer) | `pt_main_thread` | `1,938.6` | `6.5%` | `0.3 ms` / `0.2 µs` | `54.2` | `0.23` (7次) | `CPU 12,14,16,18` (4跳) | **`LLC 1` (跨 LLC!)** |
| `obs-tps-single` | 双进程 ZMQ 线程 | `24695` / `24607` (`ZMQbg/IO/0`) | `ZMQbg/IO/0` | `78.3` / `45.9` | `0.3%`/`0.1%` | `0.2 ms` / `<0.1 µs` | `136.9` / `136.8` | `0.00` | `CPU 13..18` (各4~5跳) | **`LLC 1` (跨 LLC!)** |
| **`obs-tps-tp2`** | **Engine+Rank0 (`24982`)** | **`25199` (`uvloop_0` Rank0 喂卡+采样)** | `pt_main_thread` | **`28,859.5`** | **`96.1%`** | `1.9 ms` / `0.9 µs` | `68.8` | `1.53` (46次) | `CPU 19`(20), `18`(6), `16`(4) | **`LLC 1` (分裂!)** |
| **`obs-tps-tp2`** | **Worker Rank1 (`25050`)** | **`25050` (`MainThread` Rank1 喂卡+SHM)** | `pt_main_thread` | **`21,953.9`** | **`73.1%`** | `4.4 ms` / `<0.1 µs` | **`5,392.8`** (16.2万次!) | `0.43` (13次) | `CPU 8`(28), `6`(2) | **`LLC 0` (分裂!)** |
| `obs-tps-tp2` | API Frontend (`24937`) | `24937` (`MainThread` HTTP/Tokenizer) | `pt_main_thread` | `2,338.0` | `7.8%` | `0.2 ms` / `0.1 µs` | `53.9` | `0.10` | `CPU 20`(23), `14`(7) | `LLC 1` |
| `obs-tps-tp2` | 双进程 ZMQ 线程 | `25170` / `24980` (`ZMQbg/IO/0`) | `ZMQbg/IO/0` | `102.4` / `56.9` | `0.3%`/`0.2%` | `0.2 ms` / `<0.1 µs` | `166.9` / `167.0` | `0.00` | `CPU 0,2,4,10` | **`LLC 0` (与 Rank0 反向分裂!)** |
| **`obs-tps-replicas2-sat`** | **Replica0 Engine (`26042`)** | **`26300` (`uvloop_0` GPU0 喂卡)** | `pt_main_thread` | **`29,038.2`** | **`96.7%`** | `0.4 ms` / `0.3 µs` | `45.3` | `1.07` (32次) | `CPU 9`(22), `8`(8) | `LLC 0` |
| **`obs-tps-replicas2-sat`** | **Replica1 Engine (`26052`)** | **`26301` (`uvloop_0` GPU1 喂卡)** | `pt_main_thread` | **`29,116.8`** | **`96.9%`** | `0.4 ms` / `0.2 µs` | `47.2` | `1.00` (30次) | `CPU 3`(29), `2`(1) | `LLC 0` |
| `obs-tps-replicas2-sat` | 两个 API Frontend | `25954` / `25955` (`MainThread`) | `pt_main_thread` | `2039.6`/`1902.0` | `6.8%`/`6.4%` | `0.1 ms` / `0.1 µs` | `44.0` / `38.4` | `0.17` / `0.13` | `CPU 23`, `CPU 21,22,12` | **`LLC 1` (跨 LLC!)** |
| `obs-tps-replicas2-sat` | 四个 ZMQ IO 线程 | `26212, 26214, 26050, 26040` | `ZMQbg/IO/0` | `51.8 ~ 89.8` | `~0.25%` | `0.1~0.2 ms` | `141.3 ~ 148.5` | `0.00` | **每个线程横跨 5~6 核、跳核高达 13/29 次** | **`[0, 1]` 双 LLC 乱跳** |
| **`obs-ttft-single`** | Engine+Worker (`26550`) | `26689` (`uvloop_0` 喂卡) | `pt_main_thread` | `8,416.2` | `28.0%` | `0.4 ms` / `0.5 µs` | `23.9` | `0.37` (11次) | `CPU 0`(28), `1`(2) | `LLC 0` (而 Frontend 在 `LLC 1`) |
| **`obs-ttft-tp2`** | **Engine+Rank0 (`26926`)** | **`27143` (`uvloop_0` Rank0)** | `pt_main_thread` | **`13,768.8`** | **`45.8%`** | `0.2 ms` / `0.2 µs` | `39.2` | `0.43` (13次) | `CPU 20`(18), `21`(12) | **`LLC 1` (分裂!)** |
| **`obs-ttft-tp2`** | **Worker Rank1 (`26994`)** | **`26994` (`MainThread` Rank1)** | `pt_main_thread` | **`12,331.7`** | **`41.1%`** | `2.1 ms` / `0.1 µs` | **`1,160.7`** (3.48万次!) | `0.77` (23次) | `CPU 7`(25), `8`(3), `6`(2) | **`LLC 0` (分裂!)** |

---

### 4.2 `py-spy` 活跃调用栈与 `OSRT` 系统调用归因表

### 表 6：各角色线程 CPU 时间去向与阻塞点汇总表（`pyspy-*.raw` + `osrt_sum`）

| 进程角色 | 活跃采样占比 (Active%) | Top Python / Native 活跃调用栈占比（占活跃样本百分比） | 空闲/阻塞系统调用特征（`pyspy` idle + `osrt_sum`） |
| --- | --- | --- | --- |
| **单卡 / 双副本 Engine+Worker (`uvloop_0`)** | **85.7% ~ 89.2%** (接近单核满载) | 1. `UnquantizedLinearMethod.apply` (`14.8%~17.9%`)<br>2. `torch._ops.OpOverloadPacket.__call__` (`13.4%~15.6%`)<br>3. **`Sampler._random_sample` (`8.1%~17.4%`)**<br>4. `XFormersImpl.forward` (`5.0%`)<br>5. `AsyncEngineRPCServer.generate` + `zmq.Socket.send` (`~3.7%`)<br>栈顶热点：`libcuda.so` 提交路径、Python `Module._call_impl`、`pthread_mutex_lock`、`malloc` | 仅在每步采样同步 `cudaMemcpyAsync(D2H)` / `futex` 短暂等待；无背景竞争时无排队阻塞 |
| **TP=2 Rank 0 Driver (`uvloop_0`, `PID 24982`)** | **93.2%** (TPS) / **34.1%** (稀疏 TTFT) | 1. **`Sampler._random_sample` 高达 `29.3%` (TPS) / `59.2%` (稀疏 TTFT)**（含采样阶段 `libcuda.so` 同步等待 GPU 0 完成 all-reduce 的自旋栈！）<br>2. `UnquantizedLinearMethod.apply` (`10.2%`)<br>3. `distributed_c10d.all_reduce` (`8.4%`) + `broadcast` (`1.7%`)<br>4. `OpOverloadPacket.__call__` (`7.9%`) | Rank 0 需要额外执行 Scheduler + `ShmRingBuffer` 写入 + Sampler 采样，单步 CPU 工作量显著重于 Rank 1 |
| **TP=2 Rank 1 Follower (`MainThread`, `PID 25050`)** | **59.9%** (TPS) / **45.5%** (稀疏 TTFT) | 1. `UnquantizedLinearMethod.apply` (`17.7%`)<br>2. `distributed_c10d.all_reduce` (`16.3%`)<br>3. `OpOverloadPacket.__call__` (`12.4%`)<br>4. **`ShmRingBuffer.get_metadata` (`1.3%`) + `MessageQueue.acquire_read` (`1.0%`)** | **40.1% 样本停在 `clock_nanosleep`！** 对应 `osrt_sum` 中 **`118,863` 次 `clock_nanosleep`（中位 `55.4 µs`，累计 `6.60 s`）** |

---

## 5. 四大核心瓶颈深度剖析（为什么当前基线表现如此？）

把上述 6 张表拼在一起，底层的完整因果链已经水落石出：

### 5.1 根因一：TP=2 的“假 NCCL 带宽瓶颈、真跨 L3/NUMA 唤醒与 CPU 喂卡滞后”（最大优化点！）
- **表象**：`obs-tps-tp2` 中 `ncclDevKernel_AllReduce_Sum_f16_RING_LL` 占了全卡 Kernel 时间的 **22.5%（`5.75 s`）**，`obs-ttft-tp2` 中更高达 **47.9%（`7.57 s`）**。
- **真相（逐行 `cuda_gpu_trace` 实锤）**：PCIe PHB 下的实际 Ring-LL 数据传输在 GPU 1 上只花了 **`25~28 µs`（稳态） / `85~90 µs`（稀疏）**；但同一条 AllReduce 在 GPU 0 上却持续了 **`590~1,043 µs`**！也就是说 **GPU 0 上 90% 的 `ncclAllReduce` 时间是在 GPU 上空转等 Rank 1 把算子发下来**！
- **源码与调度根因**：
  1. vLLM 0.6.1 的 `vllm/distributed/device_communicators/shm_broadcast.py` 中，Rank 1 在 `MessageQueue.acquire_read()` 轮询共享内存标志位 `metadata_buffer[0]`，若未就绪则调用 `time.sleep(1e-7)`。在 Linux 下这会变成 **`clock_nanosleep` 每次睡 `~55.4 µs`**，导致 Rank 1 每秒发生 **5,393 次睡眠/唤醒切换**。
  2. 默认内核调度器把 **Rank 0 (`TID 25199`) 放在了 `LLC 1` (Node 1)**，却把 **Rank 1 (`TID 25050`) 放在了 `LLC 0` (Node 0)**，连同 ZMQ 线程也反向放在 `LLC 0`！每次 `ShmRingBuffer` 读写都要跨虚拟 NUMA 节点（distance 20）同步缓存行。
  3. 更致命的是：Rank 1 因高频 `55 µs` 睡眠，平均 CPU 利用率只有 `41%~73%`，导致所在核心频繁进出 idle C-state、CPU 频率无法维持最高频，醒来后 Python/PyTorch 算子发射速度极慢——在 `cuda_gpu_trace` 中，**GPU 1 每两个 `4~40 µs` 的小算子之间都夹着一个 `100~180 µs` 的纯 CPU 发射空洞**（20s 内高达 **24,132 个空洞**，GPU 1 繁忙率跌至 **59.3%**）！

### 5.2 根因二：单卡与双副本的“步间 `2.28 ms` 单核串行 CPU 空洞”
- 在 `obs-tps-single` 中，GPU 0 繁忙率为 **89.5%**，20s 内有 `406` 个 `1~100ms` 级别的空洞（累计 `920.7 ms`，`P95 = 2.33 ms`）。对照 `cuda_gpu_trace` 可见：每步末尾采样结果 `[CUDA memcpy D2H]` 结束到下一步输入 `[CUDA memcpy H2D]` 开始之间，固定存在 **`~2.28 ms` 的纯 CPU 准备间隙**。
- 同期喂卡线程 `uvloop_0` (`TID 24750`) 的 **`ON_CPU = 29,103 ms / 30,000 ms (97.0%)`，而 `RQ_WAIT_ms` 仅 `0.5 ms` (`0.0%`)**！
- **结论**：在空载机器上，该线程**完全不缺调度机会**（不排队），它的瓶颈是 **单核 CPU 执行速度（IPC × 频率 × Cache 命中率）**！而且默认调度器把 `uvloop_0` 放在 `LLC 0`（CPU 6），却把 `api_server`、`Engine MainThread` 和两个 `ZMQbg/IO/0` 全放在 `LLC 1`（CPU 12..22），人为制造了跨 L3 的 ZMQ IPC 开销。

### 5.3 根因三：空载机器 `RQ_WAIT ≈ 0` 解释了为什么旧 `p40-vllm-gpu-tid.json` 不会有效甚至会退化
- 旧配置 `p40-vllm-gpu-tid.json` 设了 `slice_us: 500`、`llcs: [0, 1]`、`perf: 0`：
  1. 实测 `uvloop_0` 每次唤醒连续运行 **`13.6 ~ 23.1 ms`**（`29103 ms / 1262 slices`），`slice_us: 500` 会把一次连续喂卡强行打断 30~45 次；
  2. `llcs: [0, 1]` 完全不阻止 Rank 0 与 Rank 1 跨 NUMA/L3 分裂，也不阻止 `replicas2-sat` 中 4 个 `ZMQbg/IO/0` 跨双 LLC 乱跳；
  3. `perf: 0` 不拉高 CPU 频率，也没有 `exclusive: true` 防止超线程 sibling 干扰。

### 5.4 根因四：稀疏请求 `TTFT` 的冷唤醒成本
- `0.2 QPS` 下请求间隔约 5 秒，期间整个机器处于空闲深睡/低频状态。新请求到达时需依次唤醒：`api_server (epoll)` → `ZMQbg` → `Engine MainThread` → `uvloop_0`（TP=2 还需经 `ShmRingBuffer` 唤醒跨节点的 Rank 1）。抑制深 C-state（`idle_resume_us`）、强制最高性能档（`perf: 1024`）以及将整条唤醒链收敛进同一个 L3，直接针对这条路径。

---

## 6. 正面解答：`scx_layered` 是否支持“把关键线程独立放进一个 L3，且该组尽量只给 Worker 用”？

**完全原生支持！** 经核对本地冻结版 `scx_layered`（commit `d790ba716f2e`，见 `/data/home/paulning/tk5/scx/scheds/rust/scx_layered/src/{config.rs,main.rs}` 与 `src/bpf/main.bpf.c`），可以通过以下四个字段精确组合实现你的设想：

### 表 7：`scx_layered` 实现“独立 L3 + Worker 专属核心池”的机制对照表

| 目标能力 | `scx_layered` JSON 字段 | 源码级精确行为与参数建议 |
| --- | --- | --- |
| **1. 锁定在单个 L3 内运行** | `"kind": { "Confined": { "llcs": [0], ... } }` | `main.rs:1600` 将 `allowed_cpus` 限定为 `LLC 0`（`CPU 0..11`，6 个物理核共享 16 MiB L3）；`Confined` 在 BPF 选核与 dispatch 时禁止任务溢出到 `LLC 1`。 |
| **2. 让这组核尽量只给该层用（禁止外层借核/偷核）** | `"protected": true` + `"cpus_range": [8, 12]`（或 `[12, 12]` 包下整颗 `LLC 0`） | 1) `main.bpf.c:480` 将该层当前拥有的 CPU 标为 `is_protected=true`，从全局 `unprotected_cpumask` 移除，其他 `Open`/`Grouped` 层选核时不可借用；<br>2) `main.bpf.c:3072` 在该 CPU 空闲 dispatch 时执行 `if (owner_layer->is_protected) goto replenish;`，**绝不去拉其他层的任务**！<br>3) **关键细节**：只有“当前已分配给该层的 owned CPU”才受 `protected` 保护，因此要把 `cpus_range` 下限设为 `8` 或 `12`（配合低水位 `util_range: [0.05, 0.85]`），确保即使在稀疏请求空闲期也稳稳占住 `LLC 0` 的物理核，不被缩容释放回公共池！ |
| **3. 独占物理核（防超线程 sibling 争抢 L1/L2/ALU）** | `"exclusive": true` + `"placement": "Sticky"` | `exclusive: true` 让调度器尽量保持被选中逻辑核的 SMT sibling 空闲，使单个 `uvloop_0` / `Rank 1` 线程独享整颗物理核及 4 MiB L2；`placement: "Sticky"` 让线程唤醒时优先留在原逻辑核，消除核间漂移。 |
| **4. 把背景/压测客户端/系统杂项赶去另一个 L3** | 其他层设 `"llcs": [1]`（兜底 `Open` 层保持默认 `llcs: []` 兼容内核 per-CPU 线程） | 将非 vLLM 进程（如压测脚本 `p40_vllm_load.py`、后续混部的 `stress-ng`）显式匹配到 `"Confined": { "llcs": [1], ... }`，使 `LLC 0` 成为纯净的 vLLM 专属计算岛。 |

### 如何精准把 vLLM 关键线程匹配进这个 L3？（避开同名线程陷阱）

因为 vLLM 所有核心线程 `comm` 都叫 `pt_main_thread`，且当前机器为 hybrid cgroup（默认走 NVIDIA kprobe），**必须先启动 `scx_layered --enable-gpu-support`，再启动 `p40_vllm_load.py`**，并使用两级分层匹配：

1. **第 0 层 `vllm_feeders`（最高优核心喂卡层，独占 `LLC 0` 物理核）**：
   - 匹配规则：`[[{"UsedGpuTid": true, "CommPrefix": "pt_main_thread"}]]`
   - **为什么极准**：只有真正执行 `torch.cuda.set_device` / 初始化 CUDA 的那个核心线程（单卡/双副本的 `uvloop_0`、TP=2 的 Rank 0 `uvloop_0` 和 Rank 1 `MainThread`）会触发 `nvidia_open`/`nvidia_mmap` 并同时满足 `comm == "pt_main_thread"`！同进程里调用 `nvidia_poll` 的 `cuda-EvtHandlr` 因线程名不同被自动排除，其余 39 个 `python` / `pt_main_thread` 睡眠辅助线程因从不触发 NVIDIA 驱动调用也被自动排除！
2. **第 1 层 `vllm_ipc_rpc`（同 `LLC 0` 协同层，消除跨 NUMA ZMQ / Frontend 通信）**：
   - 匹配规则：`[[{"UsedGpuPid": true}], [{"PcommPrefix": "pt_main_thread", "CommPrefix": "ZMQbg"}], [{"PcommPrefix": "pt_main_thread"}]]`
   - **作用**：把 `api_server` 主线程、`Engine MainThread` 和 `ZMQbg/IO/0` 也收敛进同一个 `LLC 0`（使用 `LLC 0` 剩余核心），彻底消灭 `api_server ↔ Engine` 的跨 NUMA IPC，同时不抢占第 0 层核心喂卡线程的独占物理核。
3. **第 2 层 `loadgen_or_bg`（隔离到 `LLC 1`）**：
   - 匹配规则：`[[{"CommPrefix": "python"}], [{"CommPrefix": "stress-ng"}]]` -> `"Confined": { "llcs": [1], ... }`，将压测客户端 `p40_vllm_load.py` 和未来混部噪声锁死在 `LLC 1`（`CPU 12..23`）。
4. **第 3 层 `normal`（兜底层）**：`"matches": [[]]` -> `"Open": {}`。

---

## 7. 下一阶段 `scx_layered` 迭代实验矩阵与可直接使用的 JSON 配置

遵循**单变量递进验证**原则，建议按以下 4 组配置依次在 P40 上跑 `20.3` 节同款命令（只需把结果目录前缀 `base-` 改为 `scx-e1-`、`scx-e2-` 等），直接与本文 **表 2 / 表 4 / 表 5** 对照：

### 表 8：`scx_layered` 四阶段实验路线图与预期验证点

| 实验编号 | 实验名称 | 相对上一版唯一变更 | 重点测试 Case | 核心验证假设与成功判据 |
| --- | --- | --- | --- | --- |
| **Exp 1 (`e1-llc0-iso`)** | **单 L3 聚合 + `protected` + `exclusive` 物理核独占** | 启用 `llcs: [0]`、`Confined`、`protected: true`、`exclusive: true`、`placement: "Sticky"`、`slice_us: 20000`（暂保持 `perf: 0`） | **`tps-tp2`、`ttft-tp2`、`tps-single`** | 验证消除 Rank 0 / Rank 1 跨 NUMA `ShmRingBuffer` 分裂及 ZMQ 跨 LLC 后，TP=2 的 `TPS`（基线 `175.3`）和稀疏 `TPOT`（基线 `28.1 ms`）是否改善，GPU 1 繁忙率（基线 `59.3%`）是否回升 |
| **Exp 2 (`e2-llc0-perf`)** | **叠加 CPU 容量拉满（最高频 + 低延迟唤醒 QoS）** | 在 Exp 1 基础上增加 **`"perf": 1024`** 与 **`"idle_resume_us": 5`** | **全部 5 个 Case**（尤其 `ttft-single`、`ttft-tp2`、`tps-single`、`tps-replicas2-sat`） | 验证抑制 Rank 1 高频 `55 µs` 睡眠导致的降频/深 C-state 后，GPU 1 的 2.4 万个微空洞是否收缩；稀疏 `TTFT`（基线 `114ms / 97ms`）和单卡步间 `2.28ms` 空洞是否下降 |
| **Exp 3 (`e3-preempt-slice`)** | **唤醒抢占策略微调（`preempt_first` + `yield_ignore`）** | 在 Exp 2 最优基础上测试 `"preempt": true, "preempt_first": true` | `tps-tp2`、`tps-replicas2-sat` | 验证同 L3 内 `ZMQbg` / RPC 唤醒 Feeder 时立即抢占是否进一步降低尾延迟（P95/P99 TTFT & TPOT） |
| **Exp 4 (`e4-mixed-bg`)** | **CPU 混部抗干扰对照（默认内核 vs `scx_layered`）** | 在 `LLC 1` 或全机注入固定 `stress-ng --cpu 12` 干扰，对比 `sched_ext=disabled` 与 Exp 2/3 配置 | `tps-single`、`tps-replicas2-sat`、`ttft-single` | 空载时 `RQ_WAIT ≈ 0`，而在 CPU 混部竞争下验证 `protected` + `preempt` 能否守住无干扰时的 ~95%+ TPS 与 P99 TTFT |

---

### 附：首轮立即可测的 2 份 `scx_layered` 配置文件模板

保存到目标机 `/data/paul/work/p40-ai/src/scx2/configs/` 下即可直接用固定二进制启动（`--enable-gpu-support`）：

#### 配置 1：`p40-e1-llc0-iso.json`（纯拓扑收敛 + L3 保护 + 物理核 SMT 独占，不含频率变量）

```json
[
  {
    "name": "vllm_feeders",
    "comment": "Pin GPU worker/engine feeder TIDs into dedicated LLC 0 with SMT core exclusivity and protected CPUs",
    "matches": [
      [
        { "UsedGpuTid": true },
        { "CommPrefix": "pt_main_thread" }
      ]
    ],
    "kind": {
      "Confined": {
        "llcs": [0],
        "cpus_range": [4, 8],
        "util_range": [0.05, 0.85],
        "protected": true,
        "exclusive": true,
        "preempt": true,
        "preempt_first": false,
        "placement": "Sticky",
        "growth_algo": "Sticky",
        "slice_us": 20000,
        "min_exec_us": 200,
        "weight": 2000,
        "perf": 0
      }
    }
  },
  {
    "name": "vllm_ipc_rpc",
    "comment": "Keep API frontend, Engine RPC main thread, and ZMQ IO threads on the same LLC 0 to avoid cross-NUMA IPC",
    "matches": [
      [
        { "UsedGpuPid": true }
      ],
      [
        { "PcommPrefix": "pt_main_thread" },
        { "CommPrefix": "ZMQbg" }
      ],
      [
        { "PcommPrefix": "pt_main_thread" }
      ]
    ],
    "kind": {
      "Confined": {
        "llcs": [0],
        "cpus_range": [2, 4],
        "util_range": [0.05, 0.80],
        "protected": true,
        "exclusive": false,
        "preempt": false,
        "placement": "Sticky",
        "growth_algo": "Sticky",
        "slice_us": 5000,
        "weight": 800,
        "perf": 0
      }
    }
  },
  {
    "name": "loadgen_bg",
    "comment": "Isolate load generator (python) and optional stress-ng noise onto LLC 1 (CPUs 12..23)",
    "matches": [
      [
        { "CommPrefix": "python" }
      ],
      [
        { "CommPrefix": "stress-ng" }
      ]
    ],
    "kind": {
      "Confined": {
        "llcs": [1],
        "cpus_range": [2, 12],
        "util_range": [0.10, 0.90],
        "protected": false,
        "slice_us": 10000,
        "weight": 100,
        "perf": 0
      }
    }
  },
  {
    "name": "normal",
    "comment": "Catch-all Open layer for OS/kernel tasks",
    "matches": [
      []
    ],
    "kind": {
      "Open": {
        "slice_us": 10000,
        "weight": 100,
        "growth_algo": "Sticky",
        "perf": 0
      }
    }
  }
]
```

#### 配置 2：`p40-e2-llc0-perf.json`（在配置 1 基础上开启 `perf: 1024` 满频与 `idle_resume_us: 5` 抑制深睡）

只需将 `p40-e1-llc0-iso.json` 中 `vllm_feeders` 与 `vllm_ipc_rpc` 两层的 `"perf": 0` 改为：

```json
        "perf": 1024,
        "idle_resume_us": 5
```

#### 启动与校验命令（先于压测脚本在独立终端启动）

```bash
SCX_BIN=/data/paul/work/p40-ai/artifacts/scx-layered-d790ba71/scx_layered
SCX_CFG=/data/paul/work/p40-ai/src/scx2/configs/p40-e1-llc0-iso.json

"$SCX_BIN" --print-and-exit --enable-gpu-support "f:$SCX_CFG"
"$SCX_BIN" --enable-gpu-support --stats 5 "f:$SCX_CFG"
```

---

### 7.3 单命令自动化组合脚本 `p40_vllm_run_case.py` 用法速拷

`docs/notes/p40_vllm_run_case.py` 已把“可选启动 `scx_layered` → 启动压测 → 等待预热完成进入正式窗口 → 错峰采集 `pidstat/schedstat` + `py-spy` + `nsys` → 自动导出 `stats-sum.txt` / `gpu-gaps.txt` / `quick-report.txt` → 停止 `scx_layered` → 自动打包 `<case>-lite.tar.gz`”合并为单命令（同步到目标机 `/data/paul/work/p40-ai/src/bench/p40_vllm_run_case.py` 即可）：

```bash
# 1) 开启 scx_layered 跑【纯净性能轮】（加 --no-observe，与本文表 2 严格 1:1 对标）
/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_run_case.py \
  --case scx-e1-base-tps-tp2 \
  --scx \
  --scx-config /data/paul/work/p40-ai/src/scx2/configs/p40-e1-llc0-iso.json \
  --no-observe \
  --deployment tp \
  --gpu-ids 0,1 \
  --disable-custom-all-reduce \
  --warmup 30 \
  --duration 180 \
  --qps 3.0 \
  --max-inflight 32 \
  --seed 42 \
  --ignore-eos

# 2) 开启 scx_layered 跑【全量包裹观测轮】（默认带时间护栏，自动存到 results/scx-e1-obs-tps-tp2 并打出 scx-e1-obs-tps-tp2-lite.tar.gz）
/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_run_case.py \
  --case scx-e1-obs-tps-tp2 \
  --scx \
  --scx-config /data/paul/work/p40-ai/src/scx2/configs/p40-e1-llc0-iso.json \
  --deployment tp \
  --gpu-ids 0,1 \
  --disable-custom-all-reduce \
  --warmup 30 \
  --duration 240 \
  --qps 3.0 \
  --max-inflight 32 \
  --seed 42 \
  --ignore-eos

# 3) 稀疏请求 TTFT 场景（把 --qps 设为 0.2、--nsys-sec 设为 30 即可）
/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_run_case.py \
  --case scx-e2-obs-ttft-tp2 \
  --scx \
  --scx-config /data/paul/work/p40-ai/src/scx2/configs/p40-e2-llc0-perf.json \
  --deployment tp \
  --gpu-ids 0,1 \
  --disable-custom-all-reduce \
  --warmup 30 \
  --duration 240 \
  --interval 30 \
  --qps 0.2 \
  --max-inflight 2 \
  --nsys-sec 30 \
  --seed 42 \
  --ignore-eos
```

