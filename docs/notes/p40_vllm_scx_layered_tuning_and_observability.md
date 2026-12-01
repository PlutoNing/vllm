# P40 vLLM 在线推理：`scx_layered` 调优与 CPU↔GPU 瓶颈观测指南

> 状态：2026-11-13 调研版  
> 适用基线：Tesla P40、vLLM `0.6.1.post1`、Linux
> `6.6.119-50.12.scxnobt.tl4.x86_64`、`scx_layered`
> `d790ba716f2e8cf50a05ae728ab7c3fcf7524110`（显示版本 1.1.1）  
> 相关 bring-up：
> [`p40_vllm_offline_bringup.md`](./p40_vllm_offline_bringup.md)  
> 现有压测：
> [`scx_layered_vllm_bench/`](./scx_layered_vllm_bench/)

## 0. 先给结论

1. **`scx_layered` 只能改善 CPU 调度位于关键路径上的问题。** 如果 decode
   已被 P40 算力、显存带宽或 kernel 执行时间限制，调整 CPU layer 不会提高 token/s。
2. **当前 `UsedGpuTid` 不是“CUDA 提交关键线程”探针。** 本地版本只通过
   `nvidia_open`、`nvidia_mmap`、`nvidia_poll` 记录 TID/TGID；命中
   `nvidia_poll` 的线程可能正在等待 GPU。仅凭命中就缩短时间片、提高权重，可能提权了
   waiter 而不是 feeder。
3. **当前两个 GPU 配置的 `member_expire_ms` 都使用默认值 0，语义是永不过期。**
   因此配置注释中的“recently observed”并不准确：实际是“本次调度器生命周期内曾命中
   NVIDIA kprobe”。长期运行还需考虑 PID/TID 重用后的误分类。
4. **“GPU 利用率高”不应作为唯一目标。** `nvidia-smi utilization.gpu=100%`
   只表示采样窗口内存在 kernel 活动，不表示所有 SM、显存带宽都已饱和。在线推理应以
   SLA 内 goodput、P95/P99 TTFT、P95/P99 ITL、请求失败率和吞吐为主。
5. **最值得先验证的场景不是空闲独占机器，而是固定 CPU 混部。** 只有当观测证明
   GPU 有 backlog 却出现空洞，且空洞前的 feeder 已 runnable 但迟迟未获 CPU，
   才有充分理由继续调 `preempt`、`slice_us`、`cpus_range` 和 CPU 隔离。
6. **先定位，再分类，最后调参数。** 推荐顺序为：

   ```text
   容量曲线和请求形状
     → GPU timeline 中是否有不应出现的空洞
       → 空洞前后 CPU TID 的 runnable / sleep / lock / CUDA 状态
         → 找到有因果关系的线程或进程组
           → 选择稳定 matcher
             → 一次只改变一个 layer 参数并做 ABBA
   ```

仓库当前没有 P40 正式 A/B 结果目录，因此本文不能从已落盘数据断言某个配置提升或
降低了性能。已有 smoke 只证明功能链路；“已经试过但没效果”需要用下面的观测证据
区分是“确实 GPU-bound”，还是“分类没有命中关键线程”，或“收益小于实验噪声”。

## 1. 研究问题与判断边界

### 1.1 真正要回答的问题

不要从“哪个 layer 参数更激进”开始，而应依次回答：

1. 当前 workload 在目标到达率下是否存在请求 backlog？
2. backlog 存在时，GPU timeline 是否有可避免的 kernel/memcpy 空洞？
3. 空洞期间 CPU 侧是在：
   - runnable 但未被调度；
   - 执行 tokenizer、调度、采样或 Python 逻辑；
   - 等 futex、pipe、ZMQ、epoll 或进程间 RPC；
   - 等 CUDA event/stream/GPU 完成；
   - 被 IRQ、softirq、steal time 或宿主机调度干扰？
4. 哪个 TID 获得 CPU 后会立即推进下一次 CUDA launch，并结束 GPU 空洞？
5. 这个 TID 能否用稳定、低误报的 matcher 分类？
6. 改变调度后，是否同时观察到：
   - 该 TID 的 wakeup→run 延迟下降；
   - GPU 空洞下降；
   - SLA 指标改善；
   - 吞吐、失败率和其他服务没有不可接受的退化？

只有最后四项形成同一条证据链，才能把收益归因于 SCX。

### 1.2 vLLM 不等于“一请求一线程”

vLLM、PyTorch 和 CUDA 的关系更接近：

```text
request_id
  → frontend / asyncio
  → engine 排队与 batch 调度
  → 一次 engine iteration（可包含多个请求）
  → 某个 CPU TID 发起 CUDA API
  → CUDA stream 上的 kernel / memcpy
```

- asyncio task 不是 Linux TID；
- 一个 iteration 会合批多个请求；
- CUDA launch 通常异步返回；
- CPU 线程阻塞在 `cudaStreamSynchronize`、event、poll 或 ioctl 上，往往表示
  **CPU 在等 GPU**，而不是该线程需要更高 CPU 优先级；
- “命中过 NVIDIA 驱动函数”只能产生候选线程，不能直接证明其位于下一 token 的关键路径。

## 2. 本地版本边界

本文以实际冻结源码和二进制为准，而不是按其他版本的网上示例猜字段：

| 项目 | 本地事实 |
|---|---|
| 源码 | `/data/home/paulning/tk5/scx` |
| commit | `d790ba716f2e8cf50a05ae728ab7c3fcf7524110` |
| 二进制版本 | `scx_layered 1.1.1` |
| P40 固定副本 | `/data/paul/work/p40-ai/artifacts/scx-layered-d790ba71/scx_layered` |
| layer schema 来源 | `scheds/rust/scx_layered/src/config.rs` |
| matcher 实现 | `scheds/rust/scx_layered/src/bpf/main.bpf.c` |
| 默认值和校验 | `scheds/rust/scx_layered/src/main.rs` |

调研时上游 `scx_layered 1.1.4` 的 JSON layer schema 与本地版本一致，但本地冻结版
不包含至少两项后续正确性修复：

- [过滤没有 CPU 的 GPU/CXL NUMA node](https://github.com/sched-ext/scx/commit/9a3042bfa022d72371eccd1d9efa919f923041b9)
- [修复 draining LLC 上任务被困](https://github.com/sched-ext/scx/commit/5676fd5f5fe16c14b301349e423c67b6c802eb41)

第二项上游报告涉及秒级停顿，对在线尾延迟尤其敏感。不能直接用上游二进制替换当前
P40 产物，因为本地 commit 含 6.6 backport 兼容修改；正确做法是评估移植补丁，
然后重新走 verifier、load、smoke 和 ABBA 验证。

## 3. `scx_layered` 配置模型

### 3.1 匹配和优先级

一个配置是按顺序排列的 layer 数组：

```json
[
  {
    "name": "critical",
    "matches": [
      [
        {"CgroupPrefix": "system.slice/vllm.service"},
        {"CommPrefix": "worker"}
      ],
      [
        {"NiceBelow": 0}
      ]
    ],
    "kind": {
      "Grouped": {
        "util_range": [0.2, 0.8],
        "cpus_range": [2, 8]
      }
    }
  },
  {
    "name": "normal",
    "matches": [[]],
    "kind": {"Open": {}}
  }
]
```

语义为：

- `matches` 外层是 **OR**；
- 每个内层数组是 **AND**；
- task 进入数组中**第一个**匹配成功的 layer；
- 最后一层必须为 `"matches": [[]]` 的恒真兜底层；
- 最多 16 个 layer；
- 每层最多 32 个 OR block；
- 单个 AND block 不能超过 BPF 固定 matcher 种类数；
- 全配置最多 16 个 `CgroupRegex`。

多个 `f:config.json` 参数会按命令行顺序追加，不是后者覆盖前者。

### 3.2 task matcher 全表

#### cgroup

| matcher | 参数 | 语义与注意事项 |
|---|---|---|
| `CgroupPrefix` | string | default hierarchy cgroup 路径前缀；尾部 `/` 会改变匹配范围 |
| `CgroupSuffix` | string | cgroup 路径后缀 |
| `CgroupContains` | string | cgroup 路径包含子串 |
| `CgroupRegex` | string | Rust regex；用户态扫描/inotify 维护 cgroup inode 命中位图，不是在 BPF 中执行 regex |

`template` 不是额外 matcher。它只接受 `CgroupSuffix` 或 `CgroupRegex`，启动时按
匹配到的 cgroup 动态展开 layer，并读取 `cpuset.cpus.effective`。

对于 vLLM，**独立 systemd service + `CgroupPrefix` 是最稳定的整棵进程树分类方式**，
但当前 P40 是 hybrid cgroup；现有脚本因此只把该方式作为切换 unified cgroup v2 后的
fallback。

#### 名称、nice 和身份

| matcher | 参数 | 语义与注意事项 |
|---|---|---|
| `CommPrefix` | string | 当前线程的 `task_struct.comm` 前缀 |
| `CommPrefixExclude` | string | 当前线程 comm 不以前缀开头 |
| `PcommPrefix` | string | thread-group leader 的 comm 前缀 |
| `PcommPrefixExclude` | string | leader comm 不以前缀开头 |
| `NiceAbove` | i32 | 严格匹配 `nice > value` |
| `NiceBelow` | i32 | 严格匹配 `nice < value` |
| `NiceEquals` | i32 | 匹配 `nice == value` |
| `UIDEquals` | u32 | effective UID |
| `GIDEquals` | u32 | effective GID |
| `PIDEquals` | u32 | `p->pid`，对线程即 TID |
| `PPIDEquals` | u32 | 直接父任务 PID，不递归 |
| `TGIDEquals` | u32 | 线程组/进程 ID |
| `NSPIDEquals` | `[nsid, pid]` | 同时匹配 PID namespace ID 和 namespace 内 PID |
| `NSEquals` | u32 | PID namespace ID |
| `IsGroupLeader` | bool | `true` 匹配 PID==TGID；`false` 匹配其他线程 |
| `IsKthread` | bool | 当前实现有缺陷：bool 值被忽略，`false` 也只会匹配 kthread |

`comm` 不是 argv，也不是 executable path；Linux `TASK_COMM_LEN` 为 16 字节，实际配置
建议最长 15 字节。`PIDEquals`/`TGIDEquals` 跨服务重启不稳定，只适合一次诊断 run
动态生成配置，不适合作为长期生产规则。

#### 动态和运行特征

| matcher | 参数 | 语义与限制 |
|---|---|---|
| `CmdJoin` | string | 应用通过约定的 `pthread_setname_np` 命令主动加入 layer |
| `AvgRuntime` | `[min,max]` | task 连续运行时间 EWMA，单位 µs，范围 `[min,max)`；周期重分类 |
| `HintEquals` | 0..1024 | 依赖 `--task-hint-map` 外部 BPF hint |
| `SystemCpuUtilBelow` | 0..1 | 系统 CPU 利用率阈值；只能与唯一 `HintEquals` 同组 |
| `DsqInsertBelow` | 0..1 | 该 layer DSQ insert fraction 阈值；只能与唯一 `HintEquals` 同组 |
| `NumaNode` | node ID | task 的 CPU affinity 必须完全属于该 node mask；不表示当前运行 node 或内存位置 |

`SystemCpuUtilBelow` / `DsqInsertBelow` 所在 AND block 只能含一个 `HintEquals`
以及上述动态阈值，不能混入其他 matcher。`NumaNode` matcher 不能和
`NodeSpread*` growth algorithm 组合。

#### NVIDIA GPU matcher

| matcher | 参数 | 实际语义 |
|---|---|---|
| `UsedGpuTid` | bool | 按 TID 查询 NVIDIA kprobe 记录 |
| `UsedGpuPid` | bool | 按 TGID 查询记录，覆盖同进程其他线程 |

启用条件和限制：

- 启动必须增加 `--enable-gpu-support`；
- `--gpu-kprobe-level 1`：`nvidia_open`；
- level 2：再加 `nvidia_mmap`；
- level 3（默认）：再加 `nvidia_poll`；
- 没有 CUDA device ID、GPU ID、NCCL rank、CUDA launch 或 GPU NUMA matcher；
- `--enable-gpu-affinitize` 是 NVML + `sched_setaffinity` 功能，不是 matcher；
- P40 VM 的 GPU NUMA ID 为 `-1`，当前不应启用 GPU affinitize；
- `member_expire_ms=0` 表示永不过期；
- `open/mmap` 多为初始化事件；若同时设置很短 expiry 且不启用 `poll`，成员可能在正常
  推理期过期后不再刷新；
- 启用 `poll` 又可能持续刷新“等待 GPU 的线程”。因此 expiry 和 kprobe level
  必须作为分类实验验证，不能直接解释成 CUDA feeder 检测。

### 3.3 三种 layer kind

| kind | 行为 | 推荐用途 |
|---|---|---|
| `Confined` | 动态拥有一组 CPU，task 原则上限制在其中；affinity 冲突和 rescue 路径仍可能例外 | 强隔离、干扰负载、已经证明需要固定 CPU 域的服务 |
| `Grouped` | 优先本层 CPU，必要时借用未保护的外部空闲 CPU | vLLM 服务的首选，兼顾局部性与 work-conserving |
| `Open` | 使用未被 Confined/Grouped 占用的 CPU，不足时可溢出 | catch-all 背景层 |

不存在 `Closed` 或 `Ungrouped` kind。

`Confined` / `Grouped` 专属字段：

| 字段 | 默认/范围 | 语义 |
|---|---|---|
| `util_range` | 必填 `[low,high]` | 每 CPU 目标利用率的扩缩容滞回；layer 总 util 以 CPU 数量为单位；必须 `0 <= low < high` |
| `cpus_range` | 默认 `[0,全部 CPU]` | CPU 数闭区间 |
| `cpus_range_frac` | 0..1 | 总 CPU 比例；与 `cpus_range` 互斥 |
| `membw_gb` | null | 内存带宽约束，实际按 GiB/s；依赖 PMU/resctrl，只能降低目标 CPU 数 |
| `protected` | false | true 时保护本层 CPU，其他普通 layer 不借用，本层 CPU 也不主动拉其他层工作 |

`Grouped` 还支持：

| 字段 | 默认 | 语义 |
|---|---:|---|
| `util_includes_open_cputime` | false | 目标 CPU 计算是否计入借用 open CPU 的时间 |
| `idle_confined` | false | 未饱和时只找本层 CPU；饱和或全部 CPU 已分配后允许溢出 |

注意：

- 默认按完整物理 core/SMT sibling 分配；全局 `--allow-partial-core` 才允许逻辑
  CPU 粒度；
- `util_range` 的 low 不建议设为 0；
- 在 VM 上没有先验证虚拟 PMU/resctrl 前，不应启用 `membw_gb`；
- `protected`、`exclusive`、过高最小 CPU 数都可能人为制造 idle CPU，降低吞吐。

### 3.4 所有 kind 的公共字段

#### 时间片、队列和竞争

| 字段 | 本地默认值 | 语义 |
|---|---:|---|
| `min_exec_us` | 0 | vtime 计费下限，不保证物理上至少运行这么久 |
| `yield_ignore` | 0.0 | 0 表示 yield 放弃整片；1 表示完全忽略 yield |
| `slice_us` | 0 → 全局 20000 µs | layer 时间片 |
| `fifo` | false | false 使用 vtime，true 使用 FIFO |
| `preempt` | false | 无 idle CPU 时可抢占其他非 preempt layer |
| `preempt_first` | false | 先尝试抢占 previous CPU；仅 `preempt=true` 有意义 |
| `exclusive` | false | 尽量独占整个 SMT core，不是硬隔离或安全边界 |
| `prev_over_idle_core` | false | 即使有完整 idle core，也优先 previous CPU |
| `weight` | 100，范围 1..10000 | layer 间竞争权重，不等于 nice、RT 优先级或 GPU 权重 |
| `disallow_open_after_us` | 40000 | 饱和后阻止普通 Open/Grouped 借用的等待时间 |
| `disallow_preempt_after_us` | 80000 | 饱和后进一步阻止其他 preempt layer 抢占的等待时间 |

当 `preempt=true` 时，两个 `disallow_*` 会被覆盖为无限并产生 warning。

#### 拓扑、迁移和 CPU 性能

| 字段 | 默认值 | 语义 |
|---|---:|---|
| `growth_algo` | `Sticky` | layer 获得 CPU 的拓扑顺序，不是单 task 的选核策略 |
| `placement` | `Standard` | 单 task placement，可选 `Standard`、`Sticky`、`Floating` |
| `xllc_mig_min_us` | 0 | 原 LLC 预计等待低于该值时跳过跨 LLC 迁移 |
| `skip_remote_node` | false | dispatch 时跳过远端 NUMA DSQ，不是严格 NUMA pin |
| `nodes` | `[]` | 空为全部 node |
| `llcs` | `[]` | 空为全部 LLC |
| `xnuma_threshold` | `[0.6,0.7]` | 跨 NUMA 迁移开关的滞回阈值 |
| `xnuma_threshold_delta` | `[0.2,0.3]` | 跨 NUMA 迁移阈值增量 |
| `util_peak_half_life_ms` | 0 | 保留近期利用率峰值，避免过快缩容 |
| `perf` | 0 | 0 不设置；1..1024 请求 CPU performance level |
| `idle_resume_us` | null | CPU idle exit latency QoS |

`nodes` 和 `llcs` 同时设置时 CPU mask 取**并集**，不是交集。当前 P40 VM 的两个
虚拟 LLC 为 `[0,1]`，现有配置把二者都写入，等价于允许全部 LLC，并没有形成隔离。

`perf` 需要内核 cpuperf 支持，通常还要配合 `schedutil`。正式 A/B 应保持 `perf=0`，
除非研究问题明确是“调度 + CPU 频率联合策略”，否则会把频率变化混入调度收益。

可用 `growth_algo`：

```text
Sticky, Linear, Reverse, Random, Topo, RoundRobin,
BigLittle, LittleBig,
NodeSpread, NodeSpreadReverse, NodeSpreadRandom,
CpuSetSpread, CpuSetSpreadReverse, CpuSetSpreadRandom,
RandomTopo, StickyDynamic
```

当前 P40 是同质虚拟 CPU，`BigLittle` / `LittleBig` 基本无意义；在未控制 host vCPU
pinning 前，复杂 NUMA/LLC growth 策略也很难形成强因果结论。

#### 成员资格和已弃用字段

| 字段 | 默认值 | 语义 |
|---|---:|---|
| `member_expire_ms` | 0 | 0 永不过期；非 0 时周期重分类 |
| `idle_smt` | deprecated | 仅 warning；需要 SMT 独占应看 `exclusive` |
| `allow_node_aligned` | deprecated | 接受但忽略 |

### 3.5 配置校验陷阱

1. 当前 serde 结构没有统一 `deny_unknown_fields`；字段拼错或放错层级可能被静默忽略。
2. `--print-and-exit` 可证明 JSON 解析、模板展开和默认值填充成功，但其执行位置早于
   完整 `verify_layer_specs()`，不能替代一次真实加载。
3. 必须同时检查：

   ```bash
   "$SCX_BIN" --print-and-exit "f:$CONFIG"

   timeout --signal=INT --kill-after=5s 30s \
     "$SCX_BIN" --stats 1 "f:$CONFIG"

   cat /sys/kernel/sched_ext/state
   cat /sys/kernel/sched_ext/root/ops 2>/dev/null || true
   cat /sys/kernel/sched_ext/nr_rejected 2>/dev/null || true
   ```

4. 加载成功仍不等于分类正确；必须在 workload 运行期间看到目标层
   `tasks > 0`、非零 util/dispatch，并确认没有大量 fallback、affinity violation
   或异常 CPU 空闲。

## 4. 为什么现有配置可能没有效果

### 4.1 当前 `gpu-tid` 配置

`p40-vllm-gpu-tid.json` 当前采用：

- `gpu_tid`：500 µs slice、`preempt=true`、weight 2000、1～6 CPU；
- `gpu_pid`：2 ms slice、`preempt=true`、weight 500、2～12 CPU；
- `normal`：4 ms slice、weight 100；
- 三层都允许 LLC 0 和 1；
- 没有设置 `member_expire_ms`，所以 GPU 身份永不过期。

主要风险：

1. 500 µs 对 Python/PyTorch 线程可能过短，增加调度和迁移开销；
2. `UsedGpuTid` 可能优先了 poll/waiter；
3. `UsedGpuPid` 又覆盖整个进程，弱化了 TID 精细分类的意义；
4. 独占机器 CPU 不竞争时，`preempt` 和高 weight 没有可抢占对象；
5. `[0,1]` 覆盖全部虚拟 LLC，不产生局部性隔离；
6. 如果 GPU 一直有连续 kernel，CPU feeder 不在关键路径，SCX 自然不提升；
7. 当前 VM 的 host vCPU 调度不可见，guest 内小幅收益可能被 steal/noise 淹没。

### 4.2 当前 mixed-priority 配置

强优先级配置进一步将 `gpu_tid` weight 提到 10000、`gpu_pid` 提到 3000，
并为 GPU 层增加最小 CPU 数、开启 `idle_confined`。它只适合作为**固定 CPU 混部**
的对照实验，不适合作为无干扰机器上的默认配置：

- 更高 weight 不会让 GPU kernel 更快；
- `preempt` 不是 RT；
- 最小 CPU 数过高或 layer 保护过强可能制造 CPU 空洞；
- 对错误分类的 waiter 提更高优先级会放大负面影响；
- 同时改变 CPU 数、weight、slice、preempt，结果即使变化也无法知道是哪一个 knob
  造成的。

### 4.3 首选的配置思路

按稳定性从高到低：

1. **整棵服务 cgroup：** unified cgroup v2 后，vLLM systemd service 使用
   `CgroupPrefix` → `Grouped`；stress-ng 使用独立 cgroup → `Confined` 或低权重层。
2. **进程级 GPU 分类：** hybrid cgroup 下先用 `UsedGpuPid` 做宽分类，不把
   `UsedGpuTid` 自动解释成关键线程。
3. **观测后按 comm 分类：** 只有确认线程名稳定、未截断，并证明该线程有因果关系后，
   才用 cgroup + `CommPrefix` 的 AND 条件。
4. **动态 TGID/TID：** 每轮启动后从 `/proc` 生成 `TGIDEquals`/`PIDEquals` 配置；
   只用于机制验证，不用于长期配置。
5. **应用 hint / `CmdJoin`：** 若能修改 vLLM/PyTorch 侧，可显式标记 engine iteration
   或 feeder 阶段；这是最精确但侵入性最高的路线。

推荐先让 vLLM 使用一个保守的 `Grouped` 层：

- 不先用 500 µs 极短 slice，从 2 ms 或 4 ms 开始；
- `preempt=false/true` 单独做 A/B；
- `cpus_range` 下限按实际活跃 CPU 需求确定，而不是凭 GPU 型号设置；
- catch-all 保持 `Open`；
- 只有混部中观测到 runnable delay 后才提高 weight 或开启 preempt；
- 一次只改变一个参数。

## 5. 如何发现 vLLM 的关键线程

### 5.1 每次运行重新枚举

不要预设 frontend、engine、worker 或 NCCL 线程名。服务启动并 warmup 后执行：

```bash
UNIT=scx-p40-vllm-bench.service
MAIN=$(systemctl show "$UNIT" -p MainPID --value)

systemctl show "$UNIT" -p MainPID -p ControlGroup
pstree -alpT "$MAIN"
ps -eLo pid,ppid,tid,psr,stat,pri,ni,pcpu,comm,wchan:32 \
  --sort=pid,tid

for task in /proc/"$MAIN"/task/*; do
  tid=${task##*/}
  printf 'TID=%s comm=' "$tid"
  cat "$task/comm"
  cat "$task/schedstat"
done
```

若 vLLM 派生子进程，需要对 service cgroup 中所有 PID 重复采集，而不是只看 MainPID。
记录：

- PID/TID/PPID/TGID/comm；
- frontend、engine、worker、CUDA context 分别在哪个进程；
- CPU、affinity、context switch、迁移；
- `/proc/<pid>/task/<tid>/schedstat` 的 on-CPU、runqueue wait 和 timeslice 次数；
- `wchan`、R/S/D 状态；
- CUDA API 调用以及后续关联 kernel。

### 5.2 “调度关键线程”的三项必要证据

一个 TID 只有同时满足以下条件，才应进入高优先级候选：

1. GPU 有 waiting/running request backlog，却出现没有 kernel/memcpy 的空洞；
2. 空洞期间该 TID 已经 runnable，但 wakeup→sched-in 延迟明显；
3. 该 TID 获得 CPU 后立即完成准备或 CUDA launch，随后 GPU 空洞结束。

以下情况不能直接提权：

- TID 长时间处于 `cudaStreamSynchronize`、event synchronize、poll 或 NVIDIA ioctl；
- 同期 GPU 正在连续执行 kernel；
- TID 是 sleep 状态而不是 runnable；
- 没有请求 backlog；
- TID 获得 CPU 后只做日志、统计或非关键后处理。

同步线程唯一值得继续检查的情况是：GPU 完成后它被唤醒，但又遭遇明显
wakeup→run 延迟，而且其后续 CPU 工作阻塞下一轮 launch。此时只能证明“完成后的
runnable 区段”调度敏感，不能据此永久提权整个线程身份。

## 6. CPU↔GPU 瓶颈判定表

| 观测 | CPU 线程状态 | 更可能的原因 | SCX 优先级 |
|---|---|---|---|
| GPU 有空洞，有 backlog | feeder runnable、runqueue wait 高 | CPU 调度竞争 | 高 |
| GPU 有空洞，有 backlog | feeder 在 CPU 上长时间运行 | tokenizer、调度、采样或 Python 算法 | 中；先优化/并行 CPU 工作 |
| GPU 有空洞，有 backlog | futex/ZMQ/pipe/epoll sleep | 锁或 IPC | 中；先找唤醒者 |
| GPU 连续执行 kernel | CPU 在 CUDA sync/poll sleep | GPU compute/memory-bound | 低 |
| GPU 有空洞，无 backlog | request-rate/batching 导致正常空闲 | 到达率或请求形状 | 无 |
| GPU 空洞与 PCIe memcpy 重叠 | CPU 不一定繁忙 | H2D/D2H/PCIe | 低 |
| GPU cache 接近满、preemption 增长 | waiting 增长 | KV/显存容量 | 低 |
| 尾延迟与 steal/IRQ/softirq 同时上升 | feeder runnable 延迟上升 | VM 或中断噪声 | 中；先控制环境 |

### 6.1 GPU 在等 CPU

需要同时满足：

- vLLM 有 running/waiting 请求；
- CUDA stream 没有 kernel/memcpy；
- 空洞后的第一个 kernel 能关联到某个 CPU launch；
- launch 前该 TID 正在 CPU 上准备、等锁/IPC，或 runnable 但未获 CPU。

只有最后一种能直接证明 Linux scheduler 是主要调优对象。

### 6.2 CPU 在等 GPU

典型证据：

- 长 CUDA synchronize/event/poll API；
- 该时间段 GPU kernel 连续执行；
- CPU runqueue delay 很低；
- 同步调用返回接近相关 GPU 工作结束时间。

这时提高 waiter 优先级不会提高 GPU 利用率。

### 6.3 显存容量、显存带宽和 GPU compute

不要混淆：

- `utilization.gpu`：采样期内是否有 kernel 活动；
- `utilization.memory`：采样期内是否有显存读写，不是 GB/s；
- `memory.used`：显存容量，不是带宽。

显存/KV 容量压力的证据：

- `vllm:gpu_cache_usage_perc` 接近 1；
- `vllm:num_preemptions_total` 增长；
- waiting、重计算或 OOM 增长；
- 降低 `max-num-seqs`、上下文长度后异常消失。

P40/Pascal 不支持 DCGM profiling metric groups，Nsight Systems GPU Metrics 也要求更新
的 GPU 架构。若 kernel timeline 连续、PCIe 低、性能对 decode/KV 长度敏感而对 CPU
调度不敏感，只能表述为“与 GPU compute/显存带宽限制一致”，不能仅凭
`memory utilization=100%` 下结论。

### 6.4 PCIe

PCIe 瓶颈需要：

- `nvidia-smi dmon -s t` 显示持续 Rx/Tx；
- Nsight 中 H2D/D2H memcpy 位于关键路径且没有被 kernel 隐藏；
- 实际链路宽度和代际正常；
- 吞吐接近本机实测 PCIe 基线。

权重和 KV 已驻留 GPU、没有 offload/UVM 时，稳定 decode 通常不应长期受 PCIe 限制。

### 6.5 锁、IPC、CPU cache 和主机内存

- `offcputime`：谁在 futex、pipe、epoll、ZMQ 上阻塞；
- `offwaketime`：阻塞者和唤醒者两端栈；
- Nsight OS Runtime：pthread/futex 等待；
- `perf c2c`：CPU cacheline HITM/false sharing，不分析 GPU 显存；
- PSI、major fault、swap、`allocstall`：主机内存压力；
- `--swap-space 0` 只关闭 vLLM KV swap，不代表 OS 不会 swap。

`--disable-frontend-multiprocessing` 可作为诊断 A/B：若它消除 RPC 等待和 GPU
空洞，才支持 frontend IPC 假设。该选项改变了软件架构，结果不能与正式基准直接 pooled。

## 7. 分阶段观测方案

### 7.1 阶段 0：能力和环境探测

```bash
uname -a
nvidia-smi -i 0 -q
nvidia-smi topo -m

nsys --version
nsys status --environment

trace-cmd list -C
trace-cmd list -e | grep -E \
  'sched_ext|sched_(switch|wakeup|migrate)|irq|softirq'
perf list
cat /proc/sys/kernel/perf_event_paranoid
cat /proc/pressure/{cpu,memory,io}
```

若已安装 DCGM：

```bash
dcgmi discovery -l
dcgmi profile -l -i 0
```

P40 预期只能使用 DCGM 基础健康、温度、功耗、ECC、Xid 信息，不要把 profiling
metric group 不可用误判成安装故障。

同时保存：

- CPU governor、频率、SMT、online CPU、NUMA/LLC；
- guest `/proc/stat` steal；
- host 是否 pin/独占 vCPU；
- GPU 温度、功耗、graphics/memory clock、PCIe link；
- sched_ext state、ops、`nr_rejected`；
- 所有配置 SHA256 和完整命令。

### 7.2 阶段 1：低开销、可与正式 benchmark 同跑

当前 `run_benchmark.sh` 已为每个 case/round 单独生成
`gpu-telemetry-round-*.csv`，默认 500 ms 采样且不包含 warmup；`summary.md` 和
`gpu-summary.json` 会汇总 GPU/显存控制器利用率、显存容量、功耗、时钟、温度、
P-state，以及驱动支持时的 PCIe RX/TX。可使用 `--gpu-telemetry-ms` 调整间隔。

脚本还会生成 `cpu-telemetry-round-*.csv` 和 `cpu-summary.json`，统计全机 CPU、
最忙逻辑核、vLLM/stress-ng 进程树 CPU、run queue、PSI、steal、上下文切换和可用时
的 CPU 频率。默认同样为 500 ms，可用 `--cpu-telemetry-ms` 调整。

下面的独立命令适合脚本外诊断或交叉验证。

GPU：

```bash
mkdir -p "$RUN"
nvidia-smi dmon -i 0 -s pucvmet -d 1 -o T \
  >"$RUN/nvidia-dmon.txt" &
DMON_PID=$!

nvidia-smi pmon -i 0 -s um -d 1 -o T \
  >"$RUN/nvidia-pmon.txt" &
PMON_PID=$!
```

CPU 线程：

```bash
pidstat -t -u -r -w -p "$FRONT_PID,$ENGINE_PID" 1 \
  >"$RUN/pidstat.txt" &
PIDSTAT_PID=$!
```

vLLM metrics：

```bash
while sleep 1; do
  date +%s.%N
  curl -fsS http://127.0.0.1:8000/metrics |
    grep -E '^vllm:(num_requests_running|num_requests_waiting|num_requests_swapped|gpu_cache_usage_perc|num_preemptions_total|prompt_tokens_total|generation_tokens_total)'
done >"$RUN/vllm-metrics.txt" &
METRICS_PID=$!
```

每轮还应保存：

```bash
cat /proc/pressure/{cpu,memory,io} >"$RUN/psi-before.txt"
cat /proc/stat >"$RUN/proc-stat-before.txt"
cat /proc/interrupts >"$RUN/interrupts-before.txt"
cat /proc/softirqs >"$RUN/softirqs-before.txt"

# benchmark

cat /proc/pressure/{cpu,memory,io} >"$RUN/psi-after.txt"
cat /proc/stat >"$RUN/proc-stat-after.txt"
cat /proc/interrupts >"$RUN/interrupts-after.txt"
cat /proc/softirqs >"$RUN/softirqs-after.txt"
kill "$DMON_PID" "$PMON_PID" "$PIDSTAT_PID" "$METRICS_PID" 2>/dev/null || true
```

1 秒 NVML 采样适合发现降频、温度、功耗和慢趋势，不能用来定位亚毫秒 GPU 空洞。

### 7.3 阶段 2：Linux 调度与 off-CPU

先对一段可复现的 15～30 秒窗口采集：

```bash
sudo perf sched record -a -o "$RUN/perf-sched.data" -- sleep 30

sudo perf sched timehist \
  -i "$RUN/perf-sched.data" \
  -p "$ENGINE_PID" --state --wakeups \
  >"$RUN/perf-sched-timehist.txt"

sudo perf sched latency \
  -i "$RUN/perf-sched.data" \
  >"$RUN/perf-sched-latency.txt"
```

CPU profile：

```bash
sudo perf record -F 99 -g --call-graph fp \
  -p "$ENGINE_PID" \
  -o "$RUN/perf.data" -- sleep 30
```

BCC 工具名称和参数随发行版可能不同，先检查 `--help`。对候选进程分别运行：

```bash
sudo runqlat-bpfcc -p "$ENGINE_PID" 1 30 \
  >"$RUN/runqlat-engine.txt"

sudo offcputime-bpfcc -p "$ENGINE_PID" -m 1000 30 \
  >"$RUN/offcpu-engine.txt"

sudo offwaketime-bpfcc -p "$ENGINE_PID" 30 \
  >"$RUN/offwake-engine.txt"
```

判读重点不是“哪个线程 CPU 百分比最高”，而是：

- wakeup→run P95/P99；
- GPU 空洞前 feeder 的 runnable delay；
- 谁唤醒 feeder；
- feeder 在运行后做了什么；
- off-CPU 是等 GPU、等锁还是等 IPC。

`perf c2c` 仅在虚拟 PMU 暴露所需事件时使用；KVM guest 上常不可用：

```bash
perf c2c record -e list
```

### 7.4 阶段 3：ftrace / trace-cmd

先确认实际存在的 event，再运行短窗口：

```bash
sudo trace-cmd record -C mono_raw \
  -o "$RUN/sched.dat" \
  -e sched:sched_wakeup \
  -e sched:sched_wakeup_new \
  -e sched:sched_switch \
  -e sched:sched_migrate_task \
  -e irq:irq_handler_entry \
  -e irq:irq_handler_exit \
  -e irq:softirq_raise \
  -e irq:softirq_entry \
  -e irq:softirq_exit \
  -e sched_ext:sched_ext_dump \
  sleep 15
```

当前内核还有高频 `sched_ext:sched_ext_event`，只应在 5～10 秒窄窗口单独启用，避免
trace 本身改变结果。

`scx_layered --stats 1` 应保留：

- 每层 tasks、util、load；
- CPU allocation；
- preempt；
- fallback / affinity violation；
- `proc_ms`。

如果性能差异很小，需要关闭高频 stats 再重复正式 A/B，验证收益不是观测开销造成。

### 7.5 阶段 4：Nsight Systems，建立 CPU→CUDA→GPU 因果链

P40 需要固定一个仍支持 Pascal 的版本；建议先验证 Nsight Systems 2024.7。
P40 不能使用 GPU Metrics，但仍可采集：

- CPU TID；
- CUDA API；
- CUDA API → kernel correlation；
- stream 上的 kernel/memcpy；
- CPU context switch；
- NVTX；
- OS runtime wait。

先用低开销选项：

```bash
nsys launch -w true \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --cpuctxsw=process-tree \
  --osrt-threshold=1000 \
  env CUDA_VISIBLE_DEVICES=0 \
  python -m vllm.entrypoints.openai.api_server ...
```

服务 warmup 后在另一终端采集固定的 2～8 个请求：

```bash
nsys start -o "$RUN/p40-vllm"
# 发固定请求
nsys stop
```

具体 start/stop 选项以固定版本 `nsys ... --help` 为准。找到 GPU 空洞后，再对短窗口开启
CPU sampling。汇总：

```bash
nsys stats \
  --report cuda_gpu_trace \
  --report cuda_gpu_kern_sum \
  --report cuda_api_sum \
  "$RUN/p40-vllm.nsys-rep"
```

正式 TPS 数字不要从 profiler run 获取；profiler 只用于定位。

### 7.6 阶段 5：vLLM / PyTorch profiler

仅用于 2～8 个请求：

```bash
export VLLM_TORCH_PROFILER_DIR="$RUN/torch"
export VLLM_RPC_GET_DATA_TIMEOUT_MS=1800000
```

服务必须带这些环境变量启动，再使用当前 vLLM 0.6.1 benchmark 支持的 `--profile`。
它适合观察 PyTorch CPU op→CUDA kernel flow，不能替代 Linux 调度 trace。

vLLM 0.6.1 若实际 CLI 支持，还可在小流量诊断中使用：

```text
--otlp-traces-endpoint ...
--collect-detailed-traces model|worker|all
```

详细 trace 可能引入同步和额外开销，只用于诊断，不进入正式性能汇总。

## 8. 统一时间线

首选用一份 Nsight Systems report 原生关联 CPU TID、CUDA API 和 GPU kernel。
请求侧至少保存：

```text
request_id
CLOCK_MONOTONIC_RAW 发送时间
首 token 时间
每个 token 时间
完成时间
输入/输出 token 数
```

若需要关联 Nsight、ftrace 和客户端日志：

1. ftrace 使用 `mono_raw`；
2. 采集起止各写一个唯一 `SYNC=<run_uuid>` trace marker；
3. 同时记录 `CLOCK_REALTIME` 和 `CLOCK_MONOTONIC_RAW`；
4. 用起止两个锚点校正 offset 和 drift；
5. 不用 1 秒 `nvidia-smi` 时间戳推断亚毫秒 kernel gap。

理想关联键：

```text
request_id
  → engine iteration / batch ID
  → 本轮 request ID 集合或哈希
  → CUDA API correlation ID
  → GPU kernel / memcpy
```

如果允许小幅修改诊断版 vLLM，可在 engine iteration 周围增加 NVTX range；不要把该
诊断版的性能数字与未插桩版本直接比较。

## 9. 可证伪假设

### H1：SCX 能通过降低 feeder runqueue delay 提高 GPU feeding

- 预测：混部时因果 TID 的 wakeup→run 尾部下降，GPU 空洞和 TTFT/ITL 同时下降；
- 证伪：该 TID 主要在 CUDA sync/poll sleep，或 runqueue delay 下降但 GPU 空洞不变。

### H2：CPU 正在等 GPU

- 预测：长 CUDA 同步 API 与连续 kernel 重叠；减少 CPU 干扰或提权不改善；
- 证伪：同步期间 GPU 空闲，下一次 launch 被 CPU runnable delay 阻塞。

### H3：锁或 IPC 使 GPU 饥饿

- 预测：空洞期间 feeder 在 futex/ZMQ/pipe；offwaketime 找到稳定唤醒者；
- 证伪：线程已经 runnable，只是没有获得 CPU，或 GPU 实际一直繁忙。

### H4：KV/显存容量压力

- 预测：cache usage、preemption、waiting 同时上升；降低并发/上下文后恢复；
- 证伪：这些指标低且改变参数不影响异常。

### H5：PCIe 位于关键路径

- 预测：大量关键路径 memcpy、持续高 PCIe Tx/Rx，减少传输量后改善；
- 证伪：PCIe 低且只有初始化阶段传输。

### H6：GPU 空洞是请求形状或到达率导致的正常空闲

- 预测：空洞时 waiting/running 同时归零；提高到达率或 batch 后消失；
- 证伪：存在 backlog，仍因 CPU 线程迟迟未 launch。

### H7：VM/IRQ 噪声造成尾延迟

- 预测：尾部异常与同 CPU 上 IRQ/NET_RX/ksoftirqd 或 steal 峰值重叠；
- 证伪：异常窗口没有对应中断、softirq 或 steal 增量。

## 10. 推荐实验路线

### 10.1 先建立 workload 容量曲线

不要只跑 `request-rate=inf`。按请求形状分别测：

- prefill-heavy：长输入、短输出；
- decode-heavy：短输入、长输出；
- balanced；
- 长短请求混合；
- `max-num-seqs=1/2/4/8`；
- 约 30%、60%、80%、95% baseline 容量；
- `request-rate=inf` 只作为饱和吞吐。

`inf` 下 TTFT 大量包含排队时间，优先看 output TPS、TPOT 和稳定性；在线 SLA
实验使用低于容量的有限到达率，并看 P95/P99 TTFT、ITL、E2E 和 goodput。

### 10.2 最小 P40 A/B

无混部，确认“独占机器上是否本来就无 CPU 调度瓶颈”：

```bash
./run_benchmark.sh full \
  --cases baseline,gpu-tid \
  --rounds 10 \
  --drop-first
```

固定 CPU 混部，验证 SCX 的主要适用场景：

```bash
./run_benchmark.sh full \
  --mixed \
  --stress-cpus 8 \
  --stress-load 60 \
  --rounds 10 \
  --drop-first
```

然后用 baseline 容量曲线确定一个 60%～80% 负载的有限 request rate：

```bash
./run_benchmark.sh full \
  --cases baseline,gpu-tid \
  --request-rate <实测值> \
  --rounds 10 \
  --drop-first
```

每个 SCX run 的有效性门槛：

- kprobe 全部按预期 attach；
- 目标层 `tasks > 0` 且有 util/dispatch；
- `nr_rejected=0`；
- 请求失败为 0；
- 没有温度、功耗、时钟异常；
- 保存 steal、PSI、CPU/GPU 遥测；
- 没有严重 fallback/affinity violation；
- 相同 vLLM MainPID，case 之间没有重载模型。

### 10.3 分类实验优先于激进调参

建议比较：

1. baseline；
2. 当前 `UsedGpuTid` + `UsedGpuPid`；
3. 只使用 `UsedGpuPid` 的保守进程级配置；
4. unified cgroup v2 可用后，整棵 vLLM cgroup 配置；
5. 观测确认后的 comm/TID 诊断配置。

每个分类策略先保持相同 `Grouped` 参数，避免把“谁被分类”和“如何调度”同时改变。

### 10.4 单变量调参顺序

找到真实 runnable bottleneck 后：

1. `preempt=false` vs `true`；
2. `slice_us=4000/2000/1000`，500 µs 放在最后；
3. `cpus_range` 下限按实测 CPU 并发逐级增加；
4. `weight=100/500/2000`；
5. `idle_confined=false/true`；
6. `Grouped` vs `Confined`；
7. 最后才尝试 `exclusive`、`protected`、复杂 LLC/NUMA growth。

不要直接把当前配置和 mixed-priority 配置比较后归因于某一个字段，因为二者同时改变了
太多参数。

### 10.5 四副本比 TP=4 更适合主研究

- 四个单卡副本：更容易放大 frontend、engine、GPU submission 和 CPU 竞争；
- TP=4：混入 NCCL/PCIe collective，作为分布式对照；
- 两者必须分开记录，不能 pooled；
- 多副本应按 rank/副本建立独立 systemd service/cgroup；
- 当前 GPU NUMA 为 N/A、四卡 affinity 均为 0-23，不能凭拓扑猜 rank→NUMA 绑定；
- 正式 P99/P999 结论前应在 host pin 并独占 vCPU。

## 11. 结果判断标准

### 11.1 性能

- 正式实验至少 10 轮，建议 20 轮；
- 使用 ABBA/轮换顺序；
- 丢弃每个 case 自己的第一轮；
- pooled P99 来自原始请求样本，不计算“每轮 P99 的平均值”；
- 同时报告每轮 TPS、CV、paired difference 和置信区间；
- 如果变化与 run-to-run CV 同量级，不称为提升；
- 同时报告 alone 和 mixed，不能只挑有利场景。

### 11.2 因果

声称“SCX 改善 GPU feeding”至少需要：

1. 有 backlog 的 GPU 空洞下降；
2. 因果 TID 的 wakeup→run 尾部下降；
3. 空洞后的 CUDA launch 能关联到该 TID；
4. SLA 指标或 goodput 同方向改善；
5. GPU clock、温度、功耗、请求形状和服务实例保持可比；
6. baseline 与 SCX 的 profiler 只用于机制确认，正式数值来自低开销 run。

若只有 TPS 变化而没有上述机制证据，应表述为相关性，不应断言原因。

## 12. P40、KVM 与容器限制

- P40 是 Pascal CC 6.1、24 GiB GDDR5、PCIe 3.0 x16，无 Tensor Core；
- DCGM 基础监控支持 P40，profiling metric groups 需要更新架构；
- Nsight Systems GPU Metrics 需要更新架构；
- 新版 Nsight Systems 可能已移除 Pascal，需固定并记录已验证版本；
- guest perf/ftrace/eBPF 看不到 host 对 vCPU 的真实调度；
- 必须记录 steal；强因果尾延迟结论前应 host pin/独占 vCPU；
- 容器内 CPU scheduling trace 需要允许 `perf_event_open`，通常需要
  `CAP_PERFMON`/`CAP_SYS_ADMIN` 或调整 seccomp；
- eBPF/ftrace 需要 tracefs、BTF、PID namespace 映射和相应 capability，优先在 host
  采集；
- 容器 PID 与 NVML/host PID 可能不同，用 `/proc/<pid>/status` 的 `NSpid` 映射；
- profiler 会占用资源并扰动短 kernel，只用于定位，不用于正式分数。

## 13. `20261113-010558-full` 结果解读

这次正式结果为：

| 场景 | priority 相对 baseline TPS | baseline CV | priority CV | 平均 TPOT 变化 |
|---|---:|---:|---:|---:|
| alone | +0.22% | 0.62% | 0.38% | 32.323 → 32.326 ms |
| mixed | -0.26% | 0.28% | 0.43% | 32.358 → 32.508 ms |

结论：

1. `+0.22%` 和 `-0.26%` 都小于单轮波动，不能视为有效提升或回退。
2. baseline 从 alone 到 mixed 为 `+0.02%`，说明当前 8 个 worker、每个 60% 的
   可迁移 stress-ng 没有给 vLLM 制造可测的 CPU 竞争。24 vCPU 中理论上仍有约
   19.2 个 CPU 的容量未被 stress-ng 使用。
3. alone 的平均 TPOT 只变化 0.003 ms；mixed 反而增加约 0.46%。当前没有证据表明
   SCX 缩短了 decode 关键路径。
4. `request-rate=inf` 下平均 TTFT 约 10.6 秒，主要是人为排队；约 0.5%～0.7% 的
   TTFT 变化不能用于证明 feeder 调度改善。
5. 当前 priority 同时使用 500/1000 µs 短时间片、preempt、高 weight 和较高 CPU
   下限。在没有 CPU 竞争时这些机制无事可做，还可能增加调度开销。
6. `UsedGpuTid` 可能包含 poll/waiter，`UsedGpuPid` 又覆盖整个进程，目标层有 task
   也不能证明真正 feeder 被正确提权。

下一轮应先使用新加入的按 case/round GPU 遥测确认：

- GPU 利用率是否长期接近 100%，低利用率样本是否接近 0；
- priority 是否实际减少低利用率采样，而不仅是 TPS 随机变化；
- 是否接近功耗上限、发生时钟下降或显存容量压力；
- PCIe RX/TX 是否只在初始化阶段活跃。

同时检查 CPU 遥测：

- stress-ng 实际平均占用核数是否接近 `workers × load%`；
- 全机 CPU 是否饱和，还是只有某一个逻辑核接近 100%；
- vLLM 进程树的 CPU 核数是否随 priority 改变；
- CPU PSI、runnable tasks 和 guest steal 是否与性能回退同时出现。

若要验证 SCX 的混部价值，应逐级增加 CPU 干扰，例如
`8×60% → 12×80% → 20×80%`，直到 baseline 出现可重复的 TTFT/ITL 或 TPS
退化，再比较 SCX 是否恢复它。每一级都必须记录 steal、温度和 GPU 时钟，避免把
宿主机或降频噪声误认为调度效果。

## 14. 下一步执行清单

1. 把现有 P40 A/B 结果目录纳入仓库，至少包含 `summary.md`、`summary.csv`、
   `pooled-summary.json`、`environment.txt`、`scx_layered.log` 和原始 JSON。
2. 修正文档中“GPU-TID 近期命中”的表述；默认 expiry=0 实际为永不过期。
3. 在 benchmark 中自动解析每层 `tasks/util/preempt/fallback/affn_viol`，目标层从未命中时
   自动把该 run 标记为无效。
4. CPU/GPU 按轮遥测、PSI 和 steal 已加入；下一步增加 IRQ/softirq 细分与 vLLM
   metrics。
5. 先跑 baseline 容量曲线，再选择有限 request rate。
6. 在固定 mixed workload 下采集一次 `perf sched` + off-CPU。
7. 用短 Nsight Systems run 找到 GPU 空洞前后的真实 CUDA API TID。
8. 若 feeder 没有显著 runnable delay，停止继续提高 layer 优先级，转向 GPU、
   batching、KV、IPC 或请求形状。
9. 若 feeder 有显著 runnable delay，先做保守进程/cgroup `Grouped` 配置，再单变量调
   `preempt`、slice 和 CPU 下限。
10. 评估向当前 6.6 兼容分支移植上游 LLC draining 和空 NUMA node 修复。

## 15. 参考资料

### 本地源码与文档

- `/data/home/paulning/tk5/scx/scheds/rust/scx_layered/src/config.rs`
- `/data/home/paulning/tk5/scx/scheds/rust/scx_layered/src/main.rs`
- `/data/home/paulning/tk5/scx/scheds/rust/scx_layered/src/bpf/main.bpf.c`
- `/data/home/paulning/tk5/scx/scheds/rust/scx_layered/src/layer_core_growth.rs`
- `/data/home/paulning/tk5/scx/scheds/rust/scx_layered/README.md`
- [`p40_vllm_offline_bringup.md`](./p40_vllm_offline_bringup.md)
- [`p40_vllm_scheduler_plan.md`](./p40_vllm_scheduler_plan.md)
- [`scx_layered_vllm_bench/README.md`](./scx_layered_vllm_bench/README.md)

### 上游

- [当前 `scx_layered` config schema](https://github.com/sched-ext/scx/blob/2da8ddc6996620d09caae6bdd51f29bb87d81382/scheds/rust/scx_layered/src/config.rs)
- [当前 `scx_layered` matcher 实现](https://github.com/sched-ext/scx/blob/2da8ddc6996620d09caae6bdd51f29bb87d81382/scheds/rust/scx_layered/src/bpf/main.bpf.c)
- [Linux sched_ext 文档](https://docs.kernel.org/scheduler/sched-ext.html)
- [Linux ftrace](https://docs.kernel.org/trace/ftrace.html)
- [Linux event tracing](https://docs.kernel.org/trace/events.html)
- [Linux PSI](https://www.kernel.org/doc/html/latest/accounting/psi.html)
- [perf sched](https://man7.org/linux/man-pages/man1/perf-sched.1.html)
- [perf timechart](https://man7.org/linux/man-pages/man1/perf-timechart.1.html)
- [perf c2c](https://www.man7.org/linux/man-pages/man1/perf-c2c.1.html)
- [BCC 工具集](https://github.com/iovisor/bcc)
- [vLLM 0.6.1 AsyncLLMEngine](https://docs.vllm.ai/en/v0.6.1/dev/engine/async_llm_engine.html)
- [vLLM 0.6.1 Metrics](https://docs.vllm.ai/en/v0.6.1/serving/metrics.html)
- [vLLM 0.6.1 Profiling](https://docs.vllm.ai/en/v0.6.1/dev/profiling/profiling_index.html)
- [PyTorch CUDA 异步语义](https://docs.pytorch.org/docs/main/notes/cuda.html)
- [torch.profiler](https://docs.pytorch.org/docs/main/profiler.html)
- [NVIDIA `nvidia-smi`](https://docs.nvidia.com/deploy/nvidia-smi/)
- [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/)
- [Nsight Systems 2024.7 文档](https://archive.docs.nvidia.com/nsight-systems/2024.7/UserGuide/index.html)
- [DCGM profiling 支持范围](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)
- [Tesla P40 数据表](https://www.nvidia.com/content/pdf/tesla/184427-Tesla-P40-Datasheet-NV-Final-Letter-Web.pdf)
