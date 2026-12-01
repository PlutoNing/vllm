# P40 vLLM 的 uprobe + sched_ext 观测与最小验证方案

> 目标环境：Tesla P40 ×4、24 vCPU KVM guest、Linux 6.6.119 + sched_ext、
> NVIDIA proprietary 575.64.05、PyTorch 2.4.0+cu121、vLLM 0.6.1.post1、
> 本地 `scx_layered` commit `d790ba716f2e8cf50a05ae728ab7c3fcf7524110`。
>
> 本文只设计观测手段和最小机制实验，不提供一个大而全的自动化脚本。所有 profiler、
> PMU 和 BPF能力都应先在目标 P40机器探测，再决定后续实现。
>
> CUDA提交与完成通知的底层背景见
> `docs/notes/p40_cuda_submission_and_feeder_threads.md`。

## 0. 先给结论

1. 如果整机24个vCPU基本空闲，vLLM相关 runnable TID远少于可用CPU，而且每个关键
   TID的runqueue delay接近零，那么：
   - 提高整个vLLM cgroup权重不会有收益是正常结果；
   - 更精确地识别feeder再提高优先级，大概率仍然没有收益；
   - 短时间片和抢占甚至可能增加调度开销。
2. 精准动态分类仍可能有收益的例外是：
   - vLLM线程被限制在较窄affinity/cpuset/layer-owned CPU中；
   - TP rank之间短时同时争抢CPU；
   - VM存在steal time；
   - GPU completion后关键TID已runnable但未及时sched-in；
   - 锁、IPC、IRQ/helper唤醒链造成局部竞争；
   - 整棵cgroup提权后，vLLM内部非关键线程仍与关键线程同权竞争。
3. 普通uprobe不能按Python方法名直接挂
   `add_request()`、`prepare_model_input()`、`execute_model()`：
   这些是CPython解释执行的bytecode，不是ELF native symbol。
4. 要观测Python阶段，优先选择：
   - NVTX range：用于Nsight时间线；
   - 显式USDT/native marker：用于BPF事件和sched_ext hint；
   - Python自带function-entry USDT仅在解释器编译了DTrace probes时可用，而且全函数
     入口开销过大，不适合作为第一版。
5. 要识别CUDA feeder，先在`libcuda.so`挂：
   - `cuLaunchKernel`；
   - `cuGraphLaunch`；
   - 必要时H2D/D2H async copy与synchronize API。
6. “在launch时才发现已经晚了”只对第一次成立。vLLM GPU Worker TID通常长期稳定；
   第一次launch识别后，可以把该TID持续放在高优先级layer，影响后续数千次iteration。
7. 若确实要在vLLM阶段开始前分类，应添加显式native marker或USDT。marker触发时该
   TID已经在CPU上，因此hint主要影响：
   - 本阶段中途被抢占后的重新入队；
   - CUDA wait完成后的再次唤醒；
   - 后续iteration；
   而不能让“已经开始执行marker的当前TID”更早获得这一次CPU。
8. 第一版应基于`scx_layered`，不是`scx_lavd`：
   - `scx_layered`已有`HintEquals`和`--task-hint-map`；
   - layer策略、权重、slice和preempt均可控；
   - 能把“分类是否正确”和“策略是否有效”分开验证；
   - LAVD会自动推断latency criticality，难以隔离显式hint的因果效果。
9. 最低时延的hint通道是：
   ```text
   uprobe/USDT BPF program
   → 直接更新 scx_layered 共享的 task-storage map
   → scx_layered 在该task下次 select_cpu/enqueue 时读取hint并切layer
   ```
   不需要修改Linux内核，也不需要事件先绕到用户态daemon。
10. P40的“GPU各子部件利用率”能力有限：
    - `nvidia-smi/NVML`只能提供低频粗粒度SM/memory-active、容量、功耗、时钟、PCIe；
    - DCGM profiling metrics不支持Pascal；
    - 新版Nsight Compute不支持Pascal；
    - CUDA 12.1的legacy CUPTI Event/Metric API和`nvprof`仍是P40细粒度counter候选；
    - 这些counter采集会扰动执行，应与正式调度A/B分开运行。

## 1. “整棵vLLM提权无收益”意味着什么

调度策略只有在多个runnable task争用有限CPU时才能改变执行顺序。

如果某个100ms窗口中：

```text
available CPUs = 24
runnable vLLM threads ≈ 4～8
background runnable threads ≈ 0
每个关键TID run_delay ≈ 0
```

那么高权重、短slice和preempt没有工作可做：

- task唤醒后本来就能找到idle CPU；
- 没有低优先级task需要抢占；
- weight不参与无竞争场景；
- slice不会让单独运行的task更快；
- GPU kernel执行时间不受Linux CPU scheduler影响。

本地`scx_layered`的layer `weight`也不等同于给某个TID设置CFS nice权重；它主要参与
用户态layer CPU资源分配。没有跨layer CPU竞争时，把weight从500调到10000不会让
一条已独占idle CPU的指令流执行得更快。

### 1.1 不能只用“线程总数 < CPU数”下结论

仍需排除：

- task affinity只允许2～4个CPU；
- `scx_layered`的`cpus_range`或Confined/Grouped owned CPUs比24小；
- 四个TP rank集中在同一LLC/NUMA节点；
- IRQ、softirq、KVM steal占用了这些CPU；
- task短时间成批唤醒，形成亚毫秒runqueue burst；
- Worker在spin wait中占CPU；
- frontend、Engine和Worker实际不在同一cgroup/layer；
- host hypervisor没有及时调度guest vCPU。

所以正确判断依据是每TID的run-delay时间序列，而不是静态线程数。
“run delay非零”本身也不够；只有它与GPU空洞对齐，并且量级足以解释该空洞时，
才值得优化。几十纳秒/少量微秒累计不能解释毫秒级GPU瓶颈，反之亦然。

调度优化的理论收益上限受可消除GPU空洞约束。例如单次iteration为20ms，其中只有
0.2ms是“feeder runnable但未运行”导致的空洞，即使完全消除也只有约1%的上限。

### 1.2 动态精确分类的价值不一定体现为更高TPS

即使“整棵vLLM高优先级”与“仅关键TID高优先级”TPS相同，后者仍可能：

- 减少对同机其他服务的影响；
- 降低vLLM非关键helper占用；
- 用更少保留CPU达到相同TTFT/ITL；
- 改善TP rank对称性；
- 降低尾延迟而不改变平均吞吐。

正式评价应同时看：

- throughput/goodput；
- TTFT、ITL P50/P95/P99；
- feeder run-delay P50/P95/P99/max；
- GPU idle gap；
- background workload throughput；
- steal、IRQ、迁移和context switch。

## 2. 先建立统一事件时间线

建议所有自建BPF事件统一使用：

```c
bpf_ktime_get_ns()
```

输出最小事件格式：

```text
ts_ns
pid
tid
event_type
phase_or_api
arg0
arg1
```

建议事件类型：

```text
VLLM_REQ_RECEIVE
VLLM_ADD_REQUEST
VLLM_SCHEDULE_BEGIN / END
VLLM_PREPARE_INPUT_BEGIN / END
VLLM_EXEC_MODEL_BEGIN / END
CUDA_LAUNCH_KERNEL
CUDA_GRAPH_LAUNCH
CUDA_MEMCPY_H2D / D2H
CUDA_SYNC_BEGIN / END
SCX_HINT_SET / CLEAR
SCHED_WAKEUP
SCHED_SWITCH_IN / OUT
```

离线按以下方式分100ms桶：

```text
bucket_id = ts_ns / 100_000_000
```

每个`(bucket_id, tid)`聚合：

- CPU runtime delta；
- runqueue delay sum/max/count；
- 被调度次数；
- CUDA launch/graph launch次数；
- 各vLLM phase次数和持续时间；
- hint状态；
- 对应GPU kernel/memcpy busy时间。

### 2.1 不同工具的时钟不能直接假定完全一致

- BPF sched/uprobe/USDT事件：`bpf_ktime_get_ns()`；
- `/proc/.../schedstat`：累计纳秒计数，由采样器加自己的monotonic时间；
- CUPTI/Nsight：CUPTI timestamp域；
- `nvidia-smi`：工具自己的低频采样时间。

优先选择同一个Nsight Systems report完成CUDA/NVTX/CPU context-switch关联。
若必须合并BPF与CUPTI：

- 在同一TID上同时触发一个USDT事件和一个NVTX marker；
- 保存两侧时间戳；
- 用该配对marker估算offset；
- 不要直接用wall-clock字符串做亚毫秒关联。

## 3. P40目标机的第一轮能力探测

先执行以下命令并保存完整输出。

### 3.1 基础环境

```bash
uname -a
cat /proc/cmdline
nproc
lscpu -e=CPU,NODE,SOCKET,CORE,ONLINE
cat /proc/pressure/{cpu,memory,io}
cat /proc/stat | grep -E '^(cpu |procs_running|procs_blocked)'

cat /sys/kernel/sched_ext/state
cat /sys/kernel/sched_ext/root/ops 2>/dev/null || true
cat /proc/sys/kernel/sched_schedstats

perf --version
bpftrace --version
bpftool version
mount | grep -E 'bpf|cgroup'
```

如果`sched_schedstats=0`且内核启用了`CONFIG_SCHEDSTATS`，诊断run可临时启用：

```bash
sudo sysctl kernel.sched_schedstats=1
```

它有额外调度统计开销；baseline和实验case必须保持相同设置。

### 3.2 GPU、driver和慢速遥测能力

```bash
nvidia-smi -L
nvidia-smi topo -m
nvidia-smi -q

nvidia-smi \
  --query-gpu=index,name,pci.bus_id,driver_version,pstate,\
utilization.gpu,utilization.memory,memory.used,memory.total,\
power.draw,clocks.current.sm,clocks.current.memory,\
pcie.link.gen.current,pcie.link.width.current,pcie.rx_util,pcie.tx_util \
  --format=csv

nvidia-smi dmon --help
nvidia-smi pmon --help

timeout 6 nvidia-smi dmon -i 0 -s pucvmet -d 1
timeout 6 nvidia-smi pmon -i 0 -s um -d 1
```

这里：

- `utilization.gpu`/`dmon sm`表示采样窗口内至少有kernel在执行的时间比例，不是
  “30个SM中有多少个工作”，也不是occupancy；少量SM持续工作也可能显示100%；
- `utilization.memory`/`dmon mem`表示采样窗口内全局显存发生读写的时间比例，
  不是GB/s或峰值带宽百分比；
- `memory.used`是容量，不是带宽；
- NVML利用率底层采样窗口依产品而异，约1秒到1/6秒；`dmon -d 1`只是查询/输出周期；
- PCIe RX/TX反映GPU视角最近约20ms的窗口，秒级`dmon`可能漏掉burst；
- `dmon`不适合直接填充100ms因果桶；
- `pmon`可给每进程SM/memory活动和FB容量，但没有每进程PCIe/copy-engine利用率；
- P40显卡没有Tensor Core，不需要观察Tensor Core利用率。

可选的200ms查询用于观察慢趋势，不等于200ms精确积分窗口：

```bash
nvidia-smi \
  --query-gpu=timestamp,pstate,utilization.gpu,utilization.memory,\
memory.total,memory.used,memory.free,clocks.current.sm,\
clocks.current.memory,power.draw,power.limit,\
pcie.link.gen.current,pcie.link.width.current,pcie.rx_util,pcie.tx_util \
  --format=csv \
  -lms 200
```

### 3.3 profiler和counter能力

```bash
command -v nsys || true
command -v nvprof || true
command -v ncu || true
command -v dcgmi || true

nsys --version 2>/dev/null || true
nsys status -e 2>/dev/null || true
nsys profile --gpu-metrics-device=help 2>/dev/null || true

nvprof --version 2>/dev/null || true
nvprof --devices 0 --query-metrics 2>/dev/null || true
nvprof --devices 0 --query-events 2>/dev/null || true

ncu --version 2>/dev/null || true

dcgmi discovery --list 2>/dev/null || dcgmi discovery -l 2>/dev/null || true
dcgmi dmon --list 2>/dev/null || true
dcgmi profile --list --entity-id gpu:0 2>/dev/null ||
  dcgmi profile -l -i 0 2>/dev/null || true

grep -E 'RmProfilingAdminOnly|RestrictProfiling' \
  /proc/driver/nvidia/params 2>/dev/null || true
```

预期边界：

- DCGM DCP/`DCGM_FI_PROF_*`仅支持Volta+，P40通常列不出profiling metric group；
- Nsight Compute从2020.1起移除了Pascal支持，CUDA 12.1自带的新版`ncu`也不能恢复；
- Nsight Systems 2025.4起移除了Pascal/Volta支持，应优先使用CUDA 12.1同代
  Nsight Systems 2023.1.2或不晚于2025.3的版本；
- Nsight Systems的CUDA API/kernel timeline与GPU Metrics Sampling是两种能力，
  P40可使用前者，但GPU Metrics硬件周期采样要求更新架构，P40不支持；
- CUDA 12.1仍包含`nvprof`，其legacy profiler支持Pascal；
- CUDA 12.1 CUPTI Activity/Callback和legacy Event/Metric API支持Pascal，
  Range/Profiling API不支持Pascal。

错误含义要区分：

- `command not found`：工具没安装；
- `Unsupported GPU`/DCGM `NOT_SUPPORTED`：架构边界；
- `ERR_NVGPUCTRPERM`：性能counter权限不足，可用root做一次短run确认；
- timeline正常但metric失败：还可能是CUDA Graph、counter冲突或metric不存在。

### 3.4 CUPTI文件

PyTorch 2.4.0+cu121标准依赖通常包含
`nvidia-cuda-cupti-cu12==12.1.105`，先检查：

```bash
python -m pip show nvidia-cuda-cupti-cu12 || true
python - <<'PY'
from pathlib import Path
import site

for root in map(Path, site.getsitepackages()):
    for path in root.rglob("libcupti.so*"):
        print(path)
PY
```

Python wheel可能只有runtime library，没有headers、sample和`nvprof/nsys`可执行文件。

## 4. 先数清进程、线程与CPU约束

默认OpenAI server + frontend multiprocessing + TP=4通常至少有：

```text
API server process
Engine RPC + rank0 process
rank1 worker process
rank2 worker process
rank3 worker process
```

每个进程还有ZMQ、ResultHandler、WorkerMonitor、CUDA、NCCL、multiprocessing Queue
等helper TID。不要假设只有7～8个OS线程。

### 4.1 基础枚举

```bash
ps -eLo pid,ppid,tgid,tid,psr,stat,pri,ni,pcpu,comm,wchan:32 \
  --sort=pid,tid

pstree -alp <API_OR_ENGINE_PID>

for pid in <API_PID> <ENGINE_PID> <WORKER_PIDS...>; do
  echo "===== PID $pid ====="
  grep -E '^(Name|Pid|PPid|Threads|Cpus_allowed_list|Mems_allowed_list):' \
    /proc/"$pid"/status
  for task in /proc/"$pid"/task/*; do
    tid=${task##*/}
    printf 'tid=%s comm=' "$tid"
    cat "$task/comm"
    printf '  affinity='
    taskset -pc "$tid" 2>/dev/null
  done
done
```

如果由systemd启动：

```bash
systemctl show <vllm-unit> -p MainPID,ControlGroup,AllowedCPUs,AllowedMemoryNodes
systemd-cgls --no-pager "$(systemctl show <vllm-unit> -p ControlGroup --value)"
```

必须确认API、Engine和所有rank worker是否都在预期cgroup/layer中。

## 5. 每TID run delay

### 5.1 `/proc/.../schedstat`

每个TID的：

```bash
cat /proc/<PID>/task/<TID>/schedstat
```

三个累计字段分别是：

```text
CPU runtime ns
runnable但在runqueue等待的时间 ns
被调度运行次数
```

必须计算相邻采样差值，不能直接比较累计值。

最小快照命令：

```bash
for pid in <API_PID> <ENGINE_PID> <WORKER_PIDS...>; do
  for task in /proc/"$pid"/task/*; do
    tid=${task##*/}
    read runtime delay slices <"$task/schedstat"
    comm=$(cat "$task/comm")
    printf '%s,%s,%s,%s,%s,%s\n' \
      "$pid" "$tid" "$comm" "$runtime" "$delay" "$slices"
  done
done
```

100ms桶采集器后续只需要：

1. 每100ms用`CLOCK_MONOTONIC_RAW`或`time.monotonic_ns()`打时间戳；
2. 读取目标进程全部task的`schedstat`；
3. 对runtime/delay/slices做delta；
4. 保存CSV；
5. 不做在线复杂聚合。

这比第一版直接写复杂BPF runqlat程序更容易验证正确性，代价是无法得到桶内单次
run-delay分布，只能得到sum和schedule count。

100ms轮询器应绑定到未用于Worker实验的housekeeping CPU，并记录自身CPU开销；
采集器与vLLM争用同一批CPU会污染待测run delay。

### 5.2 `perf sched`

对15～30秒稳定窗口：

```bash
sudo perf sched record -a -o perf-sched.data -- sleep 20

sudo perf sched timehist \
  -i perf-sched.data \
  --state --wakeups \
  >perf-sched-timehist.txt

sudo perf sched latency \
  -i perf-sched.data \
  >perf-sched-latency.txt
```

它适合离线确认：

- 哪个TID被谁唤醒；
- wakeup→run时间；
- involuntary preemption；
- CPU迁移；
- 任务是sleep还是runnable。

### 5.3 100ms内单次delay分布

如果`schedstat delta`证明某些100ms桶存在明显delay，再实现一个小型CO-RE/BPF
collector，监听：

```text
sched_wakeup
sched_wakeup_new
sched_switch
```

逻辑：

- wakeup时记录目标TID进入runqueue的时间；
- `sched_switch`中`prev_state == TASK_RUNNING`时记录被抢占task重新排队时间；
- next task sched-in时计算`now - queued_at`；
- ringbuf只输出目标cgroup/TID的delay event；
- 用户态按100ms聚合sum/max/count/histogram。

不要用每100ms在bpftrace中打印全机map作为正式数据采集器；打印和map遍历本身可能
产生明显扰动。bpftrace只适合先验证事件逻辑。

## 6. CUDA launch时间线

先定位真实`libcuda.so`：

```bash
LIBCUDA="$(ldconfig -p |
  awk '/libcuda\.so\.1 .*x86-64/ {print $NF; exit}')"
LIBCUDA="$(readlink -f "$LIBCUDA")"
echo "$LIBCUDA"

nm -D "$LIBCUDA" |
  grep -E ' (cuLaunchKernel|cuGraphLaunch|cuMemcpy.*Async|cu.*Synchronize)'
```

短时间只计数：

```bash
sudo bpftrace -e "
uprobe:$LIBCUDA:cuLaunchKernel
{
  @[pid, tid, comm, \"kernel\"] = count();
}
uprobe:$LIBCUDA:cuGraphLaunch
{
  @[pid, tid, comm, \"graph\"] = count();
}
interval:s:5
{
  print(@);
  clear(@);
}"
```

这能快速回答：

- 哪些PID/TID调用CUDA Driver API；
- rank0 feeder是否是Engine进程的executor thread；
- rank1～3是否由worker主TID提交；
- steady decode主要是普通kernel launch还是graph launch。

限制：

- API caller不一定是最后写USERD `GPPut`的内部driver TID；
- uprobe每次命中都有trap开销；
- cuBLAS/NCCL/Graph可能使用其他Driver API；
- 只能用于发现，不应带着它做最终TPS比较。

更可靠的真值是Nsight Systems/CUPTI：

```bash
nsys profile \
  --trace=cuda,nvtx,osrt \
  --cpuctxsw=process-tree \
  --sample=none \
  -o p40-vllm-timeline \
  <vllm server command>
```

必须先确认`nsys --version`仍支持Pascal，并验证子进程是否全部被trace。
Nsight/CUPTI会注入collector和helper线程；该run用于建立因果真值，不与无profiler的
正式TPS/TTFT结果直接合并。

## 7. vLLM Python阶段如何观测

### 7.1 普通uprobe为什么挂不到Python方法

uprobe需要ELF中的native symbol或已知指令offset。下面这些函数是Python bytecode：

```text
AsyncLLMEngine.engine_step
LLMEngine.add_request
Scheduler.schedule
Worker.execute_model
ModelRunner.prepare_model_input
```

因此不能写：

```text
uprobe:vllm:prepare_model_input
```

### 7.2 第一选择：NVTX，只做观测

在关键Python函数入口/出口增加：

```python
torch.cuda.nvtx.range_push("vllm.prepare_input")
try:
    ...
finally:
    torch.cuda.nvtx.range_pop()
```

优点：

- Nsight Systems直接显示；
- 能与CUDA API、kernel、memcpy放在同一report；
- 适合先确定关键阶段。

缺点：

- Linux scheduler不能直接读取NVTX并改变layer；
- 仍需要USDT/native marker或其他hint通道。

在frontend/API进程加NVTX时要确认不会意外初始化CUDA context；也可以直接使用
独立NVTX Python/C API，而不是为了打marker触发`torch.cuda`初始化。

### 7.3 Python内建USDT先探测再决定

```bash
readelf -n "$(readlink -f "$(command -v python)")" |
  grep -A8 -B2 -i stapsdt

sudo bpftrace -l \
  "usdt:$(readlink -f "$(command -v python)"):python:*"
```

如果存在`python:function__entry/function__return`，理论上可按filename/function name
过滤，但它会经过大量Python函数调用，开销和过滤复杂度都较高，不建议作为第一版
在线hint。

### 7.4 推荐：显式native marker/USDT

最小marker库只需要导出：

```c
__attribute__((noinline, visibility("default")))
void vllm_phase_enter(unsigned long phase, unsigned long correlation) {}

__attribute__((noinline, visibility("default")))
void vllm_phase_exit(unsigned long phase, unsigned long correlation) {}
```

Python通过一个很薄的C extension或`ctypes`调用。建议阶段：

```text
1 request receive（只观测）
2 add request（只观测）
3 scheduler（只观测）
4 prepare input（候选hint）
5 execute model（候选hint）
```

HTTP请求通常是同一Uvicorn/uvloop TID上的多个asyncio Task；给每个request打marker
不会产生“一请求一TID”。该marker用于测量请求进入和排队，不应直接解释成GPU feeder。

uprobe程序读取第一个参数，写ringbuf事件，并可同时更新scx hint。
第二个参数可放递增iteration/batch ID或request ID的稳定哈希；不要让BPF热路径解析
Python字符串。

第一版只给`execute model enter/exit`加marker，避免一开始修改太多函数。

在0.6.1源码中建议的具体锚点：

- `vllm/worker/worker_base.py::LocalOrDistributedWorkerBase.execute_model`
  入口：覆盖rank0 executor thread和rank1～3 worker主线程；
- 同函数`inputs = self.prepare_input(...)`前后：`PREPARE_INPUT`；
- 同函数`self.model_runner.execute_model(...)`前后：`EXEC_MODEL`；
- `vllm/engine/llm_engine.py::LLMEngine.step`的`scheduler.schedule()`前后：
  `SCHEDULE`；
- `vllm/engine/async_llm_engine.py::RequestTracker.add_request`：
  `ADD_REQUEST`，仅观测。

真正用于critical hint的第一版只选择Worker `EXEC_MODEL`，其余先只输出事件。

## 8. 为什么先用scx_layered

### 8.1 `scx_layered`

当前本地版本已经提供：

- `HintEquals` matcher，值范围0～1024；
- `--task-hint-map <bpffs path>`；
- BPF task-local storage保存每TID hint；
- hint值到layer ID的快速映射；
- 每次`select_cpu`和必要的`enqueue`路径检查hint变化；
- `Grouped/Open/Confined`、weight、slice、preempt等明确策略。

适合回答：

```text
这个TID是否被正确分类？
分类后是否减少了run delay？
减少run delay是否减少GPU空洞？
```

### 8.2 `scx_lavd`

LAVD根据行为推断latency criticality并设置virtual deadline，适合通用交互式工作负载，
但当前没有与`scx_layered HintEquals`等价的现成外部phase-hint接口。

若第一版直接修改LAVD：

- 自动推断和显式hint效果混在一起；
- 难以解释收益来自LAVD还是uprobe；
- 需要修改更多scheduler hot path。

因此建议：

```text
机制验证：EEVDF → stock scx_layered → hinted scx_layered
后续泛化：再比较scx_lavd
```

## 9. scx_layered现有hint通道

启动时：

```text
scx_layered
  --task-hint-map /sys/fs/bpf/scx_layered_vllm_hints
  f:<config.json>
```

会创建/复用并pin：

```c
BPF_MAP_TYPE_TASK_STORAGE scx_layered_task_hint_map
```

value ABI：

```c
struct task_hint {
    __u64 hint;
    __u64 reserved[3];
};
```

用户态程序打开pinned map时，task-storage map的key不是数字PID，而是目标task的
pidfd。

### 9.1 Linux 6.6的重要限制

`PIDFD_THREAD`到Linux 6.9才加入。目标6.6内核若没有单独backport：

- 用户态daemon只能用pidfd稳定更新thread-group leader；
- 不能通过`pidfd_open(tid, PIDFD_THREAD)`更新rank0 executor等非leader TID；
- 把数值TID直接作为task-storage key是错误的。

因此用户态路径：

```text
uprobe event
→ ringbuf
→ user daemon
→ pidfd
→ task hint map
```

在当前内核上不能覆盖所有vLLM线程。

可以先检查headers和实际syscall：

```bash
grep -R 'PIDFD_THREAD' /usr/include/linux /usr/include/sys 2>/dev/null || true
```

headers存在也不能证明目标kernel实现了该flag，仍需小程序调用验证。

### 9.2 最佳路径：uprobe BPF直接更新当前task storage

外部BPF object加载时：

1. 先启动scx_layered，让它创建并pin hint map；
2. `bpf_obj_get()`打开scx_layered pinned hint map；
3. `bpf_map__reuse_fd()`让uprobe程序复用同一个map；
4. uprobe在目标TID上下文执行；
5. `bpf_get_current_task_btf()`取得当前task；
6. `bpf_task_storage_get(..., BPF_LOCAL_STORAGE_GET_F_CREATE)`创建/取得hint；
7. 直接设置`hint->hint = 42`；
8. 同时向ringbuf写`SCX_HINT_SET`事件。

这条路径：

- 不需要修改Linux内核；
- 不需要用户态daemon参与实时决策；
- 不依赖`PIDFD_THREAD`；
- 能覆盖非leader TID；
- hint在uprobe返回前已写入map。

scx_layered会在该task下次`select_cpu`或相应`enqueue`路径看到hint变化并切layer。
uprobe程序应自己输出ringbuf事件；直接修改已存在的task-storage value不一定经过
`bpf_map_update_elem()`，因此不能只依赖外部“map update”观察器记录每次phase变化。

核心BPF逻辑示意：

```c
struct task_hint *hint;
struct task_struct *task = bpf_get_current_task_btf();

hint = bpf_task_storage_get(&scx_layered_task_hint_map,
                            task,
                            NULL,
                            BPF_LOCAL_STORAGE_GET_F_CREATE);
if (hint)
    hint->hint = 42;

emit_event(bpf_ktime_get_ns(), bpf_get_current_pid_tgid(),
           EVENT_CUDA_LAUNCH, 42);
```

真正实现还需让libbpf loader在load前用`bpf_map__reuse_fd()`复用pinned map，并确保
map type、key/value BTF和`struct task_hint` ABI完全一致。
调度器重启时应核对pinned map ID是否仍被复用；若map被删除或schema变化，uprobe
program与scheduler会观察不同map，hint将静默失效。

这条路径没有可移植的固定时延数字。uprobe trap、BPF执行和task-storage更新一般应以
微秒量级机制看待，但真正生效时间还取决于task何时再次进入scheduler hook。应记录：

```text
uprobe ts
hint写入ts
task下一次enqueue/select_cpu ts
task下一次sched-in ts
```

再用目标机分布给出P50/P95/P99，不能用一个理论常数代替。

### 9.3 一个容易忽略的时序限制

uprobe触发时，当前TID已经在CPU上运行。

因此：

```text
marker/launch uprobe触发
→ 写hint
→ 当前task继续运行
```

hint不会让它“更早开始已经开始的这段代码”。它在以下时刻生效：

- task在阶段中被抢占后重新入队；
- task阻塞后再次被唤醒；
- 下一个iteration；
- scheduler下一次调用`select_cpu/enqueue`。

本地scx_layered还会在`dispatch`检查当前running task的hint是否与layer不一致；
若stale则不再续slice，促使它在当前slice边界重新入队并切层。因此：

- 睡眠task：通常在下一次wakeup/select_cpu路径内生效；
- 已在runqueue：在相应enqueue/select路径生效；
- 正在运行：通常最迟到当前slice边界，而不是等待固定的周期refresh；
- 若使用`SystemCpuUtilBelow/DsqInsertBelow`门控，则还会受约100ms用户态更新周期和
  EWMA门控影响，第一版不要启用这些条件。

`switch_to_layer()`当前没有对跨layer vtime做严格比例换算，源码也提示高频动态切层
仍需重新审视。因此不要一开始在每个Python小函数入口/出口频繁切层；优先做sticky
feeder识别，或只围绕整个`EXEC_MODEL`阶段切一次。

这也是为什么“第一次`cuLaunchKernel`才发现TID”仍然有价值：Worker TID稳定，
后续iteration都会受益。

### 9.4 清除hint

若动态phase结束后需要回普通layer，不能简单删除task-storage后就假定立即退出
高优先级layer。删除后scx_layered可能没有新的hint→layer映射来触发切换。

更稳妥的配置是：

```text
hint 42 → critical layer
hint 0  → normal-hinted layer
```

phase exit时设置`hint=0`，使下次调度hook明确切回普通layer。

如果第一版只做“发现稳定feeder并永久提权”，则不需要clear；task退出时task storage
自动释放。

### 9.5 用户态daemon路径的用途

用户态ringbuf→map路径仍适合：

- 记录和显示事件；
- 秒级策略；
- 处理process leader；
- 离线发现后写静态配置；
- scheduler控制面，而非每iteration实时hint。

其时延包含：

```text
BPF ringbuf publish
→ daemon poll wakeup
→ daemon sched-in
→ pidfd/map syscall
→ task下一次scheduler hook
```

空闲时可能是几十微秒量级，混部和尾部可能达到数百微秒或更高；不能预设固定值，
必须用同一monotonic时间线实测。对`prepare_input`这类亚毫秒阶段通常太慢。

如果必须采用“ringbuf事件→用户态daemon→按数值TID写hint”，又不能升级/回合
`PIDFD_THREAD`，可以给scx_layered新增一个普通`BPF_MAP_TYPE_HASH/LRU_HASH`
（key=`u32 tid`）作为外部hint源。这样只需修改并重编scx_layered BPF/loader，
不需要修改Linux内核；但这是第二阶段方案，第一版优先复用现有task-storage map并在
uprobe BPF中直接写当前task。

### 9.6 `CmdJoin` fallback

当前scx_layered还支持通过`pthread_setname_np()`发送二进制join/leave命令：

- 不需要pidfd；
- 对非leader线程有效；
- `task_rename` tracepoint会设置`refresh_layer`；
- 下一次调度hook重新匹配`CmdJoin` layer。

它适合先验证“这个TID进入critical layer后是否有效”，但需要应用主动调用，
并增加一次线程改名syscall；不属于纯uprobe方案。

## 10. 最小uprobe + scx_layered demo

### 10.1 Demo A：不改vLLM，先识别CUDA feeder

目标：

- 证明uprobe能识别每个rank的launch TID；
- 把这些TID写入hint 42；
- 证明scx_layered layer中出现对应task；
- 不追求性能提升。

步骤：

1. 启动带`--task-hint-map`的scx_layered；
2. 加载复用pinned task-storage map的uprobe BPF object；
3. attach到`cuGraphLaunch`和必要的`cuLaunchKernel`；
4. 第一次命中时给当前task设置`hint=42`；
5. ringbuf输出`ts/pid/tid/api/hint`；
6. 运行短vLLM workload；
7. 5～10秒后detach uprobe，保留task hint；
8. 查看scx_layered stats和TID schedstat。

这条路径第一次发现偏晚，但后续decode iteration会命中高优先级layer。

### 10.2 Demo B：显式vLLM phase marker

Demo A成功后再做：

1. 在`Worker.execute_model()`或`ModelRunner.execute_model()`最外层增加
   `phase_enter(EXEC_MODEL)`；
2. `finally`中调用`phase_exit(EXEC_MODEL)`；
3. entry uprobe设置hint 42；
4. exit uprobe设置hint 0；
5. 同时输出phase event；
6. 与CUDA launch和sched event按timestamp关联。

第一版不要同时给receive/add/schedule/prepare/execute五个阶段全部加hint：

- receive/add发生在API/Engine TID；
- 它们不一定是GPU feeder；
- 过多动态layer切换会掩盖机制。

可以给所有阶段打trace marker，但只让`EXEC_MODEL`控制hint。

### 10.3 Demo C：加入受控CPU竞争

空闲机器上验证完机制后，增加固定混部：

```bash
systemd-run --unit=p40-scx-noise \
  stress-ng \
  --cpu 20 \
  --cpu-load 70 \
  --cpu-method all \
  --timeout 120s
```

实际worker数和load应从低到高扫描，保证：

- baseline出现可重复run delay/GPU gap；
- 不触发主机swap/内存压力；
- steal、温度、功耗和GPU时钟稳定；
- noise workload本身有单独cgroup。

如果全机加压仍难以得到稳定run delay，可做一个纯机制实验：把vLLM Worker与noise
共同限制在同一组4～8个CPU，把API/系统维护任务留在其他CPU。这样能稳定制造
feeder竞争，但会改变NUMA/affinity，结果只能证明hint机制有效，不能代表生产收益。
具体CPU集合必须在查看`lscpu`和现有affinity后选择。

比较：

```text
1. default EEVDF + no noise
2. stock scx_layered + no noise
3. hinted scx_layered + no noise
4. default EEVDF + fixed noise
5. stock scx_layered + fixed noise
6. broad vLLM cgroup priority + fixed noise
7. precise feeder hint + fixed noise
```

若无noise的case均无差异，而有noise时hint降低run delay并减少GPU gap，说明机制有效，
但收益依赖CPU竞争；不能宣传为空闲机器上的普遍加速。

### 10.4 Scheduler配置原则

第一版critical layer建议保守：

- `HintEquals: 42`作为唯一matcher；
- `Grouped`；
- `slice_us`从1000～2000开始，不从500开始；
- `preempt=true`；
- weight为普通层的4～10倍，而不是100倍；
- 不先启用`idle_confined`；
- 不先限制到过窄CPU集合；
- TP=4时四个rank使用同一策略。

注意当前配置校验要求`HintEquals`不能和`CgroupPrefix`等matcher放在同一个AND block；
任何能写hint map的task都可能进入critical layer。实验时应限制bpffs map权限，不要把
world-writable hint通道直接用于生产。

本地`scx_layered`启动后会主动把pinned task-hint map `chmod 0666`。受控实验可在
所有writer加载后改成`0600`，长期方案则应修改loader权限策略或增加可信writer约束；
仅靠layer JSON不能把`HintEquals`再与cgroup条件做AND。

只用于机制验证的示意配置：

```json
[
  {
    "name": "vllm_critical",
    "matches": [[{"HintEquals": 42}]],
    "kind": {
      "Grouped": {
        "util_range": [0.05, 0.50],
        "cpus_range": [1, 6],
        "idle_confined": false,
        "min_exec_us": 50,
        "slice_us": 1500,
        "preempt": true,
        "preempt_first": true,
        "prev_over_idle_core": true,
        "weight": 800,
        "growth_algo": "Sticky",
        "xllc_mig_min_us": 100.0,
        "llcs": [0, 1],
        "perf": 0
      }
    }
  },
  {
    "name": "hint_normal",
    "matches": [[{"HintEquals": 0}]],
    "kind": {
      "Open": {
        "min_exec_us": 200,
        "slice_us": 4000,
        "weight": 100,
        "growth_algo": "Sticky",
        "xllc_mig_min_us": 500.0,
        "llcs": [0, 1],
        "perf": 0
      }
    }
  },
  {
    "name": "normal",
    "matches": [[]],
    "kind": {
      "Open": {
        "min_exec_us": 200,
        "slice_us": 4000,
        "weight": 100,
        "growth_algo": "Sticky",
        "xllc_mig_min_us": 500.0,
        "llcs": [0, 1],
        "perf": 0
      }
    }
  }
]
```

`cpus_range`、LLC编号和weight只是当前24-vCPU/2-vNUMA环境的起点，不是推荐生产值。

启动形式：

```bash
sudo mountpoint -q /sys/fs/bpf ||
  sudo mount -t bpf bpf /sys/fs/bpf

sudo "$SCX_BIN" \
  --stats 1 \
  --task-hint-map /sys/fs/bpf/scx_layered_vllm_hints \
  "f:/path/to/hint-demo.json"
```

确认map：

```bash
sudo bpftool map show pinned /sys/fs/bpf/scx_layered_vllm_hints
```

## 11. 100ms对齐后的判读

### 11.1 支持“CPU feeder调度瓶颈”

同一100ms桶内：

```text
vLLM waiting/running > 0
GPU timeline存在无kernel/memcpy空洞
关键TID有CUDA launch或EXEC_MODEL phase
关键TID在空洞前已runnable
关键TID run_delay明显
TID sched-in后很快出现CUDA launch
hint case降低run_delay
GPU gap、ITL或TTFT同步下降
```

### 11.2 不支持

以下任一情况都不支持继续强调动态提权：

- run_delay接近0；
- GPU kernel timeline连续；
- TID正在CPU上长时间做Python/tokenizer工作；
- TID在spin wait；
- TID在等NCCL、futex、ZMQ或pipe；
- GPU gap来自H2D/D2H/PCIe；
- P40已受SM计算或显存带宽限制；
- guest steal与延迟同步上升；
- 只有`nvidia-smi utilization.gpu=100%`，没有更细timeline证据。

## 12. P40 GPU子部件观测策略

### 12.1 与正式调度A/B同跑

低开销、可长期保留：

- `nvidia-smi dmon/pmon`：1秒慢趋势；
- NVML：容量、功耗、时钟、P-state、温度、PCIe；
- Nsight Systems短窗口：CUDA API、kernel、memcpy、stream、NVTX；
- vLLM metrics：waiting/running、KV cache使用率、preemption、token吞吐。

100ms桶中的“GPU是否忙”优先由CUDA kernel/memcpy timeline计算，不用
`nvidia-smi`插值。

### 12.2 单独的P40 counter诊断run

CUDA 12.1的`nvprof`或CUPTI legacy Event/Metric API可尝试：

- SM efficiency/active；
- achieved occupancy；
- IPC/issued instructions；
- DRAM read/write throughput或utilization；
- L2 read/write throughput；
- global load/store throughput；
- copy/PCIe activity。

判读：

- `sm_efficiency`是每kernel SM active类指标，不等于occupancy；
- `achieved_occupancy`是resident warp比例，warp等待显存时仍可能保持较高occupancy；
- `dram_read/write_throughput`才可与P40约346～347 GB/s峰值做量级比较；
- `dram_utilization`是离散等级，不是百分比；
- memcpy timeline可估算窗口内copy busy fraction，但不能严格称为物理copy-engine
  utilization。

先以实际查询结果为准：

```bash
nvprof --devices 0 --query-metrics
nvprof --devices 0 --query-events
```

再选择少量指标。指标采集可能需要多pass、重放或序列化kernel，不能与正式
TPS/TTFT数据合并。

Pascal legacy CUPTI Event/Metric API对CUDA Graph kernel node存在限制。若counter
采集失败，可另做一次`--enforce-eager`诊断run来识别计算/显存瓶颈；该run改变了
vLLM执行路径，不能和默认CUDA Graph性能case直接比较。

### 12.3 不应使用

- DCGM `DCGM_FI_PROF_*`：Pascal不支持；
- 新版Nsight Compute：已移除Pascal；
- 新版Nsight Systems ≥2025.4：已移除Pascal/Volta；
- 把NVML memory utilization当成GB/s；
- 把显存`memory.used`当成带宽饱和；
- 把单一`utilization.gpu=100%`当成SM全部满载。

## 13. 推荐实施顺序

1. 执行第3节能力探测命令，确认工具版本。
2. 枚举完整进程树/TID/affinity/cgroup。
3. 开启相同的schedstats设置，采集每TID 100ms schedstat delta。
4. 用短时`cuLaunchKernel/cuGraphLaunch` uprobe识别真实feeder。
5. 用支持Pascal的Nsight Systems采一段CUDA/NVTX/CPU timeline。
6. 无CPU noise先确认run-delay是否确实接近零。
7. 若接近零，不期待动态hint在空闲机上提升TPS。
8. 实现Demo A：launch uprobe直接写scx task-hint map。
9. 加受控CPU noise，证明hint→layer→run-delay→GPU gap的因果链。
10. 机制成立后再增加vLLM native phase marker，做Demo B。
11. 最后才讨论是否修改scx_layered hot path或迁移到其他scheduler。

## 14. 需要目标机回传的第一批输出

请先执行并回传：

```bash
uname -a
cat /proc/cmdline
nproc
cat /proc/sys/kernel/sched_schedstats
cat /sys/kernel/sched_ext/state
cat /sys/kernel/sched_ext/root/ops 2>/dev/null || true

nvidia-smi -L
nvidia-smi topo -m
nvidia-smi \
  --query-gpu=index,name,pci.bus_id,driver_version,pstate,\
utilization.gpu,utilization.memory,memory.used,memory.total,\
power.draw,clocks.current.sm,clocks.current.memory,\
pcie.link.gen.current,pcie.link.width.current,pcie.rx_util,pcie.tx_util \
  --format=csv

command -v nsys nvprof ncu dcgmi bpftrace bpftool perf || true
nsys --version 2>/dev/null || true
nsys status -e 2>/dev/null || true
nsys profile --gpu-metrics-device=help 2>/dev/null || true
nvprof --version 2>/dev/null || true
dcgmi profile --list --entity-id gpu:0 2>/dev/null ||
  dcgmi profile -l -i 0 2>/dev/null || true

grep -E 'RmProfilingAdminOnly|RestrictProfiling' \
  /proc/driver/nvidia/params 2>/dev/null || true
grep -R 'PIDFD_THREAD' /usr/include/linux /usr/include/sys 2>/dev/null || true

perf --version
bpftrace --version
bpftool version
mount | grep -E 'bpf|cgroup'
```

启动一次目标vLLM服务后，再回传：

```bash
ps -eLo pid,ppid,tgid,tid,psr,stat,pri,ni,pcpu,comm,wchan:32 \
  --sort=pid,tid

pstree -alp <API_OR_ENGINE_PID>
```

有了这些信息后，再决定：

- 使用哪个Nsight Systems版本；
- 是否能直接使用`nvprof`/CUPTI legacy counters；
- 100ms collector用schedstat轮询还是BPF；
- hint writer走直接BPF task-storage还是先用`CmdJoin`；
- Demo先做单卡还是直接TP=4。

## 15. 相关源码和文档

本地：

- `vllm/engine/async_llm_engine.py`
- `vllm/engine/llm_engine.py`
- `vllm/core/scheduler.py`
- `vllm/worker/worker_base.py`
- `vllm/worker/model_runner.py`
- `vllm/executor/multiproc_gpu_executor.py`
- `/data/home/paulning/tk5/scx/scheds/rust/scx_layered/src/main.rs`
- `/data/home/paulning/tk5/scx/scheds/rust/scx_layered/src/bpf/main.bpf.c`
- `/data/home/paulning/tk5/scx/scheds/rust/scx_layered/examples/cmdjoin.c`
- `/data/home/paulning/tk5/scx/tools/scx_characterize/src/record.rs`

上游：

- Linux scheduler stats:
  <https://docs.kernel.org/scheduler/sched-stats.html>
- BPF task storage:
  <https://docs.ebpf.io/linux/map-type/BPF_MAP_TYPE_TASK_STORAGE/>
- `pidfd_open(2)`:
  <https://man7.org/linux/man-pages/man2/pidfd_open.2.html>
- CUPTI 12.1:
  <https://developer.nvidia.com/cupti-ctk12_1>
- CUDA 12.1 legacy profiler guide:
  <https://docs.nvidia.com/cuda/archive/12.1.0/profiler-users-guide/index.html>
- NVIDIA-SMI:
  <https://docs.nvidia.com/deploy/nvidia-smi/>
- NVML device queries:
  <https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html>
- Nsight Systems release notes:
  <https://docs.nvidia.com/nsight-systems/ReleaseNotes/index.html>
- Nsight Compute GPU support:
  <https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/gpu-support.html>
- DCGM profiling:
  <https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html>

