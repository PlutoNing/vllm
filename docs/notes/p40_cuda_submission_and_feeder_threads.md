# P40 上 vLLM 的 CUDA 提交、完成通知与 feeder/waiter 识别

> 适用基线：vLLM `0.6.1.post1`、PyTorch `2.4.0+cu121`、Tesla P40
> （Pascal，CC 6.1）、NVIDIA proprietary driver `575.64.05`、Linux。
>
> 本文讨论的是机制与可观测性，不假定闭源的 Pascal RM 内部实现与较新
> NVIDIA Open GPU Kernel Modules 完全相同。凡是只能从较新开源驱动、公开硬件
> 文档或论文类推到 P40 的地方，都会明确标为“待实机验证”。

## 0. 先给结论

1. 这套环境的 CUDA Runtime 是 **12.1，不是 12.9**。`nvidia-smi` 显示的
   `CUDA Version 12.9` 只是 575 driver 支持的最高 CUDA driver API 版本。
   实际调用链包含 PyTorch wheel 携带的 CUDA 12.1 runtime/cuBLAS/NCCL，以及
   575 提供的 `libcuda.so` 和内核模块。
2. 稳态 CUDA 提交很可能主要发生在用户态：CUDA 用户态驱动写 pushbuffer、
   GPFIFO 和 USERD。对 P40/Pascal，575 同版本公开源码的强证据是直接写每通道
   USERD `GPPut` 完成 kickoff；不能套用 Volta+ 的独立 BAR0 doorbell。
   初始化、内存管理、channel/context 创建和异常处理仍然需要 ioctl/mmap 等内核路径。
3. GPFIFO、pushbuffer、USERD **不应一律称为 host RAM**。它们是驱动管理并同时
   建立 CPU/GPU 映射的对象，具体可以位于 system memory 或 video memory，
   取决于 GPU 代际和驱动策略。
4. USERD 不是 RAMFC 的普通别名。USERD 保存用户态可更新的 live channel
   控制信息；RAMFC/RAMIN 保存受保护的 channel context。运行中的最新
   `GP_PUT` 通常在 USERD/PBDMA live state，context switch 时才与 RAMFC
   保存状态交互。
5. P40 上首选观测点应是每通道 USERD `GPPut`（公开 C06F 结构中约为
   `USERD+0x8c`），而不是较新架构的 global BAR doorbell。USERD具体位于 sysmem
   还是显存会决定该 CPU store走普通内存还是 BAR1 aperture；需要实机确认。
6. GPU 完成通知通常依靠 GPU-visible semaphore/notifier。它是“完成状态”，
   不是中断本身。CPU 可以轮询该状态，也可以让 GPU 在更新状态后产生
   non-stall interrupt，由驱动唤醒 OS waitqueue。
7. PyTorch 默认 CUDA context 通常使用 `cudaDeviceScheduleAuto`。同步等待很可能
   spin 或 yield，而不是睡眠。因此“GPU 完成后提高被唤醒线程优先级”只在实测
   证明线程确实睡眠、被唤醒并发生 wakeup→run 延迟时成立。
8. vLLM 0.6.1 的单步 decode 中，同一个 GPU Worker 执行 TID 可以先连续提交
   CUDA 工作，随后在 sampler 的 GPU→CPU Python 化处成为 waiter。永久把
   一个 TID 标记为 feeder 或 waiter 都过于简单。
9. 当前 `nvidia_open`、`nvidia_mmap`、`nvidia_poll` kprobe 不能可靠识别 feeder。
   `nvidia_poll` 更可能捕获等待 GPU/驱动事件的线程；open/mmap 大多是初始化事件。
10. 最可靠的诊断真值来源是 CUPTI/Nsight Systems。若最终需要把信号送给
    sched_ext，优先考虑 CUDA Driver API uprobe 或一次性 CUPTI 注入识别，
    而不是先逆向 P40 USERD mapping。
11. 硬件 watchpoint 截获 USERD `GPPut` 在技术上可行；但每次写都会触发
    `#DB` 并进入内核，只适合短时间诊断，不适合直接作为性能基准中的在线分类器。
    A40/Volta+ 论文截获独立 BAR doorbell 的方案只能借鉴方法，目标地址不能照搬。

## 1. 版本边界：为什么不是 CUDA 12.9

当前栈应理解为：

```text
vLLM 0.6.1.post1
  → PyTorch 2.4.0
  → libcudart/cuBLAS/NCCL from cu121 wheel
  → libcuda.so from NVIDIA driver 575.64.05
  → proprietary nvidia.ko / nvidia_uvm.ko
  → Tesla P40
```

其中：

- CUDA Runtime、cuBLAS 等应用库来自 PyTorch 的 cu121 依赖；
- `libcuda.so` 和 CUDA Driver API 来自 575 driver；
- `nvidia-smi` 的 12.9 不表示安装或运行了 CUDA Runtime 12.9；
- 底层 command encoding 和 channel 管理由 575 用户态驱动主导；
- CUDA 12.1 runtime 通过 driver 的向后兼容能力运行在 575 上。

因此后文提到“CUDA 用户态驱动”时，主要指 575 的 `libcuda.so` 及其内部组件，
而不是 vLLM 仓库中的代码。

另外，内核符号名 `nvidia_open` 只是 NVIDIA 字符设备的 file-open handler，
名字中的 `open` 不是“开源驱动”的意思。P40 实际使用的仍是 proprietary
kernel module flavor。

## 2. 一次 vLLM decode iteration 实际做什么

对一个普通 decoder-only 请求，未启用 chunked prefill 时：

```text
一次 prefill forward
  → 计算全部 prompt token
  → 生成第 1 个输出 token

之后每次 decode forward
  → 输入上一轮生成的 1 个 token
  → 从 GPU KV Cache 读取历史 K/V
  → 生成 1 个新 token 的 K/V 并写回 GPU KV Cache
  → 采样下一个 token
```

如果 `max_tokens=N` 且没有提前 EOS，通常是：

```text
1 次 prefill + (N - 1) 次 decode model forward
```

连续批处理会把许多请求的当前 iteration 合成一个 batch，但自回归依赖没有消失：
请求的下一个 decode token 依赖本轮采样结果。
若启用 chunked prefill，长 prompt还会先拆成多个 prefill iteration；若提前生成
EOS/stop token，则 decode轮数相应减少。

0.6.1 已有 multi-step scheduling和 speculative decoding等减少“每 token回到完整
Scheduler”的机制，但基线默认 `num_scheduler_steps=1`。只有显式启用并确认 P40
路径支持后，才可能在一次 scheduler decision内连续推进多个 decode step；不能把
这种可选优化当成当前默认行为。

### 2.1 每轮不是重新把模型和全部 KV Cache 传入 GPU

稳态下常驻显存：

- 模型权重；
- KV Cache；
- CUDA Graph 静态缓冲区；
- 大部分模型工作区。

每轮 CPU→GPU 的主要内容是：

- 当前 token ID；
- position；
- slot mapping/block table 的变化；
- sampling metadata；
- 少量控制信息。

`vllm/utils.py::async_tensor_h2d()` 会先创建可选 pinned CPU Tensor，再使用
`to(..., non_blocking=True)` 发起异步 H2D。

正常 decode 不会把已有 KV Cache 从 host 搬回 GPU。历史 K/V 由 attention kernel
直接从 GPU KV Cache 读取，新 token 的 K/V 也由 GPU kernel 直接写入。

只有以下情况才有大块 KV 搬运或复制：

- scheduler 决定 swap in/out；
- copy-on-write/fork 引发 block copy；
- CPU offload 或其他显式缓存层；
- UVM page fault/迁移；
- 多 GPU 通信。

本项目基线若使用 `--swap-space 0`，正常情况下没有 KV Cache 的 CPU↔GPU swap。
KV 越长，主要增加的是 GPU attention 的显存读取和计算时间，不是 H2D 时间。

### 2.2 vLLM、PyTorch 和 CUDA 的职责

vLLM 决定：

- 本轮有哪些请求；
- 每个请求处理多少 token；
- KV block 分配和映射；
- attention backend；
- 是否使用 CUDA Graph；
- sampling 配置。

PyTorch/ATen、cuBLAS、xFormers 和 vLLM custom ops 负责把这些操作转换成具体
CUDA API 调用。

`vllm/worker/model_runner.py::execute_model()` 中：

1. `model_executable(...)` 调用模型 forward；
2. PyTorch dispatcher 选择 ATen/cuBLAS/xFormers/custom CUDA kernel；
3. kernel launch 对 host 通常异步；
4. `compute_logits()` 和 `sample()` 继续向同一 stream 排队；
5. sampler 把结果 Python 化时发生 GPU→CPU 可见性同步。

`Sampler` 的单步路径中有 `.cpu()`、`.tolist()` 等操作。这些操作需要 sampled
token/logprob 对 CPU 可见，因此会成为 iteration 末端的重要同步边界。

0.6.1 的 async output processing 可以在当前 iteration中回调处理上一轮输出，
减少 detokenize/stop-check 等 CPU后处理造成的串行空洞；它并没有消除当前单步
sampler为了得到下一个 token而发生的 GPU→CPU可见性边界。

### 2.3 CUDA Graph 改变 feeder 的外观

vLLM 0.6.1 对 decode 的模型主体可以使用 CUDA Graph：

```text
输入缓冲区增量 copy
→ graph.replay()
→ 一次 graph launch 触发已捕获的许多 kernel
→ graph 外继续 logits/sampling 等操作
```

因此：

- 不能只统计 `cuLaunchKernel`；
- 还必须观察 `cuGraphLaunch`/`cudaGraphLaunch`；
- USERD `GPPut` commit次数不等于 kernel数量；
- 一个低频 graph-launch TID 可能比高频普通 kernel-launch TID 更关键。

## 3. CPU 与 GPU 如何共同访问命令和状态内存

不要把“CPU 地址”和“GPU 地址”理解成共享同一套页表。

对一块 system memory：

```text
CPU userspace VA
  → CPU process page table
  → host physical page

GPU VA
  → GPU MMU/page table
  → system-memory aperture / IOVA
  → 可选 IOMMU translation
  → 同一个 host physical page
```

GPU 最终通过 PCIe DMA 读取或写入 host RAM。

当前机器是 KVM guest；若 P40通过 VFIO/passthrough暴露，实际还可能多一层：

```text
guest userspace VA → guest physical
→ EPT/NPT → host physical

GPU DMA IOVA
→ guest vIOMMU（若启用）
→ host IOMMU/VFIO mapping
→ host physical
```

具体是否启用 vIOMMU、是否 identity-map以及 BAR如何映射，应以目标机
`lspci -vv`、IOMMU group、启动参数和 hypervisor配置为准。guest内 sched_ext无法
观察或修复 host侧的 vCPU调度和 IOMMU服务延迟。

对一块 video memory：

```text
GPU VA
  → GPU MMU
  → VRAM physical address
```

CPU 若需要访问，通常要经过 BAR aperture 或驱动建立的特殊映射，而不是普通
host RAM 页表路径。

对 Volta+ 独立 doorbell MMIO（用于架构对照，不是 P40 首选模型）：

```text
CPU userspace VA
  → CPU page table 中的 device/PFN mapping
  → PCIe BAR address
  → CPU store 变成 PCIe Memory Write TLP
  → GPU doorbell register
```

doorbell 地址不是普通 RAM；写入值不一定可读回，也不保证保留。

### 3.1 Pushbuffer

Pushbuffer 保存 GPU method/command stream。它描述：

- kernel/compute launch；
- DMA copy；
- semaphore；
- event/timestamp；
- engine 状态和参数。

它保存的是命令、descriptor和GPU virtual address等控制信息，不是把权重矩阵内容
复制进 command stream。GEMM命令引用已经位于显存中的输入、权重和输出地址。

Pushbuffer 段由 GPU virtual address 标识。它可以来自 CPU/GPU 均能访问的映射，
但不能在没有实机证据时断言 P40 575 永远把它放在 host RAM。

GPFIFO和pushbuffer是两个逻辑上独立的内存对象，不是同一个 ring：GPFIFO entry
只是指向某段pushbuffer；多个entry可以依次引用同一pushbuffer分配中的不同片段。

### 3.2 GPFIFO

GPFIFO 是每个 channel 的环形描述符队列。每个 entry 主要指出：

- pushbuffer 段的 GPU VA；
- pushbuffer 长度；
- 控制位。

用户态驱动作为 producer 推进 `GP_PUT`；GPU/PBDMA 作为 consumer 推进
`GP_GET`。

575源码能证明 NVIDIA UVM内部 channel在 Pascal上要求 GPFIFO位于 sysmem；这不能
直接推广成“闭源 CUDA用户 channel的所有 GPFIFO都在 host RAM”。private
`libcuda.so` 的具体分配策略仍应通过实机 mapping/command-stream观测确认。

重要区别：

- `GP_GET` 表示 front-end 已消费 GPFIFO entry；
- 它不一定表示该 entry 引发的 compute kernel 已执行完成；
- 因此 `GP_GET == GP_PUT` 不能替代 CUDA event/fence 语义。

### 3.3 USERD

USERD 是 channel 的 user-accessible control area。公开资料显示它用于暴露
GPFIFO producer/consumer 等 live 状态。

概念关系是：

```text
用户态驱动更新 USERD.GP_PUT
→ GPU front-end/PBDMA 读取最新 producer state
→ GPU 消费 GPFIFO
```

USERD 不是“直接写 RAMFC”：

- RAMFC/RAMIN 保存受保护的 channel context；
- PBDMA 运行时有 live registers；
- USERD 提供用户态可更新/读取的窗口；
- context switch 时 RAMFC 与 live state 保存/恢复；
- 某些配置下 GPU 会把 `GP_GET` 写回 USERD。

所以对“是不是相当于修改 RAMFC 的 GP_PUT”最准确的回答是：**语义上是在更新同一
channel的逻辑 GP_PUT，物理上不是 CPU直接改 RAMFC那一项**。CPU写 RAMUSERD
`GP_PUT`，PBDMA随后同步/装载这个值；RAMFC中的 saved copy在 channel运行期间
可以是旧值。

USERD 的具体物理放置可能是 system memory 或 video memory，取决于架构和驱动。

公开的同代/相邻代 FIFO资料与 Pascal社区逆向实现显示，GP102 风格 RAMUSERD
通常是每 channel 512 字节，`GP_GET`/`GP_PUT` 位于约 `0x88`/`0x8c` 偏移；
用户态先写 GPFIFO entry，再写 USERD `GP_PUT`。575 同版本的
`uvm_maxwell_host.c` 提交路径直接写 `*gpPut`；独立 work-submission
offset/token mapping 只在 `isDeviceVoltaPlus()` 分支创建。因此这些偏移是 P40
最强的公开观测依据，但 private CUDA channel 的实际 USERD CPU VA仍需实机定位。

### 3.4 P40 kickoff 与 Volta+ doorbell

P40/Pascal 当前最可信的提交模型是：

```text
写 pushbuffer
→ 写 GPFIFO entry
→ memory fence，确保前面的普通/WC 写可见
→ 更新 USERD.GP_PUT
→ Pascal Host/PBDMA观察并消费新的 GP_PUT，通过dma。
```

这里的 USERD `GP_PUT` store 本身就是需要观测的 kickoff。某些材料会把这种
“推进 producer pointer”宽泛地叫作 ring doorbell，但它不等于 Volta+ 的独立
BAR0 work-submit doorbell。

较新的 Volta+ 路径则是：

```text
更新 USERD.GP_PUT
→ 向 BAR0/global doorbell 写 work-submit token
→ GPU按 token定位 channel/runlist
```

独立 doorbell通常是 posted MMIO write，比 MMIO read和完整 syscall轻，但仍有
ordering fence和 PCIe事务。A40论文监视的正是这条 Volta+ 路径；不能把其 BAR0
offset或 shadow-doorbell实现直接套到 P40。

P40 USERD具体驻留决定 `GP_PUT` store的数据路径：

- USERD在 coherent sysmem：CPU普通 store，GPU通过其映射观察；
- USERD在显存：CPU通常经 BAR1 aperture写入；
- 无论哪种，都应先找到每个 channel 的 USERD CPU VA，再监视 `+0x8c`。

575的 UVM channel代码在有本地显存的 pre-Volta设备上默认把 `gpPut`/USERD放在
vidmem并映射给 CPU，这提示 P40可能走 BAR1；但它仍不是 private CUDA channel分配
策略的直接证明。cpu通过mmio的pcie的bar访问。

## 4. 稳态提交为何可能完全绕过 syscall

内核驱动仍然负责：

- 打开设备；
- 创建 context/channel；
- 分配、pin 和映射内存；
- 建立 GPU page table；
- mmap USERD；在 Volta+ 上还可能 mmap 独立 doorbell；内核驱动把 USERD 内存以及允许用户态访问的 doorbell MMIO 页面，映射到 CUDA 进程的 CPU 虚拟地址空间。
- 中断、错误、fault 和资源管理。

完成这些初始化后，用户态驱动已经拥有必要映射。稳态提交可以只包含：

```text
普通内存写
→ write-combining memory flush/barrier
→ P40：更新 USERD.GP_PUT
→ Volta+：还可能写独立 MMIO doorbell
```

这条路径不必进入 ioctl/syscall，所以：

- kprobe `nvidia_ioctl` 看不到每个 kernel；
- kprobe `nvidia_mmap` 只看到映射建立；
- `nvidia_open` 只适合识别 CUDA 进程；
- 内核不能仅靠传统 syscall trace 得知谁刚提交了 kernel。

同时不能假定一条 CUDA API 对应一次 USERD `GP_PUT` commit：

- 用户态驱动可以聚合多个 method；
- 一个 GPFIFO entry 可以引用包含多条命令的 pushbuffer；
- CUDA Graph 一次 replay 可以触发许多 kernel；
- queue 压力、flush 策略和 CUDA 版本会改变提交粒度。

可以在模型 warm-up完成后，用短窗口验证稳态是否仍有内核 slow path：

```bash
strace -ff -ttt \
  -e trace=ioctl,mmap,mprotect,poll,ppoll,futex,sched_yield \
  -p <WORKER_PID>
```

稳态没有 NVIDIA ioctl只能支持“该 workload此时主要用户态提交”，不能证明 CUDA ABI
保证所有 launch永远零 syscall；lazy JIT、资源分配、UVM fault、锁竞争、profiling和
错误恢复都可能重新进入内核。

## 5. GPU 完成：semaphore、notifier、interrupt 与 host wait

“计算结果回到 CPU”包含两个独立问题：

1. **ready/completion：** CPU如何知道 stream中的相关工作已经完成；
2. **payload transfer：** sampled token、logprob或其他输出如何从 device memory
   复制到 host memory。

semaphore/event解决第一项；`cudaMemcpyDtoH[Async]`、PyTorch `.cpu()`/`.tolist()`
等路径解决第二项。GPU不会把完整 hidden states和KV Cache都返回给 Engine；
普通文本生成每轮真正需要回到 CPU的通常只是很小的 sampled-token和可选 logprob。
若使用异步 D2H，CPU仍必须在读取 payload前等待对应 stream/event完成。

### 5.1 Fence 不是一种传输方式

本文中的 fence 泛指“完成点/顺序条件”。NVIDIA 常见底层原语是 GPU-visible
memory semaphore：

```text
前面的 GPU 命令
→ semaphore release command
→ GPU 向目标地址写入 payload
→ 观察者发现 payload == expected
```

目标地址可以是 GPU 和 CPU 共同映射的 pinned/coherent system-memory page，
也可能是其他 GPU-visible memory，具体由等待者和驱动实现决定。

当目标是 host-observable system memory 时，路径大致是：

```text
GPU store/DMA
→ PCIe Memory Write
→ host physical page
→ CPU 通过自己的 VA 读取完成值
```

这不是“反方向 doorbell”：

- P40 kickoff主要是 CPU 写 USERD `GP_PUT`；Volta+ 另有 CPU写设备 MMIO
  doorbell的路径；
- completion semaphore 通常是 GPU 写一块内存；
- interrupt 是可选的通知机制；
- semaphore payload 才是用于确认完成和处理竞态的状态。

一次小的 PCIe write 确实有代价，但 payload 很小。驱动会通过批处理、progress
tracker 和只在需要 host 可见时插入 completion 来摊薄成本，而不是每个 GPU
instruction 都中断 CPU。

### 5.2 Spin/poll 路径

CPU 可以反复读取 completion value：

```text
while value != expected:
    spin 或 sched_yield
```

此时：

- 不需要 GPU IRQ 来唤醒业务线程；
- 等待线程可能一直是 runnable；
- 它可能消耗一个 CPU；
- 给它更高优先级可能增加干扰，而不是降低延迟。

在严重 CPU竞争下，保证 spin waiter不被长时间抢占，理论上可以缩短它观察到
completion的延迟；代价是它会持续占用 CPU并可能饿死 Scheduler、RPC或其他 rank。
这种场景更适合比较“为每个 Worker预留/绑定一个 CPU”与“全局提高优先级”，不能只看
该 TID自身延迟。

CUDA context schedule flags决定 host wait 策略：

- `cudaDeviceScheduleSpin`：主动轮询；
- `cudaDeviceScheduleYield`：轮询期间让出 CPU；
- `cudaDeviceScheduleBlockingSync`：在同步原语上睡眠；
- `cudaDeviceScheduleAuto`：按 context 数和 CPU 数等条件选择。

PyTorch 通常使用默认 Auto，不应假定它自动选择 blocking sync。

本项目的 TP=4 multiprocessing 路径通常是每个 Worker 进程持有一个主要 CUDA
context，而 VM 有 24 个 vCPU；按 CUDA 文档的 `C <= P` Auto heuristic，等待路径
更可能选择 active spin 而不是 blocking sleep。不过逻辑 CPU可见性、容器/cgroup和
driver实现都可能影响结果。`cudaGetDeviceFlags()` 只能确认配置仍是 Auto；实际选择
spin、yield还是block，还要结合 CPU profile、线程状态和 off-CPU trace实测。

### 5.3 Blocking synchronization 路径

一种典型实现是：

```text
用户态驱动创建/复用 CUDA event、notifier 和 OS event
→ 在 stream 中排入 semaphore release/progress tracker
→ 必要时排入 non-stall interrupt method
→ 调用线程或 CUDA event helper 注册 poll/waitqueue
→ 线程睡眠

GPU 执行到完成点
→ 写 semaphore/notifier payload
→ 产生 MSI/MSI-X/non-stall interrupt
→ nvidia ISR/bottom half/RM 处理 channel event
→ 驱动 post event
→ wake_up_interruptible(waitqueue)
→ poll/event helper 或应用 waiter 变为 runnable
→ 用户态驱动重新检查 semaphore/notifier
→ CUDA synchronize 返回
```

中断不必携带一个简单的“job N 已完成”消息。实际通常是：

- interrupt pending bits/engine/channel 通知；
- 驱动中的 context/event object bookkeeping；
- notifier/semaphore payload；
- 用户态再次检查完成条件。

IRQ 可以合并；也不要求每个 kernel 一个中断。

对 proprietary 575，还要允许另一层间接关系：

```text
GPU IRQ
→ 内核唤醒 CUDA event helper
→ helper 再通过 futex/condition variable 唤醒应用线程
```

因此 kprobe `nvidia_poll` 命中的 TID 可能是 helper，而不是最终推进下一轮 vLLM
iteration 的 Worker TID。

还要区分中断延迟和任务调度延迟：

- hard IRQ handler不是普通 userspace task，不能靠提高 Worker weight直接加速；
- threaded IRQ、driver kthread和bottom-half若存在，有各自 affinity/调度属性；
- sched_ext最直接影响的是 event最终唤醒后，目标 userspace TID何时 sched-in；
- 应分别记录 IRQ到达→`sched_wakeup` 和 `sched_wakeup`→userspace运行两段时间。

### 5.4 不要把 CUDA completion 等同于 Linux `dma_fence`

Linux `struct dma_fence` 主要服务于 dma-buf/DRM 等跨驱动同步。P40 proprietary
CUDA compute channel不经过 Linux DRM scheduler，也没有把每个 CUDA kernel
completion导出为公共 `dma_fence`。

因此：

- `dma_fence:*` tracepoint通常看不到普通 CUDA kernel完成；
- `nvidia-drm.ko` 的显示、dma-buf或外部 semaphore interop可能使用 fence；
- 即使捕获到 fence，也不能自动归因于 vLLM compute stream；
- 本文所说 CUDA fence/completion主要指驱动内部 semaphore/event语义。

## 6. vLLM 0.6.1 中 feeder 和 waiter 为什么可能是同一 TID

在单个 GPU Worker iteration 内：

```text
CPU 准备 input metadata
→ 发起异步 H2D
→ 连续调用 PyTorch/CUDA 算子
→ 产生 kernel/memcpy/NCCL/graph launch
→ 继续执行 logits 和 sampling
→ 读取 sampled token/logprob 到 CPU
→ 同步等待 GPU 完成
→ 返回 Engine
```

前半段，这个 TID 是 feeder；后半段，它可能变成 waiter。

因此更精确的分类对象应该是：

- “最近处于 CUDA submit critical section 的 TID”；
- “当前阻塞在 CUDA completion 的 TID”；
- “GPU 完成后已 runnable、但尚未 sched-in 的 TID”。

而不是：

- “本进程生命周期里曾调用过 NVIDIA driver 的 TID”。

### 6.1 新版 vLLM 是否仍存在这种现象

基本的自回归依赖仍然存在，所以永远需要：

- 某个执行单元提交 GPU 工作；
- 某个执行单元消费 sampled token/完成结果。

但 V1 和后续版本会改变角色分布：

- EngineCore 与 API/output processing 更强隔离；
- Persistent Batch 减少每轮 CPU input 重建；
- Worker 缓存请求状态，只接收增量；
- dedicated copy stream 和 blocking CUDA event 可以把 D2H completion 交给其他路径；
- async output processing 允许后处理与 GPU 工作重叠；
- 更新版本的 async scheduling 可以让下一轮调度与 GPU 工作重叠。

所以“一个 TID 先 feeder 后 waiter”在新版本仍可能发生，但不再是唯一拓扑。
必须按实际版本和启用特性采集，不能把 0.6.1 的 TID 角色直接套到 V1。

## 7. vLLM 0.6.1、OpenAI server、TP=4 的进程与线程

下面描述默认 frontend multiprocessing、本机 `distributed_executor_backend=mp`
和 `tensor_parallel_size=4`。实际线程数不是固定常数，必须以 `/proc` 和 trace 为准。

进程数的稳定下限通常是 5：

```text
1 × API server
1 × Engine RPC + rank-0 driver worker
3 × remote GPU worker（rank 1～3）
```

线程数没有有意义的固定答案。仅 Engine进程就至少有主事件循环、rank-0 executor、
ResultHandler和WorkerMonitor；再加 ZMQ、CUDA、NCCL、PyTorch、
`multiprocessing.Queue` 和 profiler helper后，整棵进程树可能有数十个 OS TID。
真正需要统计的是每个 TID的角色，而不是总数。

### 7.1 API Server 进程

主要执行单元：

- Uvicorn/uvloop 主事件循环 TID；
- 每个 HTTP 请求对应 asyncio Task，不是一请求一线程；
- `AsyncEngineRPCClient` 的 ZMQ proxy Task；
- libzmq 内部 I/O helper thread；
- tokenizer 线程池或 Rust tokenizer worker（取决于配置）；
- metrics/logging/debug helper。

这个进程通常不直接持有 P40 CUDA context。

### 7.2 Engine/RPC 子进程

默认 OpenAI server 会 spawn Engine RPC 子进程。它包含：

- uvloop 主 TID；
- `AsyncEngineRPCServer.run_server_loop()` asyncio Task；
- `AsyncLLMEngine.run_engine_loop()` asyncio Task；
- Scheduler/请求状态；
- rank-0 Driver Worker 对象；
- `make_async()` 使用的默认 ThreadPoolExecutor TID；
- `ResultHandler` thread；
- `WorkerMonitor` thread；
- ZMQ helper thread；
- rank-0 CUDA/NCCL/driver helper threads。

TP=4 的 rank-0 `driver_worker.execute_model()` 会由 `make_async()` 放到 executor
thread 中运行，避免阻塞 Engine uvloop。这个 executor TID 是 GPU0 feeder 的强候选，
但必须用 CUDA trace 确认。

rank 0 也是 sampling driver。标准单步路径中的 sampled token `.cpu()`/`.tolist()`
主要发生在这个 executor TID，因此它最符合“先提交 GPU0 工作、随后等待采样结果”的
feeder→waiter复合角色。Engine uvloop主 TID则继续负责 RPC/async task，不应与
rank-0 CUDA feeder混为一谈。

### 7.3 rank 1～3 Worker 子进程

`MultiprocessingGPUExecutor` 创建三个 `VllmWorkerProcess`。每个包含：

- worker process 主 TID；
- `start_worker_execution_loop()`；
- 等待 rank 0 broadcast 的控制路径；
- 对应 GPU 的 CUDA launch 路径；
- NCCL 通信；
- CUDA event/UVM/driver helper threads；
- 可能存在 Python multiprocessing Queue feeder thread。

这些进程的主执行 TID通常是 GPU1～GPU3 feeder 候选。

这里 Python `multiprocessing.Queue` 自己称为 feeder 的后台线程只负责把 pickle
写入 pipe，和本文所说的“向 GPU提交 CUDA工作”的 feeder不是同一个概念。

remote worker的同一个主 TID会在两类状态之间循环：

```text
在 broadcast_tensor_dict 等待 rank 0 metadata
→ 收到 batch
→ 提交本 rank CUDA/NCCL工作
→ 返回执行循环
→ 再次等待下一轮 broadcast
```

因为 rank 1～3不是 sampling driver，它们通常不会走 rank 0 那条 sampled-token
Python化路径。其“waiter”更可能是在等 TP broadcast、collective或下一轮控制消息，
不应看到 sleep就解释成等待本卡 GPU completion。

### 7.4 TP=4 的关键路径

TP=4 中不能只提高一个 feeder：

```text
rank 0 已提交
rank 1 已提交
rank 2 feeder 被 CPU 延迟
rank 3 已提交
→ 其他 rank 在 collective/依赖处等待 rank 2
```

P40 之间没有 NVLink且均为 PHB，PCIe/NCCL 自身也可能主导延迟。因此需要同时观察：

- 每个 rank 的 launch TID；
- 每个 rank 的 wakeup→run；
- 每个 rank 到达 collective 的时间；
- GPU timeline 上哪个 rank 先出现空洞。

实机枚举应覆盖整棵 service cgroup，而不是只看 MainPID：

```bash
ps -eLo pid,ppid,tid,psr,stat,pri,ni,pcpu,comm,wchan:32 \
  --sort=pid,tid

for p in <API_PID> <ENGINE_PID> <WORKER_PIDS...>; do
  for t in /proc/"$p"/task/*; do
    printf 'pid=%s tid=%s comm=' "$p" "${t##*/}"
    cat "$t/comm"
  done
done
```

## 8. 能否从 USERD `GPPut` 直接识别 feeder

### 8.1 逻辑上可行

如果能截获某个 TID 对目标 channel `USERD+0x8c` 的写入：

- 它确实位于一次底层提交 commit path；
- `current->pid/current->tgid` 可以识别调用线程和进程；
- 统计频率可以识别“经常提交”的候选 feeder。

但“提交次数最多”不等于“最关键”：

- CUDA Graph feeder 可能每轮只写一次；
- 一次 `GPPut` commit可以覆盖包含很多命令的 pushbuffer；
- 高频 memcpy helper 可能不是 latency critical；
- GPFIFO已满时 submitter可能在等 `GP_GET`，此时提高其优先级也不能让 GPU消费更快；
- 真正关键的是 GPU 空洞前最后一个被 CPU 延迟的 submitter。

普通 kprobe/eBPF不能附着到“某个 userspace地址被写”这一事件。可选择的机制是：

- 在已知 CUDA API函数入口放 uprobe；
- 若已逆向出 `libcuda.so` 内部 `GPPut` store指令，可在该指令 PC放 uprobe，
  但版本/ASLR/代码更新极其脆弱；
- 用 CPU hardware data watchpoint监视目标 VA；
- 修改 mmap/page-table路径，用 fault/single-step截获访问。

因此“在内核侧看 USERD写入”不是增加一个普通 NVIDIA kprobe就能完成。

### 8.2 CPU hardware watchpoint

P40上可借鉴论文的 x86 hardware watchpoint方法，但目标应从独立 doorbell改为
USERD `GPPut`：

1. 从 channel创建/map-memory/mmap路径识别每通道 USERD CPU VA；
2. 在 `USERD+0x8c` 给该 task安装 4-byte write watchpoint；
3. 用户态写 `GPPut`；
4. CPU 产生 `#DB`；
5. kernel callback 读取当前 PID/TID；
6. 可选地暂停提交者并重建 GPFIFO/pushbuffer。

如果目标只是在 callback 中计数 PID/TID，不重建命令流，原型会简单很多。

但硬件 data watchpoint只暂停发生访问的 TID，不会自动暂停整个进程，也不会停止
GPU或其他 channel。x86 data breakpoint通常在被监视的 store执行后报告，GPU可能
已经看到新的 `GPPut` 并开始消费队列。只统计 PID/TID可以接受这个事实；若要读取
完整一致的 GPFIFO/pushbuffer，就必须额外冻结或代理 kickoff，不能认为 watchpoint
天然提供静态快照。

A40/Volta+论文把真实 doorbell替换为 shadow RAM page，检查后再转发 token；该设计
依赖独立 BAR doorbell，不能原样用于 Pascal `GPPut`。P40若要做完整 command-stream
重建，需要重新设计 USERD拦截和 channel暂停方案。

但是仍有以下限制：

- 每次 `GPPut` 写都触发 debug exception；
- x86 通常只有 4 个地址 debug register；
- debugger/perf 共享这些资源；
- 需要知道每个 channel USERD 的精确 userspace VA；
- 多进程、重启、ASLR、多个 channel 都要重新建立；
- watchpoint 只能捕获 CPU 发出的访问，捕获不了 GPU DMA；
- 高频 trap 会扰动 feeder、改变 GPU gap 和调度行为；
- KVM 对 debug register、PMU 和 passthrough 行为还需实机验证。

因此它适合：

- 1～5 秒诊断窗口；
- 验证谁在写 USERD `GPPut`；
- 建立 CUPTI API 与 `GPPut` commit 的对应关系；
- 研究 command buffer。

不适合：

- 正式 TPS/TTFT/ITL A/B 中长期启用；
- 直接作为 production sched_ext 动态分类信号。

### 8.3 proprietary P40 上比论文原型更困难

公开研究原型使用 A40/Ampere、Open GPU Kernel Modules 和独立 doorbell，并依赖
`KernelChannel`、USERD/RAMFC memory descriptor和 GPU page-table walker。P40不能
使用 NVIDIA open kernel module，575 proprietary RM的这些内部对象不可直接读取。

P40 的 DKMS kernel-interface 层仍能看到 `nvidia_mmap` 等 wrapper，因此理论上可以：

- 记录 `/dev/nvidia*` mmap；
- 结合 RM allocation/map-memory信息找出 USERD VMA；
- 给 `USERD+0x8c` 安装 hardware watchpoint；
- 只统计 `current` PID/TID。

但如果要从 channel ID进一步解析 USERD、RAMFC、GPFIFO 和 pushbuffer，就需要更多
Pascal/proprietary RM 逆向，难度与稳定性风险明显提高。

## 9. perf 能否监控 USERD `GPPut`

### 9.1 普通 perf PMU不能按 PID/TID可靠统计某个 USERD字段

大多数 CPU load/store sampling、PEBS 和 PCIe uncore PMU：

- 对一次短小普通/sysmem store采样概率不足；
- 若 USERD在 BAR1，MMIO/PCIe PMU也通常只给 root-port aggregate；
- 不能稳定归因到 userspace TID、USERD offset和 CUDA channel；
- KVM guest 可能根本不暴露相应 uncore PMU。

所以不存在一个通用低开销事件：

```text
perf stat -e “this process wrote USERD.GPPut”
```

### 9.2 perf hardware breakpoint 可以诊断，但本质仍是逐次 trap

`perf_event_open` 可以给特定 userspace VA 配置 write breakpoint。它和 GDB
watchpoint使用同一类 CPU debug register。即使只计数，每次匹配访问仍然要处理
debug exception，因此不是“硬件静默累计、每 N 次才通知”的廉价 PMU counter。

定位到 VA后，可以短时尝试类似：

```bash
perf record -e 'mem:0xUSERD_GPPUT_VA/4:w' -p <WORKER_PID> -g -- sleep 5
perf script
```

具体 perf语法和 userspace watchpoint权限需在目标 6.6内核验证，并确保监视的是写
`GPPut` 的 task/进程。

### 9.3 mmiotrace 不覆盖用户态 BAR mapping

Linux `mmiotrace` 主要跟踪 kernel `ioremap()` 后的 MMIO访问。官方文档明确说明
userspace-originated MMIO尚不受支持；若 P40 USERD位于 BAR1，它也不能直接替代
userspace hardware watchpoint。USERD若在 sysmem，mmiotrace更不适用。

### 9.4 周期轮询 `GP_PUT` 只能得到粗粒度 channel activity

轮询 USERD `GP_PUT` 有以下问题：

- ring index会回绕；
- 两次采样间可发生多次提交；
- 只能得到 channel活动，无法得到 writer TID；
- 需要找到并安全读取 proprietary driver 的 USERD mapping；
- `GP_GET` 仅表示 command front-end消费，不是 kernel完成。

它可以作为粗粒度 channel activity 研究，但对 feeder TID分类不如 CUDA API trace。

## 10. CUPTI 是什么，数据从哪里来

CUPTI 是 NVIDIA 官方 CUDA Profiling Tools Interface。Nsight Systems 的 CUDA
timeline主要建立在 CUPTI 等官方接口上。

### 10.1 CUPTI Callback API

CUPTI 可以在进程调用 CUDA Runtime/Driver API 时执行 callback。例如：

- `cudaLaunchKernel`；
- `cuLaunchKernel`；
- `cuGraphLaunch`；
- `cuMemcpyHtoDAsync`；
- `cuMemcpyDtoHAsync`；
- stream/event synchronize；
- context/stream create/destroy。

callback发生在发起 API 的应用 TID上下文中，因此可以直接得到：

- PID；
- OS TID；
- API 名称；
- CUDA context；
- stream；
- callback entry/exit时刻。

这可以回答“哪个用户态 TID刚刚充当 feeder”。

更严格地说，CUPTI直接识别的是 CUDA API issuer，不保证它一定亲自执行最后那条
USERD `GPPut` store。用户态驱动可以缓冲、合并或把部分工作交给内部 helper。
大多数同步 enqueue路径中 API issuer仍是最重要候选，但如果研究目标是“物理
`GPPut` writer”，需要再用短时 hardware watchpoint或其他 command-submit证据与
CUPTI结果交叉验证。

### 10.2 CUPTI Activity API

Activity API异步输出：

- CUDA Runtime/Driver API start/end；
- process ID和 thread ID；
- GPU kernel start/end；
- memcpy/memset；
- stream/event/context synchronization activity；
- context/stream/device ID；
- correlation ID。

CPU API record和它触发的 GPU kernel/memcpy共享 correlation ID，因此可以建立：

```text
CPU TID
→ 某次 cuLaunchKernel/cuGraphLaunch
→ 某个 stream
→ 对应 GPU kernel
→ GPU 实际开始和结束时间
```

Activity records由 CUPTI 写入 client提供的 buffer，再由 CUPTI helper thread
异步交付。它不是 Linux kernel读取 NVIDIA command queue 后产生的普通 tracepoint。
底层可以借助用户态驱动、硬件 timestamp和内部 profiling机制，但对使用者表现为
用户态 profiling API。

若要把 CUPTI `threadId` 与 `/proc/<pid>/task/<tid>`、perf和 sched trace直接关联，
采集开始前应调用：

```c
cuptiSetThreadIdType(CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM);
```

Linux默认类型可能来自 `pthread_self()`，而 SYSTEM类型使用 `SYS_gettid`。profiling
session中途不能改变该类型。还应记录 `contextId`、`streamId`、`correlationId`；
CUDA Graph是一对多关系，不能假设一个 API record只对应一个 kernel；CUDA stream
也不保证与一个硬件 channel永久一一绑定。若目标 CUPTI record版本提供 `channelID`、
queued/submitted timestamp，应同时保存并检查 dropped records。

### 10.3 能否无源码注入

可以使用：

- Nsight Systems直接启动目标进程；
- CUPTI injection library；
- `CUDA_INJECTION64_PATH`；
- `LD_PRELOAD` 包装；
- vLLM源码内显式初始化 CUPTI。

这不要求修改 vLLM业务逻辑，但不是零开销：

- callback会增加每次 API调用成本；
- Activity buffer处理会创建 CUPTI helper thread；
- tracing可能改变 launch timing；
- 同一进程 CUPTI subscriber数量有限；
- 当前离线 bundle不安装完整 CUDA Toolkit；但 PyTorch `2.4.0+cu121` 的标准 Linux
  依赖通常已经包含 `nvidia-cuda-cupti-cu12==12.1.105`。应先在目标 venv检查
  `pip show nvidia-cuda-cupti-cu12` 和 `libcupti.so`，不要重复安装不匹配版本。
  Nsight Systems、CUPTI headers和官方 sample仍可能需要单独加入离线 bundle。

对正式调度信号：

- Activity API交付有缓冲延迟，不适合实时决定当前 timeslice；
- Callback API即时，但每个 launch调用 callback仍有成本；
- 更适合短窗口识别稳定 feeder TID，然后停止 profiling。

## 11. CUDA API uprobe：更适合连接到 sched_ext

若最终目标是给 sched_ext提供 hint，可先在 `libcuda.so` exported Driver API上挂
uprobes：

```text
cuLaunchKernel
cuLaunchKernelEx（若目标版本实际使用）
cuGraphLaunch
cuMemcpyHtoDAsync_v2
cuMemcpyDtoHAsync_v2
cuEventSynchronize
cuStreamSynchronize
cuCtxSynchronize
```

优先 hook Driver API而不是同时 hook Runtime和Driver API，避免同一次提交重复计数。
实际函数集合应先由 Nsight/CUPTI确认。

uprobe程序可以记录：

```text
TGID/TID
ktime
API kind
调用次数
userspace stack ID（可选）
最近一次提交时间
```

再把候选 TID写入现有 task-hint map，由 `HintEquals` 分类。

“无感”的准确含义是：

- 不需要改 vLLM/PyTorch源码；
- 不需要 proprietary driver内部符号；
- 可以按 cgroup/TGID过滤。

它识别的同样是 CUDA API caller，而不是经过硬件证明的 USERD `GPPut` writer；对
sched_ext而言，这通常已经比 `nvidia_poll` 更接近有用的 feeder，但必须通过
GPU timeline验证该 TID运行后确实推进了 GPU工作。

但它仍会：

- 在每次命中时触发 uprobe trap；
- 增加 launch开销；
- 高频普通 kernel launch下可能明显扰动；
- CUDA library更新后需要重新确认 symbol/version。

### 11.1 降低 uprobe开销的办法

推荐顺序：

1. 先短时 attach，识别每个 rank稳定的 feeder TID；
2. 将 TID/comm/cgroup写入调度配置；
3. detach launch uprobe；
4. 正式 benchmark只保留低开销 sched trace；
5. worker重启后重新 discovery。

若 decode 使用 CUDA Graph，可只监控 `cuGraphLaunch`，频率和开销远低于监控每个
普通 kernel launch。但 model graph外仍有 sampling/NCCL kernel，需先看 timeline。

即使 BPF程序只“每 N 次记录一次”，CPU仍需为每个 uprobe命中处理 breakpoint，
所以概率采样只能减少后处理，不能完全消除 trap成本。

## 12. waiter 是否更容易从内核识别

只有真正睡眠的 waiter比较容易：

- `nvidia_poll`；
- futex wait；
- epoll/poll；
- `sched_switch` 中的 sleep state；
- GPU IRQ之后的 `sched_wakeup`；
- `offwaketime` 的唤醒者/被唤醒者栈。

但仍需区分：

- CUDA event helper；
- 真正调用 `cudaEventSynchronize()` 的 Worker；
- 等 multiprocessing queue/ZMQ 的线程；
- NCCL waiter；
- 仅等待错误/event notification 的 helper。

如果 PyTorch在 spin/yield：

- TID可能一直为 `R`；
- 没有 waitqueue wakeup可追；
- `nvidia_poll`捕获到的可能是另一个 helper；
- 此时应通过 CUPTI synchronize API和 CPU profile识别 waiter。

可做一个显式 A/B：

```text
CUDA default Auto
vs
在 context初始化前设置 cudaDeviceScheduleBlockingSync
```

但这会改变系统行为，而且 PyTorch何时初始化/reset context flags需实机确认。
它只能作为“blocking wait是否更适合混部”的独立实验，不能和 baseline数据混合。

## 13. 仅挂 channel创建、中断和 ioctl 能得到什么

### 13.1 可以得到

- 哪些进程打开了 GPU；
- 哪些进程创建 CUDA context/channel；
- 哪些进程建立 BAR/USERD等 mapping；
- 哪张卡由哪些 TGID持有；
- 谁在 poll/wait驱动事件；
- 每张卡 IRQ和驱动 event活动强度；
- UVM fault、显存管理和异常事件。

### 13.2 得不到

- 每轮 decode由哪个 TID提交；
- 提交频率；
- USERD `GPPut` commit时刻；
- 一次 CUDA API对应哪些 kernel；
- 哪个 feeder导致某次 GPU空洞；
- 哪个 request对应某个 channel command。

所以这些必经内核点适合：

- 初始化时建立“GPU process ownership”；
- 将完整 vLLM worker进程树放入较高权重 cgroup；
- 为进一步 CUPTI/uprobe筛选 TGID。

它们不适合替代稳态 feeder signal。用户提出的“创建一次就结束了”判断是正确的。
特别是当前 `member_expire_ms=0` 表示命中过一次就永不过期：一次初始化期
`nvidia_open`/`nvidia_mmap` 不能证明该 TID在数小时后的稳态推理中仍是 feeder。

## 14. 推荐实验路线

### 阶段 A：建立真值，不改调度器

目标：确认每个 GPU 的真实 feeder、waiter和空洞。

采集：

```bash
nsys profile \
  --trace=cuda,nvtx,osrt \
  --cpuctxsw=process-tree \
  --sample=none \
  -o p40-vllm-submit \
  <vLLM server command>
```

P40不支持部分 Nsight GPU Metrics/DCGM profiling metric group，不等于不能采集
CUDA API、kernel、memcpy、stream和 CPU context-switch timeline；两类能力要分开
验收。多进程是否全部被当前 Nsight版本跟踪，也要先用短 run确认。

同时保存：

- vLLM waiting/running/cache/preemption metrics；
- `perf sched` 或 trace-cmd 的 wakeup/switch；
- `/proc/<pid>/task/<tid>/schedstat`；
- `/proc/interrupts`；
- 每个 rank的 PID/TID/comm/affinity；
- GPU kernel/memcpy timeline。

需要回答：

1. 哪些 TID调用 launch/graph launch？
2. 哪些 TID调用 synchronize或读取 GPU结果？
3. GPU空洞前 feeder是否 runnable？
4. feeder的 wakeup→run延迟是多少？
5. feeder运行后多久出现 GPU command/kernel？
6. completion后唤醒的是应用 Worker还是 CUDA helper？

### 阶段 B：短时 uprobe discovery

在实际使用的 `libcuda.so.575.*` 上确认 exported symbol，再只对 vLLM worker cgroup
或 TGID attach。

诊断命令可从下面的只计数版本开始；路径和 symbol必须以目标机为准：

```bash
LIBCUDA="$(ldconfig -p |
  awk '/libcuda\.so\.1 .*x86-64/ {print $NF; exit}')"
LIBCUDA="$(readlink -f "$LIBCUDA")"

nm -D "$LIBCUDA" |
  grep -E ' (cuLaunchKernel|cuGraphLaunch|cuMemcpy.*Async|cu.*Synchronize)'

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

这只是发现工具：

- 目标机可能使用版本化或不同名称的 symbol；
- 应增加 worker TGID/cgroup过滤，避免记录其他 CUDA进程；
- 还应根据 Nsight结果补充实际使用的 launch API；
- 运行几秒识别 TID后就 detach，不要拿带 uprobe的数据直接比较正式 TPS。

产出：

- rank→GPU→feeder TID映射；
- launch/graph/memcpy次数；
- feeder TID生命周期；
- worker重启时的更新规则。

### 阶段 C：静态或低频动态 sched_ext hint

优先尝试：

1. 整个 vLLM service cgroup适度提高权重；
2. 每个 rank已确认的 Worker feeder TID进入 feeder layer；
3. Engine/Scheduler TID单独进入 control layer；
4. CUDA event helper、ZMQ和logging默认不提权；
5. 使用 2～4 ms起步，不先使用极短 slice；
6. 四个 TP rank保持对称。

只有证明 TID角色频繁变化时，才保留在线 uprobe动态 hint。

如果允许对实验版 vLLM做极小改动，最低开销方案反而是 Worker初始化后主动：

- `pthread_setname_np` 设置稳定、含 rank 的短 `comm`；
- 或通过现有 `CmdJoin`/task-hint接口登记当前执行 TID；
- Worker退出时清理，重启时重新登记。

这比永久保留 CUDA uprobe开销更适合正式 A/B。缺点是它标记的是整个 Worker执行
线程，不能区分同一 TID内部的 feeder、spin waiter和普通 CPU准备阶段。

### 阶段 D：completion wakeup实验

筛选同时满足以下条件的事件：

```text
有请求 backlog
GPU刚完成且随后出现空洞
目标 TID由 sleep变为 runnable
wakeup→run延迟显著
目标 TID运行后立即开始下一轮提交
```

只对该 runnable区段证明调度敏感，不能因为线程曾在 `nvidia_poll` 中就永久提权。

### 阶段 E：可选 USERD `GPPut`研究原型

只有在以下目标下才值得做：

- 验证 private CUDA channel是否与 575公开 Pascal路径一致，通过 USERD
  `GPPut`完成稳态 kickoff；
- 验证一次 CUDA API、`GPPut` commit和GPFIFO entry的关系；
- 将 A40/Volta+ command-stream extraction论文的方法改造到 Pascal；
- 评估 CUDA Graph提交粒度。

第一版只做：

```text
channel allocation/map-memory/mmap候选映射识别
→ 一个 worker、一个 GPU
→ USERD+0x8c 的 4-byte write watchpoint
→ callback只记录 PID/TID/timestamp
→ 1～5秒窗口
```

不要第一版就解析 RAMFC/GPU page table/pushbuffer，也不要用这条路径做正式性能 A/B。
错误识别 USERD、拦截后未正确转发 `GPPut`、读取带副作用的 MMIO或长时间阻塞
提交线程，都可能造成 channel hang、Xid甚至整卡 reset；必须在可重启的单卡诊断
环境完成，不能直接在四卡正式压测环境试验。

## 15. 可行性判断

### 15.1 值得做

- CUPTI/Nsight确认真实 feeder/waiter；
- CUDA Driver API uprobe短时识别 feeder；
- 将稳定 Worker TID或worker cgroup反馈给 sched_ext；
- 关联 feeder runqueue delay与GPU空洞；
- 比较 TP各rank调度抖动；
- 单独研究 blocking completion wakeup。

### 15.2 风险较高但有研究价值

- 修改 proprietary 575 DKMS wrapper或辅助模块，识别 private CUDA channel的
  USERD CPU mapping并安装 hardware watchpoint；
- 短时记录 USERD `GPPut` writer；
- command buffer reconstruction。

### 15.3 不建议作为第一步

- 长期开启逐 `GPPut` hardware watchpoint；
- 把轮询 `GP_PUT`差值当作精确提交计数或 TID信号；
- 把 `nvidia_poll` 命中直接当 feeder；
- 用 IRQ次数代表完成 job数；
- 用 `GP_GET`代表 kernel完成；
- 仅凭“访问过GPU”永久提高TID优先级；
- 在没有GPU空洞和runqueue delay证据时调高优先级。

## 16. 最终判断标准

内核调度优化成立需要同一条因果链：

```text
vLLM存在backlog
→ GPU出现可避免空洞
→ 已确认feeder处于runnable
→ feeder发生显著wakeup→run/runqueue延迟
→ feeder获CPU后立即提交CUDA工作
→ GPU空洞结束
→ sched_ext降低该延迟
→ TTFT/ITL/goodput改善
```

若观察到的是：

```text
GPU连续执行
→ Worker在CUDA sync中spin/sleep
```

那么提高 feeder/waiter优先级不会让 P40更快。

## 17. 相关源码与资料

本仓库：

- `vllm/worker/model_runner.py`
  - `GPUModelRunner.execute_model()`
  - `CUDAGraphRunner.forward()`
- `vllm/model_executor/layers/sampler.py`
- `vllm/utils.py::async_tensor_h2d()`
- `vllm/worker/worker_base.py`
- `vllm/executor/multiproc_gpu_executor.py`
- `vllm/executor/multiproc_worker_utils.py`
- `vllm/engine/async_llm_engine.py`
- `vllm/entrypoints/openai/api_server.py`
- `vllm/entrypoints/openai/rpc/server.py`

本机项目文档：

- `/data/home/paulning/study/linuxsource/Documentation/gpt_projs/infra_p40/p40_vllm_offline_bringup.md`
- `/data/home/paulning/study/linuxsource/Documentation/gpt_projs/infra_p40/p40_vllm_scx_layered_tuning_and_observability.md`
- `/data/home/paulning/study/linuxsource/Documentation/gpt_projs/infra_p40/p40_ai_infra_notes.md`

上游资料：

- CUDA asynchronous execution:
  <https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html>
- CUDA Runtime synchronization flags:
  <https://nvidia.github.io/cuda-python/cuda-bindings/12.8.0/module/runtime.html>
- CUPTI usage and activity/callback APIs:
  <https://docs.nvidia.com/cupti/main/main.html>
- Nsight Systems analysis guide:
  <https://docs.nvidia.com/nsight-systems/AnalysisGuide/>
- NVIDIA open kernel pushbuffer implementation:
  <https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/unix/nvidia-push/src/nvidia-push.c>
- NVIDIA 575 Pascal channel class（C06F，含 USERD `GPGet/GPPut` 偏移）：
  <https://github.com/NVIDIA/open-gpu-kernel-modules/blob/575.64.05/src/common/sdk/nvidia/inc/class/clc06f.h>
- NVIDIA 575 Maxwell/Pascal host HAL（`write_gpu_put`、semaphore、interrupt）：
  <https://github.com/NVIDIA/open-gpu-kernel-modules/blob/575.64.05/kernel-open/nvidia-uvm/uvm_maxwell_host.c>
- NVIDIA 575 GPU ops（Pascal USERD mapping 与 Volta+ work-submit doorbell 分支）：
  <https://github.com/NVIDIA/open-gpu-kernel-modules/blob/575.64.05/src/nvidia/src/kernel/rmapi/nv_gpu_ops.c>
- NVIDIA 575 Linux event/poll/waitqueue接口：
  <https://github.com/NVIDIA/open-gpu-kernel-modules/blob/575.64.05/kernel-open/nvidia/nv.c>
- NVIDIA公开的 Pascal MSI/MSI-X资料：
  <https://nvidia.github.io/open-gpu-doc/pascal/gp100-msi-intr.txt>
- NVIDIA公开的 RAMUSERD/RAMFC/PBDMA参考资料（相邻代，用于结构核对）：
  <https://nvidia.github.io/open-gpu-doc/manuals/volta/gv100/dev_ram.ref.txt>
- NVIDIA公开的 Pascal资料索引：
  <https://nvidia.github.io/open-gpu-doc/pascal/>
- Linux `mmiotrace`:
  <https://docs.kernel.org/trace/mmiotrace.html>
- Linux dma-buf/dma-fence文档：
  <https://docs.kernel.org/driver-api/dma-buf.html>
- Yan, Karlin, Grant, “Revealing NVIDIA Closed-Source Driver Command Streams
  for CPU–GPU Runtime Behavior Insight”（A40/Ampere + Open GPU Kernel Modules，
  方法可借鉴，但不是 P40实证）：
  <https://arxiv.org/html/2604.26889>

