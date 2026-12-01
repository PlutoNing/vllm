# P40 录制执行轨迹 + 本地 `v0.10.2` 离线对表精读源码指南

## 1. 为什么用这套方案代替交互式断点调试？

静态阅读 vLLM V1 源码最大的痛点是**到处都是抽象接口、工厂路由和跨进程 RPC**：

- `LLMEngine` 调的是 `EngineCoreClient` 接口——实际运行的究竟是 `InprocClient`、`SyncMPClient` 还是 `AsyncMPClient`？
- `EngineCore` 调的是 `Executor.execute_model`——底层究竟走的 `UniProcExecutor` 还是 `MultiprocExecutor` + 共享内存 `MessageQueue`？
- `KVCacheManager` 调 `coordinator`——里面包着的是哪个具体子类（如 `FullAttentionManager(SingleTypeKVCacheManager)`）？每次分了哪几个 `block_id`？什么时候给满块打 Hash、什么时候触发抢占释放？
- `Qwen2ForCausalLM` 跑前向时，`Attention.forward` 最终分派到了哪个 `AttentionImpl`（在 P40 上是 `TritonAttentionImpl` 调 `unified_attention`）？TP=2 和 PP=2 的 `WorkerProc` 子进程各自跑了哪些层、在哪里做 `all_reduce` 或 `send/recv`？

如果直接挂 `debugpy`/`gdb` 单步，不仅要在远端 P40 机器长时间占卡，而且遇到多进程 ZMQ / NCCL watchdog 稍停久一点就会超时断连。

借鉴 `94c28730d2`（`9070xt trace`）的思路，本方案将**运行录制**与**源码阅读**彻底解耦为两步：

1. **在远端 P40（`100.102.32.6`）快速跑一遍 `docs/notes/p40_v0102_case_tracer.py`（几秒到一两分钟）**：
   - 基于标准库 `sys.setprofile` + `threading.setprofile`（零第三方依赖），仅过滤 `vllm/` 包内函数调用，自动屏蔽 `torch`/`transformers`/`pydantic` 噪音；
   - 自动解析运行时**真实具体类名 + 实例序号 + 继承来源 + `nn.Module` 层名**（例如 `FullAttentionManager#1(SingleTypeKVCacheManager).allocate_new_blocks`、`Attention#1[model.layers.0.self_attn.attn].forward`）；
   - 自动折叠完全同构的中间 Transformer 层（仅展开首层 `layer 0` 与末层 `layer 23`，体积缩小约 90%），并跳过 `determine_available_memory` / `compile_or_warm_up_model` 内部成千上万次假跑子调用；
   - 零 GPU 同步地打印入参与返回值摘要（`Request`、`Block`、`KVCacheBlocks`、`SchedulerOutput`、`Tensor(shape, dtype, device)`）；
   - **针对 4× P40 新增多进程子进程自动追踪**：在 `tp2`、`pp2` 或 `--multiproc` 模式下，利用 Python `spawn` 的 `__mp_main__` 阶段自动给后台 `WorkerProc`（Rank 0 / Rank 1）和 `EngineCoreProc` 挂上独立追踪器，输出并行的 `worker_rank0_trace.log`、`worker_rank1_trace.log` 与 `engine_core_trace.log`；
   - **行号 1:1 对齐本地仓库**：虽然 P40 上装的是 wheel 包（`.../site-packages/vllm/`），但脚本统一将路径归一化为相对路径 `@ vllm/.../xxx.py:行号`；此前已逐文件比对确认 `vllm-0.10.2+pascal.cu126` wheel 内的 V1 `.py` 文件与上游 `v0.10.2` tag **行号完全一致**。
2. **把生成的几 MB `.tar.gz` 拉回当前开发机，在当前仓库 `/data/home/paulning/study/vllm` 检出 `v0.10.2`**：
   - 在完全无 GPU 的开发机上，像翻看“离线单步录像机”一样，对照 `summary.md` → `kv_events.log` → `trace.log` 直接点击 `@ vllm/.../xxx.py:行号` 逐行跟读并随时添加中文源码注释。

---

## 2. 第一步：将追踪脚本同步到 P40 机器

配套脚本已保存在当前仓库：`docs/notes/p40_v0102_case_tracer.py`（同时兼容 `vllm-0102` 与未来的 `vllm-0110`，会自动识别版本并设置 `TRITON_ATTN_VLLM_V1` 或 `TRITON_ATTN` 及独立缓存目录）。

在**当前开发机**执行 `scp` 同步至 P40（`.6`）：

```bash
scp -P 36000 \
  /data/home/paulning/study/vllm/docs/notes/p40_v0102_case_tracer.py \
  root@100.102.32.6:/data/paul/work/p40-ai/src/bench/p40_v0102_case_tracer.py
```

---

## 3. 第二步：在 P40 机器一键运行 Case 获取 Trace 包

SSH 登录 P40（`ssh root@100.102.32.6 -p 36000`），无需手工配一堆环境变量，脚本在 `import vllm` 前已自动设置好离线模式、缓存隔离与注意力后端。

### 3.1 推荐首选：一条命令跑齐全部 8 个单卡/多卡 Case 并自动打包 `.tar.gz`

`--case suite` 会为每个 Case 启动独立干净的子进程依次运行（自动回收显存），全部跑完仅需约 **2～3 分钟**，最终输出一个几 MB 的 `suite_<时间戳>_p40.tar.gz`：

```bash
/data/paul/work/p40-ai/envs/vllm-0102/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_v0102_case_tracer.py \
  --case suite
```

> 若未来想录制 `0.11.0` 对比演进差异，只需把解释器换成 `/data/paul/work/p40-ai/envs/vllm-0110/bin/python`，并加 `--out-dir /data/paul/work/p40-ai/results/v0110-traces` 即可。

### 3.2 内置 8 个标准学习 Case 清单（也可按需单独运行）

每个单独 Case 耗时仅约 **8～20 秒**：

```bash
PY=/data/paul/work/p40-ai/envs/vllm-0102/bin/python
TRACER=/data/paul/work/p40-ai/src/bench/p40_v0102_case_tracer.py

# Case 1: prefill-decode（必看入门首选！单卡单进程 InprocClient + UniProcExecutor 全链路一镜到底）
# 机制：block_size=16 下 20-token Prefill (占 Block 1 满块 + Block 2 的 4 格) + 16-token Decode (填满 Block 2 触发打 Hash 入表，再跨块边界申请 Block 3)
$PY $TRACER --case prefill-decode

# Case 2: block32（切换大页 block_size=32，对比页表大小与 BlockTable.compute_slot_mapping 槽位算术）
$PY $TRACER --case block32

# Case 3: chunked-prefill（压小预算 max_num_batched_tokens=32，构造“短请求 Decode + 70-token 长请求多拍分片 Prefill”同批混合前向）
$PY $TRACER --case chunked-prefill

# Case 4: prefix-cache（GPU Automatic Prefix Caching：观察第 1 轮释放后满块惰性保留，第 2 轮 get_computed_blocks -> BlockPool.touch 零拷贝复用）
$PY $TRACER --case prefix-cache

# Case 5: preempt（仅留 12 个总块 = 11 个可用块，3 条长请求并发把块池打爆，触发 OOM -> PREEMPT-FREE 释放重排与恢复）
$PY $TRACER --case preempt

# Case 6: shared-storage-connector（v0.10.2 内置 SharedStorageConnector：第 1 轮逐层写 safetensors 落盘，第 2 轮 start_load_kv 读回显存）
$PY $TRACER --case shared-storage-connector

# Case 7: tp2（双卡 Tensor Parallelism=2：主进程 trace.log 看 MultiprocExecutor 共享内存广播，worker_rank0/1_trace.log 看切分线性层与 PyNcclCommunicator.all_reduce）
$PY $TRACER --case tp2

# Case 8: pp2（双卡 Pipeline Parallelism=2：engine_core_trace.log 看 step_with_batch_queue 微批流水，worker_rank0/1_trace.log 看跨卡 send/recv 中间激活）
$PY $TRACER --case pp2
```

### 3.3 常用精细过滤参数（想专门深挖某一个子模块时使用）

- **观察单卡 ZMQ 跨进程前后端拆解（`SyncMPClient` ↔ `EngineCoreProc`）**：
  ```bash
  $PY $TRACER --case prefill-decode --multiproc --tag zmq_mp
  ```
- **只盯某几个特定源码文件（产出几百行极精炼的专题调用树）**：
  ```bash
  $PY $TRACER --case prefix-cache \
    --scope custom \
    --include-paths "scheduler.py,kv_cache_manager.py,kv_cache_coordinator.py,single_type_kv_cache_manager.py,block_pool.py" \
    --tag kv_only
  ```
- **录制整个 `vllm/` 所有模块（含 `config`、`platforms`、`compilation` 初始化全过程）**：
  ```bash
  $PY $TRACER --case prefill-decode --scope vllm_all --trace-phase all --tag full_init
  ```
- **连同函数内调用的底层 C++/PyTorch C 算子（`c_call`）一起打印**：追加 `--include-c-calls`。

---

## 4. 第三步：拉回 Trace 包并在当前开发机检出 `v0.10.2`

### 4.1 从 P40 拉回 `.tar.gz` 并解压到开发机独立目录

建议把拉回的 Trace 放在仓库外的 `~/work/p40-v0102-traces/`（既不占 Git 仓库状态，将来切任何分支都能随时对照）：

```bash
mkdir -p ~/work/p40-v0102-traces

scp -P 36000 \
  'root@100.102.32.6:/data/paul/work/p40-ai/results/v0102-traces/suite_*_p40.tar.gz' \
  ~/work/p40-v0102-traces/

cd ~/work/p40-v0102-traces
for f in suite_*_p40.tar.gz; do tar -xzf "$f"; done
ls -la ~/work/p40-v0102-traces/
```

### 4.2 在当前仓库 `/data/home/paulning/study/vllm` 安全检出 `v0.10.2` 学习分支

当前你在 `paul/dev061` 分支（且仓库根目录下有给 `.venv-vllm-0.6.1-cpu` 编译好的未跟踪文件 `vllm/_C.abi3.so`、`vllm/_core_C.abi3.so`）。由于在开发机上我们**只读源码和写注释、不重新编译 `.so`**，按下面三步切到基于 `v0.10.2` 的个人学习分支 `paul/dev0102`，既能 1:1 对齐 P40 的 `0.10.2` 行号，又能随时一行切回 `paul/dev061` 继续跑 0.6.1 CPU 环境：

```bash
cd /data/home/paulning/study/vllm

# 1) 确认当前 paul/dev061 工作区干净（若有新写的 docs/notes 先 git add && git commit 保存到 paul/dev061）
git status -s

# 2) 基于官方 v0.10.2 tag 创建并切换到你的 0.10.2 学习分支（若已创建过则直接 git checkout paul/dev0102）
git checkout -b paul/dev0102 v0.10.2

# 3) （可选）把 paul/dev061 上的 docs/notes/ 笔记与工具脚本同步带到 paul/dev0102 分支方便查阅
git checkout paul/dev061 -- docs/notes/
```

> **防踩坑提示**：
> 1. 刚开始对着 Trace 查代码时，**先不要往 `vllm/*.py` 中插入多行注释**，这样源码行号与 Trace 中的 `@ vllm/.../xxx.py:行号` 保持 100% 零偏差；或者写注释时优先在行尾加单行注释，若插入了新行只需看相对上下几行即可。
> 2. 不要删除 `vllm/_C.abi3.so` 和 `vllm/_core_C.abi3.so`（它们已被 `.gitignore` 忽略），将来执行 `git checkout paul/dev061` 切回时，原有的 `.venv-vllm-0.6.1-cpu` 无需重编即可直接使用。

---

## 5. 第四步：像单步 Debugger 一样对照阅读（三文件联动法）

打开任意一个 Case 目录（例如 `~/work/p40-v0102-traces/suite_.../2026..._prefill-decode/`），里面包含自动协同的三类文件（`tp2`/`pp2` 还会额外多出 `worker_rank0_trace.log`、`worker_rank1_trace.log`、`engine_core_trace.log`）：

### 5.1 第一眼看 `summary.md`（1 分钟摸清真实具体类与阅读顺序）

不用再对着抽象基类猜实现，`summary.md` 直接给出本次运行真实落地的答案：

- **第 2 节《按首次触发顺序经过的源码文件清单》**：就是本次 Case 真实走过的 `.py` 文件先后顺序，照着这个清单从第 1 个读到最后一个就是完整的端到端链路。
- **第 3 节《按首次触发顺序参与的核心具体类清单》**：直接告诉你每个接口背后实例化的是哪个子类（例如一眼看到是 `InprocClient` 还是 `SyncMPClient`、是 `UniProcExecutor` 还是 `MultiprocExecutor`、是 `FullAttentionManager` 还是别的 Manager、是 `TritonAttentionBackend` / `TritonAttentionImpl`）。
- **横向 Diff 对比架构差异**：对比单卡与双卡 TP=2 到底多激活了哪些类和文件，直接跑：
  ```bash
  diff -u <prefill-decode目录>/summary.md <tp2目录>/summary.md
  diff -u <prefill-decode目录>/summary.md <tp2目录>/worker_rank0_summary.md
  ```

### 5.2 第二眼看 `kv_events.log`（当作带事件号书签的时间轴目录）

`kv_events.log` 把整个推理过程浓缩成几十行高层语义事件，每行自带 `[seq~NNNNNN]` 对应 `trace.log` 的精确行号锚点：

- `[KV-INIT-START]` / `[KV-INIT-DONE]`：看物理块池一共算出了多少块（如 `num_gpu_blocks=32`）；
- `[STEP-001]`、`[STEP-002]`...：每一拍 Scheduler 实际调度了哪几个请求、多少个 token、剩余多少空闲块；
- `[GPU-APC-HIT]`：前缀缓存命中了多少 token、复用了哪几个 `block_id`；
- `[ALLOC-SLOTS]`：每次扩块新弹出了哪个 `block_id`、当前请求的完整页表 `req_table=[[1, 2, ...]]`；
- `[SLOT-MAP]`：模型前向之前，逻辑位置 `pos=[0..19]` 被映射到了哪些物理显存槽位 `slots=[16..35]`（跳过 `0..15` 号 `null_block`）；
- `[PREEMPT-FREE]` / `[FINISH-FREE]`：区分是因为块不够被抢占释放，还是请求正常结束归还块池。

### 5.3 第三眼在 `trace.log` 按锚点空降，一键跳入 `v0.10.2` 源码

从 `kv_events.log` 挑出你关心的时刻（比如看到 `[seq~004210] [PREEMPT-FREE]` 或 `[STEP-001]`），在 `trace.log` 中直接搜 `^004210`：

```text
001245   412.830ms [MainThread]   -> EngineCore#1.step()  @ vllm/v1/engine/core.py:280
001246   412.845ms [MainThread]     -> Scheduler#1.schedule()  @ vllm/v1/core/sched/scheduler.py:177
001247   412.890ms [MainThread]       -> KVCacheManager#1.allocate_slots(request=Request(id='0', st=WAITING, comp=0/20), num_new_tokens=20, ...)  @ vllm/v1/core/kv_cache_manager.py:192
001248   412.912ms [MainThread]         -> FullAttentionManager#1(SingleTypeKVCacheManager).allocate_new_blocks(request_id='0', num_tokens=20)  @ vllm/v1/core/single_type_kv_cache_manager.py:118
001249   412.925ms [MainThread]           -> BlockPool#1.get_new_blocks(num_blocks=2)  @ vllm/v1/core/block_pool.py:165
001250   412.938ms [MainThread]           <- BlockPool#1.get_new_blocks => [Block(id=1, ref=1, hashed=False), Block(id=2, ref=1, hashed=False)]  [0.013ms]
```

**在编辑器中实现“点击即达源码”的高效技巧**：

1. **在 Cursor / VSCode 中一键跳转**：
   - 将 `~/work/p40-v0102-traces/suite_...` 软链到当前工作区下的未跟踪临时目录（如 `ln -s ~/work/p40-v0102-traces /data/home/paulning/study/vllm/.traces_view`），或者直接在集成终端里执行 `grep -n "Scheduler#1.schedule" ...`；
   - 按住 `Ctrl` 点击任意一行末尾的 `vllm/v1/core/sched/scheduler.py:177`，编辑器会直接打开当前工作区 `paul/dev0102` 分支的对应文件并定位到第 `177` 行。
   - 左右分屏：左屏放 `trace.log`（看真实入参、返回值和调用层级缩进），右屏放跳转过去的 `.py` 源码，体验与单步 `F11 Step Into` / `F10 Step Over` 完全一致，而且还能随时前后倒带！
2. **在 Neovim 中用 `gF` 瞬间带行号跳转**：
   - 在 `/data/home/paulning/study/vllm` 根目录启动 `nvim` 打开 `trace.log`；
   - 把光标移到 `@ vllm/v1/core/block_pool.py:165` 文件路径上，按 **`Ctrl-w gF`**（分屏打开并精准跳到第 165 行；单窗口直接按 **`gF`**），按 `Ctrl-o` 即可原路退回 `trace.log`！
3. **多卡 Case（`tp2` / `pp2`）对照读法**：
   - `tp2`：左屏看 `trace.log` 中 `MultiprocExecutor#1.execute_model` 如何通过 `MessageQueue#1.enqueue` 把 `SchedulerOutput` 广播出去；右屏打开 `worker_rank0_trace.log` 与 `worker_rank1_trace.log`，对比两个 Rank 如何同时收到 `RPC rank=0/1: execute_model`，在 `QKVParallelLinear` / `RowParallelLinear` 中各自切分权重并在每层末尾调用 `PyNcclCommunicator#1.all_reduce`。
   - `pp2`：先看 `engine_core_trace.log` 中 `EngineCoreProc#1.step_with_batch_queue` 如何把 3 条并发请求塞进 `batch_queue` 流水线重叠执行；再左右并排打开 `worker_rank0_trace.log`（仅执行 `layers.0..11`，未分配的 `12..23` 为 `PPMissingLayer`，末尾 `send_tensor_dict` 发送残差激活）与 `worker_rank1_trace.log`（开头 `recv_tensor_dict` 接收激活，执行 `layers.12..23` + `Sampler` 采样出词）。
