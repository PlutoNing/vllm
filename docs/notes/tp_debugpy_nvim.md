# TP=2：使用 Neovim 和 debugpy 调试 vLLM

本文对应开发机上的 `docs/notes/gpu_smoke.py`，但目标 P40 机器不要求存在
vLLM Git 仓库。调试工具安装到 `/data/paul/work/p40-ai/debug/`，实际断点设置在
`envs/vllm-p40` 中由 wheel 安装的 `site-packages/vllm/` Python 源文件。

目标是：

- 在同一台机器上分别调试 TP rank 0 和 rank 1；
- 查看每个进程中的 Python 线程、调用栈和变量；
- 产生并观察真实的 GPU KV Cache swap-out 和 swap-in；
- 在不能联网的目标机上安装 Neovim、nvim-dap 和 debugpy。

debugpy 只能调试 Python 进程及其中的 Python 线程。NCCL、CUDA Runtime、
CUDA kernel、PyTorch C++ 线程需要使用 gdb、cuda-gdb、Nsight Systems 等工具。

## 1. 进程与端口

脚本使用 MP 后端和默认 `fork` 启动方式。TP=2 时：

```text
rank 0 / port 5678
  Engine 主进程
  MultiprocessingGPUExecutor
  rank 0 Worker
  ResultHandler、WorkerMonitor 等 Python 线程

rank 1 / port 5679
  VllmWorkerProcess 子进程
  rank 1 Worker
```

每个进程在自己的 Worker 方法中调用一次 `debugpy.listen()`。监听器不会在
fork 前启动，因此两个 rank 不会继承或争用同一个 debug adapter socket。

## 2. 在联网机准备离线包

以下命令在 Linux x86_64 联网机执行。目标机使用 Python 3.11，因此必须下载
CPython 3.11 的 debugpy wheel。

```bash
set -euo pipefail

workdir="$PWD/vllm-debug-offline"
vllm_repo="/data/home/paulning/study/vllm"
rm -rf "$workdir"
mkdir -p \
  "$workdir/wheelhouse" \
  "$workdir/plugins" \
  "$workdir/tools/nvim-debug"

# Neovim 官方 Linux x86_64 预编译包。
curl -fL \
  https://github.com/neovim/neovim/releases/latest/download/nvim-linux-x86_64.tar.gz \
  -o "$workdir/nvim-linux-x86_64.tar.gz"

# 为目标 Python 3.11 / Linux x86_64 下载二进制 debugpy wheel。
python3 -m pip download \
  --dest "$workdir/wheelhouse" \
  --only-binary=:all: \
  --platform manylinux_2_17_x86_64 \
  --implementation cp \
  --python-version 311 \
  --abi cp311 \
  debugpy

# nvim-dap 是 Neovim 的 DAP 客户端，不需要插件管理器。
curl -fL \
  https://github.com/mfussenegger/nvim-dap/archive/refs/heads/master.tar.gz \
  -o "$workdir/nvim-dap.tar.gz"
tar -xzf "$workdir/nvim-dap.tar.gz" -C "$workdir/plugins"
mv "$workdir"/plugins/nvim-dap-* "$workdir/plugins/nvim-dap"

# 把目标机并不存在的仓库内调试文件一并放入离线包。
install -m 0755 \
  "$vllm_repo/docs/notes/gpu_smoke.py" \
  "$workdir/tools/gpu_smoke.py"
install -m 0644 \
  "$vllm_repo/docs/notes/nvim-debug/init.lua" \
  "$workdir/tools/nvim-debug/init.lua"
install -m 0644 \
  "$vllm_repo/docs/notes/tp_debugpy_nvim.md" \
  "$workdir/tools/tp_debugpy_nvim.md"

tar -C "$(dirname "$workdir")" \
  -czf vllm-debug-offline-x86_64-py311.tar.gz \
  "$(basename "$workdir")"
sha256sum vllm-debug-offline-x86_64-py311.tar.gz \
  > vllm-debug-offline-x86_64-py311.tar.gz.sha256
```

如果 Neovim 的最新 release 没有上述文件名，在 release 页面下载等价的
`Linux x86_64` tar 包即可。不要下载 AppImage；普通 tar 包更适合无 root
离线安装。

将下面两个文件复制到目标机：

```text
vllm-debug-offline-x86_64-py311.tar.gz
vllm-debug-offline-x86_64-py311.tar.gz.sha256
```

## 3. 在目标机无 root 安装

在目标机执行：

```bash
set -euo pipefail

export P40_ROOT=/data/paul/work/p40-ai
export VENV="$P40_ROOT/envs/vllm-p40"
export DEBUG_ROOT="$P40_ROOT/debug"

sha256sum -c vllm-debug-offline-x86_64-py311.tar.gz.sha256
tar -xzf vllm-debug-offline-x86_64-py311.tar.gz
bundle="$PWD/vllm-debug-offline"

mkdir -p \
  "$HOME/.local/opt" \
  "$HOME/.local/bin" \
  "$HOME/.local/share/nvim/site/pack/debug/start"

tar -xzf "$bundle/nvim-linux-x86_64.tar.gz" \
  -C "$HOME/.local/opt"
ln -sfn \
  "$HOME/.local/opt/nvim-linux-x86_64/bin/nvim" \
  "$HOME/.local/bin/nvim"

cp -a \
  "$bundle/plugins/nvim-dap" \
  "$HOME/.local/share/nvim/site/pack/debug/start/"

mkdir -p "$DEBUG_ROOT/nvim-debug"
install -m 0755 \
  "$bundle/tools/gpu_smoke.py" \
  "$DEBUG_ROOT/gpu_smoke.py"
install -m 0644 \
  "$bundle/tools/nvim-debug/init.lua" \
  "$DEBUG_ROOT/nvim-debug/init.lua"
install -m 0644 \
  "$bundle/tools/tp_debugpy_nvim.md" \
  "$DEBUG_ROOT/tp_debugpy_nvim.md"

export PATH="$HOME/.local/bin:$PATH"

# 一定要安装到将要运行 GPU vLLM 的虚拟环境。
"$VENV/bin/python" -m pip install \
  --no-index \
  --find-links "$bundle/wheelhouse" \
  debugpy
```

如需永久加入 PATH，可把下面一行放入 `~/.bashrc`：

```bash
export PATH="$HOME/.local/bin:$PATH"
```

验证安装：

```bash
nvim --version
"$VENV/bin/python" -c \
  'import debugpy; print("debugpy", debugpy.__version__, debugpy.__file__)'

nvim --headless \
  -u "$DEBUG_ROOT/nvim-debug/init.lua" \
  '+lua print("nvim-dap loaded")' \
  +qa
```

`E282: Cannot read from .../init.lua` 表示配置文件根本不存在；即使后面的
`+lua print()` 输出了 `nvim-dap loaded`，也不能算验证成功。

### 已经传输旧离线包时的补救

旧包如果没有 `tools/`，在开发机额外打一个小包：

```bash
cd /data/home/paulning/study/vllm
tar -czf vllm-debug-tools.tar.gz \
  docs/notes/gpu_smoke.py \
  docs/notes/nvim-debug/init.lua \
  docs/notes/tp_debugpy_nvim.md
```

把它传到 P40 的 `$P40_ROOT` 后执行：

```bash
export P40_ROOT=/data/paul/work/p40-ai
export DEBUG_ROOT="$P40_ROOT/debug"

mkdir -p "$DEBUG_ROOT"
tar -xzf "$P40_ROOT/vllm-debug-tools.tar.gz" \
  -C "$DEBUG_ROOT" \
  --strip-components=2

test -f "$DEBUG_ROOT/gpu_smoke.py"
test -f "$DEBUG_ROOT/nvim-debug/init.lua"
```

## 4. 先验证 GPU Python 环境

debugpy 不会修复 vLLM、Torch、Triton 或 CUDA 环境。运行 TP 脚本前检查：

```bash
export P40_ROOT=/data/paul/work/p40-ai
export VENV="$P40_ROOT/envs/vllm-p40"

"$VENV/bin/python" - <<'PY'
from pathlib import Path

import torch
import triton
import vllm

print("torch:", torch.__version__)
print("triton:", triton.__version__)
print("vllm:", vllm.__version__)
print("vllm package:", Path(vllm.__file__).resolve().parent)
print("cuda available:", torch.cuda.is_available())
print("gpu count:", torch.cuda.device_count())
assert torch.cuda.is_available()
assert torch.cuda.device_count() >= 2
PY
```

按照 `p40_vllm_offline_bringup.md`，目标环境应为 vLLM Pascal
`0.6.1.post1`、Torch `2.4.0+cu121` 和 Pascal Triton `3.0.0`。这里使用 wheel
安装的包，不执行 `pip install -e`，也不要求当前目录是 vLLM 仓库。

## 5. 不挂调试器，先验证真实 KV swap

从任意目录执行：

```bash
export P40_ROOT=/data/paul/work/p40-ai
export VENV="$P40_ROOT/envs/vllm-p40"
export DEBUG_ROOT="$P40_ROOT/debug"
export PATH="$HOME/.local/bin:$PATH"
export VLLM_WORKER_MULTIPROC_METHOD=fork
export CUDA_VISIBLE_DEVICES=0,1

"$VENV/bin/python" "$DEBUG_ROOT/gpu_smoke.py" \
  --mode tp \
  --scenario swap \
  --trace-kv \
  --model "$P40_ROOT/models/Qwen2.5-0.5B-Instruct" \
  2>&1 | tee /tmp/vllm-tp-swap.log
```

swap 场景使用：

```text
block_size = 16
num_gpu_blocks_override = 8
swap_space = 1 GiB / rank
preemption_mode = swap
4 个并发请求
每个 prompt = 17 token = 2 block
每个请求强制生成 48 token
```

四个 prompt 首先占满八个 GPU block。decode 跨越下一个 block 边界时没有空闲
GPU block，Scheduler 必须把请求的 KV block 换到 CPU；其他请求完成并释放
block 后，被换出的请求再换回 GPU。

检查日志：

```bash
rg '\[KV-TRACE\].*swap_out=\[\[' /tmp/vllm-tp-swap.log
rg '\[KV-TRACE\].*swap_in=\[\[' /tmp/vllm-tp-swap.log
```

rank 0 和 rank 1 应看到相同的逻辑 block 映射，但每个 rank 实际搬运的是自己
GPU 上的 TP KV 分片。日志来自 `Worker.execute_worker()`，随后会真实调用：

```text
CacheEngine.swap_out()
CacheEngine.swap_in()
attention backend swap_blocks()
底层 CUDA copy 操作
```

如果特定调度时序下没有产生自然抢占，可以用仓库内置测试开关增加抢占概率。
它改变的是抢占决策，后续仍执行真实的 BlockManager 和 CacheEngine swap：

```bash
VLLM_TEST_ENABLE_ARTIFICIAL_PREEMPT=1 \
  "$VENV/bin/python" "$DEBUG_ROOT/gpu_smoke.py" \
    --mode tp \
    --scenario swap \
    --trace-kv \
    --model "$P40_ROOT/models/Qwen2.5-0.5B-Instruct"
```

该环境变量必须在启动 Python 前设置，因为 Scheduler 在模块导入时读取它。

## 6. 启动两个 debugpy 服务

推荐先在 `execute_worker` 停住，这个位置可以直接看到 swap/copy Tensor：

```bash
export P40_ROOT=/data/paul/work/p40-ai
export VENV="$P40_ROOT/envs/vllm-p40"
export DEBUG_ROOT="$P40_ROOT/debug"
export VLLM_WORKER_MULTIPROC_METHOD=fork
export VLLM_ENGINE_ITERATION_TIMEOUT_S=86400
export CUDA_VISIBLE_DEVICES=0,1

"$VENV/bin/python" -Xfrozen_modules=off "$DEBUG_ROOT/gpu_smoke.py" \
  --mode tp \
  --scenario swap \
  --trace-kv \
  --debug-ranks 0,1 \
  --debug-port-base 5678 \
  --debug-wait \
  --break-at execute_worker \
  --model "$P40_ROOT/models/Qwen2.5-0.5B-Instruct"
```

`AsyncLLMEngine` 默认只允许一次 engine iteration 运行 60 秒。调试器停住的时间也
算在其中，因此调试前必须增大 `VLLM_ENGINE_ITERATION_TIMEOUT_S`，而且要在启动
Python 前设置；上面的 86400 秒适合人工单步。

`execute_worker` 的 debugpy 包装器在调用真实 `Worker.execute_worker()` 之前
停住。两个 rank 都显示 `waiting for attach` 时，本轮 metadata broadcast 已经
结束，KV copy、模型 forward 和模型内部 NCCL collective 尚未开始，所以可以长
时间停留。进入模型 forward 后则不能把一个 rank 单独停在 collective 两侧太久：
PyTorch/NCCL 仍有自己的 operation watchdog（默认通常约 10 分钟）。调试
collective 时应让两个 rank 一起运行到 collective 前的断点，检查完后一起越过。

Python 3.11 的 frozen-module 提示不属于 NCCL 错误。命令中的
`-Xfrozen_modules=off` 能避免 debugpy 因 frozen module 路径校验而漏掉断点；
只设置 `PYDEVD_DISABLE_FILE_VALIDATION=1` 会隐藏提示，但不会关闭 frozen
modules。

等待下面两类输出：

```text
[DEBUGPY] rank=0 ... listening=127.0.0.1:5678
[DEBUGPY] rank=1 ... listening=127.0.0.1:5679
```

如果选择 `--break-at init_device`，两个 rank 会在 NCCL 初始化前停住。必须 attach
并继续两个 rank；只继续一个 rank 时，它会正常地阻塞等待另一个 rank 加入
collective，这不是程序错误。

可选停止位置：

```text
init_device
load_model
determine_num_available_blocks
initialize_cache
execute_model
execute_worker
```

## 7. 用两个 Neovim 分别 attach

先找到当前实际执行的 wheel 包源码目录：

```bash
export P40_ROOT=/data/paul/work/p40-ai
export VENV="$P40_ROOT/envs/vllm-p40"
export DEBUG_ROOT="$P40_ROOT/debug"
export VLLM_DAP_LOG_DIR=/tmp/vllm-dap

export VLLM_PKG="$("$VENV/bin/python" - <<'PY'
from pathlib import Path
import vllm
print(Path(vllm.__file__).resolve().parent)
PY
)"
printf 'VLLM_PKG=%s\n' "$VLLM_PKG"
test -f "$VLLM_PKG/worker/worker.py"
```

再打开两个 SSH 终端，均在远端运行 Neovim。因为 Neovim 和 debugpy 位于同一
远端机器，所以连接 `127.0.0.1` 不需要 SSH 端口转发。

rank 0 终端：

```bash
nvim \
  -u "$DEBUG_ROOT/nvim-debug/init.lua" \
  "$VLLM_PKG/worker/worker.py"
```

先按 `Esc` 回到 Normal 模式，然后按：

```text
F2
```

rank 1 终端需要重新执行上面的 `P40_ROOT`、`VENV`、`DEBUG_ROOT` 和 `VLLM_PKG`
导出命令（包括 `VLLM_DAP_LOG_DIR`），再运行相同的 Neovim 命令，然后按：

```text
F3
```

`F2` 只连接 5678/rank 0，`F3` 只连接 5679/rank 1。每个端口只能由一个
Neovim 连接。两个 Neovim 都显示暂停位置之后，再分别按 `F5`；不要在 rank 1
尚未 attach 时先让 rank 0 进入模型 collective。

如果使用本地 Neovim 而不是远端 Neovim，需要先建立隧道：

```bash
ssh -L 5678:127.0.0.1:5678 \
    -L 5679:127.0.0.1:5679 \
    user@remote-host
```

### 第一次使用 Neovim 调试

Neovim 是有模式的：

```text
Normal 模式：移动、快捷键、调试操作；按 Esc 回到这里
Insert 模式：编辑文本，底部通常显示 -- INSERT --；按 i 进入
Command 模式：输入 : 开头的命令，例如 :q；按 Enter 执行
```

调试时基本不需要 Insert 模式。如果按键变成了文本，先按两次 `Esc`。

推荐的完整流程：

1. 在两个 Neovim 中分别按 `F2`、`F3` 完成 attach。
2. 两边会停在 `gpu_smoke.py` 的 debugpy 包装器，这是预期行为。
3. 按 `F8` 回到当前 Python 源码栈帧。
4. 用方向键、`j`/`k` 或 `/execute_worker` 搜索目标代码。
5. 光标放到目标行，按 `F9` 设置断点；左侧出现 `B`。
6. 两个 rank 分别按 `F5` 继续。
7. 命中断点后，用 `F10` 单步越过、`F12` 进入函数、
   `Shift+F12` 跳出函数。
8. 按 `F7` 打开调试控制台，查看线程、栈帧、局部变量或求值。

### 功能键

```text
F1          Run to cursor，运行到光标所在行
F2          attach rank 0
F3          attach rank 1
F4          线程窗口
Shift+F4    调用栈窗口
F5          Continue，继续运行
Shift+F5    结束当前 DAP 会话
F6          Pause，请求暂停
F7          打开/关闭调试控制台
F8          返回当前源码栈帧
F9          设置/取消当前行断点
F10         Step over，执行当前行但不进入函数
F11         Step into，进入当前行调用的函数
Shift+F11   Step out，运行到当前函数返回
F12         Step into 备用键（终端占用 F11 时使用）
Shift+F12   Step out 备用键

空格 e      打开/关闭左侧文件浏览器
空格 db     设置/取消断点
空格 dB     条件断点
空格 dc     Run to cursor
空格 di     Step into
空格 do     Step out
```

功能键是主操作方式，`空格 d...` 仅作为备用。如果终端把 `F11` 作为全屏键，
使用 `F12` 进入函数、`Shift+F12` 跳出函数。

### 调试控制台

按 `F7` 后会在下方打开 DAP REPL。它可以直接计算当前 Python 栈帧中的表达式：

```text
self.rank
worker_input.num_seq_groups
worker_input.blocks_to_swap_out
worker_input.blocks_to_swap_in.tolist()
```

配置增加了接近 pdb/gdb 的命令别名：

```text
bt              显示当前线程调用栈
where           同 bt
info threads    显示 Python 线程
info locals     显示当前作用域变量
up              切换到上一个栈帧
down            切换到下一个栈帧
c               Continue
n               Step over
s 或 step       Step into
finish          Step out
.help           显示所有 REPL 命令
.exit           关闭控制台
```

DAP REPL 中按上、下方向键会读取共享历史
`$VLLM_DAP_LOG_DIR/repl-history.txt`，所以 rank 0 中执行过的表达式可以在 rank 1
中直接调出。普通 `:` 命令和 `/` 搜索历史通过 ShaDa 在两个 Neovim 实例之间
自动合并，不需要等到退出 Neovim。

DAP REPL 中已经完成的输入和输出（包括 `bt`、`info threads`、`info locals` 和
表达式结果）每 100 ms 追加到：

```text
/tmp/vllm-dap/rank0.txt
/tmp/vllm-dap/rank1.txt
```

可以在第三个终端持续查看：

```bash
tail -F /tmp/vllm-dap/rank0.txt /tmp/vllm-dap/rank1.txt
```

通过启动 Neovim 前设置 `VLLM_DAP_LOG_DIR` 可以更改目录。日志采用 append，
重新 attach 不会覆盖旧内容；每次 attach 都会写入带时间和 Neovim PID 的分隔行。

DAP REPL 不是 GDB，不能可靠地用 `b file:line` 设置源码断点；在源码窗口把光标
移动到目标行后按 `F9`。输入 `b` 时配置也会提示使用 `F9`。

从控制台、变量侧栏返回源码：

```text
F8              返回当前源码栈帧
Ctrl-w p        切换到前一个 Neovim 窗口
:q              关闭当前辅助窗口
q               在线程/栈帧浮窗中关闭浮窗
Esc 后再按 F7   关闭调试控制台
```

原来的 `空格 ds` 打开的是作用域变量侧栏，不是程序退出。现在直接按 `F8`
即可返回源码；再次按 `空格 ds` 可以关闭该侧栏。

### 文件浏览器与剪贴板

按 `空格 e` 打开或关闭左侧 netrw 文件浏览器。配置优先以 `$VLLM_PKG` 为根目录；
没有该环境变量时使用当前文件目录。方向键或鼠标选择，按回车打开文件；目录中按
`-` 返回上级。netrw 是 Neovim 内置功能，不需要额外插件。

配置使用 OSC 52 把 yank 内容发送给本地 SSH 终端剪贴板。在 Visual 模式选中文本
后按 `y` 即可复制；这要求本地终端支持 OSC 52。若终端不支持，按住 `Shift` 用
鼠标选择，再使用终端自身的复制快捷键，或者直接查看上述自动日志文件。

TP collective 要求两个 rank 共同前进。单步 rank 0 时，rank 1 可能停在 broadcast、
all-reduce 或 barrier；反之亦然。检查完当前位置后及时继续另一个 rank。
`VLLM_ENGINE_ITERATION_TIMEOUT_S` 不会修改 ProcessGroupNCCL 的 watchdog。若日志
出现 `Timeout(ms)=600000`，说明某个 rank 已在 collective 中等待了 10 分钟；watchdog
会终止进程，此时即使另一个 debugpy 会话暂时仍能单步，整个分布式会话也已不可恢复，
必须重启。

## 8. 推荐断点

以下路径都相对于 `$VLLM_PKG`。断点必须设置在 wheel 实际加载的
`site-packages/vllm` 文件中；`src/vllm-upstream-0.6.1.post1` 可以用于阅读，
但在那份副本中设置断点通常不会命中。

只在 rank 0 主进程执行：

```text
vllm/engine/llm_engine.py
  step()

vllm/core/scheduler.py
  _schedule_running()
  _preempt()
  _swap_out()
  _swap_in()

vllm/executor/multiproc_gpu_executor.py
  _run_workers()
  _driver_execute_model()
```

两个 rank 都会执行：

```text
vllm/worker/worker_base.py
  prepare_input()
  execute_model()

vllm/worker/worker.py
  prepare_worker_input()
  execute_worker()

vllm/worker/cache_engine.py
  swap_out()
  swap_in()
  copy()

vllm/worker/model_runner.py
  execute_model()
```

父进程与子进程 Queue/RPC：

```text
vllm/executor/multiproc_worker_utils.py
  ProcessWorkerWrapper.execute_method()
  _run_worker_process()
  ResultHandler.run()
```

rank 0 debugpy 会话可以在“调用栈和线程”窗口看到主进程 Python 线程，例如主线程、
结果处理线程和 Worker 监控线程。rank 1 会话只能看到 rank 1 子进程中的线程。

## 9. 常见问题

### `ModuleNotFoundError: debugpy`

debugpy 装到了错误的 Python 环境。确认：

```bash
which python
python -c 'import sys, debugpy; print(sys.executable, debugpy.__file__)'
```

### Neovim 报 `nvim-dap is not installed`

确认目录存在：

```bash
test -f \
  "$HOME/.local/share/nvim/site/pack/debug/start/nvim-dap/lua/dap.lua"
```

### 只有一个端口出现

确认使用：

```bash
VLLM_WORKER_MULTIPROC_METHOD=fork
```

本脚本通过 fork 把 Worker monkey patch 带入 rank 1。`spawn` 会重新导入主模块，
不会继承父进程运行时安装的 monkey patch。

### attach 后像是卡死

先检查另一个 rank 是否仍处于断点或 `wait_for_client()`。TP 中一个 rank 暂停后，
另一个 rank 阻塞在 collective 是预期行为。

### `Found a swap file ... gpu_smoke.py.swp`

两个 Neovim 的 DAP 会跳到同一个 `gpu_smoke.py` 包装器栈帧。专用
`init.lua` 已设置 `vim.opt.swapfile = false`；如果目标机使用的是旧配置，先退出
两个 Neovim，删除提示中准确列出的旧 `.swp` 文件，并更新 `init.lua` 后重开。
这不是 debugpy 或 TP rank 连接失败。

### 修改了端口基数

脚本与 Neovim 使用同一个环境变量：

```bash
export VLLM_DEBUG_PORT_BASE=6000

"$VENV/bin/python" "$DEBUG_ROOT/gpu_smoke.py" \
  --mode tp \
  --debug-ranks 0,1 \
  --debug-port-base "$VLLM_DEBUG_PORT_BASE" \
  --debug-wait

nvim -u "$DEBUG_ROOT/nvim-debug/init.lua"
```
