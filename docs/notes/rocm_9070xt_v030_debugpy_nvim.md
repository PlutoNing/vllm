# RX 9070 XT (ROCm 7.2.1)：使用 Neovim + debugpy 单步调试 vLLM v0.30.0 KV Cache

本文档针对你手头已联网的 **Ubuntu 24.04 + AMD Radeon RX 9070 XT (`gfx1201`)** 裸机编写，所有目录约定严格对齐你机器上的既定基线（参考 `infra_amd/plan.txt`），并且**把全部配置文件（`init.lua` 与 `rocm_kv_debug.py`）直接内联在文档中**，即使两台机器互不联网，你在 AMD 机器上按顺序复制粘贴即可从零跑通单步断点调试。

---

## 0. 先核对机器基线与两条防踩坑铁律

根据你机器的基线记录，当前已经存在以下资产：

- **操作系统与驱动**：Ubuntu 24.04.4 LTS，自编译内核 `6.17.0-amddev`（in-tree `amdgpu/amdkfd`）
- **显卡拓扑**：0 号卡为独显 **RX 9070 XT (`gfx1201`)**，另有一块核显 `gfx1036` $\rightarrow$ **任何时候必须显式 `export HIP_VISIBLE_DEVICES=0`**！
- **ROCm 路径**：`/opt/rocm-7.2.1`
- **已有已跑通模型**：**`Qwen/Qwen3-0.6B`**，已缓存在本地 **`~/work/ai/hf-cache`**（直接复用，零重复下载！）
- **原有环境（不动它！）**：`~/work/ai/src/vllm`（`paul/dev` 分支）+ `~/work/ai/envs/torch-rocm`（`PyTorch 2.9.1 + ROCm 7.2.1`）

### 为什么不能直接在原 `torch-rocm` 环境里切 `v0.30.0`？（必看避坑）

1. **保护已知可用基线**：遵循“一次只动一个变量，绝不污染已知 working baseline”原则，我们用 **`git worktree`** 切出独立目录 `~/work/ai/src/vllm-v030`，并新建独立虚拟环境 `~/work/ai/envs/vllm-030-rocm`，原 `~/work/ai/src/vllm` 和 `~/work/ai/envs/torch-rocm` 保持 100% 原样随时可回退。
2. **PyTorch C++ ABI 硬约束**：`v0.30.0` 的核心缓存算子库 `_C_stable_libtorch`（含 `csrc/libtorch_stable/cache_kernels.cu`）使用了 **PyTorch $\ge 2.11$** 才引入的 `<torch/csrc/stable/*.h>` 稳定 ABI（`TORCH_TARGET_VERSION=0x020B...`），无法在旧版 PyTorch `2.9.1` 上编译；同时 vLLM 官方 ROCm `rocm721` 预编译包要求 **Python 3.12**。

---

## 1. 用 `git worktree` 检出 vLLM `v0.30.0` 源码

在 RX 9070 XT 机器终端执行：

```bash
set -euo pipefail

cd ~/work/ai/src/vllm

# 拉取官方 v0.30.0 tag（commit: ced6857afa0ea7b2e3f0846a62e1394e90f15607）
git fetch https://github.com/vllm-project/vllm.git tag v0.30.0 --no-tags

# 用 worktree 独立切出 ~/work/ai/src/vllm-v030，完全不影响原 ~/work/ai/src/vllm
git worktree add -b paul/dev030 ~/work/ai/src/vllm-v030 v0.30.0

cd ~/work/ai/src/vllm-v030
git log -n 1 --oneline
```

> **小提示**：如果你把当前学习机上刚加好中文注释的 `paul/dev030` 分支 `git push origin paul/dev030` 推到了你的 GitHub（`PlutoNing/vllm`），在 AMD 机器上也可以直接 `git fetch git@github.com:PlutoNing/vllm.git paul/dev030` 然后基于它建 worktree，这样你在 Neovim 单步时源码里直接带有全套中文注释！

---

## 2. 创建独立 Python 3.12 环境并安装 vLLM `v0.30.0`（Editable 模式）

下面提供**路径 A（首选极速方案，约 3 分钟，直接复用官方 `rocm721` 预编译 `.so` + 本地 Python 源码可编辑）**与**路径 B（全源码编译 `gfx1201` 兜底方案）**，先跑路径 A 即可。

### 2.1 安装 `uv` 并创建独立虚拟环境 `~/work/ai/envs/vllm-030-rocm`

```bash
# 如本机还没有 uv，先装到 ~/.local/bin
command -v uv >/dev/null 2>&1 || (curl -LsSf https://astral.sh/uv/install.sh | sh)
export PATH="$HOME/.local/bin:$PATH"

# 必须使用 Python 3.12（vLLM 官方 rocm721 wheel 仅构建了 cp312）
uv venv --python 3.12 --seed ~/work/ai/envs/vllm-030-rocm
source ~/work/ai/envs/vllm-030-rocm/bin/activate
python --version
```

### 2.2 路径 A（推荐首选）：预编译 C++/HIP 算子 + Python 源码 Editable 安装

你的机器正好是 `/opt/rocm-7.2.1`，精确对应 vLLM 官方 **`rocm721`** 变体（内置 `gfx1201` RX 9070 XT 支持）：

```bash
source ~/work/ai/envs/vllm-030-rocm/bin/activate
cd ~/work/ai/src/vllm-v030

export ROCM_PATH=/opt/rocm-7.2.1
export VLLM_COMMIT=ced6857afa0ea7b2e3f0846a62e1394e90f15607

# 1) 先用该 commit 对应的 rocm721 索引把匹配的 PyTorch + Triton + 运行时依赖一次装齐
export VLLM_VERSION=$(curl -fsSL "https://wheels.vllm.ai/rocm/${VLLM_COMMIT}/rocm721/vllm/" \
  | grep -oP 'vllm-\K[^-]+' | head -1 | sed 's/%2B/+/g')
echo "Detected wheel version: ${VLLM_VERSION}"

uv pip install "vllm==${VLLM_VERSION}" \
  --extra-index-url "https://wheels.vllm.ai/rocm/${VLLM_COMMIT}/rocm721" \
  --index-strategy unsafe-best-match

# 2) 将二进制扩展抽取到本地仓库并以 Editable (-e) 方式指向 ~/work/ai/src/vllm-v030/vllm
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT="${VLLM_COMMIT}" \
VLLM_PRECOMPILED_WHEEL_VARIANT="rocm721" \
  python setup.py develop

# 3) 安装调试器依赖 debugpy 和 amdsmi
uv pip install debugpy
test -d /opt/rocm-7.2.1/share/amd_smi && uv pip install /opt/rocm-7.2.1/share/amd_smi
```

> **如果步骤 1 中特定 commit 索引返回 404**：可直接改用最新 `rocm721` nightly 索引拉齐配套 `torch` 和 `triton`（`uv pip install --pre vllm --extra-index-url https://wheels.vllm.ai/rocm/nightly/rocm721 --index-strategy unsafe-best-match`），或者走下面的**路径 B 本地编译**。

### 2.3 路径 B（备选 / 后续要改 `.cu`/`.hip` 核函数时使用）：纯本地源码编译 `gfx1201`

如果预编译包版本不匹配，或你后续想顺着 `vLLM -> HIP Kernel -> ROCr` 改 C++ 代码，在 `~/work/ai/envs/vllm-030-rocm` 中单独针对 `gfx1201` 编译（单架构编译很快，约 5~8 分钟）：

```bash
source ~/work/ai/envs/vllm-030-rocm/bin/activate
cd ~/work/ai/src/vllm-v030

export ROCM_PATH=/opt/rocm-7.2.1
export PATH="/opt/rocm-7.2.1/llvm/bin:/opt/rocm-7.2.1/bin:$HOME/.local/bin:$PATH"
export PYTORCH_ROCM_ARCH="gfx1201"

# 安装 PyTorch (>= 2.11, ROCm 7.2) 与构建依赖
uv pip install --upgrade pip packaging 'cmake<4' ninja wheel 'setuptools<80' setuptools-scm jinja2 debugpy
uv pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/rocm7.2
uv pip install /opt/rocm-7.2.1/share/amd_smi
uv pip install -r requirements/rocm.txt

# 清理可能残留的预编译产物，仅针对 gfx1201 编译 Editable 安装（无 cargo 时自动跳过可选 Rust 前端）
rm -rf build vllm/_C*.so vllm/_rocm_C*.so vllm/_moe_C*.so vllm/cumem_allocator*.so
MAX_JOBS=12 python setup.py develop
```

### 2.4 验证 `vllm.__file__` 确实指向你的 `vllm-v030` 源码树且识别出 `RX 9070 XT`

```bash
source ~/work/ai/envs/vllm-030-rocm/bin/activate
export HIP_VISIBLE_DEVICES=0

python - <<'PY'
from pathlib import Path
import torch
import vllm
from vllm.platforms import current_platform

pkg_dir = Path(vllm.__file__).resolve().parent
print("torch            :", torch.__version__, "hip:", torch.version.hip)
print("vllm version     :", vllm.__version__)
print("vllm source path :", pkg_dir)
print("platform         :", current_platform.device_type, current_platform.get_device_name(0))
print("device count     :", torch.cuda.device_count())

assert str(pkg_dir).startswith(str(Path.home() / "work/ai/src/vllm-v030")), \
    f"预期加载源码目录，实际加载了 {pkg_dir}"
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
PY
```

看到 `vllm source path : /home/.../work/ai/src/vllm-v030/vllm` 以及 `RX 9070 XT`（且 `device count : 1`，证明核显 `gfx1036` 已被屏蔽），环境就彻底稳了！

---

## 3. 安装 Neovim + `nvim-dap` 并写入 Lua 配置与调试脚本

Ubuntu 24.04 官方 `apt` 源里的 Neovim 版本较老（0.9.x，缺少内置 OSC52 剪贴板），我们直接下载官方最新 `nvim-linux-x86_64.tar.gz` 到 `~/.local/opt`（无需 `sudo`），并用原生 `packpath` 装入 `nvim-dap`（无需任何插件管理器）：

### 3.1 一键在线安装 Neovim 与 `nvim-dap`

```bash
set -euo pipefail

mkdir -p \
  "$HOME/.local/opt" \
  "$HOME/.local/bin" \
  "$HOME/.local/share/nvim/site/pack/debug/start" \
  "$HOME/work/ai/debug/nvim-debug"

# 1. 下载并解压官方最新 Neovim x86_64 预编译包
curl -fL \
  https://github.com/neovim/neovim/releases/latest/download/nvim-linux-x86_64.tar.gz \
  -o /tmp/nvim-linux-x86_64.tar.gz
rm -rf "$HOME/.local/opt/nvim-linux-x86_64"
tar -xzf /tmp/nvim-linux-x86_64.tar.gz -C "$HOME/.local/opt"
ln -sfn "$HOME/.local/opt/nvim-linux-x86_64/bin/nvim" "$HOME/.local/bin/nvim"

# 2. 克隆 nvim-dap 到原生 pack/debug/start 目录
rm -rf "$HOME/.local/share/nvim/site/pack/debug/start/nvim-dap"
git clone --depth 1 https://github.com/mfussenegger/nvim-dap.git \
  "$HOME/.local/share/nvim/site/pack/debug/start/nvim-dap"

# 确保 ~/.local/bin 在 PATH 中
grep -qxF 'export PATH="$HOME/.local/bin:$PATH"' ~/.bashrc \
  || echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
export PATH="$HOME/.local/bin:$PATH"

nvim --version | head -n 2
```

### 3.2 写入 Neovim 调试配置 `~/work/ai/debug/nvim-debug/init.lua`

这套配置与你之前在 `tp_debugpy_nvim.md` 中的按键肌肉记忆 **100% 一致**（`F2` 连 `5678`、`F5` 继续、`F7` 调试控制台支持 `bt` / `info locals` / Python 表达式求值、`F8` 回源码、`F9` 打断点、`F10` 单步越过、`F12` 单步进入、`空格 e` 打开左侧源码树）：

```bash
cat <<'EOF' > "$HOME/work/ai/debug/nvim-debug/init.lua"
vim.g.mapleader = " "
vim.opt.number = true
vim.opt.relativenumber = true
vim.opt.signcolumn = "yes"
vim.opt.termguicolors = true
vim.opt.mouse = "a"
vim.opt.swapfile = false

local has_osc52, osc52 = pcall(require, "vim.ui.clipboard.osc52")
if has_osc52 then
  vim.g.clipboard = {
    name = "OSC 52",
    copy = { ["+"] = osc52.copy("+"), ["*"] = osc52.copy("*") },
    paste = { ["+"] = osc52.paste("+"), ["*"] = osc52.paste("*") },
  }
  vim.opt.clipboard = "unnamedplus"
end

local history_group =
  vim.api.nvim_create_augroup("vllm_shared_history", { clear = true })
vim.api.nvim_create_autocmd({ "CmdlineEnter", "FocusGained" }, {
  group = history_group,
  callback = function() vim.cmd("silent! rshada") end,
})
vim.api.nvim_create_autocmd("CmdlineLeave", {
  group = history_group,
  callback = function()
    vim.schedule(function() vim.cmd("silent! wshada") end)
  end,
})

vim.g.netrw_banner = 0
vim.g.netrw_liststyle = 3
vim.g.netrw_browse_split = 4
vim.g.netrw_altv = 1
vim.g.netrw_winsize = 28

local loaded, load_error = pcall(vim.cmd.packadd, "nvim-dap")
if not loaded then
  error("nvim-dap is not installed: " .. tostring(load_error))
end

local dap = require("dap")
local repl = require("dap.repl")
local widgets = require("dap.ui.widgets")
local port_base = tonumber(vim.env.VLLM_DEBUG_PORT_BASE) or 5678
local scopes_sidebar = widgets.sidebar(widgets.scopes)
local dap_log_dir = vim.env.VLLM_DAP_LOG_DIR or "/tmp/vllm-dap"
local shared_repl_history = dap_log_dir .. "/repl-history.txt"
local active_slot = nil
local repl_logged_line_count = {}
local repl_history_index = {}

vim.fn.mkdir(dap_log_dir, "p")

local function append_file(path, lines)
  if #lines == 0 then return end
  pcall(vim.fn.writefile, lines, path, "a")
end

local function slot_log_path()
  if active_slot == nil then return nil end
  return string.format("%s/proc%d.txt", dap_log_dir, active_slot)
end

local function append_slot_event(message)
  local path = slot_log_path()
  if path == nil then return end
  append_file(path, {
    string.format("\n===== %s pid=%d %s =====",
      os.date("%Y-%m-%d %H:%M:%S"), vim.fn.getpid(), message),
  })
end

local function flush_repl_logs()
  local path = slot_log_path()
  if path == nil then return end
  for _, buf in ipairs(vim.api.nvim_list_bufs()) do
    if vim.api.nvim_buf_is_loaded(buf) and vim.bo[buf].filetype == "dap-repl" then
      local finalized = math.max(vim.api.nvim_buf_line_count(buf) - 1, 0)
      local previous = repl_logged_line_count[buf] or 0
      if finalized < previous then previous = 0 end
      if finalized > previous then
        local lines = vim.api.nvim_buf_get_lines(buf, previous, finalized, false)
        append_file(path, lines)
        for _, line in ipairs(lines) do
          local command = line:match("^dap> (.+)$")
          if command ~= nil then
            append_file(shared_repl_history, { command })
            repl_history_index[buf] = nil
          end
        end
      end
      repl_logged_line_count[buf] = finalized
    end
  end
end

local uv = vim.uv or vim.loop
local repl_log_timer = uv.new_timer()
repl_log_timer:start(100, 100, vim.schedule_wrap(function() pcall(flush_repl_logs) end))

vim.api.nvim_create_autocmd("VimLeavePre", {
  callback = function()
    if repl_log_timer and not repl_log_timer:is_closing() then
      repl_log_timer:stop()
      repl_log_timer:close()
    end
    pcall(flush_repl_logs)
    vim.cmd("silent! wshada")
  end,
})

local function read_shared_repl_history()
  if vim.fn.filereadable(shared_repl_history) ~= 1 then return {} end
  local entries = vim.fn.readfile(shared_repl_history)
  local compact = {}
  for _, entry in ipairs(entries) do
    if entry ~= "" and compact[#compact] ~= entry then
      table.insert(compact, entry)
    end
  end
  return compact
end

local function move_shared_repl_history(buf, delta)
  local entries = read_shared_repl_history()
  if #entries == 0 then return end
  local index = repl_history_index[buf] or (#entries + 1)
  index = math.max(1, math.min(#entries + 1, index + delta))
  repl_history_index[buf] = index
  local command = index <= #entries and entries[index] or ""
  local text = "dap> " .. command
  local line_count = vim.api.nvim_buf_line_count(buf)
  vim.api.nvim_buf_set_lines(buf, line_count - 1, line_count, false, { text })
  vim.api.nvim_win_set_cursor(0, { line_count, #text })
end

vim.api.nvim_create_autocmd("FileType", {
  pattern = "dap-repl",
  callback = function(args)
    vim.keymap.set("i", "<Up>", function() move_shared_repl_history(args.buf, -1) end,
      { buffer = args.buf, silent = true })
    vim.keymap.set("i", "<Down>", function() move_shared_repl_history(args.buf, 1) end,
      { buffer = args.buf, silent = true })
  end,
})

dap.adapters.python = function(callback, config)
  local connect = config.connect or {}
  callback({
    type = "server",
    host = connect.host or "127.0.0.1",
    port = assert(connect.port, "debugpy attach configuration has no port"),
    options = { source_filetype = "python" },
  })
end

dap.configurations.python = {
  {
    type = "python",
    request = "attach",
    name = "Attach vLLM Inproc / EngineCore (port 5678)",
    connect = { host = "127.0.0.1", port = port_base },
    justMyCode = false,
  },
  {
    type = "python",
    request = "attach",
    name = "Attach vLLM Secondary Worker (port 5679)",
    connect = { host = "127.0.0.1", port = port_base + 1 },
    justMyCode = false,
  },
}

vim.fn.sign_define("DapBreakpoint", { text = "B", texthl = "DiagnosticError" })
vim.fn.sign_define("DapStopped", { text = ">", texthl = "DiagnosticWarn", linehl = "Visual" })

local function map(lhs, rhs, description)
  vim.keymap.set("n", lhs, rhs, { silent = true, desc = description })
end

local function attach_slot(slot)
  active_slot = slot
  repl_logged_line_count = {}
  append_slot_event("attach requested")
  dap.run(dap.configurations.python[slot + 1])
end

local function toggle_file_explorer()
  for _, win in ipairs(vim.api.nvim_tabpage_list_wins(0)) do
    local buf = vim.api.nvim_win_get_buf(win)
    if vim.bo[buf].filetype == "netrw" then
      vim.api.nvim_win_close(win, true)
      return
    end
  end
  local root = vim.env.VLLM_PKG
  if root == nil or vim.fn.isdirectory(root) ~= 1 then
    local current_file = vim.api.nvim_buf_get_name(0)
    root = current_file ~= "" and vim.fn.fnamemodify(current_file, ":p:h") or vim.fn.getcwd()
  end
  vim.cmd("topleft 32vnew")
  vim.cmd("Explore " .. vim.fn.fnameescape(root))
end

local function add_repl_alias(command, aliases)
  for _, alias in ipairs(aliases) do
    if not vim.tbl_contains(repl.commands[command], alias) then
      table.insert(repl.commands[command], alias)
    end
  end
end

add_repl_alias("continue", { "c" })
add_repl_alias("next_", { "n" })
add_repl_alias("into", { "s", "step" })
add_repl_alias("out", { "finish" })
add_repl_alias("frames", { "bt", "where" })
add_repl_alias("threads", { "info threads" })
add_repl_alias("scopes", { "info locals" })
repl.commands.custom_commands["b"] = function()
  vim.notify("Move cursor to source line and press F9 to toggle breakpoint", vim.log.levels.WARN)
end

local function return_to_source()
  repl.close()
  local window_config = vim.api.nvim_win_get_config(0)
  if window_config.relative ~= "" then vim.api.nvim_win_close(0, true) end
  dap.focus_frame()
end

map("<F1>", dap.run_to_cursor, "DAP run to cursor")
map("<F2>", function() attach_slot(0) end, "Attach port 5678")
map("<F3>", function() attach_slot(1) end, "Attach port 5679")
map("<F4>", function() widgets.centered_float(widgets.threads) end, "DAP threads")
map("<S-F4>", function() widgets.centered_float(widgets.frames) end, "DAP stack frames")
map("<F5>", dap.continue, "DAP continue")
map("<S-F5>", dap.terminate, "DAP terminate")
map("<F6>", dap.pause, "DAP pause")
map("<F7>", repl.toggle, "DAP console")
map("<F8>", return_to_source, "Return to current source frame")
map("<F9>", dap.toggle_breakpoint, "DAP toggle breakpoint")
map("<F10>", dap.step_over, "DAP step over")
map("<F11>", dap.step_into, "DAP step into")
map("<S-F11>", dap.step_out, "DAP step out")
map("<F12>", dap.step_into, "DAP step into fallback")
map("<S-F12>", dap.step_out, "DAP step out fallback")

map("<leader>e", toggle_file_explorer, "Toggle file explorer")
map("<leader>db", dap.toggle_breakpoint, "DAP toggle breakpoint")
map("<leader>dB", function() dap.set_breakpoint(vim.fn.input("Breakpoint condition: ")) end, "Conditional breakpoint")
map("<leader>dh", widgets.hover, "DAP inspect value")
map("<leader>ds", function() scopes_sidebar.toggle() end, "DAP scopes")

dap.listeners.after.event_initialized["vllm_debug"] = function()
  append_slot_event("debugpy attached")
  vim.notify("debugpy attached", vim.log.levels.INFO)
end
EOF

# 自检 init.lua 与 nvim-dap 加载无报错
nvim --headless -u "$HOME/work/ai/debug/nvim-debug/init.lua" '+lua print("nvim-dap ready!")' +qa
```

### 3.3 写入 v0.30 KV Cache 专用调试驱动脚本 `~/work/ai/debug/rocm_kv_debug.py`

这个脚本专门为你学习 **vLLM v0.30 KV Cache** 定制：
1. 自动启用 **`VLLM_ENABLE_V1_MULTIPROCESSING=0`**（把前端、`EngineCore`、`Scheduler`、`KVCacheManager`、`GPUWorker`、`GPUModelRunner`、`Attention` 全部收敛在**同一个进程**里，只需开 1 个 Neovim 按 `F2` 就能一竿子插到底！）；
2. 自动设置 **`enforce_eager=True`**（关闭 `torch.compile` 图融合与 HIP Graph，保证模型每一层 Python `Attention.forward` 都能真实停住单步！）；
3. 自动把物理块总数压小到 **`32` 或 `12` 个块**（`num_gpu_blocks_override`），在调试器里一眼就能看清整个 `BlockPool` 双向链表和 `block_table`，不再面对几万个块发懵；
4. 默认复用你本机 `~/work/ai/hf-cache` 里的 **`Qwen/Qwen3-0.6B`**，零网络请求秒启动！

```bash
cat <<'EOF' > "$HOME/work/ai/debug/rocm_kv_debug.py"
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import functools
import os
import threading


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Debug vLLM v0.30 KV Cache on ROCm RX 9070 XT")
    parser.add_argument(
        "--scenario",
        choices=("prefill-decode", "prefix-cache", "preempt", "offload"),
        default="prefill-decode",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--dtype", default="float16", choices=("auto", "float16", "bfloat16"))
    parser.add_argument(
        "--attention-backend",
        default="TRITON_ATTN",
        choices=("auto", "TRITON_ATTN", "ROCM_ATTN"),
    )
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-gpu-blocks", type=int, default=None)
    parser.add_argument("--multiproc", action="store_true")
    parser.add_argument("--trace-kv", action="store_true")
    parser.add_argument("--debug-port", type=int, default=int(os.environ.get("VLLM_DEBUG_PORT_BASE", "5678")))
    parser.add_argument("--debug-wait", action="store_true")
    parser.add_argument(
        "--break-at",
        choices=("entry", "init_kv", "schedule", "allocate_slots", "execute_model", "attn_forward", "preempt", "offload"),
        default="entry",
    )
    return parser.parse_args()


def configure_env_before_import(args: argparse.Namespace) -> None:
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
    hf_cache = os.path.expanduser("~/work/ai/hf-cache")
    if os.path.isdir(hf_cache):
        os.environ.setdefault("HF_HOME", hf_cache)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1" if args.multiproc else "0"
    os.environ.setdefault("VLLM_ENGINE_ITERATION_TIMEOUT_S", "86400")
    os.environ.setdefault("VLLM_RPC_TIMEOUT", "86400000")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def resolve_target(break_at: str):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    return {
        "init_kv": (EngineCore, "_initialize_kv_caches"),
        "schedule": (Scheduler, "schedule"),
        "allocate_slots": (KVCacheManager, "allocate_slots"),
        "execute_model": (GPUModelRunner, "execute_model"),
        "attn_forward": (Attention, "forward"),
        "preempt": (Scheduler, "_preempt_request"),
        "offload": (OffloadingConnector, "start_load_kv"),
    }[break_at]


def setup_debugpy(args: argparse.Namespace) -> None:
    if not args.debug_wait:
        return
    import debugpy

    debugpy.listen(("127.0.0.1", args.debug_port))
    print(
        f"[DEBUGPY] pid={os.getpid()} thread={threading.current_thread().name} "
        f"listening=127.0.0.1:{args.debug_port} break_at={args.break_at}",
        flush=True,
    )
    print("[DEBUGPY] waiting for Neovim attach (press F2 in Neovim)...", flush=True)
    debugpy.wait_for_client()
    print("[DEBUGPY] client attached!", flush=True)

    if args.break_at == "entry":
        debugpy.breakpoint()
        return

    cls, method_name = resolve_target(args.break_at)
    original = getattr(cls, method_name)
    fired = False

    @functools.wraps(original)
    def wrapped(*f_args, **f_kwargs):
        nonlocal fired
        if not fired:
            fired = True
            debugpy.breakpoint()
        return original(*f_args, **f_kwargs)

    setattr(cls, method_name, wrapped)


def install_kv_trace() -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu.block_table import BlockTables

    orig_get_computed = KVCacheManager.get_computed_blocks
    orig_alloc = KVCacheManager.allocate_slots
    orig_free = KVCacheManager.free
    orig_preempt = Scheduler._preempt_request
    orig_slot_map = BlockTables.compute_slot_mappings
    orig_ext_match = OffloadingConnector.get_num_new_matched_tokens

    @functools.wraps(orig_get_computed)
    def traced_get_computed(self, request):
        blocks, num_hits, boundary = orig_get_computed(self, request)
        if num_hits > 0:
            print(f"[KV-TRACE][GPU-APC-HIT] req={request.request_id} hit_tokens={num_hits} hit_blocks={blocks.get_block_ids()}", flush=True)
        return blocks, num_hits, boundary

    @functools.wraps(orig_alloc)
    def traced_alloc(self, request, num_new_tokens, *args, **kwargs):
        res = orig_alloc(self, request, num_new_tokens, *args, **kwargs)
        new_ids = res.get_block_ids() if res is not None else "OOM(None)"
        free_left = self.block_pool.get_num_free_blocks()
        print(f"[KV-TRACE][ALLOC] req={request.request_id} computed={request.num_computed_tokens} new_toks={num_new_tokens} new_blocks={new_ids} free_blocks_left={free_left}", flush=True)
        return res

    @functools.wraps(orig_free)
    def traced_free(self, request):
        orig_free(self, request)
        print(f"[KV-TRACE][FREE] req={request.request_id} free_blocks_now={self.block_pool.get_num_free_blocks()} cached_hashes={len(self.block_pool.cached_block_hash_to_block)}", flush=True)

    @functools.wraps(orig_preempt)
    def traced_preempt(self, request, *args, **kwargs):
        print(f"[KV-TRACE][PREEMPT] req={request.request_id} computed_before={request.num_computed_tokens} preempt_count={request.num_preemptions + 1}", flush=True)
        return orig_preempt(self, request, *args, **kwargs)

    @functools.wraps(orig_slot_map)
    def traced_slot_map(self, idx_mapping, query_start_loc, positions, num_tokens_padded, out=None):
        slots = orig_slot_map(self, idx_mapping, query_start_loc, positions, num_tokens_padded, out=out)
        n_actual = int(positions.shape[0])
        if n_actual <= 64:
            valid_slots = [s for s in slots[0, :n_actual].tolist() if s >= 0]
            if valid_slots:
                print(f"[KV-TRACE][SLOTS] actual_toks={len(valid_slots)} positions={positions[: len(valid_slots)].tolist()} slot_mappings={valid_slots}", flush=True)
        return slots

    @functools.wraps(orig_ext_match)
    def traced_ext_match(self, request, num_computed_tokens):
        ext_tokens, async_load = orig_ext_match(self, request, num_computed_tokens)
        if ext_tokens:
            print(f"[KV-TRACE][CPU-OFFLOAD-HIT] req={request.request_id} local_hit={num_computed_tokens} cpu_hit_tokens={ext_tokens} async_load={async_load}", flush=True)
        return ext_tokens, async_load

    KVCacheManager.get_computed_blocks = traced_get_computed
    KVCacheManager.allocate_slots = traced_alloc
    KVCacheManager.free = traced_free
    Scheduler._preempt_request = traced_preempt
    BlockTables.compute_slot_mappings = traced_slot_map
    OffloadingConnector.get_num_new_matched_tokens = traced_ext_match


def run_scenario(args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams, TokensPrompt

    scenario_blocks = {"prefill-decode": 32, "prefix-cache": 32, "preempt": 12, "offload": 16}
    num_blocks = args.num_gpu_blocks or scenario_blocks[args.scenario]

    llm_kwargs: dict[str, object] = {
        "model": args.model,
        "dtype": args.dtype,
        "enforce_eager": True,
        "block_size": args.block_size,
        "num_gpu_blocks_override": num_blocks,
        "max_model_len": 256,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 128,
        "enable_prefix_caching": True,
        "gpu_memory_utilization": 0.5,
    }
    if args.attention_backend != "auto":
        llm_kwargs["attention_backend"] = args.attention_backend
    if args.scenario == "offload":
        llm_kwargs["kv_offloading_size"] = 0.5
        llm_kwargs["kv_offloading_backend"] = "native"
        if args.attention_backend == "ROCM_ATTN":
            llm_kwargs["attention_backend"] = "TRITON_ATTN"

    print(f"==> Initializing LLM with kwargs: {llm_kwargs}", flush=True)
    llm = LLM(**llm_kwargs)

    if args.scenario == "prefill-decode":
        prompt = TokensPrompt(prompt_token_ids=[100 + i for i in range(20)])
        params = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
        out = llm.generate([prompt], params, use_tqdm=False)[0]
        print(f"==> Done! output_token_ids={list(out.outputs[0].token_ids)}", flush=True)

    elif args.scenario == "prefix-cache":
        shared_prefix = [200 + i for i in range(32)]
        p1 = TokensPrompt(prompt_token_ids=shared_prefix + [501, 502, 503, 504])
        p2 = TokensPrompt(prompt_token_ids=shared_prefix + [601, 602, 603, 604])
        params = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
        print("==> Round 1: cold prefill", flush=True)
        llm.generate([p1], params, use_tqdm=False)
        print("==> Round 2: warm prefill (expecting 32-token GPU APC hit!)", flush=True)
        out2 = llm.generate([p2], params, use_tqdm=False)[0]
        print(f"==> Done! round2 output={list(out2.outputs[0].token_ids)}", flush=True)

    elif args.scenario == "preempt":
        prompts = [TokensPrompt(prompt_token_ids=[300 + r * 100 + i for i in range(20)]) for r in range(3)]
        params = SamplingParams(temperature=0.0, max_tokens=40, ignore_eos=True)
        outs = llm.generate(prompts, params, use_tqdm=False)
        for idx, o in enumerate(outs):
            print(f"==> req[{idx}] generated {len(o.outputs[0].token_ids)} tokens", flush=True)

    elif args.scenario == "offload":
        target_prefix = [700 + i for i in range(48)]
        p_store = TokensPrompt(prompt_token_ids=target_prefix + [901, 902, 903, 904])
        params_short = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
        print("==> Step 1: populate GPU & offload to CPU memory", flush=True)
        llm.generate([p_store], params_short, use_tqdm=False)
        print("==> Step 2: flush small GPU BlockPool with unrelated tokens", flush=True)
        flush_prompts = [TokensPrompt(prompt_token_ids=[1000 + r * 200 + i for i in range(64)]) for r in range(4)]
        llm.generate(flush_prompts, params_short, use_tqdm=False)
        print("==> Step 3: re-send target_prefix (expecting CPU-OFFLOAD-HIT!)", flush=True)
        p_reload = TokensPrompt(prompt_token_ids=target_prefix + [991, 992, 993, 994])
        out = llm.generate([p_reload], params_short, use_tqdm=False)[0]
        print(f"==> Done! reloaded output={list(out.outputs[0].token_ids)}", flush=True)


def main() -> None:
    args = parse_args()
    configure_env_before_import(args)
    if args.trace_kv:
        install_kv_trace()
    setup_debugpy(args)
    run_scenario(args)


if __name__ == "__main__":
    main()
EOF
chmod +x "$HOME/work/ai/debug/rocm_kv_debug.py"
```

---

## 4. 先不挂调试器：1 分钟跑通 4 个 KV Cache 轨迹观察场景

在挂调试器之前，先加 `--trace-kv` 直接看终端打印出的每一拍块分配、槽位映射、抢占和 CPU 换入：

```bash
export VENV="$HOME/work/ai/envs/vllm-030-rocm"
export DEBUG_ROOT="$HOME/work/ai/debug"
export HIP_VISIBLE_DEVICES=0

# 场景 1：看 20 个词 Prefill 占 [Block 1, Block 2] (slot 16..35)，随后 16 步 Decode 逐格填满 Block 2 并跨进 Block 3 (slot 48)！
"$VENV/bin/python" "$DEBUG_ROOT/rocm_kv_debug.py" --scenario prefill-decode --trace-kv

# 场景 2：看 Round 1 释放后块留在空闲链表队尾，Round 2 触发 [GPU-APC-HIT] 零拷贝复活 32 个前缀词！
"$VENV/bin/python" "$DEBUG_ROOT/rocm_kv_debug.py" --scenario prefix-cache --trace-kv

# 场景 3：11 个可用块跑 3 条长请求，看触发 [PREEMPT] 零拷贝释放与恢复！
"$VENV/bin/python" "$DEBUG_ROOT/rocm_kv_debug.py" --scenario preempt --trace-kv

# 场景 4：开启 0.5 GiB CPU Offload，把 GPU 块冲掉后再发同前缀，看触发 [CPU-OFFLOAD-HIT] 从 CPU 异步拉回！
"$VENV/bin/python" "$DEBUG_ROOT/rocm_kv_debug.py" --scenario offload --trace-kv
```

---

## 5. 正式启动 `debugpy` + Neovim 单步调试

打开**两个终端窗口**（本机终端 Tab 或 tmux 左右分屏均可）：

### 终端 1：启动被调试的 vLLM 进程（等待 Neovim 连接）

```bash
export VENV="$HOME/work/ai/envs/vllm-030-rocm"
export DEBUG_ROOT="$HOME/work/ai/debug"
export HIP_VISIBLE_DEVICES=0

# -Xfrozen_modules=off 确保 Python 3.12 不会因 frozen module 漏掉断点
# --break-at 可选: entry | init_kv | schedule | allocate_slots | execute_model | attn_forward | preempt | offload
"$VENV/bin/python" -Xfrozen_modules=off "$DEBUG_ROOT/rocm_kv_debug.py" \
  --scenario prefill-decode \
  --trace-kv \
  --debug-wait \
  --break-at init_kv
```

当终端 1 输出下面两行时，说明进程已安全停住等待连接：

```text
[DEBUGPY] pid=... thread=MainThread listening=127.0.0.1:5678 break_at=init_kv
[DEBUGPY] waiting for Neovim attach (press F2 in Neovim)...
```

### 终端 2：启动 Neovim 并按 `F2` 一键 Attach

```bash
export VLLM_PKG="$HOME/work/ai/src/vllm-v030/vllm"
export DEBUG_ROOT="$HOME/work/ai/debug"
export VLLM_DAP_LOG_DIR=/tmp/vllm-dap
export PATH="$HOME/.local/bin:$PATH"

nvim \
  -u "$DEBUG_ROOT/nvim-debug/init.lua" \
  "$VLLM_PKG/v1/core/kv_cache_manager.py"
```

进入 Neovim 后的标准单步手法：

1. 按一次 `Esc` 确保在 Normal 模式，直接按 **`F2`** 完成连接（底部提示 `debugpy attached`，自动停在 `--break-at` 指定的位置，例如 `EngineCore._initialize_kv_caches`）。
2. 按 **`空格 e`** 可随时展开左侧 `vllm/` 源码目录树找文件；或者用 `:e $VLLM_PKG/v1/worker/gpu/model_runner.py` 直接跳文件。
3. 把光标移到你想看的源码行按 **`F9`** 打上断点（行号左侧出现红色 `B`）。
4. 按 **`F5`** 继续运行到下一个断点；命中断点后：
   - **`F10`**：单步越过（Step Over，等同 gdb 的 `n`）
   - **`F12`**（或 `F11`）：单步进入函数内部（Step Into，等同 gdb 的 `s`）
   - **`Shift+F12`**：跳出当前函数（Step Out，等同 gdb 的 `finish`）
   - **`F1`**：直接运行到当前光标所在行（Run to Cursor）
   - **`Shift+F4`**：弹出当前完整调用栈浮窗（上下选栈帧按回车可穿越回上层调用者！）
   - **`F7`**：打开/关闭底部 DAP 交互式控制台（所有输出自动实时追加到 `/tmp/vllm-dap/proc0.txt`）
   - **`F8`**：关闭控制台/浮窗，瞬间回到当前暂停的源码行！

---

## 6. 学习 v0.30 KV Cache 的黄金断点与 `F7` 控制台求值清单

按顺序在下面 **6 个位置** 按 `F9` 打上断点，跑一遍 `--scenario prefill-decode`，整套 KV Cache 架构就会彻底透明：

### 断点 ①：显存总仓库是怎么一次性切出来的？
- **文件**：`$VLLM_PKG/v1/worker/utils.py` $\rightarrow$ 搜索 `/def allocate_kv_cache`（约第 438 行 `buf = torch.zeros(...)` 后）
- 按 **`F7`** 在 `dap>` 里输入：
  ```python
  buf.shape, buf.dtype, buf.nbytes / 1024 / 1024
  kv_cache_config.num_blocks
  layout
  [(k, v.shape, v.stride()) for k, v in list(kv_caches.items())[:2]]
  ```
  你会亲眼看到：28 层 `Qwen3-0.6B` 共享同一个 `buf`（底层 `untyped_storage().data_ptr()` 完全相同，只是每层 `storage_offset()` 不同），逻辑形状全都是 `[32, 8, 16, 256]`（32 个块、8 个 KV 头、每块 16 词、`128 Key + 128 Value = 256`）！

### 断点 ②：调度器怎么给 Prefill 和每步 Decode 分块？
- **文件**：`$VLLM_PKG/v1/core/kv_cache_manager.py` $\rightarrow$ 搜索 `/def allocate_slots`（约第 585 行 `new_blocks = self.coordinator.allocate_new_blocks(...)` 后）
- 按 **`F7`** 输入：
  ```python
  request.request_id, request.num_computed_tokens, num_new_tokens
  [b.block_id for b in self.coordinator.single_type_managers[0].req_to_blocks[request.request_id]]
  self.block_pool.get_num_free_blocks()
  len(self.block_pool.cached_block_hash_to_block)
  ```
  连续按 **`F5`** 观察多次命中：
  - 第 1 次（Prefill 20 词）：分出 `[1, 2]` 两块（`Block 0` 被 `null_block` 占着！），跑完这行下面的 `cache_blocks` 后 `cached_block_hash_to_block` 长度立刻变成 `1`（满块 `Block 1` 入库！）。
  - 第 2~13 次（Decode 前 12 步）：`new_blocks` 全是空 `( [], )`，不申请任何新块！但在第 13 次（第 32 个词填满 `Block 2`）时，`cached_block_hash_to_block` 长度变成 `2`！
  - 第 14 次（第 33 个词跨块边界）：`new_blocks` 弹出 `[3]`，该请求页表变成 `[1, 2, 3]`！

### 断点 ③：GPU 页表收集与 `slot_mapping` 怎么算出来的？
- **文件**：`$VLLM_PKG/v1/worker/gpu/model_runner.py` $\rightarrow$ 搜索 `/def prepare_attn`（`return block_tables, slot_mappings` 这一行）
- 按 **`F7`** 输入：
  ```python
  input_batch.input_ids.tolist()
  input_batch.positions.tolist()
  input_batch.query_start_loc.tolist()
  input_batch.seq_lens.tolist()
  block_tables[0][0, :4].tolist()
  slot_mappings[0, :input_batch.num_tokens].tolist()
  ```
  你会亲手验证公式 `slot = block_id * 16 + (pos % 16)`：
  - Prefill 20 词时：`block_tables` 是 `[1, 2, 0, 0]`，`slot_mappings` 是 `[16, 17, ..., 31, 32, 33, 34, 35]`！
  - Decode 第 1 步（`pos=20`）：`slot_mappings` 只有 1 个数 `[36]`（即 `2 * 16 + 4 = 36`）！

### 断点 ④：模型每一层里怎么“写缓存”和“读缓存”？
- **文件**：`$VLLM_PKG/model_executor/layers/attention/attention.py` $\rightarrow$ 搜索 `/unified_kv_cache_update`
- 这里可以按 **`F12`（Step Into）** 直接钻进：
  - `unified_kv_cache_update` $\rightarrow$ `TritonAttentionImpl.do_kv_cache_update`（或 `RocmAttentionImpl.do_kv_cache_update`）：在执行前后分别在 `F7` 里看 `self.kv_cache[1, :, 0, :4]`，亲眼看到全 `0` 的物理块格子被写进真实的 Key/Value 浮点数！
  - 下一行 `unified_attention_with_output` $\rightarrow$ `impl.forward()`：看到它拿着 `attn_metadata.block_table` 和整块 `kv_cache` 算出当前层的注意力输出。

### 断点 ⑤：显存不够抢占时发生了什么？（配 `--scenario preempt --break-at preempt`）
- **文件**：`$VLLM_PKG/v1/core/sched/scheduler.py` $\rightarrow$ 搜索 `/def _preempt_request`
- 单步跟进 `self._free_request_blocks(request)` $\rightarrow$ `BlockPool.free_blocks()`，在 `F7` 查看被抢占块的 `block.ref_cnt`（变为 `0`）和 `block.block_hash`（**依然保留非 `None`！没有发生任何 CPU Swap 拷贝！**）。

### 断点 ⑥：CPU 二级缓存怎么异步换入换出？（配 `--scenario offload --break-at offload`）
- **文件**：
  - 控制面查表：`$VLLM_PKG/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py` $\rightarrow$ `get_num_new_matched_tokens`
  - 数据面 DMA 搬运：`$VLLM_PKG/v1/kv_offload/cpu/gpu_worker.py` $\rightarrow$ `self._swap_blocks_batch(...)`（约第 663 行）
- 在 `F7` 查看 `src.tolist()`、`dst.tolist()`、`sizes.tolist()`，可以看到独立后台 Stream 正把 CPU Pinned Memory 里的块字节异步搬回 RX 9070 XT 显存块中！

---

## 7. 常见问题速查

1. **为什么看到 `device count: 2` 或报 `gfx1036` 不支持？**
   忘记导出 `export HIP_VISIBLE_DEVICES=0`，导致 Ryzen 9 7900X 里的核显 `gfx1036` 暴露给了 ROCm。
2. **打了断点按 `F5` 直接跑完了没停住？**
   - 检查 Python 启动命令是否加了 `-Xfrozen_modules=off`；
   - 检查 Neovim 打开的文件路径是否是 `$HOME/work/ai/src/vllm-v030/vllm/...`（千万别打开成旧的 `~/work/ai/src/vllm/vllm/...`！用 `echo $VLLM_PKG` 确认）；
   - 若手动加了 `--multiproc`，`EngineCore` 在子进程运行，默认单端口 `debugpy` 只挂在父进程上——学习 KV Cache 时保持默认单进程（不传 `--multiproc`，即 `VLLM_ENABLE_V1_MULTIPROCESSING=0`）最省心。
3. **为什么要把 `Attention.forward` 单步进去必须开 `enforce_eager=True`？**
   默认情况下 vLLM V1 开启 `-O2`（`torch.compile` 分段图编译 + HIP/CUDA Graph 捕获），录制完成后推理步直接重放底层图不再走 Python `forward` 函数。`rocm_kv_debug.py` 已默认帮你设好 `enforce_eager=True`。
