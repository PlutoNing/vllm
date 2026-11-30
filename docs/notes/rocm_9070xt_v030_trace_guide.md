# RX 9070 XT (ROCm 7.2.1)：vLLM v0.30 快速搭建与全执行路径离线 Trace 复现手册

本文档是一份**100% 自包含（Self-Contained）的独立操作手册**。即使在完全脱离当前工作机器与 AI 助手的情况下，你只需拿着这一份 Markdown 文件，在家庭主机 **Ubuntu 24.04 + AMD Radeon RX 9070 XT (`gfx1201`)** 上按顺序复制执行，即可：

1. **保护原有基线且省磁盘空间**地跑起 `v0.30` 分支，**零拷贝离线复用**本地已下载好的 `Qwen/Qwen3-0.6B` 模型；
2. **免交互式单步断点**，通过单条命令运行不同配置的 KV Cache / Attention / KVConnector 测试 Case，生成类似 `strace` + Linux `ftrace function_graph` 的**完整类/对象/函数/参数/返回值/行号调用轨迹文件**；
3. 将生成的轻量级 Trace 目录（或一键全套 `.tar.gz` 归档包）拷回工作机器，对照同一分支源码逐行精读。

---

## 0. 核心架构权衡与防踩坑决策（先看结论）

结合你家庭主机的既有基线（`/opt/rocm-7.2.1`、内核 `6.17.0-amddev`、原有 `~/work/ai/src/vllm` 分支 `paul/dev` + `~/work/ai/envs/torch-rocm`、本地模型缓存 `~/work/ai/hf-cache` 中的 `Qwen/Qwen3-0.6B`）：

### 0.1 建新 `git worktree` 还是留在原目录建隐藏 `.venv`？

- **推荐组合（兼顾安全隔离与省空间）**：**新建 `git worktree`（`~/work/ai/src/vllm-v030`）+ 在该目录内创建隐藏虚拟环境 `.venv-v030-rocm`**。
- **空间账本与原因**：
  1. `git worktree` **100% 共享原仓库的 `.git/objects` 历史对象库**，新检出的纯文本源码树仅占 **约 140 MB**。
  2. 如果不建 `worktree` 而直接在原 `~/work/ai/src/vllm` 切分支并重新安装 Editable `.so`，新版的 `vllm/_C*.so`、`vllm/_rocm_C*.so` 会覆盖原目录下为旧分支 + `PyTorch 2.9.1` 编译好的动态库，立刻破坏你原有的 `~/work/ai/envs/torch-rocm` known-good baseline（违背“一次只动一个变量，保留可工作基线”原则）。
  3. 仓库根目录的 `.gitignore` 已内置 `.venv-*/` 忽略规则，把虚拟环境建在 `~/work/ai/src/vllm-v030/.venv-v030-rocm` 完全不会污染 `git status`，用完随时可删。
  4. *（备选说明：若你确实不想多一个源码目录，想直接在原 `~/work/ai/src/vllm` 里切分支 + `.venv-v030-rocm`，只需在切分支前先把原目录下的 `vllm/*.so` 备份到 `~/work/ai/backup-paul-dev-so/`，切回 `paul/dev` 时拷回即可。）*

### 0.2 需要新配 CUDA、ROCm 还是 PyTorch？

- **系统驱动与 ROCm（完全不动）**：RX 9070 XT 是 AMD GPU（`gfx1201`），不使用 NVIDIA CUDA，而是直接使用你机器上已就绪的 **`/opt/rocm-7.2.1`** 与内核 `amdgpu/amdkfd`（PyTorch ROCm 在 Python 层复用 `torch.cuda.*` 命名属于正常现象）。
- **唯一需要在新 `.venv-v030-rocm` 内安装的组件**：
  - 旧环境里的 `PyTorch 2.9.1` 无法加载 `v0.30.0` 的 `_C_stable_libtorch.abi3.so`（依赖 PyTorch $\ge 2.11$ Stable ABI）。
  - **省空间极速秘诀（路径 A）**：vLLM 官方为 `v0.30.0` 基准提交（`ced6857afa0ea7b2e3f0846a62e1394e90f15607`）构建的 ROCm 轮子位于 `wheels.vllm.ai` 的 `rocm723` 索引下——其中配套的 `torch-2.12.0+git6bbd260` 轮子直接动态复用系统 `/opt/rocm` 库，下载体积仅 **1.28 GB**（对比 PyTorch 官方 `rocm7.2` 轮子单个包高达 **5.94 GB**，**直接省下近 5 GB 磁盘空间**！），且 `vllm-0.30.0+rocm723` 轮子内的 `_rocm_C.abi3.so` 已内置 **`gfx1201`** 架构支持。
  - 若系统 `/opt/rocm-7.2.1` 与 `rocm723` 轮子出现极个别小版本符号差异，直接走下方的**路径 B（仅针对单卡 `PYTORCH_ROCM_ARCH=gfx1201` 本地编译 C++/HIP 算子）**，单架构 `.so` 体积比多架构预编译包再小 80%，在 Ryzen 9 7900X 上约 5~8 分钟即可编完。

### 0.3 必守铁律：屏蔽核显 `gfx1036` 与离线复用模型

- 你的 Ryzen 9 7900X 带有一块 `gfx1036` 核显，运行任何命令前务必确保 `export HIP_VISIBLE_DEVICES=0`（下文的 `vllm_case_tracer.py` 已在 `import vllm` 前自动注入该变量并默认挂载 `~/work/ai/hf-cache` 开启离线模式）。

---

## 1. 检出 `v0.30` 代码并搭建 `.venv-v030-rocm` 环境

### 1.1 用 `git worktree` 切出 `v0.30` 目录

优先拉取你推送到 GitHub 的 `paul/dev030` 分支（自带你在工作机添加的全部中文注释，且与工作机源码**行号 100% 一致**，看 Trace 时行号零偏差）；若只拉官方原版 `v0.30.0` tag 也完全兼容：

```bash
set -euo pipefail

cd ~/work/ai/src/vllm

# 方式 1（首选）：拉取你自己的带注释分支 paul/dev030（确保与工作机行号完全一致）
git fetch git@github.com:PlutoNing/vllm.git paul/dev030:paul/dev030
git worktree add ~/work/ai/src/vllm-v030 paul/dev030

# 方式 2（备选）：若未配 GitHub SSH，也可直接拉取官方 v0.30.0 tag
# git fetch https://github.com/vllm-project/vllm.git tag v0.30.0 --no-tags
# git worktree add -b paul/dev030 ~/work/ai/src/vllm-v030 v0.30.0

cd ~/work/ai/src/vllm-v030
git log -n 2 --oneline
```

### 1.2 创建隐藏虚拟环境 `.venv-v030-rocm`（Python 3.12）

```bash
cd ~/work/ai/src/vllm-v030

# 确保 uv 已安装（uv 全局缓存支持硬链接，最省磁盘空间）
command -v uv >/dev/null 2>&1 || (curl -LsSf https://astral.sh/uv/install.sh | sh)
export PATH="$HOME/.local/bin:$PATH"

# vLLM 官方预编译 ROCm wheel 针对 cp312 构建，统一使用 Python 3.12
uv venv --python 3.12 --seed .venv-v030-rocm
source .venv-v030-rocm/bin/activate
python --version
```

### 1.3 安装 PyTorch 与 vLLM `v0.30`（二选一：先走路径 A，需本地编算子再走路径 B）

#### 路径 A（推荐首选，约 3 分钟零编译，最省磁盘空间）

> **关键避坑点**：`v0.30.0` 基准 commit (`ced6857afa0ea7b2e3f0846a62e1394e90f15607`) 在 `wheels.vllm.ai` 上发布的子目录是 `rocm723`（并非 `rocm721`）。由于主机装的是 `/opt/rocm-7.2.1`，必须显式传入 `VLLM_PRECOMPILED_WHEEL_LOCATION` 直接指定该 `0.30.0` wheel URL，防止 `setup.py` 自动回退去下载旧版 `0.13.0` wheel。

```bash
source ~/work/ai/src/vllm-v030/.venv-v030-rocm/bin/activate
cd ~/work/ai/src/vllm-v030

export ROCM_PATH=/opt/rocm-7.2.1
export LD_LIBRARY_PATH="/opt/rocm-7.2.1/lib:${LD_LIBRARY_PATH:-}"
export VLLM_COMMIT="ced6857afa0ea7b2e3f0846a62e1394e90f15607"
export VLLM_ROCM_IDX="https://wheels.vllm.ai/rocm/${VLLM_COMMIT}/rocm723"
export VLLM_WHL_URL="https://wheels.vllm.ai/rocm/${VLLM_COMMIT}/vllm-0.30.0%2Brocm723-cp312-cp312-manylinux_2_39_x86_64.whl"

# 1) 一次性装齐配套的轻量版 torch (1.28GB) + triton + vllm 全部运行时依赖
uv pip install "vllm==0.30.0+rocm723" \
  --extra-index-url "${VLLM_ROCM_IDX}" \
  --index-strategy unsafe-best-match

# 2) 安装本机 ROCm 自带的 amdsmi Python 绑定（如存在）
test -d /opt/rocm-7.2.1/share/amd_smi && uv pip install /opt/rocm-7.2.1/share/amd_smi

# 3) 从 0.30.0 wheel 解压预编译 C++/HIP/Rust .so 到当前工作区，并切换为 Editable (-e) 指向本地源码
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_LOCATION="${VLLM_WHL_URL}" \
  uv pip install -e . --no-build-isolation --no-deps
```

#### 路径 B（备选兜底：若 `.so` 报 `7.2.1` vs `7.2.3` 符号不匹配，或后续要改 `.cu` 核函数）

仅针对 `gfx1201` 单一架构本地编译，且显式设置 `CXX=/opt/rocm-7.2.1/llvm/bin/clang++` 避免 CMake ROCm LTO 编译器不一致报错：

```bash
source ~/work/ai/src/vllm-v030/.venv-v030-rocm/bin/activate
cd ~/work/ai/src/vllm-v030

export ROCM_PATH=/opt/rocm-7.2.1
export PATH="/opt/rocm-7.2.1/llvm/bin:/opt/rocm-7.2.1/bin:$HOME/.local/bin:$PATH"
export LD_LIBRARY_PATH="/opt/rocm-7.2.1/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_ROCM_ARCH="gfx1201"
export CXX="/opt/rocm-7.2.1/llvm/bin/clang++"

# 安装构建工具与官方 ROCm 7.2 PyTorch 2.13.0（与 CMakeLists.txt TORCH_SUPPORTED_VERSION_ROCM 精确对齐）
uv pip install --upgrade pip 'packaging>=24.2' 'cmake>=3.26.1,<4' ninja wheel \
  'setuptools>=77.0.3,<80.0.0' 'setuptools-scm>=8' 'setuptools-rust>=1.9.0' jinja2
uv pip install "torch==2.13.0+rocm7.2" --index-url https://download.pytorch.org/whl/rocm7.2
test -d /opt/rocm-7.2.1/share/amd_smi && uv pip install /opt/rocm-7.2.1/share/amd_smi
uv pip install -r requirements/rocm.txt

# 清理旧 C++/HIP .so（若本机未装 Rust cargo，传 VLLM_USE_PRECOMPILED_RUST=0 并禁用 cargo）
rm -rf build vllm/_C*.so vllm/_rocm_C*.so vllm/_moe_C*.so vllm/cumem_allocator*.so
if command -v cargo >/dev/null 2>&1; then
  MAX_JOBS=12 uv pip install -e . --no-build-isolation --no-deps
else
  RUSTC=/nonexistent/rustc CARGO=/nonexistent/cargo MAX_JOBS=12 \
    uv pip install -e . --no-build-isolation --no-deps
fi
```

### 1.4 30 秒验证：源码指向、独显 `RX 9070 XT` 识别与本地模型缓存就绪

```bash
source ~/work/ai/src/vllm-v030/.venv-v030-rocm/bin/activate
export HIP_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/opt/rocm-7.2.1/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="$HOME/work/ai/hf-cache"
export HF_HUB_OFFLINE=1

python - <<'PY'
import os
from pathlib import Path
import torch
import vllm
from vllm.platforms import current_platform

pkg_dir = Path(vllm.__file__).resolve().parent
print("vllm.__file__ :", pkg_dir)
print("vllm version  :", vllm.__version__)
print("torch version :", torch.__version__, "| hip:", torch.version.hip)
print("platform      :", current_platform.device_type)
print("device_count  :", torch.cuda.device_count())
print("device[0]     :", torch.cuda.get_device_name(0))
print("HF_HOME exists:", Path(os.environ["HF_HOME"]).is_dir())

assert torch.cuda.is_available() and torch.cuda.device_count() == 1
assert "vllm-v030" in str(pkg_dir)
PY
```

---

## 2. 确认或一键写入全路径追踪器 `docs/notes/vllm_case_tracer.py`

### 2.1 这个追踪器是怎么实现“像 `strace` 一样记录全部类/对象/函数执行路径”的？

直接对 vLLM 跑标准库 `python -m trace --trace` 会把 `torch`、`transformers`、`pydantic` 内部的数千万行字节码全部打出来，单次生成数 GB 噪音文本。`vllm_case_tracer.py` 采用 **零第三方依赖** 的标准库 `sys.setprofile` + `threading.setprofile`（连后台异步 DMA 拷贝线程一并捕获），做了四层精准降噪与增强：

1. **包边界过滤 + O(1) Code 对象缓存**：仅录制 `vllm/` 源码树内的函数进出（`->` 调用、`<-` 返回），微秒级过滤全部第三方库调用。
2. **类、实例编号、多态继承与 `nn.Module` 层名解析**：
   - 自动识别运行时真实子类与父类方法定义关系，例如：`FullAttentionManager#1(SingleTypeKVCacheManager).allocate_new_blocks`；
   - 自动扫描模型 `named_modules()`，将模型层实例直接标注为 `Attention#1[model.layers.0.self_attn.attn].forward`；
   - 默认开启**重复层折叠**（仅完整展开第 `0` 层与最后一层 `27`，将完全同构的 `layers.1..26` 折叠为 1 行提示，使日志体积缩小近 90%）。
3. **零 GPU 同步领域摘要器**：像 `strace` 一样在每次调用与返回时直接打印关键状态，如 `Request(id='0', st=WAITING, comp=0/36)`、`Block(id=1, ref=0, hashed=True)`、`BlockHash=b'8e41d2..'(32B)`、`Tensor(shape=[32, 8, 16, 256], float16, cuda:0)`，且绝不在 GPU Tensor 上调用 `.tolist()` 破坏异步流。
4. **每次运行一个 Case 自动生成三份协同文件**：
   - `kv_events.log`：**高层 KV 语义目录导航**（记录每拍 `STEP`、`ALLOC-SLOTS`、`SLOT-MAP`、`GPU-APC-HIT`、`PREEMPT`、`OFFLOAD-HIT`，并附带对应的 `[seq~NNNNNN]` 事件号锚点）；
   - `trace.log`：**完整函数级调用树轨迹**（含事件序号、相对毫秒时间戳、线程名、缩进栈、入参摘要、返回值摘要、函数耗时、`@ vllm/.../xxx.py:行号`）；
   - `summary.md`：**执行地图**（按首次执行顺序列出本次 Case 走过的全部 `.py` 文件清单、参与的全部核心类清单、以及调用频次 Top 30 统计）。

### 2.2 检查或直接生成脚本文件（完全离线自包含）

如果你在步骤 `1.1` 拉取了最新的 `paul/dev030` 分支，`docs/notes/vllm_case_tracer.py` 已经在仓库中；若你是只拷走了本 `.md` 文档并检出了原版 `v0.30.0`，直接执行下面整段命令即可原地生成 `docs/notes/vllm_case_tracer.py`：

```bash
mkdir -p ~/work/ai/src/vllm-v030/docs/notes
cat <<'EOF' > ~/work/ai/src/vllm-v030/docs/notes/vllm_case_tracer.py
#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""vLLM v0.30.0 全路径调用追踪器与单卡多配置 KV Cache 实验套件。

核心定位：
  无需交互式单步断点（debugpy/gdb），像 Linux `strace` + `ftrace function_graph` 一样，
  按 Case 一键运行一轮推理并离线录制完整 Python 执行路径（精确到：相对时间、线程、缩进层级、
  运行时真实类名、对象实例编号/Module 层名、关键入参摘要、返回值摘要、函数耗时、源码相对行号），
  同时产出高层次 KV Cache 语义事件时间线（`kv_events.log`）与执行地图（`summary.md`）。

面向目标环境：
  - 主力运行机：AMD Radeon RX 9070 XT (gfx1201, ROCm 7.2.1) 单卡 + 本地缓存 Qwen/Qwen3-0.6B
  - 离线阅读机：任意工作机（检出相同分支即可按 `vllm/.../xxx.py:行号` 1:1 精确跳转）
  - 同时兼容 CUDA / CPU 环境（支持 `--device cpu` 在无卡机器上冒烟验证）
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import enum
import functools
import inspect
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from collections import Counter
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

ALL_SINGLE_CASES: tuple[str, ...] = (
    "prefill-decode",
    "rocm-attn",
    "block32",
    "chunked-prefill",
    "prefix-cache",
    "preempt",
    "offload-native",
    "simple-cpu-offload",
    "example-connector",
)

KV_FOCUS_PATH_PREFIXES: tuple[str, ...] = (
    "vllm/entrypoints/",
    "vllm/v1/engine/",
    "vllm/v1/core/",
    "vllm/v1/executor/",
    "vllm/v1/worker/",
    "vllm/v1/attention/",
    "vllm/v1/kv_offload/",
    "vllm/v1/simple_kv_offload/",
    "vllm/v1/sample/",
    "vllm/v1/kv_cache_interface.py",
    "vllm/v1/request.py",
    "vllm/distributed/kv_transfer/",
    "vllm/model_executor/layers/attention/",
    "vllm/model_executor/layers/logits_processor.py",
    "vllm/model_executor/models/",
)

NOISY_FUNC_NAMES: frozenset[str] = frozenset(
    {
        "<listcomp>",
        "<dictcomp>",
        "<setcomp>",
        "<genexpr>",
        "<lambda>",
        "__repr__",
        "__str__",
        "__hash__",
        "__eq__",
        "__ne__",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
        "__bool__",
        "__len__",
        "__iter__",
        "__next__",
        "__getitem__",
        "__setitem__",
        "__contains__",
        "__enter__",
        "__exit__",
        "__post_init__",
        "__torch_function__",
        "init_logger",
        "is_rocm_aiter",
        "_maybe_add_hidden_state",
        "get_num_kernel_states",
        "unpadded_page_size_bytes",
    }
)

DUMMY_WARMUP_METHODS: frozenset[str] = frozenset(
    {
        "determine_available_memory",
        "compile_or_warm_up_model",
        "_dummy_run",
        "_dummy_sampler_run",
    }
)

LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--case",
        choices=(*ALL_SINGLE_CASES, "suite"),
        default="prefill-decode",
        help="要运行的预设测试 Case（传 suite 可一键顺序跑完全部适用 Case 并打包 .tar.gz）",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "rocm", "cuda", "cpu"),
        default="auto",
        help="目标设备类型（默认 auto：在 9070XT 上自动走 ROCm GPU）",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="模型名或本地目录（ROCm/CUDA 默认 Qwen/Qwen3-0.6B；CPU 默认 tiny-llama）",
    )
    parser.add_argument(
        "--hf-home",
        default=os.environ.get("HF_HOME", os.path.expanduser("~/work/ai/hf-cache")),
        help="本地 HuggingFace 缓存目录（存在时默认开启离线复用）",
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="允许联网拉取缺失模型文件（默认当 hf-home 存在时强制离线复用本地缓存）",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
        help="模型与 KV Cache 数据类型（ROCm 默认选 float16，CPU 默认选 float32）",
    )
    parser.add_argument(
        "--attention-backend",
        default=None,
        help="覆盖注意力后端（如 TRITON_ATTN / ROCM_ATTN / CPU_ATTN）",
    )
    parser.add_argument("--block-size", type=int, default=None, help="覆盖物理块大小")
    parser.add_argument(
        "--num-gpu-blocks", type=int, default=None, help="覆盖物理块总数"
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=None,
        help="覆盖单步最大调度 token 预算（调小可强制触发 Chunked Prefill）",
    )
    parser.add_argument(
        "--lazy-offload",
        action="store_true",
        help="在 simple-cpu-offload 场景下切换为 Lazy LRU 驱逐时卸载（默认为 Eager 卸载）",
    )
    parser.add_argument(
        "--simple-offload-backend",
        choices=("cpu", "disk"),
        default="cpu",
        help="在 simple-cpu-offload 场景下选择二级存储介质（cpu 或 disk）",
    )
    parser.add_argument(
        "--scope",
        choices=("kv_focus", "vllm_all", "custom"),
        default="kv_focus",
        help=(
            "函数追踪范围：kv_focus(推荐，聚焦引擎/调度/KV/Worker/Connector/Attention)，"
            "vllm_all(录制整个 vllm/ 源码树)，custom(配合 --include-paths 自定义)"
        ),
    )
    parser.add_argument(
        "--include-paths",
        default="",
        help="逗号分隔的路径子串过滤（如 'kv_connector,block_pool,kv_cache_manager'）",
    )
    parser.add_argument(
        "--trace-phase",
        choices=("kv_init+generate", "generate", "all"),
        default="kv_init+generate",
        help=(
            "录制时间窗：kv_init+generate(推荐，录制 KV 初始化握手 + 正式推理，自动跳过权重加载与假跑热身)，"
            "generate(仅录制正式推理步)，all(从 LLM 构造起全程录制)"
        ),
    )
    parser.add_argument(
        "--no-collapse-layers",
        action="store_true",
        help="关闭重复 Transformer 层折叠（默认仅完整展开第 0 层与末层，折叠中间层以大幅提升可读性）",
    )
    parser.add_argument(
        "--include-warmup",
        action="store_true",
        help="连同 determine_available_memory / compile_or_warm_up_model 内部假跑一并展开录制",
    )
    parser.add_argument(
        "--include-c-calls",
        action="store_true",
        help="同时记录 vllm 函数内部直接发起的底层 C/C++/PyTorch C 算子调用事件 (c_call)",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=40,
        help="最大调用树追踪深度（防止极端递归膨胀）",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=250_000,
        help="单个 Case 最大记录事件行数保护上限",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("trace_outputs"),
        help="Trace 产物输出根目录（默认 ./trace_outputs）",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="附加在输出子目录名末尾的自定义标签",
    )
    parser.add_argument(
        "--multiproc",
        action="store_true",
        help="使用多进程 EngineCore（默认关闭即 VLLM_ENABLE_V1_MULTIPROCESSING=0，确保单进程全链路连通）",
    )
    return parser


def detect_effective_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if os.environ.get("VLLM_TARGET_DEVICE") == "cpu":
        return "cpu"
    if Path("/opt/rocm").exists() or any(Path("/opt").glob("rocm-*")):
        return "rocm"
    if shutil.which("nvidia-smi"):
        return "cuda"
    return "cpu"


def configure_env_before_import(args: argparse.Namespace, eff_device: str) -> None:
    """必须在 import vllm 之前完成环境变量注入，使 vllm.envs 读取生效。"""
    if eff_device == "rocm":
        os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
    elif eff_device == "cuda":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    elif eff_device == "cpu":
        os.environ["VLLM_TARGET_DEVICE"] = "cpu"
        os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "1")
        os.environ.setdefault("VLLM_CPU_OMP_THREADS_BIND", "0-7")

    hf_home = os.path.expanduser(args.hf_home)
    if os.path.isdir(hf_home):
        os.environ.setdefault("HF_HOME", hf_home)
        if not args.online:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1" if args.multiproc else "0"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def summarize_value(val: Any, max_len: int = 96, _depth: int = 0) -> str:
    """零副作用、零 GPU 同步地将任意 Python / PyTorch / vLLM 对象压缩为单行可读摘要。"""
    if val is None or isinstance(val, (bool, int)):
        return repr(val)
    if isinstance(val, float):
        return f"{val:.4g}"
    if isinstance(val, bytes):
        hex_head = val[:4].hex()
        return f"b'{hex_head}..'({len(val)}B)" if len(val) > 4 else f"b'{hex_head}'"
    if isinstance(val, str):
        return repr(val) if len(val) <= 40 else repr(val[:37] + "...")
    if isinstance(val, enum.Enum):
        return f"{type(val).__name__}.{val.name}"
    if isinstance(val, Path):
        return repr(str(val))

    cls = type(val)
    cls_name = cls.__name__

    # PyTorch Tensor: 绝不在 GPU Tensor 上调用 .tolist() / .item() 以免触发隐式流同步
    if cls_name == "Tensor" and hasattr(val, "shape") and hasattr(val, "dtype"):
        shape_list = list(val.shape)
        dtype_short = str(val.dtype).replace("torch.", "")
        dev = str(val.device)
        extra = ""
        if (
            dev == "cpu"
            and val.ndim == 1
            and 0 < val.numel() <= 16
            and "int" in dtype_short
        ):
            try:
                extra = f", vals={val.tolist()}"
            except Exception:
                extra = ""
        return f"Tensor(shape={shape_list}, {dtype_short}, {dev}{extra})"

    # vLLM 核心领域对象专用高信息密度摘要
    if cls_name == "Request" and hasattr(val, "request_id"):
        st = getattr(getattr(val, "status", None), "name", getattr(val, "status", "?"))
        comp = getattr(val, "num_computed_tokens", "?")
        tot = getattr(val, "num_tokens", "?")
        pre = getattr(val, "num_preemptions", 0)
        extra_pre = f", preempt={pre}" if pre else ""
        return f"Request(id={val.request_id!r}, st={st}, comp={comp}/{tot}{extra_pre})"

    if cls_name == "KVCacheBlock" and hasattr(val, "block_id"):
        has_h = getattr(val, "block_hash", None) is not None
        return f"Block(id={val.block_id}, ref={val.ref_cnt}, hashed={has_h})"

    if cls_name == "KVCacheBlocks" and hasattr(val, "blocks"):
        try:
            ids = val.get_block_ids()
            return f"KVCacheBlocks(ids={ids})"
        except Exception:
            return "KVCacheBlocks(...)"

    if cls_name == "SchedulerOutput" and hasattr(val, "total_num_scheduled_tokens"):
        new_n = len(getattr(val, "scheduled_new_reqs", ()))
        cached_r = getattr(val, "scheduled_cached_reqs", None)
        cached_n = getattr(cached_r, "num_reqs", 0) if cached_r is not None else 0
        sched_map = dict(list(getattr(val, "num_scheduled_tokens", {}).items())[:4])
        return (
            f"SchedulerOutput(new={new_n}, running={cached_n}, "
            f"toks={sched_map}, total={val.total_num_scheduled_tokens})"
        )

    if cls_name == "SamplingParams":
        return (
            f"SamplingParams(max_toks={getattr(val, 'max_tokens', '?')}, "
            f"temp={getattr(val, 'temperature', '?')})"
        )

    if _depth >= 2:
        return f"<{cls_name}>"

    if isinstance(val, dict):
        n = len(val)
        if n == 0:
            return "{}"
        items = []
        for k, v in list(val.items())[:3]:
            items.append(
                f"{summarize_value(k, 24, _depth + 1)}: "
                f"{summarize_value(v, 36, _depth + 1)}"
            )
        suffix = f", ...+{n - 3}" if n > 3 else ""
        res = "{" + ", ".join(items) + suffix + "}"
        return res if len(res) <= max_len else res[: max_len - 3] + "...}"

    if isinstance(val, (list, tuple, set)):
        n = len(val)
        open_b, close_b = (
            ("[", "]")
            if isinstance(val, list)
            else (("(", ")") if isinstance(val, tuple) else ("{", "}"))
        )
        if n == 0:
            return f"{open_b}{close_b}"
        seq = list(val)[:4]
        if all(isinstance(x, int) for x in seq) and n <= 12:
            return repr(val)
        items = [summarize_value(x, 36, _depth + 1) for x in seq]
        suffix = f", ...+{n - 4}" if n > 4 else ""
        res = f"{open_b}{', '.join(items)}{suffix}{close_b}"
        return res if len(res) <= max_len else res[: max_len - 4] + f"...{close_b}"

    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        fields = dataclasses.fields(val)[:3]
        parts = [
            f"{f.name}={summarize_value(getattr(val, f.name, None), 28, _depth + 1)}"
            for f in fields
        ]
        more = "..." if len(dataclasses.fields(val)) > 3 else ""
        return f"{cls_name}({', '.join(parts)}{more})"

    layer_name = getattr(val, "layer_name", None)
    if isinstance(layer_name, str):
        return f"<{cls_name} layer={layer_name}>"

    return f"<{cls_name}>"


class ExecutionTracer:
    """基于 sys.setprofile + threading.setprofile 的零入侵 Python 执行图录制器。"""

    def __init__(
        self,
        *,
        repo_root: Path,
        vllm_pkg_dir: Path,
        trace_file: Path,
        scope: str,
        include_paths: list[str],
        collapse_layers: bool,
        include_warmup: bool,
        include_c_calls: bool,
        max_depth: int,
        max_events: int,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.vllm_pkg_dir = vllm_pkg_dir.resolve()
        self.trace_file = trace_file
        self.scope = scope
        self.include_paths = [p.strip() for p in include_paths if p.strip()]
        self.collapse_layers = collapse_layers
        self.include_warmup = include_warmup
        self.include_c_calls = include_c_calls
        self.max_depth = max_depth
        self.max_events = max_events

        self._fp = trace_file.open("w", encoding="utf-8", buffering=1024 * 64)
        self._lock = threading.RLock()
        self._t0 = time.perf_counter()
        self._enabled = False
        self._pause_depth = 0
        self._truncated = False
        self._event_seq = 0

        self._code_cache: dict[CodeType, tuple[bool, str]] = {}
        self._obj_seq_counter: Counter[str] = Counter()
        self._obj_labels: dict[int, tuple[type, str]] = {}
        self._module_names: dict[int, str] = {}
        self._layer_indices: dict[int, int] = {}
        self._max_layer_index: int = -1

        self._tls = threading.local()

        self.func_call_counts: Counter[str] = Counter()
        self.func_self_time_ms: Counter[str] = Counter()
        self.visited_files_ordered: list[str] = []
        self._visited_files_set: set[str] = set()
        self.visited_classes_ordered: list[str] = []
        self._visited_classes_set: set[str] = set()

    def write_header(self, meta_lines: list[str]) -> None:
        with self._lock:
            self._fp.write("=" * 96 + "\n")
            for line in meta_lines:
                self._fp.write(f"# {line}\n")
            self._fp.write("=" * 96 + "\n\n")
            self._fp.flush()

    def mark_phase(self, title: str) -> None:
        now_ms = (time.perf_counter() - self._t0) * 1000.0
        with self._lock:
            self._fp.write(f"\n{'=' * 20} [+{now_ms:8.2f}ms] {title} {'=' * 20}\n")
            self._fp.flush()

    @contextlib.contextmanager
    def paused(self):
        self._pause_depth += 1
        try:
            yield
        finally:
            self._pause_depth -= 1

    def register_from_engine_core(self, engine_core: Any) -> None:
        """在 EngineCore 初始化阶段提前扫描模型 Module 名称与层索引。"""
        try:
            worker = engine_core.model_executor.driver_worker.worker
            model = worker.model_runner.model
        except Exception:
            return
        self._index_model(model)

    def register_model_modules(self, llm: Any) -> None:
        """扫描已加载的 PyTorch 模型，为每个 nn.Module 绑定可读层名与层号。"""
        try:
            engine_core = llm.llm_engine.engine_core.engine_core
            worker = engine_core.model_executor.driver_worker.worker
            model = worker.model_runner.model
        except Exception:
            return
        self._index_model(model)

    def _index_model(self, model: Any) -> None:
        max_idx = self._max_layer_index
        for name, mod in model.named_modules():
            if not name:
                name = "<root_model>"
            mod_id = id(mod)
            self._module_names[mod_id] = name
            m = LAYER_INDEX_RE.search(name)
            if m:
                idx = int(m.group(1))
                self._layer_indices[mod_id] = idx
                if idx > max_idx:
                    max_idx = idx
        self._max_layer_index = max_idx

    def start(self) -> None:
        if self._enabled:
            return
        self._enabled = True
        threading.setprofile(self._profile_hook)
        sys.setprofile(self._profile_hook)

    def stop(self) -> None:
        if not self._enabled:
            return
        self._enabled = False
        sys.setprofile(None)
        threading.setprofile(None)
        with self._lock:
            self._fp.flush()

    def close(self) -> None:
        self.stop()
        with self._lock:
            if not self._fp.closed:
                self._fp.close()

    def _classify_code(self, code: CodeType) -> tuple[bool, str]:
        cached = self._code_cache.get(code)
        if cached is not None:
            return cached

        func_name = code.co_name
        if func_name in NOISY_FUNC_NAMES or (
            func_name.startswith("__")
            and func_name.endswith("__")
            and func_name not in ("__init__", "__call__")
        ):
            res = (False, "")
            self._code_cache[code] = res
            return res

        raw_file = code.co_filename
        if not raw_file or raw_file.startswith("<"):
            res = (False, "")
            self._code_cache[code] = res
            return res

        try:
            abs_path = Path(raw_file).resolve()
        except Exception:
            res = (False, "")
            self._code_cache[code] = res
            return res

        if not abs_path.is_relative_to(self.vllm_pkg_dir):
            res = (False, "")
            self._code_cache[code] = res
            return res

        try:
            rel_str = abs_path.relative_to(self.repo_root).as_posix()
        except ValueError:
            rel_str = "vllm/" + abs_path.relative_to(self.vllm_pkg_dir).as_posix()

        if self.include_paths:
            keep = any(sub in rel_str for sub in self.include_paths)
        elif self.scope == "vllm_all":
            keep = True
        else:
            keep = rel_str.startswith(KV_FOCUS_PATH_PREFIXES)

        res = (keep, rel_str)
        self._code_cache[code] = res
        return res

    def _format_owner_and_func(
        self, frame: FrameType, rel_path: str
    ) -> tuple[str, str | None, int | None]:
        """返回 (可读调用主体与方法名, 类名或None, 层号或None)。"""
        code = frame.f_code
        func_name = code.co_name
        qual = getattr(code, "co_qualname", func_name)
        def_cls = qual.rsplit(".", 1)[0] if "." in qual else None

        f_locals = frame.f_locals
        if "self" in f_locals:
            self_obj = f_locals["self"]
            rt_type = type(self_obj)
            rt_cls = rt_type.__name__
            obj_id = id(self_obj)

            mod_name = self._module_names.get(obj_id)
            layer_idx = self._layer_indices.get(obj_id)
            if mod_name is None:
                ln = getattr(self_obj, "layer_name", None)
                if isinstance(ln, str):
                    mod_name = ln
                    m = LAYER_INDEX_RE.search(ln)
                    if m:
                        layer_idx = int(m.group(1))

            prev = self._obj_labels.get(obj_id)
            if prev is not None and prev[0] is rt_type:
                inst_tag = prev[1]
            else:
                self._obj_seq_counter[rt_cls] += 1
                seq_n = self._obj_seq_counter[rt_cls]
                inst_tag = f"#{seq_n}"
                self._obj_labels[obj_id] = (rt_type, inst_tag)

            if mod_name:
                owner = f"{rt_cls}{inst_tag}[{mod_name}]"
            else:
                owner = f"{rt_cls}{inst_tag}"

            if def_cls and def_cls != rt_cls and "<locals>" not in def_cls:
                return f"{owner}({def_cls}).{func_name}", rt_cls, layer_idx
            return f"{owner}.{func_name}", rt_cls, layer_idx

        if "cls" in f_locals and isinstance(f_locals["cls"], type):
            cls_name = f_locals["cls"].__name__
            return f"{cls_name}.{func_name}", cls_name, None

        mod_short = rel_path.removesuffix(".py").replace("/", ".")
        return f"{mod_short}::{qual}", def_cls, None

    def _format_call_args(self, frame: FrameType) -> str:
        code = frame.f_code
        total_named = code.co_argcount + code.co_kwonlyargcount
        varnames = code.co_varnames
        f_locals = frame.f_locals

        parts: list[str] = []
        for idx in range(total_named):
            name = varnames[idx]
            if idx == 0 and name in ("self", "cls"):
                continue
            if name in f_locals:
                parts.append(f"{name}={summarize_value(f_locals[name], 64)}")
            if len(parts) >= 5:
                if total_named - idx - 1 > 0:
                    parts.append("...")
                break

        idx_cursor = total_named
        if code.co_flags & inspect.CO_VARARGS and idx_cursor < len(varnames):
            vname = varnames[idx_cursor]
            idx_cursor += 1
            vval = f_locals.get(vname)
            if vval:
                parts.append(f"*{vname}={summarize_value(vval, 48)}")
        if code.co_flags & inspect.CO_VARKEYWORDS and idx_cursor < len(varnames):
            kname = varnames[idx_cursor]
            kval = f_locals.get(kname)
            if kval:
                parts.append(f"**{kname}={summarize_value(kval, 48)}")

        return ", ".join(parts)

    def _get_thread_state(self) -> dict[str, Any]:
        st = getattr(self._tls, "state", None)
        if st is None:
            st = {
                "stack": [],
                "mute_frame": None,
                "mute_reason": "",
                "muted_subcalls": 0,
                "collapsed_banner_emitted": False,
                "tname": threading.current_thread().name,
            }
            self._tls.state = st
        return st

    def _profile_hook(self, frame: FrameType, event: str, arg: Any) -> None:
        if not self._enabled or self._pause_depth > 0 or self._truncated:
            return

        if event == "call":
            st = self._get_thread_state()
            if st["mute_frame"] is not None:
                st["muted_subcalls"] += 1
                return

            keep, rel_path = self._classify_code(frame.f_code)
            if not keep:
                return

            stack = st["stack"]
            depth = len(stack)
            if depth >= self.max_depth:
                return

            label, cls_name, layer_idx = self._format_owner_and_func(frame, rel_path)
            func_name = frame.f_code.co_name

            # 折叠中间重复的 Transformer 层调用 (保留 layer 0 与最后一层完整展开)
            if (
                self.collapse_layers
                and layer_idx is not None
                and func_name
                in ("forward", "__call__", "get_kv_cache_spec", "get_attn_backend")
                and layer_idx > 0
                and (self._max_layer_index <= 1 or layer_idx < self._max_layer_index)
            ):
                st["mute_frame"] = frame
                st["mute_reason"] = "layer"
                st["muted_subcalls"] = 0
                if not st["collapsed_banner_emitted"]:
                    st["collapsed_banner_emitted"] = True
                    end_l = (
                        self._max_layer_index - 1
                        if self._max_layer_index > 1
                        else layer_idx
                    )
                    indent = "  " * depth
                    now_ms = (time.perf_counter() - self._t0) * 1000.0
                    self._emit_line(
                        f"{now_ms:9.3f}ms [{st['tname']}] {indent}"
                        f"... [collapsed middle layers 1..{end_l} "
                        f"(identical call graph to layer 0)] ..."
                    )
                return

            if layer_idx == 0 or (
                self._max_layer_index > 0 and layer_idx == self._max_layer_index
            ):
                st["collapsed_banner_emitted"] = False

            args_str = self._format_call_args(frame)
            now = time.perf_counter()
            now_ms = (now - self._t0) * 1000.0
            indent = "  " * depth
            lineno = frame.f_lineno

            self._emit_line(
                f"{now_ms:9.3f}ms [{st['tname']}] {indent}-> "
                f"{label}({args_str})  @ {rel_path}:{lineno}"
            )

            stat_key = (
                f"{cls_name}.{func_name}"
                if cls_name
                else f"{rel_path}:{func_name}"
            )
            self.func_call_counts[stat_key] += 1
            if rel_path not in self._visited_files_set:
                self._visited_files_set.add(rel_path)
                self.visited_files_ordered.append(rel_path)
            if cls_name and cls_name not in self._visited_classes_set:
                self._visited_classes_set.add(cls_name)
                self.visited_classes_ordered.append(cls_name)

            stack.append((frame, label, stat_key, now))

            # 对假数据热身/显存探测入口：记录完入口与返回值，自动静音内部成千上万次假跑子调用
            if not self.include_warmup and func_name in DUMMY_WARMUP_METHODS:
                st["mute_frame"] = frame
                st["mute_reason"] = "warmup"
                st["muted_subcalls"] = 0

        elif event == "return":
            st = self._get_thread_state()
            if st["mute_frame"] is not None:
                if frame is not st["mute_frame"]:
                    return
                mute_reason = st["mute_reason"]
                skipped = st["muted_subcalls"]
                st["mute_frame"] = None
                st["mute_reason"] = ""
                st["muted_subcalls"] = 0
                if mute_reason == "layer":
                    return
                # warmup 入口自身在 stack 栈顶，继续向下输出其返回值与总耗时
            else:
                skipped = 0

            stack = st["stack"]
            if not stack or stack[-1][0] is not frame:
                # 若异常/提前介入导致栈尾非当前 frame，安全回溯对齐
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx][0] is frame:
                        del stack[idx + 1 :]
                        break
                else:
                    return

            _, label, stat_key, start_t = stack.pop()
            now = time.perf_counter()
            dur_ms = (now - start_t) * 1000.0
            now_ms = (now - self._t0) * 1000.0
            self.func_self_time_ms[stat_key] += dur_ms

            indent = "  " * len(stack)
            ret_str = summarize_value(arg, 84)
            skip_note = (
                f" (skipped {skipped} internal warmup sub-calls)" if skipped else ""
            )
            self._emit_line(
                f"{now_ms:9.3f}ms [{st['tname']}] {indent}<- "
                f"{label} => {ret_str}  [{dur_ms:.3f}ms]{skip_note}"
            )

        elif event == "c_call" and self.include_c_calls:
            st = self._get_thread_state()
            if st["mute_frame"] is not None or not st["stack"]:
                return
            if st["stack"][-1][0] is not frame:
                return
            c_name = getattr(arg, "__qualname__", getattr(arg, "__name__", ""))
            if not c_name or c_name in ("len", "isinstance", "getattr", "hasattr"):
                return
            now_ms = (time.perf_counter() - self._t0) * 1000.0
            indent = "  " * len(st["stack"])
            self._emit_line(
                f"{now_ms:9.3f}ms [{st['tname']}] {indent}.. [C-CALL] {c_name}"
            )

    def _emit_line(self, body: str) -> None:
        with self._lock:
            if self._truncated:
                return
            self._event_seq += 1
            if self._event_seq > self.max_events:
                self._truncated = True
                self._fp.write(
                    f"\n[WARN] Reached max_events={self.max_events}, trace truncated. "
                    "Pass --max-events <N> or use --scope kv_focus.\n"
                )
                self._fp.flush()
                return
            self._fp.write(f"{self._event_seq:06d} {body}\n")


def install_kv_semantic_hooks(
    kv_log_fp: Any, tracer: ExecutionTracer, trace_phase: str
) -> None:
    """挂载高层语义事件钩子（产出 kv_events.log 目录导航，并精确控制 kv_init+generate 录制窗口）。"""
    from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
        ExampleConnector,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
        SimpleCPUOffloadConnector,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore

    t0 = time.perf_counter()
    step_counter = 0

    def emit_kv(tag: str, msg: str) -> None:
        ms = (time.perf_counter() - t0) * 1000.0
        line = f"[+{ms:8.2f}ms] [seq~{tracer._event_seq:06d}] [{tag}] {msg}\n"
        kv_log_fp.write(line)
        kv_log_fp.flush()

    if trace_phase == "kv_init+generate":
        orig_init_kv = EngineCore._initialize_kv_caches

        @functools.wraps(orig_init_kv)
        def wrapped_init_kv(self, vllm_config):
            tracer.register_from_engine_core(self)
            tracer.mark_phase("PHASE 1: EngineCore._initialize_kv_caches")
            emit_kv("KV-INIT-START", "Starting 5-step KV Cache handshake & allocation")
            tracer.start()
            try:
                cfg = orig_init_kv(self, vllm_config)
                with tracer.paused():
                    emit_kv(
                        "KV-INIT-DONE",
                        f"num_blocks={cfg.num_blocks}, layout={cfg.kv_cache_layout}",
                    )
                return cfg
            finally:
                tracer.stop()

        EngineCore._initialize_kv_caches = wrapped_init_kv

    orig_sched = Scheduler.schedule
    orig_get_comp = KVCacheManager.get_computed_blocks
    orig_alloc = KVCacheManager.allocate_slots
    orig_free = KVCacheManager.free
    orig_preempt = Scheduler._preempt_request

    @functools.wraps(orig_sched)
    def wrapped_sched(self, *a, **kw):
        nonlocal step_counter
        out = orig_sched(self, *a, **kw)
        with tracer.paused():
            if out.total_num_scheduled_tokens > 0:
                step_counter += 1
                emit_kv(
                    f"STEP-{step_counter:03d}",
                    f"scheduled_toks={dict(out.num_scheduled_tokens)} "
                    f"total={out.total_num_scheduled_tokens} "
                    f"free_blocks={self.kv_cache_manager.block_pool.get_num_free_blocks()}",
                )
        return out

    @functools.wraps(orig_get_comp)
    def wrapped_get_comp(self, request):
        blocks, hits, boundary = orig_get_comp(self, request)
        with tracer.paused():
            if hits > 0:
                emit_kv(
                    "GPU-APC-HIT",
                    f"req={request.request_id} hit_tokens={hits} "
                    f"reused_blocks={blocks.get_block_ids()}",
                )
        return blocks, hits, boundary

    @functools.wraps(orig_alloc)
    def wrapped_alloc(self, request, num_new_tokens, *a, **kw):
        res = orig_alloc(self, request, num_new_tokens, *a, **kw)
        with tracer.paused():
            all_blks = [
                [b.block_id for b in mgr.req_to_blocks.get(request.request_id, [])]
                for mgr in self.coordinator.single_type_managers
            ]
            emit_kv(
                "ALLOC-SLOTS",
                f"req={request.request_id} comp={request.num_computed_tokens} "
                f"+new_toks={num_new_tokens} -> new_blocks={res.get_block_ids() if res else 'OOM(None)'} "
                f"req_table={all_blks} free_left={self.block_pool.get_num_free_blocks()}",
            )
        return res

    @functools.wraps(orig_free)
    def wrapped_free(self, request):
        orig_free(self, request)
        with tracer.paused():
            emit_kv(
                "FREE-REQ",
                f"req={request.request_id} free_blocks_now={self.block_pool.get_num_free_blocks()} "
                f"cached_hash_entries={len(self.block_pool.cached_block_hash_to_block)}",
            )

    @functools.wraps(orig_preempt)
    def wrapped_preempt(self, request, *a, **kw):
        with tracer.paused():
            emit_kv(
                "PREEMPT",
                f"req={request.request_id} computed_before={request.num_computed_tokens} "
                f"preempt_cnt={request.num_preemptions + 1}",
            )
        return orig_preempt(self, request, *a, **kw)

    Scheduler.schedule = wrapped_sched
    KVCacheManager.get_computed_blocks = wrapped_get_comp
    KVCacheManager.allocate_slots = wrapped_alloc
    KVCacheManager.free = wrapped_free
    Scheduler._preempt_request = wrapped_preempt

    # GPU BlockTables 槽位映射钩子 (若当前是 GPU 场景)
    try:
        from vllm.v1.worker.gpu.block_table import BlockTables

        orig_slot_map = BlockTables.compute_slot_mappings

        @functools.wraps(orig_slot_map)
        def wrapped_slot_map(
            self, idx_mapping, query_start_loc, positions, num_tokens_padded, out=None
        ):
            slots = orig_slot_map(
                self,
                idx_mapping,
                query_start_loc,
                positions,
                num_tokens_padded,
                out=out,
            )
            if tracer._enabled:
                with tracer.paused():
                    n_act = int(positions.shape[0])
                    if 0 < n_act <= 96:
                        valid_slots = [s for s in slots[0, :n_act].tolist() if s >= 0]
                        if valid_slots:
                            emit_kv(
                                "SLOT-MAP",
                                f"toks={len(valid_slots)} "
                                f"pos={positions[: len(valid_slots)].tolist()} "
                                f"slots={valid_slots}",
                            )
            return slots

        BlockTables.compute_slot_mappings = wrapped_slot_map
    except Exception:
        pass

    # 三大 KVConnector 外部命中钩子
    for conn_cls, tag_name in (
        (OffloadingConnector, "NATIVE-OFFLOAD-HIT"),
        (SimpleCPUOffloadConnector, "SIMPLE-OFFLOAD-HIT"),
        (ExampleConnector, "EXAMPLE-DISK-HIT"),
    ):
        orig_match = conn_cls.get_num_new_matched_tokens

        def _make_match_wrapper(fn, tag):
            @functools.wraps(fn)
            def _wrapped(self, request, num_computed_tokens):
                ext_toks, is_async = fn(self, request, num_computed_tokens)
                if ext_toks:
                    emit_kv(
                        tag,
                        f"req={request.request_id} gpu_hit={num_computed_tokens} "
                        f"ext_hit_tokens={ext_toks} async_load={is_async}",
                    )
                return ext_toks, is_async

            return _wrapped

        conn_cls.get_num_new_matched_tokens = _make_match_wrapper(orig_match, tag_name)


def resolve_default_model_and_dtype(
    args: argparse.Namespace, eff_device: str
) -> tuple[str, str]:
    dtype = args.dtype
    if dtype == "auto":
        dtype = "float32" if eff_device == "cpu" else "float16"

    if args.model:
        return args.model, dtype

    if eff_device == "cpu":
        for cand in (
            Path("/data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct"),
            Path("/data/paul/work/p40-ai/models/tiny-random-LlamaForCausalLM"),
        ):
            if cand.is_dir():
                return str(cand), dtype
        return "hmellor/tiny-random-LlamaForCausalLM", dtype

    return "Qwen/Qwen3-0.6B", dtype


def build_case_llm_kwargs(
    args: argparse.Namespace, eff_device: str, model: str, dtype: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """根据所选 Case 组装 LLM 初始化参数与临时目录上下文。"""
    from vllm.config import KVTransferConfig

    case = args.case
    ctx: dict[str, Any] = {}

    if eff_device == "cpu" and case in (
        "rocm-attn",
        "offload-native",
        "simple-cpu-offload",
    ):
        raise SystemExit(
            f"[SKIP/ERROR] Case '{case}' 依赖 ROCm/CUDA GPU 算子或 hipMemcpyBatchAsync，"
            f"请在 RX 9070 XT 机器上运行（当前检测设备为 cpu）。"
        )

    default_blocks = {
        "prefill-decode": 32,
        "rocm-attn": 32,
        "block32": 24,
        "chunked-prefill": 32,
        "prefix-cache": 32,
        "preempt": 12,
        "offload-native": 16,
        "simple-cpu-offload": 16,
        "example-connector": 32,
    }[case]

    default_block_size = 32 if (case == "block32" or eff_device == "cpu") else 16
    block_size = args.block_size or default_block_size
    num_blocks = args.num_gpu_blocks or default_blocks
    max_batched = args.max_num_batched_tokens or (
        32 if case == "chunked-prefill" else 128
    )

    kwargs: dict[str, Any] = {
        "model": model,
        "dtype": dtype,
        "enforce_eager": True,
        "block_size": block_size,
        "max_model_len": 256,
        "max_num_seqs": 4,
        "max_num_batched_tokens": max_batched,
        "enable_prefix_caching": (case != "example-connector"),
    }

    if eff_device != "cpu" or args.num_gpu_blocks is not None or case == "preempt":
        kwargs["num_gpu_blocks_override"] = num_blocks
    if eff_device != "cpu":
        kwargs["gpu_memory_utilization"] = 0.5

    # 注意力后端选择
    if args.attention_backend:
        kwargs["attention_backend"] = args.attention_backend
    elif eff_device == "rocm":
        kwargs["attention_backend"] = (
            "ROCM_ATTN" if case == "rocm-attn" else "TRITON_ATTN"
        )

    # 三大 KV Offload / KVConnector 配置注入
    if case == "offload-native":
        kwargs["kv_offloading_size"] = 0.25
        kwargs["kv_offloading_backend"] = "native"

    elif case == "simple-cpu-offload":
        extra: dict[str, Any] = {
            "cpu_bytes_to_use": 256 * 1024 * 1024,
            "lazy_offload": bool(args.lazy_offload),
            "kv_offload_backend": args.simple_offload_backend,
        }
        if args.simple_offload_backend == "disk":
            disk_dir = Path("/tmp/vllm_trace_simple_disk_kv")
            shutil.rmtree(disk_dir, ignore_errors=True)
            disk_dir.mkdir(parents=True, exist_ok=True)
            extra["disk_path"] = str(disk_dir)
            extra["disk_capacity_bytes"] = 512 * 1024 * 1024
            ctx["cleanup_dir"] = disk_dir
        kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="SimpleCPUOffloadConnector",
            kv_role="kv_both",
            kv_connector_extra_config=extra,
        )

    elif case == "example-connector":
        storage_dir = Path("/tmp/vllm_trace_example_kv")
        shutil.rmtree(storage_dir, ignore_errors=True)
        storage_dir.mkdir(parents=True, exist_ok=True)
        ctx["storage_dir"] = storage_dir
        kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"shared_storage_path": str(storage_dir)},
        )

    return kwargs, ctx


def run_case_workload(
    case: str,
    llm: Any,
    tracer: ExecutionTracer,
    block_size: int,
) -> list[str]:
    """执行指定 Case 的请求序列，返回输出摘要文本列表。"""
    from vllm import SamplingParams, TokensPrompt

    notes: list[str] = []

    if case in ("prefill-decode", "rocm-attn", "block32"):
        # 让初始 Prompt 占 1 个满块 + 4 个尾部词；随后生成 block_size 个词，必定填满第 2 块并跨入第 3 块！
        p_len = block_size + 4
        gen_len = block_size
        tracer.mark_phase(
            f"CASE [{case}]: {p_len}-token Prefill + {gen_len}-token Decode (cross block boundary)"
        )
        prompt = TokensPrompt(prompt_token_ids=[100 + i for i in range(p_len)])
        params = SamplingParams(temperature=0.0, max_tokens=gen_len, ignore_eos=True)
        out = llm.generate([prompt], params, use_tqdm=False)[0]
        notes.append(
            f"prompt_len={p_len}, generated_tokens={list(out.outputs[0].token_ids)}"
        )

    elif case == "chunked-prefill":
        # req_0 (20 词) 第 1 拍进入 Decode；req_1 (70 词) 在单步预算 32 下被切成多拍 Chunked Prefill 与 req_0 混合同批执行
        tracer.mark_phase(
            "CASE [chunked-prefill]: Mixed Decode (req_0) + Multi-step Chunked Prefill (req_1, 70 toks, budget=32)"
        )
        p_short = TokensPrompt(prompt_token_ids=[100 + i for i in range(20)])
        p_long = TokensPrompt(prompt_token_ids=[300 + i for i in range(70)])
        params = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
        outs = llm.generate([p_short, p_long], params, use_tqdm=False)
        for idx, o in enumerate(outs):
            notes.append(f"req[{idx}] out_len={len(o.outputs[0].token_ids)}")

    elif case == "prefix-cache":
        shared_len = block_size * 2
        shared_prefix = [200 + i for i in range(shared_len)]
        p1 = TokensPrompt(prompt_token_ids=shared_prefix + [501, 502, 503, 504])
        p2 = TokensPrompt(prompt_token_ids=shared_prefix + [601, 602, 603, 604])
        params = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)

        tracer.mark_phase(
            f"CASE [prefix-cache] Round 1: Cold Prefill ({shared_len + 4} toks -> cache 2 full blocks)"
        )
        out1 = llm.generate([p1], params, use_tqdm=False)[0]
        notes.append(f"round1 out={list(out1.outputs[0].token_ids)}")

        tracer.mark_phase(
            f"CASE [prefix-cache] Round 2: Warm Prefill (expect {shared_len}-token zero-copy GPU APC hit)"
        )
        out2 = llm.generate([p2], params, use_tqdm=False)[0]
        notes.append(f"round2 out={list(out2.outputs[0].token_ids)}")

    elif case == "preempt":
        # 12 个总块(扣除 null_block 剩 11 个可用块)：
        # 3 条并发请求每条初始占 2 块(共 6 块)，各自继续生成 2*block_size+4 词(每条需扩至 4 块，3*4=12 > 11) -> 必触发抢占与重算！
        p_len = block_size + 4
        gen_len = block_size * 2 + 4
        tracer.mark_phase(
            f"CASE [preempt]: 3 concurrent requests (prompt={p_len}, gen={gen_len}) on 12-block pool -> force Preemption"
        )
        prompts = [
            TokensPrompt(prompt_token_ids=[300 + r * 100 + i for i in range(p_len)])
            for r in range(3)
        ]
        params = SamplingParams(temperature=0.0, max_tokens=gen_len, ignore_eos=True)
        outs = llm.generate(prompts, params, use_tqdm=False)
        for idx, o in enumerate(outs):
            notes.append(f"req[{idx}] out_len={len(o.outputs[0].token_ids)}")

    elif case in ("offload-native", "simple-cpu-offload"):
        target_prefix = [700 + i for i in range(block_size * 3)]
        p_store = TokensPrompt(prompt_token_ids=target_prefix + [901, 902, 903, 904])
        params = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)

        tracer.mark_phase(
            f"CASE [{case}] Step 1: Populate GPU KV & async offload {len(target_prefix)} prefix tokens to CPU"
        )
        out_s = llm.generate([p_store], params, use_tqdm=False)[0]
        notes.append(f"step1_store out={list(out_s.outputs[0].token_ids)}")

        tracer.mark_phase(
            f"CASE [{case}] Step 2: Evict small 16-block GPU pool with 4 unrelated {block_size * 5}-token requests"
        )
        flush_prompts = [
            TokensPrompt(
                prompt_token_ids=[1000 + r * 300 + i for i in range(block_size * 5)]
            )
            for r in range(4)
        ]
        llm.generate(flush_prompts, params, use_tqdm=False)

        tracer.mark_phase(
            f"CASE [{case}] Step 3: Re-send target prefix -> expect GPU miss + CPU Offload H2D reload hit!"
        )
        p_reload = TokensPrompt(prompt_token_ids=target_prefix + [991, 992, 993, 994])
        out_r = llm.generate([p_reload], params, use_tqdm=False)[0]
        notes.append(f"step3_reload out={list(out_r.outputs[0].token_ids)}")

    elif case == "example-connector":
        # 关闭本地 GPU APC，干净用 2 轮直击 ExampleConnector：Round 1 逐层存 safetensors -> Round 2 从 safetensors 同步注入显存
        shared_prefix = [800 + i for i in range(block_size * 2)]
        p1 = TokensPrompt(prompt_token_ids=shared_prefix + [911, 912, 913, 914])
        p2 = TokensPrompt(prompt_token_ids=shared_prefix + [921, 922, 923, 924])
        params = SamplingParams(temperature=0.0, max_tokens=3, ignore_eos=True)

        tracer.mark_phase(
            "CASE [example-connector] Round 1: Save per-layer KV Cache to /tmp safetensors via save_kv_layer"
        )
        out1 = llm.generate([p1], params, use_tqdm=False)[0]
        notes.append(f"round1_disk_save out={list(out1.outputs[0].token_ids)}")

        tracer.mark_phase(
            "CASE [example-connector] Round 2: Re-send shared prefix -> hit ExampleConnector disk safetensors via start_load_kv!"
        )
        out2 = llm.generate([p2], params, use_tqdm=False)[0]
        notes.append(f"round2_disk_load out={list(out2.outputs[0].token_ids)}")

    return notes


def write_summary_md(
    summary_path: Path,
    *,
    case: str,
    eff_device: str,
    llm_kwargs: dict[str, Any],
    tracer: ExecutionTracer,
    notes: list[str],
    elapsed_s: float,
) -> None:
    lines: list[str] = [
        f"# Execution Trace Summary: `{case}`",
        "",
        "## 1. 运行配置元数据",
        f"- **Case**: `{case}`",
        f"- **Device**: `{eff_device}`",
        f"- **Total Recorded Events**: `{tracer._event_seq}` (truncated={tracer._truncated})",
        f"- **Wall Time**: `{elapsed_s:.2f}s`",
        f"- **LLM Kwargs**: `{llm_kwargs}`",
        f"- **Workload Output**: `{notes}`",
        "",
        "## 2. 按首次触发顺序经过的源码文件清单（阅读路线图）",
    ]
    for idx, fpath in enumerate(tracer.visited_files_ordered, 1):
        lines.append(f"{idx}. `{fpath}`")

    lines.extend(
        [
            "",
            "## 3. 按首次触发顺序参与的核心类清单",
            ", ".join(f"`{c}`" for c in tracer.visited_classes_ordered) or "(none)",
            "",
            "## 4. 调用频次 Top 30 方法统计",
            "| 排名 | 类.方法 | 调用次数 | 累计包含耗时 (ms) |",
            "|---:|:---|---:|---:|",
        ]
    )
    for rank, (fn_key, cnt) in enumerate(tracer.func_call_counts.most_common(30), 1):
        t_ms = tracer.func_self_time_ms[fn_key]
        lines.append(f"| {rank} | `{fn_key}` | {cnt} | {t_ms:.2f} |")

    lines.append("")
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def run_single_case(args: argparse.Namespace) -> Path:
    eff_device = detect_effective_device(args.device)
    configure_env_before_import(args, eff_device)
    model, dtype = resolve_default_model_and_dtype(args, eff_device)

    import torch
    import vllm
    from vllm import LLM

    vllm_pkg_dir = Path(vllm.__file__).resolve().parent
    repo_root = vllm_pkg_dir.parent

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{args.tag}" if args.tag else ""
    run_dir = (args.out_dir / f"{ts}_{args.case}{suffix}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    trace_path = run_dir / "trace.log"
    kv_events_path = run_dir / "kv_events.log"
    summary_path = run_dir / "summary.md"

    llm_kwargs, _ctx = build_case_llm_kwargs(args, eff_device, model, dtype)
    effective_block_size = int(llm_kwargs["block_size"])

    tracer = ExecutionTracer(
        repo_root=repo_root,
        vllm_pkg_dir=vllm_pkg_dir,
        trace_file=trace_path,
        scope=args.scope,
        include_paths=args.include_paths.split(",") if args.include_paths else [],
        collapse_layers=not args.no_collapse_layers,
        include_warmup=args.include_warmup,
        include_c_calls=args.include_c_calls,
        max_depth=args.max_depth,
        max_events=args.max_events,
    )

    dev_desc = (
        torch.cuda.get_device_name(0)
        if eff_device in ("rocm", "cuda") and torch.cuda.is_available()
        else eff_device
    )
    tracer.write_header(
        [
            f"vLLM Execution Trace ({vllm.__version__})",
            f"Source Tree : {vllm_pkg_dir}",
            f"PyTorch     : {torch.__version__} (hip={getattr(torch.version, 'hip', None)})",
            f"Device      : {eff_device} ({dev_desc})",
            f"Case        : {args.case}",
            f"Scope       : {args.scope} | Phase: {args.trace_phase} | CollapseLayers: {not args.no_collapse_layers}",
            f"LLM Kwargs  : {llm_kwargs}",
        ]
    )

    t_start = time.perf_counter()
    with kv_events_path.open("w", encoding="utf-8") as kv_fp:
        kv_fp.write(f"# High-level KV Semantic Timeline — case={args.case}\n\n")
        install_kv_semantic_hooks(kv_fp, tracer, args.trace_phase)

        print(f"==> [{args.case}] Initializing LLM -> {run_dir}", flush=True)
        if args.trace_phase == "all":
            tracer.mark_phase("PHASE 0: LLM.__init__")
            tracer.start()

        try:
            llm = LLM(**llm_kwargs)
            tracer.register_model_modules(llm)

            tracer.start()
            notes = run_case_workload(args.case, llm, tracer, effective_block_size)
        finally:
            tracer.close()

    elapsed_s = time.perf_counter() - t_start
    write_summary_md(
        summary_path,
        case=args.case,
        eff_device=eff_device,
        llm_kwargs=llm_kwargs,
        tracer=tracer,
        notes=notes,
        elapsed_s=elapsed_s,
    )

    # 关闭分布式通信组以便干净退出
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel

        destroy_model_parallel()
    except Exception:
        pass

    trace_kb = trace_path.stat().st_size / 1024.0
    print(
        f"==> [{args.case}] Done in {elapsed_s:.2f}s! "
        f"events={tracer._event_seq} ({trace_kb:.1f} KiB)\n"
        f"    - Full Call Trace : {trace_path}\n"
        f"    - KV Timeline     : {kv_events_path}\n"
        f"    - Execution Map   : {summary_path}",
        flush=True,
    )
    return run_dir


def run_suite(args: argparse.Namespace) -> None:
    eff_device = detect_effective_device(args.device)
    cases = [
        c
        for c in ALL_SINGLE_CASES
        if not (
            eff_device == "cpu"
            and c in ("rocm-attn", "offload-native", "simple-cpu-offload")
        )
    ]

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    suite_dir = (args.out_dir / f"suite_{ts}_{eff_device}").resolve()
    suite_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"==> Running trace suite ({len(cases)} cases) into {suite_dir} ...",
        flush=True,
    )

    results: list[tuple[str, str, Path | None]] = []
    passthrough_argv: list[str] = []
    skip_next = False
    raw_argv = sys.argv[1:]
    for i, tok in enumerate(raw_argv):
        if skip_next:
            skip_next = False
            continue
        if tok in ("--case", "--out-dir"):
            skip_next = True
            continue
        if tok.startswith(("--case=", "--out-dir=")):
            continue
        passthrough_argv.append(tok)

    for idx, case_name in enumerate(cases, 1):
        print(f"\n[{idx}/{len(cases)}] >>> Launching isolated subprocess for case: {case_name}", flush=True)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--case",
            case_name,
            "--out-dir",
            str(suite_dir),
            *passthrough_argv,
        ]
        proc = subprocess.run(cmd, check=False)
        subdirs = sorted(suite_dir.glob(f"*_{case_name}*"))
        latest_sub = subdirs[-1] if subdirs else None
        status = "OK" if proc.returncode == 0 else f"FAILED(rc={proc.returncode})"
        results.append((case_name, status, latest_sub))

    index_lines = [
        f"# vLLM v0.30.0 Trace Suite Index (`{eff_device}`)",
        "",
        "| Case | Status | Trace Directory |",
        "|:---|:---|:---|",
    ]
    for cname, st, sdir in results:
        rel = sdir.name if sdir else "-"
        index_lines.append(f"| `{cname}` | `{st}` | `{rel}/` |")
    (suite_dir / "INDEX.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    tar_path = suite_dir.with_suffix(".tar.gz")
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(suite_dir, arcname=suite_dir.name)

    tar_mb = tar_path.stat().st_size / (1024 * 1024)
    print(
        f"\n{'=' * 72}\n"
        f"Suite finished! Portable archive ready to copy to workstation:\n"
        f"  {tar_path} ({tar_mb:.2f} MiB)\n"
        f"{'=' * 72}",
        flush=True,
    )


def main() -> None:
    args = build_parser().parse_args()
    if args.case == "suite":
        run_suite(args)
    else:
        run_single_case(args)


if __name__ == "__main__":
    main()
EOF
chmod +x ~/work/ai/src/vllm-v030/docs/notes/vllm_case_tracer.py
```

---

## 3. 单卡 9 大核心 Case 设计与一键运行命令

在 RX 9070 XT 终端先设置好公共环境变量（默认复用 `~/work/ai/hf-cache` 中的 `Qwen/Qwen3-0.6B`，并将所有 Trace 输出集中存放在 `~/work/ai/logs/vllm-v030-traces`）：

```bash
cd ~/work/ai/src/vllm-v030
source .venv-v030-rocm/bin/activate

export HIP_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/opt/rocm-7.2.1/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="$HOME/work/ai/hf-cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OUT_ROOT="$HOME/work/ai/logs/vllm-v030-traces"
mkdir -p "$OUT_ROOT"
```

### 3.1 懒人首选：一条命令跑齐全部 9 个单卡场景并自动打包 `.tar.gz`

如果你在 9070 XT 机器旁只有几分钟时间，直接跑 `suite` 模式——脚本会为每个 Case 启动独立隔离的子进程依次跑完（自动回收显存零干扰），生成 `INDEX.md` 并打包成一个几 MB 的 `.tar.gz` 文件供你直接拷走：

```bash
python docs/notes/vllm_case_tracer.py \
  --case suite \
  --model Qwen/Qwen3-0.6B \
  --out-dir "$OUT_ROOT"
```

### 3.2 按需单独运行某一个 Case（及自定义参数变体）

每个单独 Case 耗时仅 **约 5 ~ 15 秒**：

#### Case 1：`prefill-decode`（基础分页分配 + 填满块打 Hash + 跨块边界扩块）
- **机制覆盖**：`block_size=16` 下输入 20 tokens（占满 `Block 1` 的 16 格 + `Block 2` 前 4 格），随后连续 Decode 16 步（前 12 步填满 `Block 2` 触发 `cache_full_blocks` 打 Hash 入表，第 13 步跨块边界触发 `get_new_blocks` 弹出 `Block 3`）。
```bash
python docs/notes/vllm_case_tracer.py --case prefill-decode --out-dir "$OUT_ROOT"
```

#### Case 2：`rocm-attn`（切换 AMD 原生 `ROCM_ATTN` 后端对比 `TRITON_ATTN`）
- **机制覆盖**：同样工作负载，将注意力后端从 `TRITON_ATTN` 切换为 `ROCM_ATTN`（观察 `RocmAttentionBackend.customize_spec`、`LHBNC` 物理布局决议、以及 `RocmAttentionImpl.forward` 分派差异）。
```bash
python docs/notes/vllm_case_tracer.py --case rocm-attn --out-dir "$OUT_ROOT"
```

#### Case 3：`block32`（切换大页 `block_size=32` 观察页表与槽位算术变化）
- **机制覆盖**：观察 `FullAttentionSpec.page_size_bytes` 翻倍、`BlockTables.compute_slot_mappings` 中 `block_id * 32 + offset` 的映射变化。
```bash
python docs/notes/vllm_case_tracer.py --case block32 --out-dir "$OUT_ROOT"
```

#### Case 4：`chunked-prefill`（单卡压小预算强制触发“老请求 Decode + 长请求分片 Prefill”混合批）
- **机制覆盖**：设置 `max_num_batched_tokens=32`，并发提交 20-token 短请求与 70-token 长请求。短请求第 2 拍进入 1-token Decode，长请求在同批内被切成 `12 + 31 + 27` 三拍增量分配物理块并与 Decode 混合前向。
```bash
python docs/notes/vllm_case_tracer.py --case chunked-prefill --out-dir "$OUT_ROOT"
```

#### Case 5：`prefix-cache`（GPU Automatic Prefix Caching 惰性保留与零拷贝 `touch` 复活）
- **机制覆盖**：Round 1 跑完释放后满块保留在 `FreeKVCacheBlockQueue`（`ref=0, hashed=True`）；Round 2 发送同前缀请求，触发 `get_computed_blocks` $\rightarrow$ `BlockHashToBlockMap.get_one_block` $\rightarrow$ `BlockPool.touch` 从空闲队列 O(1) 摘出并恢复 `ref=1`，仅计算尾部 4 个新词。
```bash
python docs/notes/vllm_case_tracer.py --case prefix-cache --out-dir "$OUT_ROOT"
```

#### Case 6：`preempt`（单卡压小物理块池 `num_gpu_blocks=12` 强制触发抢占与 APC 恢复）
- **机制覆盖**：仅留 11 个可用物理块，并发跑 3 条长生成请求直至空闲块耗尽，触发 `Scheduler._preempt_request` 零 Swap 释放队尾请求物理块；待前序请求完成后，观察被抢占请求重新入队并通过未覆写块命中 APC 或重算恢复。
```bash
python docs/notes/vllm_case_tracer.py --case preempt --out-dir "$OUT_ROOT"
```

#### Case 7：`offload-native`（vLLM V1 原生 `OffloadingConnector` 分层卸载与异步换入）
- **机制覆盖**：开启 `kv_offloading_size=0.25` GiB + `kv_offloading_backend="native"`，限制 GPU 仅 16 个物理块。Step 1 写入前缀并异步备份至 CPU 锁页内存 $\rightarrow$ Step 2 用 4 条无关长请求把 GPU 15 个可用块全部覆写冲刷 $\rightarrow$ Step 3 重发前缀触发 `OffloadingConnector` + `CPUOffloadingWorker` (`ops.swap_blocks_batch`) 从 CPU 异步 H2D 换入显存。
```bash
python docs/notes/vllm_case_tracer.py --case offload-native --out-dir "$OUT_ROOT"
```

#### Case 8：`simple-cpu-offload`（`SimpleCPUOffloadConnector` + 后台线程 `hipMemcpyBatchAsync` DMA）
- **机制覆盖**：覆盖 Eager 卸载、Lazy 卸载（加 `--lazy-offload`）以及本地磁盘卸载（加 `--simple-offload-backend disk`）。由于追踪器同时挂载了 `threading.setprofile`，在 `trace.log` 中能同时看到主推理线程与后台守护线程 `[Thread-1 (_copy_loop)]` 调用 `cuda_mem_ops.copy_blocks` (`hipMemcpyBatchAsync`) 的完整交互！
```bash
# 8a) 默认 Eager CPU 锁页内存卸载
python docs/notes/vllm_case_tracer.py --case simple-cpu-offload --tag eager_cpu --out-dir "$OUT_ROOT"

# 8b) Lazy LRU 游标扫描按需卸载
python docs/notes/vllm_case_tracer.py --case simple-cpu-offload --lazy-offload --tag lazy_cpu --out-dir "$OUT_ROOT"

# 8c) Disk 二级缓存后端
python docs/notes/vllm_case_tracer.py --case simple-cpu-offload --simple-offload-backend disk --tag disk --out-dir "$OUT_ROOT"
```

#### Case 9：`example-connector`（最小参考实现 `ExampleConnector` 本地 safetensors 同步存取闭环）
- **机制覆盖**：Round 1 在每层注意力算完后经装饰器触发 `ExampleConnector.save_kv_layer` 抽出槽位写成 `/tmp/vllm_trace_example_kv/.../*.safetensors`；Round 2 在前向启动前由 `KVConnectorModelRunnerMixin` 调用 `ExampleConnector.start_load_kv` 读回 safetensors 直接灌入各层 Paged KV 显存。
```bash
python docs/notes/vllm_case_tracer.py --case example-connector --out-dir "$OUT_ROOT"
```

### 3.3 高阶过滤与全栈底层串联参数（按需选用）

- **录制整个 `vllm/` 全部模块（含 `config`、`compilation`、`platforms`、`linear` 等）**：
  ```bash
  python docs/notes/vllm_case_tracer.py --case prefill-decode --scope vllm_all --trace-phase all --out-dir "$OUT_ROOT"
  ```
- **只盯某几个特定源码子目录/文件（极短极纯粹的专题 Trace）**：
  ```bash
  python docs/notes/vllm_case_tracer.py --case simple-cpu-offload \
    --scope custom --include-paths "kv_connector,simple_kv_offload,kv_cache_manager,block_pool" \
    --out-dir "$OUT_ROOT"
  ```
- **连同 C++/PyTorch 底层 C 算子分发事件（`c_call`）一并记录**：追加 `--include-c-calls`。
- **与 ROCm 底层 HIP Runtime / Kernel / `/dev/kfd` 串联（对应 `infra_amd/plan.txt` 全栈闭环）**：
  ```bash
  # 同时抓取 Python 调用树 + ROCm HIP API & GPU Kernel 硬件执行轨迹
  /opt/rocm-7.2.1/bin/rocprofv3 --hip-trace --kernel-trace -d "$OUT_ROOT/rocprof_prefill" -- \
    python docs/notes/vllm_case_tracer.py --case prefill-decode --trace-phase generate --out-dir "$OUT_ROOT"
  ```

---

## 4. 拿到工作机器后如何高效阅读 Trace（三文件联动法）

把 `~/work/ai/logs/vllm-v030-traces/*.tar.gz` 拷回工作机器解压后，每个 Case 目录下有 `summary.md`、`kv_events.log`、`trace.log` 三个文件。推荐在 VSCode / Cursor 或 Neovim 中按以下三步阅读：

1. **第 1 步：先打开 `summary.md` 看全局地图（1 分钟）**
   - 查看第 2 节《按首次触发顺序经过的源码文件清单》和第 3 节《参与的核心类清单》，对本次配置究竟激活了哪些模块建立全局鸟瞰。
   - 横向对比两个 Case（例如 `diff -u <case1>/summary.md <case2>/summary.md`），5 秒钟就能看出切换 `ROCM_ATTN` 或开启 `SimpleCPUOffloadConnector` 后多走了哪几个文件与类。

2. **第 2 步：打开 `kv_events.log` 当作“时间轴书签目录”**
   - 例如在 `preempt` 的 `kv_events.log` 中看到：
     ```text
     [+ 7884.76ms] [seq~039749] [PREEMPT] req=2-beca7c40 computed_before=96 preempt_cnt=1
     ```
   - 记下锚点序号 `039749`。

3. **第 3 步：在 `trace.log` 中直跳锚点序号，对照源码逐行顺藤摸瓜**
   - 在编辑器中打开 `trace.log` 搜索 `^039749`（或用 `less +/039749 trace.log`），立刻就能看到抢占发生前后的完整上下游调用栈、每个对象的实例编号（如 `BlockPool#1`、`KVCacheBlock#5`）、每次调用的实参与返回值：
     ```text
     005063 12507.316ms [MainThread] -> BlockPool#1.touch(blocks=[Block(id=1, ref=0, hashed=True), ...])  @ vllm/v1/core/block_pool.py:757
     005064 12507.407ms [MainThread]   -> FreeKVCacheBlockQueue#1.remove(block=Block(id=1, ref=0, hashed=True))  @ vllm/v1/core/kv_cache_utils.py:377
     005065 12507.415ms [MainThread]   <- FreeKVCacheBlockQueue#1.remove => None  [0.008ms]
     ```
   - 行尾的 `@ vllm/v1/core/block_pool.py:757` 与你工作机 `paul/dev030` 分支的行号 **1:1 严格对应**：
     - 在 VSCode / Cursor 终端或编辑器中按住 `Ctrl` 点击 `vllm/v1/core/block_pool.py:757` 直接跳入源码；
     - 在 Neovim 中把光标放在路径上按 **`gF`**（大写 `F` 连同行号一起跳！）瞬间跳到对应源码第 757 行。
