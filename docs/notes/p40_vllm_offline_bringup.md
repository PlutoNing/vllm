# 4× Tesla P40 离线 vLLM 环境全貌、安装与验收手册

本文档承担两个核心用途：（1）在不登录目标机的前提下，完整给出硬件/内核/驱动规格、并列共存的多版本 vLLM 软件栈以及所有目录和文件的精确位置；（2）每次上机或迁移环境时，按章节顺序直接复制脚本和命令即可完成离线安装与全链路验收。（早期探测与概念背景见 `p40_vllm_scheduler_plan.md` 与 `p40_ai_infra_notes.md`。）

## 1. 硬件、内核与驱动环境规格

- **主机信息**：主测试机 `root@100.102.32.6 -p 36000`，统一根目录 `/data/paul/work/p40-ai`；同系统镜像从机 `root@100.102.32.5 -p 36000`，根目录 `/data/rue/work/p40-ai`。
- **操作系统与系统依赖**：TencentOS Server 4.4（x86_64，`glibc 2.38`），系统自带 `Python 3.11.6`（`venv` 可用）、`gcc` 及 `python3-devel`（提供 `/usr/include/python3.11/Python.h` 供 `0.6.1` 的 Triton JIT 编译 `cuda_utils`）；不安装系统级 `/usr/local/cuda` Toolkit、cuDNN 或系统级 `libnccl`。
- **运行内核**：`6.6.119-50.12.scxnobt.tl4.x86_64`（`#1 SMP Thu Nov 12 10:50:50 CST 2026`，下游分支 `paul/scx-scheduler-set5`，切换前历史内核为 `6.12.117-herbert`）。关闭 `CONFIG_BT_SCHED`，启用 VirtIO、EXT4、devtmpfs、IKCONFIG、BPF/BTF（`/sys/kernel/btf/vmlinux`）、kprobe 与 `CONFIG_SCHED_CLASS_EXT=y`（`/sys/kernel/sched_ext/state`）；`/lib/modules/$(uname -r)/build` 由对应 `kernel-devel` RPM 提供。
- **CPU 与 cgroup**：KVM 虚拟机，24 vCPU，2 个 virtual NUMA node（VM 内 GPU NUMA ID 为 `-1`）；cgroup 为 v1/v2 hybrid（`scx_layered` 默认通过 NVIDIA kprobe 的 `UsedGpuTid/UsedGpuPid` 识别 GPU 任务，不要求 unified cgroup v2）。
- **GPU 与互联拓扑**：4× NVIDIA Tesla P40（每卡 24 GiB 显存，Pascal 架构，Compute Capability `6.1` / `sm_61`）；四卡互联全部为 PCIe Host Bridge（`PHB`），无 NVLink。
- **NVIDIA 驱动基线**：固定使用 proprietary `575.64.05` 三个 RPM（`kmod-nvidia-575-dkms-575.64.05-1.oc9.x86_64`、`nvidia-575-575.64.05-1.oc9.x86_64`、`nvidia-driver-575-575.64.05-1.oc9.x86_64`，DKMS 源码位于 `/usr/src/nvidia-575.64.05/dkms.conf`）。`nvidia-smi` 显示最高支持 CUDA 12.9，向下兼容各 Python 虚拟环境内置的 CUDA 12.1 / 12.6 Runtime；KO 导出 `nvidia_open`、`nvidia_mmap`、`nvidia_poll` 三个 kprobe 符号。

## 2. 并列共存的 vLLM 软件栈与版本边界

两套环境通过独立虚拟环境、独立 wheelhouse 与独立运行时缓存目录完全隔离，只读共享同一套 `models/` 模型权重，互不影响，甚至可在不同 GPU 上同时运行。任何环境下均严禁联网 `pip install` 或对 `src/` 执行 `pip install -e`。

### 2.1 环境一：`vLLM 0.6.1.post1`（V0 基线环境，已安装就绪）

- **位置**：虚拟环境 `/data/paul/work/p40-ai/envs/vllm-p40`（由系统 `Python 3.11.6` 创建）；离线包仓库 `packages/python/` + `packages/requirements-p40.txt`。
- **核心版本**：`vllm-pascal==0.6.1.post1`、`torch==2.4.0+cu121`、`torchvision==0.19.0+cu121`、`xformers==0.0.27.post2`、`triton-pascal==3.0.0`、`transformers==4.45.2`、`tokenizers==0.20.1`、`huggingface-hub==0.25.2`、`numpy==1.26.4`、`nvidia-cuda-cupti-cu12==12.1.105`。
- **运行必填约束**：启动参数固定带 `--dtype half --enforce-eager --guided-decoding-backend lm-format-enforcer`，环境变量固定导出 `VLLM_ATTENTION_BACKEND=XFORMERS`。

### 2.2 环境二：`vLLM 0.10.2 / 0.11.0`（V1 演进环境，`0.10.2` 已安装验收，`0.11.0` 同源一键可装）

- **位置**：
  - 独立免安装解释器：`/data/paul/work/p40-ai/runtimes/python3.12`（来自官方 `cpython-3.12.16+20261124-x86_64-unknown-linux-gnu-install_only.tar.gz`，自带 `include/python3.12/Python.h` 与 `libpython3.12.so`，不触碰系统 Python 3.11）。
  - 虚拟环境：`/data/paul/work/p40-ai/envs/vllm-0102`（已安装并通过四卡/TP=2 验收）、`/data/paul/work/p40-ai/envs/vllm-0110`（预留路径，复用同一离线包源换参即可安装）。
  - 离线包仓库：`packages/runtime/` + `packages/python-cu126/` + `packages/requirements-cu126-common.txt` + `packages/SHA256SUMS-vllm-cu126`。
- **核心版本**：`vllm==0.10.2+pascal.cu126`（保留 V0/V1 双代码树，默认开启 V1）或 `vllm==0.11.0+pascal.cu126`（彻底移除 V0，纯 V1 引擎）；PyTorch 官方 `torch==2.8.0+cu126`（含 `sm_50/sm_60` 原生 cubin，并在 venv 内自带 `nvidia-cuda-runtime-cu12==12.6.77`、`nvidia-cublas-cu12==12.6.4.1`、`nvidia-cudnn-cu12==9.10.2.21`、`nvidia-nccl-cu12==2.27.3`、`nvidia-cuda-cupti-cu12==12.6.80`）、`torchvision==0.23.0+cu126`、`torchaudio==2.8.0+cu126`；Pascal 补丁版 `triton==3.4.0`（内置 CUDA `12.8.93` `ptxas`，支持 `-arch=sm_61`）；`xformers==0.0.32.post1`、`transformers 4.57.x (<5.0)`、`xgrammar==0.1.23`（0.10.2 专用）/ `0.1.25`（0.11.0 专用）。新 venv 内已将 `torch/_inductor/scheduler.py` 与 `torch/utils/_triton.py` 中的 `.major < 7` / `>= 7` 补丁为 `6`。
- **运行必填约束与缓存隔离**：
  - 启动参数指定 `--dtype half --enforce-eager`（内置 `xgrammar` 默认可用，无需 `--guided-decoding-backend`）；多进程使用 `VLLM_WORKER_MULTIPROC_METHOD=spawn`（离线 Python 脚本须保存为带 `if __name__ == "__main__":` 的 `.py` 文件，不可通过 `<stdin>` heredoc 直接运行）。
  - Attention 后端：`xformers 0.0.32.post1` 仅编译 `sm_75+`，P40 在 V1 引擎下统一改用纯 Triton 分页注意力——**`0.10.2` 必须设 `VLLM_ATTENTION_BACKEND=TRITON_ATTN_VLLM_V1`**，**`0.11.0` 必须设 `VLLM_ATTENTION_BACKEND=TRITON_ATTN`**。
  - JIT 缓存物理隔离：显式设置 `TRITON_CACHE_DIR`、`VLLM_CACHE_ROOT`、`TORCHINDUCTOR_CACHE_DIR` 到 `$P40_ROOT/cache/vllm-0102/`（或 `vllm-0110/`），绝不读写 `~/.triton` 与 `~/.cache/vllm`。

### 2.3 P40 支持的 vLLM 版本上限说明

- **底层边界**：NVIDIA 自 CUDA 13.0 起移除 `sm_60/sm_61`；本机 `575.64.05` 驱动配合 CUDA 12.x 及 PyTorch 官方 `cu126` 分支（持续保留 `sm_60` 原生 cubin）是 P40 运行新版生态的基础。
- **免编译预构建包上限**：`sasha0552/pascal-pkgs-ci` 最高提供 `0.9.1+cu121`；`ampir-nn/vllm-pascal` 提供 `0.10.2`、`0.11.0` 及最高 `0.13.0`（配套 `torch 2.9.0+cu126` + `triton 3.5.0`）。
- **源码编译上限**：在 CUDA 12.x 工具链下将 `CMakeLists.txt` 的 `CUDA_SUPPORTED_ARCHS` 改为 `"6.0;6.1"`（如社区分支 `uaysk/vllm-pascal`），最高可构建至 `vLLM 0.16.x`。

## 3. 统一目录结构与全量文件位置图

```text
/data/paul/work/p40-ai/
  runtimes/
    python3.12/                       # 独立免安装 CPython 3.12.16（含 bin/python3.12、include/python3.12/Python.h）
  envs/
    vllm-p40/                         # [已装] vLLM 0.6.1.post1 + PyTorch 2.4.0+cu121 (Python 3.11.6)
    vllm-0102/                        # [已装] vLLM 0.10.2+pascal.cu126 + PyTorch 2.8.0+cu126 (Python 3.12.16)
    vllm-0110/                        # [按需一键安装] vLLM 0.11.0+pascal.cu126 预留虚拟环境路径
  cache/
    vllm-0102/{triton,vllm,inductor}/ # 0.10.2 专属隔离编译缓存
    vllm-0110/{triton,vllm,inductor}/ # 0.11.0 专属隔离编译缓存
  packages/
    python/                           # 0.6.1.post1 完整离线 wheelhouse
    requirements-p40.txt              # 0.6.1.post1 锁定依赖清单
    runtime/                          # cpython-3.12.16+20261124-...-install_only.tar.gz 原始归档
    python-cu126/                     # 0.10.2 与 0.11.0 共用的完整离线 wheelhouse (PyTorch 2.8+cu126 / Triton 3.4)
    requirements-cu126-common.txt     # 0.10.2 / 0.11.0 锁定上界的公共依赖清单
    SHA256SUMS-vllm-cu126             # 新版离线包 SHA256 校验清单
    driver-575/                       # 可选：575.64.05 驱动 RPM 备份目录
    tools/                            # 可选：Nsight Systems 2025.1.3.140 离线 tar.xz 归档存放处
  models/                             # 多版本环境只读共享的离线 HuggingFace 模型目录
    TinyLlama-1.1B-Chat-v1.0/         # 1.1B, FP16 约 2.1 GiB（默认基线模型）
    Qwen2.5-0.5B-Instruct/            # 0.5B, FP16 约 954 MiB
    Qwen2.5-7B-Instruct/              # 7.6B, FP16 约 15 GiB（从机 .5 为省空间不传此目录）
    SmolLM2-360M-Instruct/            # 360M, FP16 约 694 MiB
    opt-125m/                         # 125M, FP16 约 241 MiB
    .cache/                           # 本地离线 HF_HOME 缓存目录
  src/
    vllm-upstream-0.6.1.post1/        # 0.6.1 上游参考源码（含 benchmarks/benchmark_serving.py）
    pascal-pkgs-ci/                   # 0.6.1 Pascal 构建脚本与补丁参考
    triton-upstream-3.0.0/            # Triton 3.0 参考源码
    scx2/                             # 下游 6.6 兼容版 scx_layered 固定源码树（commit d790ba71）
    bench/
      p40_vllm_load.py                # 在线混合长短请求负载发生器（支持 single / tp / pp / replicas）
      p40_vllm_run_case.py            # 压测 + 多维观测 (pidstat/schedstat/py-spy/nsys) + scx 编排脚本
      gpu_smoke.py                    # 离线 AsyncLLMEngine TP/PP/KV-swap/beam 验证与 debugpy 调试脚本
      scx_layered_vllm_bench/         # 早期 ABBA 调度器压测辅助套件
  artifacts/
    scx-layered-d790ba71/scx_layered  # 固化的 scx_layered release 可执行文件与 .sha256
  build/
    scx2-target-d790ba71/             # scx2 原始 Cargo 编译产物目录
  debug/                              # Neovim + nvim-dap + debugpy 双进程 TP 源码断点调试配置
  tools/
    nsight-systems-2025.1.3.140/      # 解压式安装的 Nsight Systems（target-linux-x64/nsys）
  tests/                              # 逐项验收与离线分析小脚本
    torch_four_gpus.py                # 4 卡 (6,1) 架构与 FP16 计算验证
    nccl_allreduce.py                 # 多卡 NCCL all-reduce 通信验证
    triton_add.py                     # Triton Pascal (arch=61) kernel 编译运行验证
    vllm_v1_tp_smoke.py               # 0.10.2 / 0.11.0 离线 V1 Engine 双卡 TP=2 推理验证
    torch_profiler_smoke.py           # PyTorch Kineto/CUPTI Chrome trace 验证
    nsys_cuda_smoke.py                # Nsight Systems CUDA/NVTX/OSRT 采集验证
    sched_delta.py                    # 线程级 /proc/<pid>/task/<tid>/schedstat 差分统计
    nsys_gpu_gaps.py                  # Nsight SQLite 全流合并 GPU 空洞量化统计
  logs/                               # 服务运行日志
  results/                            # 压测与观测结果目录
```

## 4. 离线安装包准备与跨机同步

### 4.1 准备 `vLLM 0.6.1.post1` 离线包、源码与五个模型（联网机执行）

自动化一键打包脚本位于 `linuxsource` 仓库根目录：

```bash
cd /data/home/paulning/study/linuxsource
P40_ROOT=/data/paul/work/p40-ai bash ./prepare_p40_offline_bundle.sh
# 产物：/data/paul/work/p40-ai-offline.tar.gz 及其 .sha256
```

如需手工分步构建离线目录 `$P40_BUNDLE`：

```bash
set -Eeuo pipefail
export P40_BUNDLE="$HOME/work/p40-ai-offline"
mkdir -p "$P40_BUNDLE"/{src,packages/python,packages/driver-575,models}

cat >"$P40_BUNDLE/packages/requirements-p40.txt" <<'EOF'
vllm-pascal==0.6.1.post1
torch==2.4.0
torchvision==0.19.0
xformers==0.0.27.post2
numpy==1.26.4
transformers==4.45.2
tokenizers==0.20.1
huggingface-hub==0.25.2
ray==2.37.0
openai==1.51.2
pydantic==2.9.2
fastapi==0.115.0
transient-package
outlines==0.0.46
datasets==2.21.0
pyarrow==17.0.0
dill==0.3.8
multiprocess==0.70.16
fsspec==2024.6.1
EOF

docker run --rm --user "$(id -u):$(id -g)" --env HOME=/tmp \
  --volume "$P40_BUNDLE:/bundle" --workdir /bundle python:3.11-slim sh -euxc '
    python -m pip download --dest /bundle/packages/python \
      --index-url https://download.pytorch.org/whl/cu121 \
      torch==2.4.0 torchvision==0.19.0 xformers==0.0.27.post2
    python -m pip download --dest /bundle/packages/python \
      --find-links /bundle/packages/python \
      --extra-index-url https://sasha0552.github.io/pascal-pkgs-ci/ \
      --requirement /bundle/packages/requirements-p40.txt
    python -m pip download --dest /bundle/packages/python --no-deps \
      --extra-index-url https://sasha0552.github.io/pascal-pkgs-ci/ triton-pascal==3.0.0
    python -m pip download --dest /bundle/packages/python pip setuptools wheel
    for sdist in /bundle/packages/python/pyairports-*.tar.gz; do
      [ -e "$sdist" ] || continue
      python -m pip wheel --no-deps --wheel-dir /bundle/packages/python "$sdist"
      rm -f "$sdist"
    done
  '

git clone --depth 1 --branch v0.6.1.post1 https://github.com/vllm-project/vllm.git \
  "$P40_BUNDLE/src/vllm-upstream-0.6.1.post1"
git clone --depth 1 https://github.com/sasha0552/pascal-pkgs-ci.git \
  "$P40_BUNDLE/src/pascal-pkgs-ci"
git clone --depth 1 --branch v3.0.0 https://github.com/triton-lang/triton.git \
  "$P40_BUNDLE/src/triton-upstream-3.0.0"

python3 -m venv "$P40_BUNDLE/.download-env"
"$P40_BUNDLE/.download-env/bin/python" -m pip install "huggingface-hub==0.25.2"
P40_BUNDLE="$P40_BUNDLE" "$P40_BUNDLE/.download-env/bin/python" - <<'PY'
import os
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

root = Path(os.environ["P40_BUNDLE"])
models = (
    ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "TinyLlama-1.1B-Chat-v1.0"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B-Instruct"),
    ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct"),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2-360M-Instruct"),
    ("facebook/opt-125m", "opt-125m"),
)
ignore_patterns = ("*.h5", "*.msgpack", "*.ot", "*.tflite", "onnx/*", "coreml/*")
api = HfApi()
for repo_id, directory in models:
    dest = root / "models" / directory
    info = api.model_info(repo_id)
    snapshot_download(
        repo_id=repo_id, revision=info.sha, local_dir=dest,
        local_dir_use_symlinks=False, ignore_patterns=ignore_patterns,
    )
    (dest / "MODEL_REPO.txt").write_text(repo_id + "\n")
    (dest / "MODEL_REVISION.txt").write_text(info.sha + "\n")
PY
rm -rf "$P40_BUNDLE/.download-env"
```

### 4.2 准备 `vLLM 0.10.2 / 0.11.0` 并列离线包（联网机执行，无需 Docker）

一次打包同时涵盖独立 `Python 3.12.16`、`vLLM 0.10.2` 与 `vLLM 0.11.0`（约 3.6 GiB）：

```bash
set -Eeuo pipefail

export WORK_DIR="$HOME/work/p40-vllm-new-bundle"
export RUNTIME_DIR="$WORK_DIR/packages/runtime"
export WHEELHOUSE="$WORK_DIR/packages/python-cu126"

rm -rf "$WORK_DIR"
mkdir -p "$RUNTIME_DIR" "$WHEELHOUSE"

# 1. 下载免安装可重定位 Python 3.12.16（自带 Python.h 与 libpython3.12.so）
PY312_TAR="cpython-3.12.16+20261124-x86_64-unknown-linux-gnu-install_only.tar.gz"
curl -fL --retry 3 \
  "https://github.com/astral-sh/python-build-standalone/releases/download/20261124/cpython-3.12.16%2B20261124-x86_64-unknown-linux-gnu-install_only.tar.gz" \
  -o "$RUNTIME_DIR/$PY312_TAR"

TMP_PY_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_PY_DIR"' EXIT
tar -xzf "$RUNTIME_DIR/$PY312_TAR" -C "$TMP_PY_DIR"
DL_PY="$TMP_PY_DIR/python/bin/python3.12"

# 2. 下载 Pascal 预编译 vllm (0.10.2 + 0.11.0) 与 Pascal 补丁版 triton-3.4.0
for whl in \
  "vllm-0.10.2+pascal.cu126-cp312-cp312-linux_x86_64.whl" \
  "vllm-0.11.0+pascal.cu126-cp312-cp312-linux_x86_64.whl" \
  "triton-3.4.0-cp312-cp312-linux_x86_64.whl"
do
  curl -fL --retry 3 \
    "https://github.com/ampir-nn/vllm-pascal/releases/download/wheels/$whl" \
    -o "$WHEELHOUSE/$whl"
done

# 3. 下载官方含 sm_60 cubin 的 PyTorch 2.8.0+cu126 及全部 nvidia-*-cu12 运行库
"$DL_PY" -m pip download --dest "$WHEELHOUSE" --only-binary=:all: \
  --index-url https://download.pytorch.org/whl/cu126 \
  "torch==2.8.0+cu126" "torchvision==0.23.0+cu126" \
  "torchaudio==2.8.0+cu126" "xformers==0.0.32.post1"

# 4. 写入锁定版本上界的公共依赖清单（避开 transformers 5.x / numpy 2.4+ / openai 2.x 破坏性大版本）
cat >"$WORK_DIR/packages/requirements-cu126-common.txt" <<'EOF'
torch==2.8.0+cu126
torchvision==0.23.0+cu126
torchaudio==2.8.0+cu126
xformers==0.0.32.post1
triton==3.4.0
pip
wheel
setuptools>=77.0.3,<80.0.0
numpy>=2.1,<2.3
transformers>=4.56.0,<5.0.0
huggingface-hub>=0.34.0,<1.0.0
tokenizers>=0.21.1,<0.23.0
protobuf>=5.26.0,<6.0.0
opencv-python-headless>=4.11.0,<5.0.0
openai>=1.99.1,<2.0.0
fastapi[standard]>=0.115.0,<0.125.0
pydantic>=2.11.7,<2.13.0
prometheus_client>=0.18.0
prometheus-fastapi-instrumentator>=7.0.0,<8.0.0
ray[cgraph]>=2.48.0,<2.50.0
cupy-cuda12x>=13.3.0,<14.0.0
lm-format-enforcer==0.11.3
llguidance>=0.7.11,<0.8.0
outlines_core==0.2.11
diskcache==5.6.3
lark==1.2.2
compressed-tensors==0.11.0
depyf==0.19.0
numba==0.61.2
mistral_common[audio,image]>=1.8.2,<1.10.0
gguf>=0.13.0,<0.18.0
openai-harmony>=0.0.3,<0.1.0
regex
cachetools
psutil
sentencepiece
requests>=2.26.0
tqdm
blake3
py-cpuinfo
aiohttp
pillow
tiktoken>=0.6.0
typing_extensions>=4.10
filelock>=3.16.1
partial-json-parser
pyzmq>=25.0.0
msgspec
pyyaml
six>=1.16.0
einops
cloudpickle
watchfiles
python-json-logger
scipy
ninja
pybase64
cbor2
setproctitle
EOF

# 5. 分两步下载公共依赖与两个版本的 xgrammar（避免单次解析双版本互斥），并剔除无补丁的原版 triton
"$DL_PY" -m pip download --dest "$WHEELHOUSE" --find-links "$WHEELHOUSE" \
  --extra-index-url https://download.pytorch.org/whl/cu126 --only-binary=:all: \
  --requirement "$WORK_DIR/packages/requirements-cu126-common.txt" "xgrammar==0.1.25"
"$DL_PY" -m pip download --dest "$WHEELHOUSE" --no-deps --only-binary=:all: "xgrammar==0.1.23"
rm -f "$WHEELHOUSE"/triton-3.4.0-*manylinux*.whl "$WHEELHOUSE"/numpy-2.5*.whl

# 6. 打包前断网离线闭合预检（同时确认 0.10.2 与 0.11.0 依赖完整无冲突）
for ver_pair in "0.10.2:0.1.23" "0.11.0:0.1.25"; do
  v_ver="${ver_pair%%:*}"
  xg_ver="${ver_pair##*:}"
  "$DL_PY" -m venv "$TMP_PY_DIR/verify-$v_ver"
  PYTHONNOUSERSITE=1 "$TMP_PY_DIR/verify-$v_ver/bin/python" -m pip install \
    --no-index --find-links "$WHEELHOUSE" \
    --requirement "$WORK_DIR/packages/requirements-cu126-common.txt" \
    "xgrammar==$xg_ver" \
    "$WHEELHOUSE/vllm-${v_ver}+pascal.cu126-cp312-cp312-linux_x86_64.whl"
  PYTHONNOUSERSITE=1 "$TMP_PY_DIR/verify-$v_ver/bin/python" -m pip check
  rm -rf "$TMP_PY_DIR/verify-$v_ver"
done

# 7. 生成校验清单并打包
(
  cd "$WORK_DIR"
  find packages -type f -print0 | sort -z | xargs -0 sha256sum > packages/SHA256SUMS-vllm-cu126
  tar -czf "$HOME/work/p40-vllm-0102-0110-offline.tar.gz" packages
  sha256sum "$HOME/work/p40-vllm-0102-0110-offline.tar.gz" > "$HOME/work/p40-vllm-0102-0110-offline.tar.gz.sha256"
)
```

### 4.3 离线包传输与同镜像从机精简同步

- **开发机 → 主测试机（`.6`）**：内网 SSH 直传或按 1 GiB 分片（`split -b 1024m -d -a 3 <pkg>.tar.gz <pkg>.tar.gz.part-`）经 `rz/sz` 上传后执行 `cat *.part-* > <pkg>.tar.gz && sha256sum -c <pkg>.tar.gz.sha256`。
- **主测试机（`.6`）→ 从机（`.5` `/data/rue/work/p40-ai`）**：不搬运含绝对路径的 `envs/`、不传 15G 的 7B 模型与 `scx`/日志/结果，只同步 wheelhouse、小模型和基础测试脚本，随后在从机按第 6 节重建 `venv` 并执行 `sed -i 's|/data/paul/work/p40-ai|/data/rue/work/p40-ai|g' /data/rue/work/p40-ai/src/bench/*.py`：

```bash
rsync -avhP -e 'ssh -p 36000' \
  --rsync-path='mkdir -p /data/rue/work/p40-ai && rsync' \
  --exclude='/artifacts' --exclude='/bench' --exclude='/build' --exclude='/cache' \
  --exclude='/check_net.sh' --exclude='/debug' --exclude='/envs' --exclude='/logs' \
  --exclude='/results' --exclude='/run' --exclude='/runtimes' --exclude='/SHA256SUMS' \
  --exclude='/vllm-debug-offline' --exclude='/models/Qwen2.5-7B-Instruct' \
  --exclude='/models/QWEN2_5_7B_SHA256SUMS' --exclude='/models/EXTRA_MODELS_SHA256SUMS' \
  --exclude='/models/.cache' --exclude='/src/scx' --exclude='/src/scx2' \
  --exclude='/src/SOURCE_COMMITS.txt' --exclude='/src/pascal-pkgs-ci' \
  --exclude='/src/triton-upstream-3.0.0' --exclude='/src/bench/scx_layered_vllm_bench' \
  --exclude='/src/bench/p40_vllm_run_case.py' --exclude='/tests/sched_delta.py' \
  --exclude='/tests/nsys_gpu_gaps.py'   --exclude='/tests/nsys_cuda_smoke.py' --exclude='/tests/torch_profiler_smoke.py' \
  --exclude='/*.tar.gz' --exclude='/*.sha256' --exclude='__pycache__' --exclude='*.pyc' \
  /data/paul/work/p40-ai/ root@100.102.32.5:/data/rue/work/p40-ai/
```

## 5. 内核、575 驱动构建与运行态验收

### 5.1 内核关键配置与 575.64.05 DKMS 构建

目标内核 `6.6.119-50.12.scxnobt.tl4.x86_64` 关键配置基线：

```text
CONFIG_VIRTIO=y  CONFIG_VIRTIO_PCI=y  CONFIG_VIRTIO_BLK=y  CONFIG_EXT4_FS=y
CONFIG_DEVTMPFS=y  CONFIG_DEVTMPFS_MOUNT=y  CONFIG_IKCONFIG=y  CONFIG_IKCONFIG_PROC=y
# CONFIG_BT_SCHED is not set
CONFIG_BPF=y  CONFIG_BPF_SYSCALL=y  CONFIG_BPF_JIT=y
CONFIG_SCHED_CLASS_EXT=y  CONFIG_KPROBES=y  CONFIG_DEBUG_INFO_BTF=y
```

确认或补做当前内核的 575.64.05 DKMS 模块构建：

```bash
export KVER="$(uname -r)"
test "$KVER" = "6.6.119-50.12.scxnobt.tl4.x86_64"
test -e "/lib/modules/$KVER/build/Makefile"
rpm -q kmod-nvidia-575-dkms nvidia-575 nvidia-driver-575
test -e /usr/src/nvidia-575.64.05/dkms.conf

dkms status
sudo dkms autoinstall -k "$KVER"
sudo depmod -a "$KVER"
sudo dracut -f "/boot/initramfs-$KVER.img" "$KVER"
modinfo -k "$KVER" -F filename nvidia
modinfo -k "$KVER" -F version nvidia
```

### 5.2 内核、驱动、四卡拓扑与 kprobe 符号一键验收

```bash
uname -a
stat -fc %T /sys/fs/cgroup
test -r /sys/kernel/sched_ext/state && cat /sys/kernel/sched_ext/state
test -r /sys/kernel/btf/vmlinux

cat /proc/driver/nvidia/version
dkms status
nvidia-smi -L
nvidia-smi topo -m
ls -l /dev/nvidia*

for module in nvidia nvidia_uvm nvidia_modeset nvidia_drm nvidia_peermem; do
  printf "%-16s %s (%s)\n" "$module" "$(modinfo -F version "$module")" "$(modinfo -F filename "$module")"
done

sudo awk '$3=="nvidia_open" || $3=="nvidia_mmap" || $3=="nvidia_poll" {print}' /proc/kallsyms
sudo dmesg -T | grep -Ei 'NVRM|Xid|sched_ext|BPF' | tail -n 50
```

验收标准：`uname -r` 为 `6.6.119-50.12.scxnobt.tl4.x86_64`；BTF 与 `sched_ext` sysfs 可读；用户态与全部 KO 版本均为 `575.64.05` 且位于当前内核模块目录；4 张 P40 与 `/dev/nvidia0..3`、`nvidiactl`、`nvidia-uvm` 齐全；无 Xid 报错；三个 `nvidia_*` kprobe 符号存在。

### 5.3 可选的 cgroup v2 切换

默认实验不要求切换。仅当需要测试 `scx_layered` 的 `CgroupPrefix` 分类且 `stat -fc %T /sys/fs/cgroup` 非 `cgroup2fs` 时执行并重启：

```bash
export KVER="$(uname -r)"
sudo grubby --update-kernel="/boot/vmlinuz-$KVER" \
  --remove-args="systemd.unified_cgroup_hierarchy=0" \
  --args="systemd.unified_cgroup_hierarchy=1"
```

## 6. 离线安装与重建 Python 虚拟环境

### 6.1 安装 `vLLM 0.6.1.post1` 环境（`envs/vllm-p40`）

```bash
set -Eeuo pipefail

export P40_ROOT="/data/paul/work/p40-ai"
export VENV="$P40_ROOT/envs/vllm-p40"
export WHEELHOUSE="$P40_ROOT/packages/python"

mkdir -p "$P40_ROOT"/{envs,tests,src/bench,logs,results}
python3 -m venv "$VENV"

export PYTHONNOUSERSITE=1
export PIP_NO_INDEX=1
export PIP_FIND_LINKS="$WHEELHOUSE"

"$VENV/bin/python" -m pip install --no-index --find-links "$WHEELHOUSE" \
  --upgrade pip setuptools wheel
"$VENV/bin/python" -m pip install --no-index --find-links "$WHEELHOUSE" \
  --requirement "$P40_ROOT/packages/requirements-p40.txt"

"$VENV/bin/transient-package" install \
  --interpreter "$VENV/bin/python" --source triton --target triton-pascal || {
    "$VENV/bin/python" -m pip uninstall -y triton
    "$VENV/bin/python" -m pip install --no-index --find-links "$WHEELHOUSE" \
      --no-deps triton-pascal==3.0.0
  }

"$VENV/bin/python" - <<'PY'
import torch, triton, transformers, vllm, xformers
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "archs:", torch.cuda.get_arch_list())
print("triton:", triton.__version__)
print("transformers:", transformers.__version__)
print("vllm:", vllm.__version__)
print("xformers:", xformers.__version__)
PY
```

### 6.2 解压 `Python 3.12` 并并列安装 `vLLM 0.10.2 / 0.11.0` 环境

第一步：首次导入离线包时，解压 `packages/runtime` 与 `packages/python-cu126` 并就位独立 `Python 3.12.16`（全程不修改现有 `packages/python` 与 `envs/vllm-p40`）：

```bash
set -Eeuo pipefail

export P40_ROOT="/data/paul/work/p40-ai"

cd /data/paul/work
sha256sum -c p40-vllm-0102-0110-offline.tar.gz.sha256
tar -xzf p40-vllm-0102-0110-offline.tar.gz -C "$P40_ROOT"

cd "$P40_ROOT"
sha256sum -c packages/SHA256SUMS-vllm-cu126

mkdir -p "$P40_ROOT/runtimes"
rm -rf "$P40_ROOT/runtimes/python3.12"
tar -xzf "$P40_ROOT/packages/runtime/cpython-3.12.16+20261124-x86_64-unknown-linux-gnu-install_only.tar.gz" \
  -C "$P40_ROOT/runtimes"
mv "$P40_ROOT/runtimes/python" "$P40_ROOT/runtimes/python3.12"

"$P40_ROOT/runtimes/python3.12/bin/python3.12" --version
test -f "$P40_ROOT/runtimes/python3.12/include/python3.12/Python.h"
```

第二步：通用安装函数（当前机器已安装 `vllm-0102`；后续安装 `vllm-0110` 无需再下载或解压任何归档，只需把函数调用参数换为 `"vllm-0110" "0.11.0" "0.1.25"` 执行一次即可）：

```bash
set -Eeuo pipefail

export P40_ROOT="/data/paul/work/p40-ai"
export PY312="$P40_ROOT/runtimes/python3.12/bin/python3.12"
export WHEELHOUSE="$P40_ROOT/packages/python-cu126"

install_p40_vllm_env() {
  local env_name="$1"   # 虚拟环境目录名：vllm-0102 或 vllm-0110
  local vllm_ver="$2"   # vLLM 版本号：0.10.2 或 0.11.0
  local xg_ver="$3"     # 对应 xgrammar 版本：0.1.23 (0.10.2) 或 0.1.25 (0.11.0)
  local venv_dir="$P40_ROOT/envs/$env_name"

  "$PY312" -m venv "$venv_dir"
  PYTHONNOUSERSITE=1 "$venv_dir/bin/python" -m pip install \
    --no-index --find-links "$WHEELHOUSE" \
    --requirement "$P40_ROOT/packages/requirements-cu126-common.txt" \
    "xgrammar==$xg_ver" \
    "$WHEELHOUSE/vllm-${vllm_ver}+pascal.cu126-cp312-cp312-linux_x86_64.whl"

  # 放行 PyTorch 2.8 对 Pascal (major == 6) 使用 Triton 的检查（仅修改当前新 venv 内文件）
  sed -e 's/\.major < 7/.major < 6/g' \
      -e 's/\.major >= 7/.major >= 6/g' \
      -i \
      "$venv_dir/lib/python3.12/site-packages/torch/_inductor/scheduler.py" \
      "$venv_dir/lib/python3.12/site-packages/torch/utils/_triton.py"

  PYTHONNOUSERSITE=1 "$venv_dir/bin/python" -m pip check
  mkdir -p "$P40_ROOT/cache/$env_name"/{triton,vllm,inductor}
  echo "PASS: $venv_dir (vLLM $vllm_ver) installed"
}

# 已安装环境：vLLM 0.10.2
install_p40_vllm_env "vllm-0102" "0.10.2" "0.1.23"

# 后续安装 vLLM 0.11.0 时，直接单独执行下面这一行即可：
# install_p40_vllm_env "vllm-0110" "0.11.0" "0.1.25"
```

## 7. 底层环境通用验收（PyTorch 四卡 / NCCL / Triton Pascal）

本节三个测试脚本通用于任意已装虚拟环境（将首行 `VENV` 设为 `vllm-p40`、`vllm-0102` 或 `vllm-0110` 均可直接验收）。

```bash
set -Eeuo pipefail

export P40_ROOT="/data/paul/work/p40-ai"
export VENV="$P40_ROOT/envs/vllm-p40"   # 可替换为 $P40_ROOT/envs/vllm-0102 或 vllm-0110

# 7.1 系统编译头文件检查（0.6.1 的 Python 3.11 Triton JIT 依赖；若缺失执行 sudo dnf install -y python3-devel）
rpm -q gcc python3 python3-devel
test -f /usr/include/python3.11/Python.h

# 7.2 四张 P40 独立 FP16 CUDA 计算验证
cat >"$P40_ROOT/tests/torch_four_gpus.py" <<'PY'
import torch

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 4

for index in range(torch.cuda.device_count()):
    device = torch.device(f"cuda:{index}")
    capability = torch.cuda.get_device_capability(index)
    assert capability == (6, 1), (index, capability)
    x = torch.arange(4096, dtype=torch.float16, device=device)
    y = x * 2
    torch.cuda.synchronize(device)
    assert torch.equal(y.cpu(), (torch.arange(4096).float() * 2).half())
    free, total = torch.cuda.mem_get_info(index)
    print(index, torch.cuda.get_device_name(index), capability,
          f"free={free // 2**20}MiB", f"total={total // 2**20}MiB")

print("PASS: all four P40 devices executed CUDA work")
PY

CUDA_VISIBLE_DEVICES=0,1,2,3 "$VENV/bin/python" "$P40_ROOT/tests/torch_four_gpus.py"

# 7.3 四卡 NCCL all-reduce 集合通信验证（期望每 rank 输出 value=6.0；若受 PCIe P2P 限制可加 NCCL_P2P_DISABLE=1 复测）
cat >"$P40_ROOT/tests/nccl_allreduce.py" <<'PY'
import os
import torch
import torch.distributed as dist

local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group("nccl")

value = torch.tensor([float(dist.get_rank())], device="cuda")
dist.all_reduce(value)
torch.cuda.synchronize()
expected = dist.get_world_size() * (dist.get_world_size() - 1) / 2
assert value.item() == expected, (value.item(), expected)
print(f"rank={dist.get_rank()} device={local_rank} value={value.item()}")

dist.barrier()
dist.destroy_process_group()
PY

CUDA_VISIBLE_DEVICES=0,1,2,3 "$VENV/bin/torchrun" \
  --standalone --nproc-per-node=4 "$P40_ROOT/tests/nccl_allreduce.py"

# 7.4 Triton Pascal (arch=61) kernel 编译与执行验证（期望输出 GPUTarget(backend='cuda', arch=61, warp_size=32)）
cat >"$P40_ROOT/tests/triton_add.py" <<'PY'
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)

n = 4096
x = torch.rand(n, device="cuda", dtype=torch.float32)
y = torch.rand(n, device="cuda", dtype=torch.float32)
out = torch.empty_like(x)
add_kernel[(triton.cdiv(n, 256),)](x, y, out, n=n, BLOCK=256)
torch.cuda.synchronize()
torch.testing.assert_close(out, x + y)
print("target:", triton.runtime.driver.active.get_current_target())
print("PASS: triton-pascal kernel executed on P40")
PY

CUDA_VISIBLE_DEVICES=0 "$VENV/bin/python" "$P40_ROOT/tests/triton_add.py"
```

## 8. `vLLM 0.6.1.post1` 服务与 Smoke 验收（V0 基线）

### 8.1 单卡 OpenAI API Server

终端 1 启动单卡服务：

```bash
export P40_ROOT="/data/paul/work/p40-ai"
export VENV="$P40_ROOT/envs/vllm-p40"
export MODEL="$P40_ROOT/models/TinyLlama-1.1B-Chat-v1.0"

CUDA_VISIBLE_DEVICES=0 \
PYTHONNOUSERSITE=1 \
HF_HOME="$P40_ROOT/models/.cache" \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
TOKENIZERS_PARALLELISM=false \
VLLM_ATTENTION_BACKEND=XFORMERS \
  "$VENV/bin/python" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name tinyllama-p40 \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype half \
  --enforce-eager \
  --guided-decoding-backend lm-format-enforcer \
  --max-model-len 2048 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.80 \
  --swap-space 0 \
  --disable-log-requests
```

终端 2 请求验证：

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"tinyllama-p40","prompt":"Linux GPU scheduling is","max_tokens":32,"temperature":0}'
```

### 8.2 四张卡运行四个独立副本

启动前先确认 8000～8003 端口及四卡无残留进程：

```bash
export P40_ROOT="/data/paul/work/p40-ai"
export VENV="$P40_ROOT/envs/vllm-p40"
export MODEL="$P40_ROOT/models/TinyLlama-1.1B-Chat-v1.0"

mkdir -p "$P40_ROOT/logs/four-replicas"
for gpu in 0 1 2 3; do
  port=$((8000 + gpu))
  nohup env \
    CUDA_VISIBLE_DEVICES="$gpu" \
    PYTHONNOUSERSITE=1 \
    HF_HOME="$P40_ROOT/models/.cache" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    VLLM_ATTENTION_BACKEND=XFORMERS \
    "$VENV/bin/python" -m vllm.entrypoints.openai.api_server \
      --model "$MODEL" \
      --served-model-name tinyllama-p40 \
      --host 127.0.0.1 \
      --port "$port" \
      --dtype half \
      --enforce-eager \
      --guided-decoding-backend lm-format-enforcer \
      --max-model-len 2048 \
      --max-num-seqs 8 \
      --max-num-batched-tokens 2048 \
      --gpu-memory-utilization 0.80 \
      --swap-space 0 \
      --disable-log-requests \
    >"$P40_ROOT/logs/four-replicas/gpu-$gpu.log" 2>&1 &
  echo "$!" >"$P40_ROOT/logs/four-replicas/gpu-$gpu.pid"
done

for port in 8000 8001 8002 8003; do
  until curl -fsS "http://127.0.0.1:$port/v1/models" >/dev/null; do sleep 2; done
  echo "===== port $port ====="
  curl -fsS "http://127.0.0.1:$port/v1/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"tinyllama-p40","prompt":"GPU scheduling test","max_tokens":16,"temperature":0}'
  echo
done
nvidia-smi

# 验收完毕停止四副本
for pidfile in "$P40_ROOT"/logs/four-replicas/*.pid; do
  kill "$(cat "$pidfile")" 2>/dev/null || true
done
```

### 8.3 最小在线 8 请求并发 Smoke（`benchmark_serving.py`）

保持 8.1 节的 `8000` 端口单卡服务运行，在另一终端执行：

```bash
export P40_ROOT="/data/paul/work/p40-ai"
export VENV="$P40_ROOT/envs/vllm-p40"
export MODEL="$P40_ROOT/models/TinyLlama-1.1B-Chat-v1.0"
export BENCH_SRC="$P40_ROOT/src/vllm-upstream-0.6.1.post1"
export RUN_DIR="$P40_ROOT/results/$(date +%Y%m%d-%H%M%S)-smoke"
mkdir -p "$RUN_DIR"

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$VENV/bin/python" "$BENCH_SRC/benchmarks/benchmark_serving.py" \
  --backend vllm \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/completions \
  --model tinyllama-p40 \
  --tokenizer "$MODEL" \
  --dataset-name random \
  --num-prompts 8 \
  --random-input-len 64 \
  --random-output-len 32 \
  --random-range-ratio 1 \
  --request-rate inf \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,90,99 \
  --save-result \
  --result-dir "$RUN_DIR" \
  --result-filename result.json \
  2>&1 | tee "$RUN_DIR/output.txt"

"$VENV/bin/python" -m json.tool "$RUN_DIR/result.json" >/dev/null
grep -E 'Successful requests|Request throughput|TTFT|TPOT' "$RUN_DIR/output.txt"
```

## 9. `vLLM 0.10.2 / 0.11.0` 离线与在线 Smoke 验收（V1 新环境）

> **版本切换规则**：下方命令默认指向已安装的 `ENV_NAME="vllm-0102"` 与 `ATTN_BACKEND="TRITON_ATTN_VLLM_V1"`。切换验收 `0.11.0` 时，只需把首两行改为 `ENV_NAME="vllm-0110"` 与 `ATTN_BACKEND="TRITON_ATTN"`，其余参数完全一致。

### 9.1 静态版本检查与离线 V1 双卡 TP=2 Smoke

V1 引擎在 `spawn` 模式下会派生独立 `EngineCore` 与 `Worker` 子进程，测试代码必须保存为带 `if __name__ == "__main__":` 保护的 `.py` 文件，不可用 `python - <<'PY'` 直接从 `<stdin>` 启动：

```bash
set -Eeuo pipefail

export P40_ROOT="/data/paul/work/p40-ai"
export ENV_NAME="vllm-0102"                     # 0.11.0 改为 vllm-0110
export ATTN_BACKEND="TRITON_ATTN_VLLM_V1"       # 0.11.0 改为 TRITON_ATTN
export VENV="$P40_ROOT/envs/$ENV_NAME"
export MODEL="$P40_ROOT/models/Qwen2.5-0.5B-Instruct"

mkdir -p "$P40_ROOT/cache/$ENV_NAME"/{triton,vllm,inductor}

export PYTHONNOUSERSITE=1
export HF_HOME="$P40_ROOT/models/.cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="$P40_ROOT/cache/$ENV_NAME/triton"
export VLLM_CACHE_ROOT="$P40_ROOT/cache/$ENV_NAME/vllm"
export TORCHINDUCTOR_CACHE_DIR="$P40_ROOT/cache/$ENV_NAME/inductor"
export VLLM_ATTENTION_BACKEND="$ATTN_BACKEND"

# 1. 静态包版本与 sm_60 cubin 架构列表核对
"$VENV/bin/python" - <<'PY'
import torch, triton, vllm
print("torch:", torch.__version__, "archs:", torch.cuda.get_arch_list())
print("triton:", triton.__version__)
print("vllm:", vllm.__version__)
assert "sm_60" in torch.cuda.get_arch_list()
assert torch.cuda.device_count() == 4
PY

# 2. 生成并执行离线 V1 Engine 双卡 TP=2 推理 Smoke
cat >"$P40_ROOT/tests/vllm_v1_tp_smoke.py" <<'PY'
import os
from vllm import LLM, SamplingParams


def main() -> None:
    llm = LLM(
        model=os.environ["MODEL"],
        dtype="half",
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enforce_eager=True,
        max_model_len=1024,
        max_num_seqs=4,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=0.80,
    )
    outs = llm.generate(
        ["Explain paged attention in one sentence:", "Linux kernel scheduling is"],
        SamplingParams(temperature=0.0, max_tokens=24),
    )
    for o in outs:
        print("PROMPT:", o.prompt, "->", repr(o.outputs[0].text))


if __name__ == "__main__":
    main()
PY

CUDA_VISIBLE_DEVICES=0,1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  "$VENV/bin/python" "$P40_ROOT/tests/vllm_v1_tp_smoke.py"
```

### 9.2 在线 `vllm serve` 与内置 `vllm bench serve` Smoke

终端 1 在 GPU 0 启动服务（使用 `8010` 端口避免与 `0.6.1` 默认 `8000` 冲突）：

```bash
export P40_ROOT="/data/paul/work/p40-ai"
export ENV_NAME="vllm-0102"                     # 0.11.0 改为 vllm-0110
export ATTN_BACKEND="TRITON_ATTN_VLLM_V1"       # 0.11.0 改为 TRITON_ATTN
export VENV="$P40_ROOT/envs/$ENV_NAME"
export MODEL="$P40_ROOT/models/TinyLlama-1.1B-Chat-v1.0"

CUDA_VISIBLE_DEVICES=0 \
PYTHONNOUSERSITE=1 \
HF_HOME="$P40_ROOT/models/.cache" \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
TOKENIZERS_PARALLELISM=false \
TRITON_CACHE_DIR="$P40_ROOT/cache/$ENV_NAME/triton" \
VLLM_CACHE_ROOT="$P40_ROOT/cache/$ENV_NAME/vllm" \
TORCHINDUCTOR_CACHE_DIR="$P40_ROOT/cache/$ENV_NAME/inductor" \
VLLM_ATTENTION_BACKEND="$ATTN_BACKEND" \
  "$VENV/bin/vllm" serve "$MODEL" \
  --served-model-name "tinyllama-$ENV_NAME" \
  --host 127.0.0.1 \
  --port 8010 \
  --dtype half \
  --enforce-eager \
  --max-model-len 2048 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.80 \
  --swap-space 0 \
  --no-enable-log-requests
```

终端 2 执行单请求与内置 8 请求并发压测验证（且此时可在 GPU 2,3 同时运行 `envs/vllm-p40` 验证双版本并列零干扰）：

```bash
export P40_ROOT="/data/paul/work/p40-ai"
export ENV_NAME="vllm-0102"                     # 0.11.0 改为 vllm-0110
export VENV="$P40_ROOT/envs/$ENV_NAME"
export MODEL="$P40_ROOT/models/TinyLlama-1.1B-Chat-v1.0"

curl -fsS http://127.0.0.1:8010/v1/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"tinyllama-$ENV_NAME\",\"prompt\":\"Linux GPU scheduling is\",\"max_tokens\":24,\"temperature\":0}"
echo

PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$VENV/bin/vllm" bench serve \
  --backend vllm \
  --base-url http://127.0.0.1:8010 \
  --endpoint /v1/completions \
  --model "tinyllama-$ENV_NAME" \
  --tokenizer "$MODEL" \
  --dataset-name random \
  --num-prompts 8 \
  --random-input-len 64 \
  --random-output-len 32 \
  --request-rate inf
```

## 10. `scx_layered` 固定基线与加载验证

### 10.1 固定源码、产物位置与运行约束

- **固定版本**：SCX commit `d790ba716f2e8cf50a05ae728ab7c3fcf7524110`（已适配下游 `6.6.119` BPF verifier 与 watchdog）。
- **离线源码包**：`/data/paul/scx-source-d790ba716f2e-20261112-230332.tar.gz`
- **固定源码与编译目录**：`/data/paul/work/p40-ai/src/scx2`、`/data/paul/work/p40-ai/build/scx2-target-d790ba71/release/scx_layered`
- **日常运行固定副本**：`/data/paul/work/p40-ai/artifacts/scx-layered-d790ba71/scx_layered`（不要执行 `cargo clean` 或覆盖此基线副本）
- **最小配置**：`/data/paul/work/p40-ai/src/scx2/configs/p40-layered-smoke.json`
- **P40 调度约束**：`--enable-gpu-support` 基于 NVIDIA kprobe `UsedGpuTid/UsedGpuPid` 分类，不依赖 NVML 或 unified cgroup v2；VM 内 GPU NUMA ID 为 `-1`，不启用 `--enable-gpu-affinitize`。

### 10.2 固化校验与 30s 加载验收命令

首次固化二进制与生成 SHA256（仅需一次）：

```bash
set -euo pipefail
SCX_ROOT=/data/paul/work/p40-ai/src/scx2
BUILD_BIN=/data/paul/work/p40-ai/build/scx2-target-d790ba71/release/scx_layered
BASELINE_DIR=/data/paul/work/p40-ai/artifacts/scx-layered-d790ba71

grep -Fx 'commit=d790ba716f2e8cf50a05ae728ab7c3fcf7524110' "$SCX_ROOT/SOURCE_STATE.txt"
test -x "$BUILD_BIN"
install -d -m 0755 "$BASELINE_DIR"
install -m 0755 "$BUILD_BIN" "$BASELINE_DIR/scx_layered"
( cd "$BASELINE_DIR" && sha256sum scx_layered >scx_layered.sha256 && sha256sum -c scx_layered.sha256 )
"$BASELINE_DIR/scx_layered" --version
```

日常校验与 30s 加载/自动注销验收（运行期间另一终端查看 `/sys/kernel/sched_ext/state` 应为 `enabled`，退出后恢复 `disabled`）：

```bash
set -euo pipefail
SCX_ROOT=/data/paul/work/p40-ai/src/scx2
BASELINE_DIR=/data/paul/work/p40-ai/artifacts/scx-layered-d790ba71
SCX_BIN="$BASELINE_DIR/scx_layered"
SCX_CONFIG="$SCX_ROOT/configs/p40-layered-smoke.json"

( cd "$BASELINE_DIR" && sha256sum -c scx_layered.sha256 )
"$SCX_BIN" --print-and-exit "f:$SCX_CONFIG"

rc=0
timeout --signal=INT --kill-after=5s 30s "$SCX_BIN" --stats 1 "f:$SCX_CONFIG" || rc=$?
test "$rc" -eq 124
test "$(cat /sys/kernel/sched_ext/state)" = disabled
```

## 11. Nsight Systems 与 PyTorch Profiler 安装位置与验收用法

### 11.1 能力边界与安装位置

- **零系统 CUDA Toolkit 依赖**：`torch.profiler`（Kineto）直接使用各自虚拟环境内的 `nvidia-cuda-cupti-cu12` wheel（`vllm-p40` 为 `12.1.105`，`vllm-0102/0110` 为 `12.6.80`）；Nsight Systems 使用自身解压目录 `target-linux-x64/` 内置的目标端 CUPTI 与注入组件，二者仅需现有 `575.64.05` 驱动提供的 `libcuda.so.1`。
- **P40 硬件与版本边界**：
  - Nsight Systems 固定使用仍支持 Pascal 的 **`2025.1.3.140`**（备选 `2024.7`；`2025.2+` 已移除 Pascal/Volta 支持，勿执行无版本约束的在线安装）。
  - P40 可采：CUDA API、API→kernel 关联、GPU kernel/memcpy/memset、CUDA stream、NVTX、OS runtime、CPU TID 与上下文切换（要求 `kernel.perf_event_paranoid <= 2`）。
  - P40 不可采：Nsight **GPU Metrics Sampling**（硬件要求 Turing 及以上架构）。
  - **互斥纪律**：PyTorch Profiler 与 Nsight Systems 均订阅 CUPTI，严禁在同一进程同时开启（否则触发 `CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED`）。

联网开发机下载归档并在 P40 解压就位：

```bash
# [联网机] 下载官方可再分发归档
NSYS_VER=2025.1.3.140
NSYS_TAR="nsight_systems-linux-x86_64-${NSYS_VER}-archive.tar.xz"
mkdir -p "$HOME/work/p40-ai-offline/tools" && cd "$HOME/work/p40-ai-offline/tools"
curl -fLO "https://developer.download.nvidia.com/compute/cuda/redist/nsight_systems/linux-x86_64/$NSYS_TAR"
sha256sum "$NSYS_TAR" >"$NSYS_TAR.sha256"
```

```bash
# [P40 目标机] 将归档放入 packages/tools/ 后解压并执行环境预检
set -euo pipefail
export P40_ROOT=/data/paul/work/p40-ai
export NSYS_VER=2025.1.3.140
export NSYS_TAR="nsight_systems-linux-x86_64-${NSYS_VER}-archive.tar.xz"
export NSYS_PKG_DIR="$P40_ROOT/packages/tools"
export NSYS_HOME="$P40_ROOT/tools/nsight-systems-$NSYS_VER"
export NSYS_BIN="$NSYS_HOME/target-linux-x64/nsys"

cd "$NSYS_PKG_DIR" && sha256sum -c "$NSYS_TAR.sha256"
mkdir -p "$NSYS_HOME"
tar -xJf "$NSYS_TAR" --strip-components=1 -C "$NSYS_HOME"

test -x "$NSYS_BIN"
"$NSYS_BIN" --version
"$NSYS_BIN" status -e
cat /proc/sys/kernel/perf_event_paranoid
```

### 11.2 PyTorch Profiler 最小验收（`tests/torch_profiler_smoke.py`）

```bash
export P40_ROOT=/data/paul/work/p40-ai
export VENV="$P40_ROOT/envs/vllm-p40"   # 亦可替换为 vllm-0102 / vllm-0110

cat >"$P40_ROOT/tests/torch_profiler_smoke.py" <<'PY'
#!/usr/bin/env python3
import gzip, importlib.metadata as metadata, json, shutil
from pathlib import Path
import torch

out = Path("/data/paul/work/p40-ai/results/torch-profiler-smoke")
out.mkdir(parents=True, exist_ok=True)
json_path, gzip_path = out / "trace.json", out / "trace.json.gz"

print("torch:", torch.__version__, "cuda:", torch.version.cuda,
      "kineto:", torch.profiler.kineto_available(),
      "activities:", torch.profiler.supported_activities(),
      "cupti:", metadata.version("nvidia-cuda-cupti-cu12"))

assert torch.cuda.is_available() and torch.profiler.kineto_available()
assert torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities()

a = torch.randn(1024, 1024, device="cuda")
b = torch.randn(1024, 1024, device="cuda")
for _ in range(3):
    torch.mm(a, b)
torch.cuda.synchronize()

with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
) as prof:
    for _ in range(4):
        with torch.profiler.record_function("p40_mm_relu"):
            result = torch.mm(a, b).relu_()
    torch.cuda.synchronize()

assert result.is_cuda
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15))
prof.export_chrome_trace(str(json_path))
with json_path.open("rb") as src, gzip.open(gzip_path, "wb") as dst:
    shutil.copyfileobj(src, dst)

trace = json.loads(json_path.read_text())
gpu_events = [
    e for e in trace.get("traceEvents", [])
    if str(e.get("cat", "")).lower() == "kernel" or str(e.get("cat", "")).lower().startswith("gpu_")
]
print("GPU activity count:", len(gpu_events), "sample:", [e.get("name") for e in gpu_events[:5]])
if not gpu_events:
    raise SystemExit("FAIL: Chrome trace 中无真实 GPU kernel activity")
print("PASS: Chrome trace 中存在真实 CUDA activity")
PY
chmod +x "$P40_ROOT/tests/torch_profiler_smoke.py"

rm -rf "$P40_ROOT/results/torch-profiler-smoke"
CUDA_VISIBLE_DEVICES=0 "$VENV/bin/python" "$P40_ROOT/tests/torch_profiler_smoke.py" \
  2>&1 | tee "$P40_ROOT/logs/torch-profiler-smoke.log"
```

### 11.3 Nsight Systems 最小验收（`tests/nsys_cuda_smoke.py`）

```bash
set -euo pipefail
export P40_ROOT=/data/paul/work/p40-ai
export VENV="$P40_ROOT/envs/vllm-p40"
export NSYS_BIN="${NSYS_BIN:-$(command -v nsys || echo $P40_ROOT/tools/nsight-systems-2025.1.3.140/target-linux-x64/nsys)}"

cat >"$P40_ROOT/tests/nsys_cuda_smoke.py" <<'PY'
#!/usr/bin/env python3
import torch

assert torch.cuda.is_available()
a = torch.randn(1024, 1024, device="cuda")
b = torch.randn(1024, 1024, device="cuda")
for _ in range(3):
    torch.mm(a, b)
torch.cuda.synchronize()

torch.cuda.nvtx.range_push("p40_nsys_mm")
for _ in range(20):
    result = torch.mm(a, b).relu_()
torch.cuda.synchronize()
torch.cuda.nvtx.range_pop()
assert result.is_cuda
print("PASS: CUDA workload completed")
PY
chmod +x "$P40_ROOT/tests/nsys_cuda_smoke.py"

RUN="$P40_ROOT/results/nsys-smoke"
rm -rf "$RUN" && mkdir -p "$RUN"

# 首轮关闭 CPU ctxsw 验证纯 CUDA/NVTX/OSRT；如需采集线程调度再将 --cpuctxsw=none 改为 process-tree（需 perf_event_paranoid<=2）
CUDA_VISIBLE_DEVICES=0 "$NSYS_BIN" profile \
  --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --osrt-threshold=1000 \
  --force-overwrite=true --output="$RUN/torch-cuda" \
  "$VENV/bin/python" "$P40_ROOT/tests/nsys_cuda_smoke.py"

test -s "$RUN/torch-cuda.nsys-rep"
"$NSYS_BIN" stats \
  --report cuda_api_sum --report cuda_gpu_kern_sum \
  --report cuda_gpu_trace --report nvtx_sum \
  "$RUN/torch-cuda.nsys-rep" | tee "$RUN/stats.txt"
```

### 11.4 采集 vLLM 的三种标准方式

1. **Nsight Systems 延迟窗口采集在线 vLLM**（`launch` 阶段不采集，待模型加载与 warmup 后再 `start`/`stop`）：

```bash
# 终端 A：包裹启动服务（TP=2 时需额外加 VLLM_WORKER_MULTIPROC_METHOD=spawn 确保注入 Rank 1 子进程）
export P40_ROOT=/data/paul/work/p40-ai
export VENV="$P40_ROOT/envs/vllm-p40"
export MODEL="$P40_ROOT/models/TinyLlama-1.1B-Chat-v1.0"
export SESSION=p40vllm

CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 HF_HOME="$P40_ROOT/models/.cache" \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
VLLM_ATTENTION_BACKEND=XFORMERS \
  nsys launch --session-new="$SESSION" --trace=cuda,nvtx,osrt --osrt-threshold=1000 \
  "$VENV/bin/python" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --served-model-name tinyllama-p40 --host 127.0.0.1 --port 8000 \
    --dtype half --enforce-eager --guided-decoding-backend lm-format-enforcer \
    --max-model-len 2048 --max-num-seqs 8 --max-num-batched-tokens 2048 \
    --gpu-memory-utilization 0.80 --swap-space 0 --disable-log-requests
```

```bash
# 终端 B：预热请求 -> 开启采集 -> 发送 4 条请求 -> 停止采集并导出汇总
until curl -fsS http://127.0.0.1:8000/v1/models >/dev/null; do sleep 2; done
curl -fsS http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"tinyllama-p40","prompt":"warmup","max_tokens":8,"temperature":0}' >/dev/null

RUN="$P40_ROOT/results/nsys-vllm-$(date +%Y%m%d-%H%M%S)" && mkdir -p "$RUN"
nsys start --session=p40vllm --sample=none --cpuctxsw=process-tree \
  --force-overwrite=true --output="$RUN/p40-vllm"
for _ in 1 2 3 4; do
  curl -fsS http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"model":"tinyllama-p40","prompt":"Linux GPU scheduling is","max_tokens":32,"temperature":0}' >/dev/null
done
nsys stop --session=p40vllm
nsys stats --report cuda_gpu_trace --report cuda_gpu_kern_sum --report cuda_api_sum \
  --report cuda_gpu_mem_time_sum --report nvtx_sum --report osrt_sum \
  "$RUN/p40-vllm.nsys-rep" | tee "$RUN/stats.txt"
```

2. **PyTorch Profiler 采集在线 vLLM**（启动服务**前**必须导出 `VLLM_TORCH_PROFILER_DIR` 以注册 `/start_profile`、`/stop_profile`，并调大 RPC 超时留出 gzip trace 落盘时间）：

```bash
export RUN="$P40_ROOT/results/torch-vllm-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN/torch"
export VLLM_TORCH_PROFILER_DIR="$RUN/torch"
export VLLM_RPC_GET_DATA_TIMEOUT_MS=1800000
# 随后在同一 shell 按 8.1 节启动服务；就绪后在另一终端触发 2~8 请求短窗口（或用 benchmark_serving.py --profile）：
curl -fsS -X POST http://127.0.0.1:8000/start_profile
for _ in 1 2 3 4; do
  curl -fsS http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"model":"tinyllama-p40","prompt":"Linux GPU scheduling is","max_tokens":32,"temperature":0}' >/dev/null
done
curl -fsS -X POST http://127.0.0.1:8000/stop_profile
for trace in "$RUN"/torch/*.pt.trace.json.gz; do gzip -t "$trace" && ls -lh "$trace"; done
```

3. **PyTorch Profiler 采集离线 `LLM.generate`**（构造 `LLM` 前设置 `VLLM_TORCH_PROFILER_DIR`）：

```python
import os
os.environ["VLLM_TORCH_PROFILER_DIR"] = "/data/paul/work/p40-ai/results/offline-profile"
from vllm import LLM, SamplingParams

llm = LLM(model="/data/paul/work/p40-ai/models/opt-125m", dtype="half", enforce_eager=True)
params = SamplingParams(temperature=0, max_tokens=32)
llm.generate(["warmup"], params, use_tqdm=False)
llm.start_profile()
llm.generate(["Linux GPU scheduling is", "The Linux kernel"], params, use_tqdm=False)
llm.stop_profile()
```

### 11.5 分工原则与开销纪律

- **Nsight Systems** 用于观测 GPU stream 空洞、发起 CUDA API 的 CPU TID、线程睡眠唤醒与多进程时序；**PyTorch Profiler** 用于定位 Python/ATen 算子耗时、算子到 kernel 映射及调用栈。
- Profiler 仅采集 warmup 后的 2～8 个请求或 10～30s 窄窗口；开启 Profiler 轮次的吞吐与延迟受插桩及 trace flush 干扰，不可混入纯净性能基线。

## 12. 多模型与多部署模式运行指南（单卡 / TP / PP / 双副本）

### 12.1 已就绪模型规格、显存预算与负载特征

五个模型均已就绪于 `/data/paul/work/p40-ai/models/`，可由 `envs/vllm-p40`（`0.6.1.post1`）及 `envs/vllm-0102` / `envs/vllm-0110` 环境直接共享读取（均原生支持 `LlamaForCausalLM`、`Qwen2ForCausalLM`、`OPTForCausalLM`）：

- **`TinyLlama-1.1B-Chat-v1.0`**（`/data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0`，
  rev `fe8a4ea1ffedaf415f4da2f062534de366a451e6`）：`LlamaForCausalLM`，参数
  `1,100,048,384`，22 层，hidden 2048，32 heads / 4 KV heads（head_dim 64），词表
  32000，FP16 权重约 2.05 GiB；KV 约 22 KiB/token（8×2048 约 352 MiB）。作为基线，
  `--enforce-eager` 下 QPS 3 早期窗口约交付 138 output tok/s、完成约 2 req/s 并积压。
- **`Qwen2.5-0.5B-Instruct`**（`/data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct`，
  rev `7ae557604adf67be50417f59c2c2f167def9a775`）：`Qwen2ForCausalLM`，参数
  `494,032,768`，24 层，hidden 896，14 heads / 2 KV heads（head_dim 64），词表
  151936，FP16 权重约 942 MiB；KV 约 12 KiB/token（8×2048 约 192 MiB）。FLOPs 约为
  TinyLlama 的 45%，但 24 层且大词表拉高 logits/softmax/sampling 成本，预期吞吐仅高约
  1.4～2.0 倍，eager launch 压力与 TinyLlama 相近或更高。
- **`SmolLM2-360M-Instruct`**（`/data/paul/work/p40-ai/models/SmolLM2-360M-Instruct`，
  rev `a10cc1512eabd3dde888204e902eca88bddb4951`）：`LlamaForCausalLM`，参数
  `361,821,120`，32 层，hidden 960，15 heads / 5 KV heads（head_dim 64），词表
  49152，FP16 权重约 690 MiB；KV 约 40 KiB/token（8×2048 约 640 MiB）。FLOPs 约为
  TinyLlama 的 33%，但深达 32 层且 step 频率更高，预期吞吐高约 1.8～2.8 倍，最易暴露
  CPU feeder 提交瓶颈。
- **`opt-125m`**（`/data/paul/work/p40-ai/models/opt-125m`，
  rev `27dcfa74d334bc871f3234de431e71c6eeba5dd6`）：`OPTForCausalLM`，标称 125M，
  12 层，hidden 768，12 heads（无 GQA，head_dim 64），词表 50272，FP16 权重约
  239 MiB；KV 约 36 KiB/token（8×2048 约 576 MiB）。非 instruction-tuned（不考核文本
  质量），用于构造低 GPU 计算、高 decode step 频率的 CPU launch/sampling-bound 压力点
  （固定调度与 Python/D2H 开销不按参数缩小，预期吞吐高约 3～6 倍而非 8.8 倍）。
- **`Qwen2.5-7B-Instruct`**（`/data/paul/work/p40-ai/models/Qwen2.5-7B-Instruct`，
  rev `a09a35458c702b33eeacc393d103063234e8bc28`）：`Qwen2ForCausalLM`，参数
  `7,615,616,512`，28 层，hidden 3584，28 heads / 4 KV heads（head_dim 128），词表
  152064，4 个 FP16 safetensors 共 `15,231,271,888` bytes（约 14.19 GiB）；KV 约
  56 KiB/token（`max-model-len=2048` 下 `max-num-seqs=4` 约 448 MiB、`8` 约
  896 MiB）。

理论 KV 公式 `2 × num_layers × num_kv_heads × head_dim × 2 bytes` 仅计 K/V
payload（不含 block metadata、对齐与临时 workspace）。vLLM 会按
`--gpu-memory-utilization`（小模型默认 `0.80`，7B 单卡起始 `0.90`）将剩余显存预留为
KV cache，因此 `nvidia-smi` 显存远高于静态权重（如 7B 单卡约 20～22 GiB）属正常预留。

五模型本地完整性快速预检：

```bash
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
PYTHONNOUSERSITE=1 \
  /data/paul/work/p40-ai/envs/vllm-p40/bin/python - <<'PY'
from pathlib import Path
from transformers import AutoConfig, AutoTokenizer

for path in (
    Path("/data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0"),
    Path("/data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct"),
    Path("/data/paul/work/p40-ai/models/SmolLM2-360M-Instruct"),
    Path("/data/paul/work/p40-ai/models/opt-125m"),
    Path("/data/paul/work/p40-ai/models/Qwen2.5-7B-Instruct"),
):
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    assert list(path.glob("*.safetensors")) or list(path.glob("pytorch_model*.bin"))
    print(
        path.name,
        config.architectures,
        f"layers={config.num_hidden_layers}",
        f"heads={config.num_attention_heads}",
        f"vocab={tokenizer.vocab_size}",
        (path / "MODEL_REVISION.txt").read_text().strip(),
    )
PY
```

### 12.2 部署模式约束与双卡 NCCL 预检

四种运行模式的机制与模型约束：

- **单卡（`single`）**：单 GPU 独立加载完整权重并处理全部请求。
- **张量并行（`tp`）**：将同一层的 attention/MLP 矩阵切分到多卡，每 token 每层
  协同计算并执行 NCCL all-reduce。可降低单卡权重和计算量，但对 PCIe/NCCL 延迟
  敏感；要求 `num_attention_heads` 能被 TP size 整除（TinyLlama 32、opt-125m 12、
  Qwen2.5-7B 28 均支持 TP=2/4；Qwen2.5-0.5B 为 14 heads，仅支持 TP=2、不支持
  TP=4；SmolLM2-360M 为 15 heads，不支持 TP=2/4）。
- **流水线并行（`pp`）**：按层切分 stage（如 7B 28 层 PP=2 每卡约 14 层），仅在
  stage 边界传递 activation，通信次数少于 TP；但单请求/低并发存在 pipeline
  bubble，需靠多个 microbatch 重叠。小模型层数少、单 stage 计算短，通常不适合
  双卡吞吐对照；7B 在当前全 PHB、无 NVLink 拓扑下与 TP 孰优由实测决定。
- **独立副本（`replicas`）**：非模型并行，每卡加载完整模型（如 `--gpu-ids 0,1`
  默认启动 `127.0.0.1:8000` 与 `127.0.0.1:8001`），请求轮询分发，卡间无 NCCL；
  单请求仅用单卡，全 PHB 拓扑下聚合并发与吞吐通常更高（小模型 TP=2 主要用于测量
  单请求模型并行、NCCL/PCIe 成本及多 rank feeder 调度）。

双卡 NCCL 预检注意：切勿混用 `CUDA_VISIBLE_DEVICES=0,1` 与 `--nproc-per-node=4`。
此时子进程仅见 `cuda:0` 和 `cuda:1`，rank 2/3 调用 `torch.cuda.set_device(2/3)`
会在 NCCL 初始化之前直接报 `CUDA error: invalid device ordinal`，并非 P2P、PHB、
IOMMU 或 NCCL transport 失败。确认 `/data/paul/work/p40-ai/tests/nccl_allreduce.py`
按 `world_size` 动态断言（`expected = dist.get_world_size() * (dist.get_world_size() - 1) / 2`）
后执行：

```bash
CUDA_VISIBLE_DEVICES=0,1 \
NCCL_DEBUG=INFO \
NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P,SHM,NET \
NCCL_TOPO_DUMP_FILE=/data/paul/work/p40-ai/results/nccl-topo-2gpu.xml \
  /data/paul/work/p40-ai/envs/vllm-p40/bin/torchrun \
  --standalone \
  --nproc-per-node=2 \
  /data/paul/work/p40-ai/tests/nccl_allreduce.py \
  2>&1 | tee /data/paul/work/p40-ai/results/nccl-allreduce-2gpu.log
```

### 12.3 负载脚本功能与通用运行规则

压测统一使用 `/data/paul/work/p40-ai/src/bench/p40_vllm_load.py`（对应本仓库
`Documentation/gpt_projs/infra_p40/p40_vllm_load.py`）。脚本只负责拉起本地 vLLM
并以泊松到达发送短（50%）、中（35%）、长（15%）混合请求（比例定义在脚本顶部
`PROMPT_MIX`），不切换调度器，也不跑 ABBA 或 CPU 混部（旧 `scx_layered_vllm_bench/`
仅作调度器专项工具）。

核心参数语义与运行纪律：

- **端口、命名与日志**：`--gpu-id N` / `--gpu-ids` 默认起始端口为 `8000 + 首卡编号`
  （`replicas` 依次递增），模型目录名自动作为 `--served-model-name` 并写入日志名。
  窗口与汇总指标（成功率、timeout/error/dropped、输入/输出 tok/s 及 TTFT/TPOT/E2E
  的 P50/P95/P99）写入 `/data/paul/work/p40-ai/results/simple-load/*.log`，各实例
  服务日志写入同名 `.server.log`。
- **语料与生成长度**：`--prompt-file` 可加载本地脱敏语料（每非空行一段）；日常模式默认
  允许正常输出 EOS，跨模型或跨部署容量对比统一加 `--ignore-eos` 强制生成到 `max_tokens`。
- **多卡参数作用域**：`pp` 自动追加 `--pipeline-parallel-size <N> --distributed-executor-backend mp`；
  `replicas` 下 `--qps` 为所有副本**合计** offered QPS 并按请求轮询（如总 QPS 3 时双卡
  平均每卡约 1.5 QPS，切勿按单卡重复传 3 导致负载翻倍），`--max-inflight` 为客户端共享
  上限，`--max-num-seqs` 在 `single/tp/pp` 作用于唯一服务、在 `replicas` 作用于单副本。
- **清场与 NCCL 基线纪律**：每次启动前先执行 `nvidia-smi` 确认目标 GPU 无残留进程，
  退出后确认端口释放且无残留 vLLM 进程；TP 首次基线统一加 `--disable-custom-all-reduce`
  强制走 NCCL，通过后再单独去掉该参数测 custom all-reduce，两类结果不可混为同一 case。

### 12.4 小模型各模式运行（TinyLlama / Qwen2.5-0.5B / SmolLM2 / OPT）

1. **单卡运行（`single`）**

日常业务负载（允许正常 EOS，以默认模型 TinyLlama 为例）：

```bash
/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
  --deployment single \
  --gpu-id 0 \
  --model /data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0 \
  --duration 300 \
  --warmup 30 \
  --qps 0.5 \
  --max-inflight 16 \
  --interval 10
```

四小模型逐个低 QPS 容量基线 smoke（固定 `--ignore-eos`；要求无架构/权重/tokenizer/CUDA/Xid
报错、有成功请求与非零 token、GPU 归属正确且退出无残留）：

```bash
for model_dir in \
  /data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0 \
  /data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct \
  /data/paul/work/p40-ai/models/SmolLM2-360M-Instruct \
  /data/paul/work/p40-ai/models/opt-125m
do
  /data/paul/work/p40-ai/envs/vllm-p40/bin/python \
    /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
    --deployment single \
    --gpu-id 0 \
    --model "$model_dir" \
    --duration 180 \
    --warmup 30 \
    --qps 0.5 \
    --max-inflight 8 \
    --interval 10 \
    --ignore-eos
done
```

2. **双卡 TP=2（`tp`，NCCL 基线，以 Qwen2.5-0.5B 为例；TinyLlama / opt-125m 替换 `--model` 全路径即可）**

```bash
NCCL_DEBUG=INFO \
NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P,SHM,NET \
NCCL_TOPO_DUMP_FILE=/data/paul/work/p40-ai/results/nccl-topo-qwen-tp2.xml \
  /data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
  --deployment tp \
  --gpu-ids 0,1 \
  --disable-custom-all-reduce \
  --model /data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct \
  --duration 600 \
  --warmup 60 \
  --qps 3 \
  --max-inflight 64 \
  --max-num-seqs 8 \
  --interval 10 \
  --ignore-eos
```

3. **双卡双副本（`replicas`，保持相同总 QPS、seed、输出策略和 inflight；四小模型均适用）**

```bash
/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
  --deployment replicas \
  --gpu-ids 0,1 \
  --model /data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct \
  --duration 600 \
  --warmup 60 \
  --qps 3 \
  --max-inflight 64 \
  --max-num-seqs 8 \
  --interval 10 \
  --ignore-eos
```

### 12.5 Qwen2.5-7B 各模式运行（单卡 / TP=2 / PP=2 / 双副本）

1. **单卡 smoke（`single`）**

```bash
/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
  --deployment single \
  --gpu-id 0 \
  --model /data/paul/work/p40-ai/models/Qwen2.5-7B-Instruct \
  --duration 120 \
  --warmup 60 \
  --qps 0.10 \
  --max-inflight 4 \
  --max-model-len 2048 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.90 \
  --interval 10 \
  --ignore-eos
```

若初始化报可用 KV cache block 不足，勿改权重或重装 CUDA 包，按顺序排查：
（1）保持 `max-model-len=2048`，确认无其他进程占卡；（2）`max-num-seqs` 从 4 降到
2；（3）仅在显存确有余量时将 `gpu-memory-utilization` 从 0.90 提到 0.92；（4）保留
完整 server log。

2. **双卡 TP=2（`tp`，NCCL 基线）**

```bash
NCCL_DEBUG=INFO \
NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P,SHM,NET \
NCCL_TOPO_DUMP_FILE=/data/paul/work/p40-ai/results/nccl-topo-qwen7b-tp2.xml \
  /data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
  --deployment tp \
  --gpu-ids 0,1 \
  --disable-custom-all-reduce \
  --model /data/paul/work/p40-ai/models/Qwen2.5-7B-Instruct \
  --duration 300 \
  --warmup 60 \
  --qps 0.25 \
  --max-inflight 16 \
  --max-model-len 2048 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.85 \
  --interval 10 \
  --ignore-eos
```

3. **双卡 PP=2（`pp`）**

```bash
NCCL_DEBUG=INFO \
NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P,SHM,NET \
NCCL_TOPO_DUMP_FILE=/data/paul/work/p40-ai/results/nccl-topo-qwen7b-pp2.xml \
  /data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
  --deployment pp \
  --gpu-ids 0,1 \
  --model /data/paul/work/p40-ai/models/Qwen2.5-7B-Instruct \
  --duration 300 \
  --warmup 60 \
  --qps 0.25 \
  --max-inflight 16 \
  --max-model-len 2048 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.85 \
  --interval 10 \
  --ignore-eos
```

4. **双卡双副本（`replicas`）**

```bash
/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
  --deployment replicas \
  --gpu-ids 0,1 \
  --model /data/paul/work/p40-ai/models/Qwen2.5-7B-Instruct \
  --duration 300 \
  --warmup 60 \
  --qps 0.25 \
  --max-inflight 16 \
  --max-model-len 2048 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.90 \
  --interval 10 \
  --ignore-eos
```

### 12.6 容量扫描、公平口径与 Feeder 压力分析

- **并发上限口径**：单服务模式（`single/tp/pp`）与多副本（双副本/四副本）的
  `--max-num-seqs` 作用范围不同，报告时须同时注明每服务配置与全局 active sequence
  上限。双卡对照分两档：（1）部署级口径：每服务保持各自配置上限（如 0.5B TP=2
  全局最多 8 vs 双副本每服务 8、合计 16），反映副本架构真实并发能力；（2）等全局
  上限口径：控制全局上限一致（如 TP=2 `--max-num-seqs 8` vs 双副本
  `--max-num-seqs 4`、合计 8）。
- **QPS 梯度扫描**：先通过低 QPS smoke，再按梯度独立寻找最大稳定点（正式点至少
  warmup 60s、duration 300s，固定相同 seed、prompt mix、`--ignore-eos` 与 eager
  配置；不假设各模型/各模式饱和点相同，同总 QPS 比在线延迟，各自饱和后比最大 goodput）：
  - 小模型单卡：`0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0`（6 QPS 仍无积压则继续上探）
  - 小模型双卡对照：`1, 2, 3, 4, 5, 6, 8`
  - Qwen2.5-7B 各模式：`0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00`
- **最大稳定点判据与采集项**：要求 inflight 不持续增长（记录斜率）、无
  dropped/timeout/error、TTFT 与 E2E 不随时间单调上升。统一记录：聚合 completed
  req/s（而非仅看 offered QPS）、input/output tok/s；TTFT、TPOT、E2E 的
  P50/P95/P99；每卡 SM/利用率、memory active、功耗、显存；每个 worker/executor
  TID 的 CPU%、runqueue wait、context switches 及 `cuLaunchKernel` 次数/秒；TP/PP
  的 NCCL transport 与 collective/send-recv 时间；双副本两实例完成量与 GPU 利用率
  均衡性；Nsight Systems 中的 GPU kernel gap 与 pipeline bubble。
- **Feeder 提交压力派生量与调度判据**：

  ```text
  decode steps/s       ≈ 1000 / 稳态 TPOT(ms)
  CPU time/step        = executor CPU seconds / decode steps
  launches/step        = cuLaunchKernel count / decode steps
  runqueue wait ratio  = Δschedstat.wait / (Δruntime + Δwait)
  ```

  executor CPU 100% 不能单独解释为提交瓶颈，它混合了 Python/PyTorch dispatch、CUDA
  launch、驱动锁与 sampling 同步时的 active spin。只有同时观测到 executor
  `runqueue wait` 与同一时段的 GPU timeline 空洞，调度器提高该 TID/cgroup 运行机会
  才有明确吞吐收益；若线程持续 on-CPU 在 `libcuda` 中 spin 且 GPU 已满，提高调度
  优先级通常不会增加 TPS。

## 13. 内核调度基线压测与多维观测速拷手册（TPS / 稀疏 TTFT）

本章面向实际内核调度调优前的**基线采集与瓶颈定位**，提供可直接顺着拷贝执行的完整命令流。当前阶段固定关闭 `scx_layered`（使用内核默认调度器获取基线），围绕两个核心方向寻找优化切入点：

1. **唤醒与抢占优先级路径**：观测关键 feeder / RPC / NCCL 线程的上下文切换频率（主动睡眠唤醒 `cswch/s`、时间片耗尽或被抢占 `nvcswch/s`）、就绪队列等待时间（`%wait`、`schedstat`），以及是否由此产生 **GPU stream 空洞**。
2. **CPU 容量、频率与微架构局部性**：观测关键线程的单核 CPU 饱和度（`py-spy` Python + Native 栈分布）、运行逻辑核漂移、跨核/跨 LLC 迁移以及空闲唤醒后的频率爬升成本（重点体现在低频稀疏请求的 **TTFT** 抖动）。

### 13.1 五个标准测试 Case 与无环境变量目录规范

1. **五个标准测试 Case（统一默认基于 `TinyLlama-1.1B-Chat-v1.0`，换其他模型仅需改 `--model`）**
   - **吞吐组（高负载稳态测 TPS、TPOT 与 GPU 连续性，强制 `--ignore-eos`）**
     - **Case 1（单卡单副本 TPS）**：`--deployment single --gpu-id 0`
     - **Case 2（双卡 TP=2 TPS）**：`--deployment tp --gpu-ids 0,1 --disable-custom-all-reduce`
     - **Case 3（双卡双副本 TPS）**：`--deployment replicas --gpu-ids 0,1`（提供与前两者同总流量 `--qps 3.0` 对照，以及双卡满载 `--qps 5.0` 对照）
   - **稀疏请求组（“时不时发一个请求”，零排队延迟下测唤醒与首 token 延迟 TTFT）**
     - **Case 4（单卡单副本稀疏 TTFT）**：`--deployment single --gpu-id 0 --qps 0.2 --max-inflight 2`（平均约 5s 一条请求，请求间服务完全空闲）
     - **Case 5（双卡 TP=2 稀疏 TTFT）**：`--deployment tp --gpu-ids 0,1 --disable-custom-all-reduce --qps 0.2 --max-inflight 2`（叠加双进程唤醒与每层 NCCL all-reduce 同步屏障）

2. **目录与命名硬性约定（不用散乱环境变量）**
   - **不再使用 `$CASE`、`$REP` 或随机 `$SESSION` 环境变量**：每次测试直接把 Case 名写进唯一的 `RUN` 文件夹路径中（纯净基线用 `/data/paul/work/p40-ai/results/base-<case>`，带观测运行用 `/data/paul/work/p40-ai/results/obs-<case>`；后续验证不同 `scx_layered` 配置时，只需把前缀 `base-`/`obs-` 换成配置名如 `scx-preempt-tps-tp2`）。
   - `nsys` 固定使用唯一会话名 `p40vllm`（每次启动前自动清理旧会话），输出产物统一落在当前 `$RUN` 目录下的固定文件名：`load.log`、`pids.txt`、`threads.txt`、`pidstat.txt`、`pidstat-threads.txt`、`schedstat.txt`、`pyspy-<pid>.raw`、`trace.nsys-rep`、`summary.txt`、`stats.txt`。
   - 每个代码块首行均自带该 Case 的 `RUN=/data/paul/work/p40-ai/results/...`，跨 SSH 终端直接复制粘贴即可独立运行。

3. **纯净基线轮与包裹观测轮分离纪律**
   - **第一阶段（13.3 节，纯净基线轮）**：直接运行 `p40_vllm_load.py`，不挂 `nsys`、不采 `py-spy`，获取无扰动的真实 `tok/s(in/out)` 与 `ttft/tpot/e2e (p50/p95/p99)`；固定 `--seed 42 --ignore-eos` 保证各轮请求序列长度分布严格一致。
   - **第二阶段（13.4 节，包裹观测轮）**：开两个 SSH 终端。**终端 1** 用 `nsys launch --session-new=p40vllm` 包裹启动 `p40_vllm_load.py`；待终端 1 输出 `开始压测`（预热结束进入正式窗口）后，在**终端 2** 拷贝观测块，**自动按顺序错峰执行** `pidstat + schedstat (30s)` → `py-spy (30s)` → `nsys start/stop (20s~30s)`，避免 `py-spy --native` 栈采样干扰 Nsight 时间线。`nsys stop` 完成后可在终端 1 按一次 `Ctrl+C` 优雅收尾（或等其自然结束），随后在终端 2 执行 `nsys stats` 生成报告。

### 13.2 登录目标机、环境预检与观测辅助脚本准备（开测前执行一次）

在跳板机登录 P40 目标机（若本地修改过 `docs/notes/p40_vllm_load.py`，先同步至目标机 `/data/paul/work/p40-ai/src/bench/p40_vllm_load.py`）：

```bash
# 如需同步最新压测脚本，在本地开发机执行：
# scp -P 36000 docs/notes/p40_vllm_load.py root@100.102.32.6:/data/paul/work/p40-ai/src/bench/p40_vllm_load.py

ssh root@100.102.32.6 -p 36000
```

登录目标机后，执行一次性环境检查、开启内核 `schedstats` 计时（用于统计精确就绪队列排队延迟 `rq_wait`），并写入两个轻量离线分析脚本（线程调度差分统计 `sched_delta.py` 与 Nsight GPU 空洞统计 `nsys_gpu_gaps.py`）：

```bash
set -euo pipefail

# 1. 确认当前未加载 scx_layered（基线必须为 disabled）
cat /sys/kernel/sched_ext/state
test "$(cat /sys/kernel/sched_ext/state)" = "disabled"

# 2. 开启内核 schedstat 统计（后续对比 scx 配置时保持同样为 1）
sysctl -w kernel.sched_schedstats=1

# 3. 清理残留 nsys 会话，确认 GPU 0/1 无残留进程、8000/8001 端口空闲
nsys shutdown --session=p40vllm 2>/dev/null || true
nvidia-smi
ss -tlnp | grep -E ':800[01]\b' || echo "ports 8000/8001 free"

# 4. 检查观测工具与脚本就绪，并保存机器静态拓扑与 CPU 调频策略快照
nsys --version
py-spy --version
pidstat -V
test -f /data/paul/work/p40-ai/src/bench/p40_vllm_load.py

mkdir -p /data/paul/work/p40-ai/results/host-baseline-info /data/paul/work/p40-ai/tests
{
  uname -a
  lscpu -e=CPU,NODE,SOCKET,CORE,CACHE,ONLINE,MHZ
  head -n 1 /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null || true
  nvidia-smi topo -m
} | tee /data/paul/work/p40-ai/results/host-baseline-info/env.txt

# 5. 生成线程级 schedstat 就绪等待与被动抢占差分脚本
cat >/data/paul/work/p40-ai/tests/sched_delta.py <<'PY'
#!/usr/bin/env python3
import sys, time
from pathlib import Path

pids = [p.strip() for p in sys.argv[1].split(",") if p.strip()]
dur = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0

def snap():
    out = {}
    for pid in pids:
        tdir = Path(f"/proc/{pid}/task")
        if not tdir.is_dir():
            continue
        for tp in tdir.iterdir():
            tid = tp.name
            try:
                comm = (tp / "comm").read_text().strip()
                run_ns, wait_ns, slices = map(int, (tp / "schedstat").read_text().split()[:3])
                st = (tp / "stat").read_text()
                cpu = int(st[st.rfind(")") + 2:].split()[36])
                vcs = nvcs = 0
                cpus_allow = ""
                for line in (tp / "status").read_text().splitlines():
                    if line.startswith("voluntary_ctxt_switches:"):
                        vcs = int(line.split()[1])
                    elif line.startswith("nonvoluntary_ctxt_switches:"):
                        nvcs = int(line.split()[1])
                    elif line.startswith("Cpus_allowed_list:"):
                        cpus_allow = line.split()[1]
                out[(int(pid), int(tid))] = (comm, run_ns, wait_ns, slices, vcs, nvcs, cpu, cpus_allow)
            except Exception:
                continue
    return out

s0 = snap()
time.sleep(dur)
s1 = snap()

rows = []
for key, v1 in s1.items():
    if key not in s0:
        continue
    v0 = s0[key]
    d_run = (v1[1] - v0[1]) / 1e6
    d_wait = (v1[2] - v0[2]) / 1e6
    d_sl = v1[3] - v0[3]
    d_vcs = v1[4] - v0[4]
    d_nvcs = v1[5] - v0[5]
    avg_w_us = (d_wait * 1000.0 / d_sl) if d_sl > 0 else 0.0
    wait_pct = (d_wait * 100.0 / (d_run + d_wait)) if (d_run + d_wait) > 0 else 0.0
    rows.append((d_run, key[0], key[1], v1[0], v0[6], v1[6], v1[7], d_wait, wait_pct, d_sl, avg_w_us, d_vcs, d_nvcs))

rows.sort(reverse=True)
print(f"{'PID':>7} {'TID':>7} {'COMM':<16} {'CPU0->1':>7} {'ALLOW':<7} {'ON_CPU_ms':>10} {'RQ_WAIT_ms':>10} {'WAIT%':>6} {'SLICES':>8} {'AVG_W_us':>9} {'VCS':>8} {'NVCS':>8}")
for d_run, pid, tid, comm, c0, c1, allow, d_wait, wpct, d_sl, avg_w, vcs, nvcs in rows:
    if d_run < 1.0 and d_wait < 1.0 and vcs == 0 and nvcs == 0:
        continue
    print(f"{pid:7d} {tid:7d} {comm:<16} {f'{c0}->{c1}':>7} {allow:<7} {d_run:10.1f} {d_wait:10.1f} {wpct:5.1f}% {d_sl:8d} {avg_w:9.1f} {vcs:8d} {nvcs:8d}")
PY

# 6. 生成 Nsight SQLite 全流合并 GPU 空洞（Idle Gap）量化脚本
cat >/data/paul/work/p40-ai/tests/nsys_gpu_gaps.py <<'PY'
#!/usr/bin/env python3
import math, sqlite3, sys
from collections import defaultdict

db = sys.argv[1]
conn = sqlite3.connect(db)
cur = conn.cursor()
tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
target_tables = [t for t in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET") if t in tables]

by_dev = defaultdict(list)
for t in target_tables:
    for dev, s, e in cur.execute(f"SELECT deviceId, start, end FROM {t} WHERE end > start"):
        by_dev[int(dev)].append((int(s), int(e)))

def pct(vals, p):
    if not vals:
        return 0.0
    pos = (len(vals) - 1) * p / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return vals[lo] if lo == hi else vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)

for dev in sorted(by_dev):
    ivs = sorted(by_dev[dev])
    merged = [list(ivs[0])]
    gaps_us = []
    for s, e in ivs[1:]:
        if s > merged[-1][1]:
            gaps_us.append((s - merged[-1][1]) / 1000.0)
            merged.append([s, e])
        elif e > merged[-1][1]:
            merged[-1][1] = e
    win_ms = (merged[-1][1] - merged[0][0]) / 1e6
    busy_ms = sum(e - s for s, e in merged) / 1e6
    gs = sorted(gaps_us)
    intra = [g for g in gs if 100.0 <= g < 100000.0]
    g1000 = [g for g in gs if 1000.0 <= g < 100000.0]
    idle_100m = [g for g in gs if g >= 100000.0]
    print(
        f"GPU {dev}: window={win_ms:.1f}ms busy={busy_ms:.1f}ms ({busy_ms*100.0/win_ms:.1f}%) "
        f"merged_spans={len(merged)} intra_gaps(0.1~100ms)={len(intra)}({sum(intra)/1000.0:.1f}ms) "
        f"intra_gaps(1~100ms)={len(g1000)}({sum(g1000)/1000.0:.1f}ms) idle_periods(>=100ms)={len(idle_100m)} "
        f"intra_gap_us(p50/p95/p99/max)={pct(intra,50):.1f}/{pct(intra,95):.1f}/{pct(intra,99):.1f}/{(intra[-1] if intra else 0.0):.1f}"
    )
PY

chmod +x /data/paul/work/p40-ai/tests/sched_delta.py /data/paul/work/p40-ai/tests/nsys_gpu_gaps.py
```

---

### 13.3 第一阶段：五个 Case 纯净基线压测（不挂 Profiler，获取真实 TPS 与 TTFT）

单终端按顺序拷贝执行即可；每个命令运行结束后会自动关闭 vLLM 服务并把结果写入对应 `RUN` 目录下的 `load.log`。

#### 13.3.1 Case 1：单卡单副本测 TPS（`base-tps-single`）

```bash
RUN=/data/paul/work/p40-ai/results/base-tps-single
mkdir -p "$RUN"

/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
  --deployment single \
  --gpu-id 0 \
  --model /data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0 \
  --warmup 30 \
  --duration 180 \
  --qps 3.0 \
  --max-inflight 32 \
  --max-num-seqs 8 \
  --interval 10 \
  --seed 42 \
  --ignore-eos \
  2>&1 | tee "$RUN/load.log"
```

#### 13.3.2 Case 2：双卡 TP=2 测 TPS（`base-tps-tp2`）

```bash
RUN=/data/paul/work/p40-ai/results/base-tps-tp2
mkdir -p "$RUN"

/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
  --deployment tp \
  --gpu-ids 0,1 \
  --disable-custom-all-reduce \
  --model /data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0 \
  --warmup 30 \
  --duration 180 \
  --qps 3.0 \
  --max-inflight 32 \
  --max-num-seqs 8 \
  --interval 10 \
  --seed 42 \
  --ignore-eos \
  2>&1 | tee "$RUN/load.log"
```

#### 13.3.3 Case 3：双卡双副本测 TPS（`base-tps-replicas2` 同总流量 + `base-tps-replicas2-sat` 双卡满载）

先跑与单卡 / TP=2 完全相同的总到达率（`--qps 3.0`，两副本轮询各约 1.5 QPS）：

```bash
RUN=/data/paul/work/p40-ai/results/base-tps-replicas2
mkdir -p "$RUN"

/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
  --deployment replicas \
  --gpu-ids 0,1 \
  --model /data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0 \
  --warmup 30 \
  --duration 180 \
  --qps 3.0 \
  --max-inflight 32 \
  --max-num-seqs 8 \
  --interval 10 \
  --seed 42 \
  --ignore-eos \
  2>&1 | tee "$RUN/load.log"
```

再加跑一组双卡饱和吞吐上限（`--qps 5.0 --max-inflight 64`，把两张卡的 batch 都打满以测双副本聚合峰值 TPS）：

```bash
RUN=/data/paul/work/p40-ai/results/base-tps-replicas2-sat
mkdir -p "$RUN"

/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
  --deployment replicas \
  --gpu-ids 0,1 \
  --model /data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0 \
  --warmup 30 \
  --duration 180 \
  --qps 5.0 \
  --max-inflight 64 \
  --max-num-seqs 8 \
  --interval 10 \
  --seed 42 \
  --ignore-eos \
  2>&1 | tee "$RUN/load.log"
```

#### 13.3.4 Case 4：单卡单副本稀疏请求测 TTFT（`base-ttft-single`）

`--qps 0.2` 平均每 5 秒发一条请求，前一条早已执行完毕，`inflight` 基本在 `0` 与 `1` 间切换，剔除排队时间后直接暴露线程睡眠唤醒、CPU 频率爬升与 Cache 冷热对 `TTFT` 的影响：

```bash
RUN=/data/paul/work/p40-ai/results/base-ttft-single
mkdir -p "$RUN"

/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
  --deployment single \
  --gpu-id 0 \
  --model /data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0 \
  --warmup 30 \
  --duration 240 \
  --qps 0.2 \
  --max-inflight 2 \
  --max-num-seqs 8 \
  --interval 30 \
  --seed 42 \
  --ignore-eos \
  2>&1 | tee "$RUN/load.log"
```

#### 13.3.5 Case 5：双卡 TP=2 稀疏请求测 TTFT（`base-ttft-tp2`）

```bash
RUN=/data/paul/work/p40-ai/results/base-ttft-tp2
mkdir -p "$RUN"

/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
  --deployment tp \
  --gpu-ids 0,1 \
  --disable-custom-all-reduce \
  --model /data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0 \
  --warmup 30 \
  --duration 240 \
  --qps 0.2 \
  --max-inflight 2 \
  --max-num-seqs 8 \
  --interval 30 \
  --seed 42 \
  --ignore-eos \
  2>&1 | tee "$RUN/load.log"
```

#### 13.3.6 一键横向对比全部基线结果

```bash
grep -H ' total=' /data/paul/work/p40-ai/results/base-*/load.log
```

---

### 13.4 第二阶段：带观测运行（`nsys` 包裹 + 上下文切换 + `py-spy` + `nsys stats`）

每个 Case 均需要打开**两个 SSH 终端**：

- 先在**终端 1** 拷贝执行启动命令，观察日志直到出现 `开始压测 duration=...`（代表模型已加载且 30s warmup 结束，进入稳态）；
- 立即在**终端 2** 拷贝执行“压测中采集块”（约 80～90 秒自动完成 `pidstat/schedstat` → `py-spy` → `nsys start/stop`）；
- 看到终端 2 打印出 `trace.nsys-rep` 文件大小后，等待终端 1 自然结束（或在终端 1 按一次 `Ctrl+C` 让脚本优雅停服退出），然后在**终端 2** 拷贝执行“压测后统计块”生成 `summary.txt`、`stats.txt` 与 GPU 空洞统计。

> **重要说明（参数归属与 TP=2 子进程注入）**：
> 1. Nsight Systems 自 `v2021.5` 之后将 `--cpuctxsw`、`--sample`、`--backtrace` 等内核采样开关从 `nsys launch` 移到了 `nsys start`（和 `nsys profile`）。因此 `nsys launch` **只传进程注入参数**（`--session-new`、`--trace`、`--osrt-threshold`），`--sample=none --cpuctxsw=none` 统一放在 `nsys start` 上。
> 2. vLLM 默认通过不带 `exec` 的 `fork` 创建 TP=2 的 Rank 1 子进程（`VllmWorkerProcess`），而 Nsight Systems 默认 `--trace-fork-before-exec=false` 只注入经过 `exec` 的子进程，会导致 `.nsys-rep` 漏掉 GPU 1 的 CUDA 数据。因此下方 TP=2 的 `nsys launch` 显式加了 `VLLM_WORKER_MULTIPROC_METHOD=spawn`，确保 GPU 0（Rank 0）和 GPU 1（Rank 1）完整落入同一份 `.nsys-rep`。

#### 13.4.1 观测 Case 1：单卡单副本 TPS（`obs-tps-single`）

**【终端 1】`nsys` 包裹启动单卡压测：**

```bash
RUN=/data/paul/work/p40-ai/results/obs-tps-single
mkdir -p "$RUN"
nsys shutdown --session=p40vllm 2>/dev/null || true

nsys launch \
  --session-new=p40vllm \
  --trace=cuda,nvtx,osrt \
  --osrt-threshold=1000 \
  /data/paul/work/p40-ai/envs/vllm-p40/bin/python \
    /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
    --deployment single \
    --gpu-id 0 \
    --model /data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0 \
    --warmup 30 \
    --duration 180 \
    --qps 3.0 \
    --max-inflight 32 \
    --max-num-seqs 8 \
    --interval 10 \
    --seed 42 \
    --ignore-eos \
  2>&1 | tee "$RUN/load.log"
```

**【终端 2 - 步骤 A】看到终端 1 打印 `开始压测` 后拷贝执行（约 80s）：**

```bash
RUN=/data/paul/work/p40-ai/results/obs-tps-single
mkdir -p "$RUN"

PID0=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits | awk 'NR==1{print $1}')
API_PIDS=$(pgrep -d, -f 'vllm.entrypoints.openai.api_server' || true)
ALL_PIDS="${API_PIDS:+$API_PIDS,}$PID0"
printf 'PID0=%s API_PIDS=%s ALL_PIDS=%s\n' "$PID0" "$API_PIDS" "$ALL_PIDS" | tee "$RUN/pids.txt"

ps -eLo pid,ppid,tid,psr,stat,pri,ni,pcpu,comm,wchan:24 --sort=pid,tid \
  | awk -v p=",$ALL_PIDS," 'NR==1 || index(p, ","$1",")' >"$RUN/threads.txt"

# 1) 30s 采集切换次数、核分布与就绪队列等待
test -f /data/paul/work/p40-ai/tests/sched_delta.py && \
  /data/paul/work/p40-ai/envs/vllm-p40/bin/python /data/paul/work/p40-ai/tests/sched_delta.py "$ALL_PIDS" 30 >"$RUN/schedstat.txt" &
pidstat -u -w -p "$PID0" 1 30 >"$RUN/pidstat.txt" &
pidstat -t -u -w -p "$ALL_PIDS" 1 30 | tee "$RUN/pidstat-threads.txt"
wait

# 2) 30s 采集 py-spy (Python + Native 调用栈与线程活跃/空闲)
py-spy record \
  --pid "$PID0" \
  --duration 30 \
  --rate 99 \
  --threads \
  --idle \
  --native \
  --format raw \
  --output "$RUN/pyspy-${PID0}.raw" \
  >"$RUN/pyspy-${PID0}-raw.log" 2>&1

# 3) 20s 采集 Nsight Systems 稳态时间线
nsys start \
  --session=p40vllm \
  --sample=none \
  --cpuctxsw=none \
  --force-overwrite=true \
  --output="$RUN/trace"
sleep 20
nsys stop --session=p40vllm
ls -lh "$RUN"
```

**【终端 2 - 步骤 B】终端 1 压测结束（或 `Ctrl+C` 收尾）后拷贝执行导出统计：**

```bash
RUN=/data/paul/work/p40-ai/results/obs-tps-single

nsys stats \
  --force-export=true \
  --report cuda_gpu_kern_sum:base \
  --report cuda_gpu_mem_time_sum \
  --report cuda_api_sum \
  "$RUN/trace.nsys-rep" | tee "$RUN/summary.txt"

nsys stats \
  --report cuda_gpu_kern_sum \
  --report cuda_api_sum \
  --report cuda_gpu_mem_time_sum \
  --report nvtx_sum \
  --report osrt_sum \
  --report cuda_gpu_trace \
  "$RUN/trace.nsys-rep" >"$RUN/stats.txt"

/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/tests/nsys_gpu_gaps.py "$RUN/trace.sqlite" \
  | tee "$RUN/gpu-gaps.txt"
cat "$RUN/schedstat.txt"
```

---

#### 13.4.2 观测 Case 2：双卡 TP=2 TPS（`obs-tps-tp2`）

**【终端 1】`nsys` 包裹启动双卡 TP=2 压测：**

```bash
RUN=/data/paul/work/p40-ai/results/obs-tps-tp2
mkdir -p "$RUN"
nsys shutdown --session=p40vllm 2>/dev/null || true

VLLM_WORKER_MULTIPROC_METHOD=spawn \
nsys launch \
  --session-new=p40vllm \
  --trace=cuda,nvtx,osrt \
  --osrt-threshold=1000 \
  /data/paul/work/p40-ai/envs/vllm-p40/bin/python \
    /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
    --deployment tp \
    --gpu-ids 0,1 \
    --disable-custom-all-reduce \
    --model /data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0 \
    --warmup 30 \
    --duration 180 \
    --qps 3.0 \
    --max-inflight 32 \
    --max-num-seqs 8 \
    --interval 10 \
    --seed 42 \
    --ignore-eos \
  2>&1 | tee "$RUN/load.log"
```

**【终端 2 - 步骤 A】看到终端 1 打印 `开始压测` 后拷贝执行（约 80s）：**

```bash
RUN=/data/paul/work/p40-ai/results/obs-tps-tp2
mkdir -p "$RUN"

PID0=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits | awk 'NR==1{print $1}')
PID1=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits | awk 'NR==1{print $1}')
PIDS="$PID0,$PID1"
API_PIDS=$(pgrep -d, -f 'vllm.entrypoints.openai.api_server' || true)
ALL_PIDS="${API_PIDS:+$API_PIDS,}$PIDS"
printf 'PID0=%s PID1=%s PIDS=%s API_PIDS=%s ALL_PIDS=%s\n' "$PID0" "$PID1" "$PIDS" "$API_PIDS" "$ALL_PIDS" | tee "$RUN/pids.txt"

ps -eLo pid,ppid,tid,psr,stat,pri,ni,pcpu,comm,wchan:24 --sort=pid,tid \
  | awk -v p=",$ALL_PIDS," 'NR==1 || index(p, ","$1",")' >"$RUN/threads.txt"

# 1) 30s 采集切换次数、核分布与就绪队列等待
test -f /data/paul/work/p40-ai/tests/sched_delta.py && \
  /data/paul/work/p40-ai/envs/vllm-p40/bin/python /data/paul/work/p40-ai/tests/sched_delta.py "$ALL_PIDS" 30 >"$RUN/schedstat.txt" &
pidstat -u -w -p "$PIDS" 1 30 >"$RUN/pidstat.txt" &
pidstat -t -u -w -p "$ALL_PIDS" 1 30 | tee "$RUN/pidstat-threads.txt"
wait

# 2) 30s 并行采集双卡两个进程的 py-spy
for pid in "$PID0" "$PID1"; do
  py-spy record \
    --pid "$pid" \
    --duration 30 \
    --rate 99 \
    --threads \
    --idle \
    --native \
    --format raw \
    --output "$RUN/pyspy-${pid}.raw" \
    >"$RUN/pyspy-${pid}-raw.log" 2>&1 &
done
wait

# 3) 20s 采集 Nsight Systems 稳态时间线
nsys start \
  --session=p40vllm \
  --sample=none \
  --cpuctxsw=none \
  --force-overwrite=true \
  --output="$RUN/trace"
sleep 20
nsys stop --session=p40vllm
ls -lh "$RUN"
```

**【终端 2 - 步骤 B】终端 1 压测结束（或 `Ctrl+C` 收尾）后拷贝执行导出统计：**

```bash
RUN=/data/paul/work/p40-ai/results/obs-tps-tp2

nsys stats \
  --force-export=true \
  --report cuda_gpu_kern_sum:base \
  --report cuda_gpu_mem_time_sum \
  --report cuda_api_sum \
  "$RUN/trace.nsys-rep" | tee "$RUN/summary.txt"

nsys stats \
  --report cuda_gpu_kern_sum \
  --report cuda_api_sum \
  --report cuda_gpu_mem_time_sum \
  --report nvtx_sum \
  --report osrt_sum \
  --report cuda_gpu_trace \
  "$RUN/trace.nsys-rep" >"$RUN/stats.txt"

/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/tests/nsys_gpu_gaps.py "$RUN/trace.sqlite" \
  | tee "$RUN/gpu-gaps.txt"
cat "$RUN/schedstat.txt"
```

---

#### 13.4.3 观测 Case 3：双卡双副本 TPS（`obs-tps-replicas2`）

> 若想观测双副本双卡打满时的竞争状态，只需把下方终端 1 中的 `--qps 3.0 --max-inflight 32` 改为 `--qps 5.0 --max-inflight 64`（并将 `RUN` 改为 `.../obs-tps-replicas2-sat`）。

**【终端 1】`nsys` 包裹启动双卡双副本压测：**

```bash
RUN=/data/paul/work/p40-ai/results/obs-tps-replicas2
mkdir -p "$RUN"
nsys shutdown --session=p40vllm 2>/dev/null || true

nsys launch \
  --session-new=p40vllm \
  --trace=cuda,nvtx,osrt \
  --osrt-threshold=1000 \
  /data/paul/work/p40-ai/envs/vllm-p40/bin/python \
    /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
    --deployment replicas \
    --gpu-ids 0,1 \
    --model /data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0 \
    --warmup 30 \
    --duration 180 \
    --qps 3.0 \
    --max-inflight 32 \
    --max-num-seqs 8 \
    --interval 10 \
    --seed 42 \
    --ignore-eos \
  2>&1 | tee "$RUN/load.log"
```

**【终端 2 - 步骤 A】看到终端 1 打印 `开始压测` 后拷贝执行（约 80s）：**

```bash
RUN=/data/paul/work/p40-ai/results/obs-tps-replicas2
mkdir -p "$RUN"

PID0=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits | awk 'NR==1{print $1}')
PID1=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits | awk 'NR==1{print $1}')
PIDS="$PID0,$PID1"
API_PIDS=$(pgrep -d, -f 'vllm.entrypoints.openai.api_server' || true)
ALL_PIDS="${API_PIDS:+$API_PIDS,}$PIDS"
printf 'PID0=%s PID1=%s PIDS=%s API_PIDS=%s ALL_PIDS=%s\n' "$PID0" "$PID1" "$PIDS" "$API_PIDS" "$ALL_PIDS" | tee "$RUN/pids.txt"

ps -eLo pid,ppid,tid,psr,stat,pri,ni,pcpu,comm,wchan:24 --sort=pid,tid \
  | awk -v p=",$ALL_PIDS," 'NR==1 || index(p, ","$1",")' >"$RUN/threads.txt"

# 1) 30s 采集切换次数、核分布与就绪队列等待
test -f /data/paul/work/p40-ai/tests/sched_delta.py && \
  /data/paul/work/p40-ai/envs/vllm-p40/bin/python /data/paul/work/p40-ai/tests/sched_delta.py "$ALL_PIDS" 30 >"$RUN/schedstat.txt" &
pidstat -u -w -p "$PIDS" 1 30 >"$RUN/pidstat.txt" &
pidstat -t -u -w -p "$ALL_PIDS" 1 30 | tee "$RUN/pidstat-threads.txt"
wait

# 2) 30s 并行采集两个独立副本 Engine/Worker 的 py-spy
for pid in "$PID0" "$PID1"; do
  py-spy record \
    --pid "$pid" \
    --duration 30 \
    --rate 99 \
    --threads \
    --idle \
    --native \
    --format raw \
    --output "$RUN/pyspy-${pid}.raw" \
    >"$RUN/pyspy-${pid}-raw.log" 2>&1 &
done
wait

# 3) 20s 采集 Nsight Systems 稳态时间线
nsys start \
  --session=p40vllm \
  --sample=none \
  --cpuctxsw=none \
  --force-overwrite=true \
  --output="$RUN/trace"
sleep 20
nsys stop --session=p40vllm
ls -lh "$RUN"
```

**【终端 2 - 步骤 B】终端 1 压测结束（或 `Ctrl+C` 收尾）后拷贝执行导出统计：**

```bash
RUN=/data/paul/work/p40-ai/results/obs-tps-replicas2

nsys stats \
  --force-export=true \
  --report cuda_gpu_kern_sum:base \
  --report cuda_gpu_mem_time_sum \
  --report cuda_api_sum \
  "$RUN/trace.nsys-rep" | tee "$RUN/summary.txt"

nsys stats \
  --report cuda_gpu_kern_sum \
  --report cuda_api_sum \
  --report cuda_gpu_mem_time_sum \
  --report nvtx_sum \
  --report osrt_sum \
  --report cuda_gpu_trace \
  "$RUN/trace.nsys-rep" >"$RUN/stats.txt"

/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/tests/nsys_gpu_gaps.py "$RUN/trace.sqlite" \
  | tee "$RUN/gpu-gaps.txt"
cat "$RUN/schedstat.txt"
```

---

#### 13.4.4 观测 Case 4：单卡单副本稀疏请求测 TTFT（`obs-ttft-single`）

> 稀疏场景平均约 5s 才到达一个请求，因此 `nsys` 采集窗口拉长到 `30s`（覆盖约 5～7 次“空闲睡眠 → 唤醒 → prefill → decode”完整过程，且由于大半时间无 kernel，报告体积依然很小）。

**【终端 1】`nsys` 包裹启动单卡稀疏 TTFT 压测：**

```bash
RUN=/data/paul/work/p40-ai/results/obs-ttft-single
mkdir -p "$RUN"
nsys shutdown --session=p40vllm 2>/dev/null || true

nsys launch \
  --session-new=p40vllm \
  --trace=cuda,nvtx,osrt \
  --osrt-threshold=1000 \
  /data/paul/work/p40-ai/envs/vllm-p40/bin/python \
    /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
    --deployment single \
    --gpu-id 0 \
    --model /data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0 \
    --warmup 30 \
    --duration 240 \
    --qps 0.2 \
    --max-inflight 2 \
    --max-num-seqs 8 \
    --interval 30 \
    --seed 42 \
    --ignore-eos \
  2>&1 | tee "$RUN/load.log"
```

**【终端 2 - 步骤 A】看到终端 1 打印 `开始压测` 后拷贝执行（约 90s）：**

```bash
RUN=/data/paul/work/p40-ai/results/obs-ttft-single
mkdir -p "$RUN"

PID0=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits | awk 'NR==1{print $1}')
API_PIDS=$(pgrep -d, -f 'vllm.entrypoints.openai.api_server' || true)
ALL_PIDS="${API_PIDS:+$API_PIDS,}$PID0"
printf 'PID0=%s API_PIDS=%s ALL_PIDS=%s\n' "$PID0" "$API_PIDS" "$ALL_PIDS" | tee "$RUN/pids.txt"

ps -eLo pid,ppid,tid,psr,stat,pri,ni,pcpu,comm,wchan:24 --sort=pid,tid \
  | awk -v p=",$ALL_PIDS," 'NR==1 || index(p, ","$1",")' >"$RUN/threads.txt"

# 1) 30s 采集脉冲唤醒时的切换次数与就绪延迟
test -f /data/paul/work/p40-ai/tests/sched_delta.py && \
  /data/paul/work/p40-ai/envs/vllm-p40/bin/python /data/paul/work/p40-ai/tests/sched_delta.py "$ALL_PIDS" 30 >"$RUN/schedstat.txt" &
pidstat -u -w -p "$PID0" 1 30 >"$RUN/pidstat.txt" &
pidstat -t -u -w -p "$ALL_PIDS" 1 30 | tee "$RUN/pidstat-threads.txt"
wait

# 2) 30s 采集 py-spy
py-spy record \
  --pid "$PID0" \
  --duration 30 \
  --rate 99 \
  --threads \
  --idle \
  --native \
  --format raw \
  --output "$RUN/pyspy-${PID0}.raw" \
  >"$RUN/pyspy-${PID0}-raw.log" 2>&1

# 3) 30s 采集 Nsight Systems 稀疏请求唤醒过程
nsys start \
  --session=p40vllm \
  --sample=none \
  --cpuctxsw=none \
  --force-overwrite=true \
  --output="$RUN/trace"
sleep 30
nsys stop --session=p40vllm
ls -lh "$RUN"
```

**【终端 2 - 步骤 B】终端 1 压测结束（或 `Ctrl+C` 收尾）后拷贝执行导出统计：**

```bash
RUN=/data/paul/work/p40-ai/results/obs-ttft-single

nsys stats \
  --force-export=true \
  --report cuda_gpu_kern_sum:base \
  --report cuda_gpu_mem_time_sum \
  --report cuda_api_sum \
  "$RUN/trace.nsys-rep" | tee "$RUN/summary.txt"

nsys stats \
  --report cuda_gpu_kern_sum \
  --report cuda_api_sum \
  --report cuda_gpu_mem_time_sum \
  --report nvtx_sum \
  --report osrt_sum \
  --report cuda_gpu_trace \
  "$RUN/trace.nsys-rep" >"$RUN/stats.txt"

/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/tests/nsys_gpu_gaps.py "$RUN/trace.sqlite" \
  | tee "$RUN/gpu-gaps.txt"
cat "$RUN/schedstat.txt"
```

---

#### 13.4.5 观测 Case 5：双卡 TP=2 稀疏请求测 TTFT（`obs-ttft-tp2`）

**【终端 1】`nsys` 包裹启动双卡 TP=2 稀疏 TTFT 压测：**

```bash
RUN=/data/paul/work/p40-ai/results/obs-ttft-tp2
mkdir -p "$RUN"
nsys shutdown --session=p40vllm 2>/dev/null || true

VLLM_WORKER_MULTIPROC_METHOD=spawn \
nsys launch \
  --session-new=p40vllm \
  --trace=cuda,nvtx,osrt \
  --osrt-threshold=1000 \
  /data/paul/work/p40-ai/envs/vllm-p40/bin/python \
    /data/paul/work/p40-ai/src/bench/p40_vllm_load.py \
    --deployment tp \
    --gpu-ids 0,1 \
    --disable-custom-all-reduce \
    --model /data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0 \
    --warmup 30 \
    --duration 240 \
    --qps 0.2 \
    --max-inflight 2 \
    --max-num-seqs 8 \
    --interval 30 \
    --seed 42 \
    --ignore-eos \
  2>&1 | tee "$RUN/load.log"
```

**【终端 2 - 步骤 A】看到终端 1 打印 `开始压测` 后拷贝执行（约 90s）：**

```bash
RUN=/data/paul/work/p40-ai/results/obs-ttft-tp2
mkdir -p "$RUN"

PID0=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits | awk 'NR==1{print $1}')
PID1=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits | awk 'NR==1{print $1}')
PIDS="$PID0,$PID1"
API_PIDS=$(pgrep -d, -f 'vllm.entrypoints.openai.api_server' || true)
ALL_PIDS="${API_PIDS:+$API_PIDS,}$PIDS"
printf 'PID0=%s PID1=%s PIDS=%s API_PIDS=%s ALL_PIDS=%s\n' "$PID0" "$PID1" "$PIDS" "$API_PIDS" "$ALL_PIDS" | tee "$RUN/pids.txt"

ps -eLo pid,ppid,tid,psr,stat,pri,ni,pcpu,comm,wchan:24 --sort=pid,tid \
  | awk -v p=",$ALL_PIDS," 'NR==1 || index(p, ","$1",")' >"$RUN/threads.txt"

# 1) 30s 采集脉冲唤醒时的切换次数与就绪延迟
test -f /data/paul/work/p40-ai/tests/sched_delta.py && \
  /data/paul/work/p40-ai/envs/vllm-p40/bin/python /data/paul/work/p40-ai/tests/sched_delta.py "$ALL_PIDS" 30 >"$RUN/schedstat.txt" &
pidstat -u -w -p "$PIDS" 1 30 >"$RUN/pidstat.txt" &
pidstat -t -u -w -p "$ALL_PIDS" 1 30 | tee "$RUN/pidstat-threads.txt"
wait

# 2) 30s 并行采集 Rank 0 与 Rank 1 的 py-spy
for pid in "$PID0" "$PID1"; do
  py-spy record \
    --pid "$pid" \
    --duration 30 \
    --rate 99 \
    --threads \
    --idle \
    --native \
    --format raw \
    --output "$RUN/pyspy-${pid}.raw" \
    >"$RUN/pyspy-${pid}-raw.log" 2>&1 &
done
wait

# 3) 30s 采集 Nsight Systems 稀疏请求唤醒过程
nsys start \
  --session=p40vllm \
  --sample=none \
  --cpuctxsw=none \
  --force-overwrite=true \
  --output="$RUN/trace"
sleep 30
nsys stop --session=p40vllm
ls -lh "$RUN"
```

**【终端 2 - 步骤 B】终端 1 压测结束（或 `Ctrl+C` 收尾）后拷贝执行导出统计：**

```bash
RUN=/data/paul/work/p40-ai/results/obs-ttft-tp2

nsys stats \
  --force-export=true \
  --report cuda_gpu_kern_sum:base \
  --report cuda_gpu_mem_time_sum \
  --report cuda_api_sum \
  "$RUN/trace.nsys-rep" | tee "$RUN/summary.txt"

nsys stats \
  --report cuda_gpu_kern_sum \
  --report cuda_api_sum \
  --report cuda_gpu_mem_time_sum \
  --report nvtx_sum \
  --report osrt_sum \
  --report cuda_gpu_trace \
  "$RUN/trace.nsys-rep" >"$RUN/stats.txt"

/data/paul/work/p40-ai/envs/vllm-p40/bin/python \
  /data/paul/work/p40-ai/tests/nsys_gpu_gaps.py "$RUN/trace.sqlite" \
  | tee "$RUN/gpu-gaps.txt"
cat "$RUN/schedstat.txt"
```

---

### 13.5 观测文件速查命令与内核调度优化线索判读

1. **在 SSH 终端直接汇总 `pidstat`、`py-spy` 与 `nsys` 核心指标（把首行 `RUN=` 改成你要查看的目录即可）**

```bash
RUN=/data/paul/work/p40-ai/results/obs-tps-tp2

echo "===== 1. 线程级平均 CPU% / %wait / 主动切换(cswch/s) / 被动抢占(nvcswch/s) ====="
grep '^Average:' "$RUN/pidstat-threads.txt"

echo "===== 2. 精确 schedstat 就绪等待(RQ_WAIT_ms / AVG_W_us)与核迁移 ====="
cat "$RUN/schedstat.txt"

echo "===== 3. GPU 时间线空洞统计 ====="
cat "$RUN/gpu-gaps.txt"

echo "===== 4. py-spy 各进程 Top 20 栈顶函数（含 Python 与 Native C/CUDA） ====="
for raw in "$RUN"/pyspy-*.raw; do
  echo "--- $raw ---"
  awk '
    {
      cnt = $NF
      sub(/ [0-9]+$/, "", $0)
      n = split($0, frames, ";")
      leaf[frames[n]] += cnt
      thr[frames[1]] += cnt
      total += cnt
    }
    END {
      printf "Total samples: %d\n", total
      for (t in thr) printf "  [thread] %-40s %8d (%.1f%%)\n", t, thr[t], thr[t]*100.0/total
      print "  --- top leaves ---"
      cmd = "sort -rn | head -n 20"
      for (f in leaf) printf "%8d\t%5.1f%%\t%s\n", leaf[f], leaf[f]*100.0/total, f | cmd
      close(cmd)
    }
  ' "$raw"
done

echo "===== 5. Nsight OSRT / CUDA API / Kernel 汇总前部 ====="
head -n 120 "$RUN/stats.txt"
```

2. **需要把 CPU 上下文切换直接画进 Nsight 时间线时的开关（无需重启 `nsys launch`）**
   - 上述默认命令在 `nsys start` 中采用 `--cpuctxsw=none` 以保持最小采集扰动。当你已在某个 Case 中发现明显 `GPU gap` 或 `RQ_WAIT_ms`，想在 Nsight Systems GUI 中直接对齐查看“GPU 空洞发生的那几百微秒里，feeder TID 是在睡眠、runnable 等核，还是被别的进程抢占了逻辑核”，甚至无需重启终端 1 的压测服务：确认 `sysctl -w kernel.perf_event_paranoid=-1` 后，直接在终端 2 再跑一条把 `--cpuctxsw=none` 改为 `--cpuctxsw=process-tree` 的 `nsys start --session=p40vllm --sample=none --cpuctxsw=process-tree --force-overwrite=true --output="$RUN/trace-ctxsw"` 采 20s 即可。

3. **从基线观测现象定位 `scx_layered` / 内核调优方向**
   - **线索 A（唤醒与抢占受阻 → 调高优先级 / `preempt` / 唤醒选核）**：`gpu-gaps.txt` 中 `gaps>=100us` 占比明显，同时对应 Engine/Worker 主线程或 ZMQ/RPC 线程在 `schedstat.txt` 中 `RQ_WAIT_ms`、`AVG_W_us` 偏高，或 `pidstat-threads.txt` 中 `nvcswch/s`（非自愿切换/被抢占）显著。说明关键线程就绪后没能立刻拿到 CPU 或运行中途被抢占，后续 `scx_layered` 应重点验证将关键线程放入 `preempt: true`、`preempt_first: true` 层并调优 `slice_us`。
   - **线索 B（稀疏请求跨进程唤醒链延迟 → 低延迟唤醒层 + 抑制深睡降频）**：对比 `obs-ttft-single` 与 `obs-ttft-tp2`，若 `RQ_WAIT` 不大但稀疏请求 `TTFT` 明显劣化，或 TP=2 下 `cswch/s` 脉冲伴随 `osrt_sum` 中 `futex` / `poll` / `epoll_wait` 唤醒开销放大，说明空闲态下 CPU 降频/C-state 唤醒慢或 Rank 0 ↔ Rank 1 跨核唤醒距离远。后续可重点测试 `scx_layered` 的 `perf: 1024`（拉高频率）、`idle_resume_us`（限制深 C-state）以及把 Frontend + Rank 0 + Rank 1 收敛到同一虚拟 NUMA/LLC 域。
   - **线索 C（单线程 CPU 容量受限 → 提频 / 独占物理核 / Cache 亲和）**：`gpu-gaps.txt` 显示 GPU 仍有空洞，但关键 feeder 线程 `RQ_WAIT_ms ≈ 0`、`nvcswch/s` 极低、单线程 `%CPU` 逼近 `100%`，且 `py-spy` 栈顶集中在 Python 调度、`_prepare_model_input`、`sample`、`cuLaunchKernel`（而非 `cudaStreamSynchronize` 空等）。此时线程并不缺调度机会，而是单核执行速度决定了喂卡速度；优化重点应放在提升 CPU 频率、启用 `exclusive: true` 独占物理核心避免 SMT 超线程争抢执行单元与 L1/L2 Cache，以及 `placement: "Sticky"` 消除 `CPU0->1` 跨核跳动。
   - **线索 D（纯 GPU 算力/带宽饱和 → 控制开销与混部隔离）**：`gpu-gaps.txt` 中 GPU busy 接近 `98%+`，且 `py-spy` 非空闲样本主要停在 `cudaStreamSynchronize` / `libcuda.so` 等待 GPU 完成。说明无背景干扰下已达 P40 硬件上限，单机无干扰下改调度器不会凭空提高 TPS；后续应引入背景干扰负载验证 `scx_layered` 的抗干扰保 SLA 能力，或在业务侧优先采用双副本（`replicas`）规避 PCIe PHB 下的 TP all-reduce 通信损耗。

### 13.6 打包回传轻量分析包（排除巨型二进制与逐行 Trace）

`obs-*` 目录里真正占体积（99% 以上）的是三类文件：`trace.sqlite`（数百 MB～GB 级导出库）、`trace.nsys-rep`（GUI 原始二进制报告）以及 `stats.txt` 末尾数十万行的 `cuda_gpu_trace` 逐 kernel 明细（而空洞统计已浓缩进 `gpu-gaps.txt`）。回传开发机做离线分析时，先从 `stats.txt` 切出前部全部 5 张汇总表（含 `osrt_sum`、`cuda_api_sum`、`cuda_gpu_kern_sum`）与前 200 行样本写入 `stats-sum.txt`，再排除上述三个大文件打包，压缩包通常只有 **1～3 MB**：

```bash
cd /data/paul/work/p40-ai/results

for f in obs-*/stats.txt; do
  [ -f "$f" ] || continue
  awk '
    /(CUDA GPU Trace|cuda_gpu_trace|Start.*Duration.*CorrId)/ { in_trace=1 }
    !in_trace { print; next }
    in_trace && ++n <= 200 { print }
  ' "$f" > "${f%stats.txt}stats-sum.txt"
done

tar -czf ~/p40-ai-base-obs-lite.tar.gz \
  --exclude='*.sqlite' \
  --exclude='*.sqlite-*' \
  --exclude='*.nsys-rep' \
  --exclude='*.qdstrm' \
  --exclude='stats.txt' \
  $( [ -d host-baseline-info ] && echo host-baseline-info ) \
  base-* obs-*

ls -lh ~/p40-ai-base-obs-lite.tar.gz
```



