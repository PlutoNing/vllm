#!/usr/bin/env bash
# 一键创建并验证可移植的 vLLM v0.30.0 CPU 开发与调试虚拟环境（支持 x86_64 AVX2 / AVX512）。
#
# 默认在仓库根目录创建: .venv-vllm-0.30.0-cpu
# 可通过环境变量覆盖:
#   PYTHON_BIN=python3.11 VENV_DIR=.venv-vllm-0.30.0-cpu MAX_JOBS=12 RUN_SMOKE_TEST=1 bash docs/notes/setup_cpu_env.sh
#   SKIP_RUST=1  # 可选：跳过可选的 Rust 扩展编译以加快新机器初始化速度

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv-vllm-0.30.0-cpu}"
DEFAULT_JOBS="$(nproc 2>/dev/null || echo 8)"
if (( DEFAULT_JOBS > 16 )); then
    DEFAULT_JOBS=16
fi
MAX_JOBS="${MAX_JOBS:-${DEFAULT_JOBS}}"
RUN_SMOKE_TEST="${RUN_SMOKE_TEST:-1}"
SKIP_RUST="${SKIP_RUST:-0}"

if [[ -d "${HOME}/.cargo/bin" ]]; then
    export PATH="${HOME}/.cargo/bin:${PATH}"
fi

if [[ "${VENV_DIR}" = /* ]]; then
    VENV_PATH="${VENV_DIR}"
else
    VENV_PATH="${REPO_ROOT}/${VENV_DIR}"
fi

cd "${REPO_ROOT}"

if [[ ! -f pyproject.toml || ! -f requirements/cpu.txt || ! -f requirements/build/cpu.txt ]]; then
    echo "error: ${REPO_ROOT} 不是预期的 vLLM v0.30+ 源码目录（缺少 pyproject.toml 或 requirements/cpu.txt）" >&2
    exit 1
fi

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "error: 本脚本面向 Linux CPU 环境，当前系统为 $(uname -s)" >&2
    exit 1
fi

ARCH="$(uname -m)"
if [[ "${ARCH}" == "x86_64" ]]; then
    if grep -Eqm1 -w 'avx512f' /proc/cpuinfo; then
        DETECTED_ISA="x86_64 (AVX512)"
    elif grep -Eqm1 -w 'avx2' /proc/cpuinfo; then
        DETECTED_ISA="x86_64 (AVX2)"
    else
        echo "error: vLLM x86_64 CPU 后端至少需要 AVX2 或 AVX512 指令集支持" >&2
        exit 1
    fi

    # cmake/cpu_extension.cmake 要求 x86_64 GNU C++ >= 12.3
    CXX_BIN="${CXX:-c++}"
    if ! command -v "${CXX_BIN}" >/dev/null 2>&1; then
        echo "error: 未找到 C++ 编译器 (${CXX_BIN})，请先安装 gcc/g++ >= 12.3" >&2
        exit 1
    fi
    "${PYTHON_BIN}" - "${CXX_BIN}" <<'PY'
import re
import subprocess
import sys

cxx = sys.argv[1]
out = subprocess.check_output([cxx, "-dumpfullversion", "-dumpversion"], text=True).strip()
parts = [int(x) for x in re.findall(r"\d+", out)[:2]]
if tuple(parts) < (12, 3):
    raise SystemExit(f"error: x86_64 CPU 后端要求 g++ >= 12.3，当前 {cxx} 版本为 {out}")
PY
else
    DETECTED_ISA="${ARCH}"
fi

if [[ ! -f /usr/include/numa.h ]]; then
    echo "error: 缺少 libnuma 开发头文件 (/usr/include/numa.h)，请先安装 libnuma-devel 或 libnuma-dev" >&2
    exit 1
fi

if ! command -v git >/dev/null 2>&1; then
    echo "error: 需要安装 git（CMake FetchContent 拉取 oneDNN 时使用）" >&2
    exit 1
fi

"${PYTHON_BIN}" - <<'PY'
import sys

if not ((3, 10) <= sys.version_info[:2] < (3, 15)):
    raise SystemExit(
        f"error: vLLM v0.30 需要 Python 3.10 ~ 3.14，当前版本为 {sys.version.split()[0]}"
    )
PY

if [[ -e "${VENV_PATH}" ]]; then
    echo "error: 虚拟环境目录已存在: ${VENV_PATH}" >&2
    echo "请指定其他 VENV_DIR=... 或手动删除旧目录后重试。" >&2
    exit 1
fi

echo "==> [1/5] 创建虚拟环境: ${VENV_PATH} (ISA: ${DETECTED_ISA}, MAX_JOBS=${MAX_JOBS})"
"${PYTHON_BIN}" -m venv "${VENV_PATH}"
# shellcheck disable=SC1091
source "${VENV_PATH}/bin/activate"

echo "==> [2/5] 安装构建与 CPU 运行时依赖 (PyTorch CPU wheel 源)..."
python -m pip install --upgrade pip
python -m pip install \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements/build/cpu.txt \
    -r requirements/cpu.txt \
    debugpy

echo "==> [3/5] 清理残留构建产物并以 Editable 模式编译 vLLM CPU 扩展..."
rm -rf build
rm -f vllm/_C*.so vllm/spinloop*.so vllm/fs_io_C*.so

EXTRA_ENV=()
if [[ "${SKIP_RUST}" == "1" ]]; then
    echo "    (SKIP_RUST=1: 跳过可选的 Rust 扩展构建)"
    EXTRA_ENV+=("RUSTC=/nonexistent/rustc" "CARGO=/nonexistent/cargo")
elif command -v cargo >/dev/null 2>&1; then
    EXTRA_ENV+=("CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-4}")
fi

# 显式传入 -DCMAKE_DISABLE_FIND_PACKAGE_CUDA=ON，确保即使在装有 CUDA 的新机器上也纯粹构建 CPU 后端
env "${EXTRA_ENV[@]}" \
    VLLM_TARGET_DEVICE=cpu \
    MAX_JOBS="${MAX_JOBS}" \
    CMAKE_ARGS="${CMAKE_ARGS:--DCMAKE_DISABLE_FIND_PACKAGE_CUDA=ON}" \
    python -m pip install -e . --no-build-isolation --no-deps

echo "==> [4/5] 验证 vLLM CPU 平台识别与指令集内核加载..."
VLLM_TARGET_DEVICE=cpu python - <<'PY'
from importlib.metadata import version

import torch
import vllm
from vllm.platforms import current_platform

dist_ver = version("vllm")
assert current_platform.device_type == "cpu", f"预期 cpu 平台，实际为 {current_platform.device_type}"
current_platform.import_kernels()

avx512 = bool(getattr(torch.cpu, "_is_avx512_supported", lambda: False)())
avx512_bf16 = bool(getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)())
print(f"vLLM version     : {vllm.__version__} (dist: {dist_ver})")
print(f"PyTorch version  : {torch.__version__}")
print(f"Platform         : {current_platform.device_type} ({current_platform.__class__.__name__})")
print(f"CPU ISA          : avx512={avx512}, avx512_bf16={avx512_bf16}")
print(f"Custom ops check : hasattr(torch.ops, '_C')={hasattr(torch.ops, '_C')}")
PY

# 若新机器尚未配置 .vscode/launch.json，则自动从版本库中的模板初始化
if [[ -f "${SCRIPT_DIR}/vscode_launch.json" && ! -f "${REPO_ROOT}/.vscode/launch.json" ]]; then
    mkdir -p "${REPO_ROOT}/.vscode"
    cp "${SCRIPT_DIR}/vscode_launch.json" "${REPO_ROOT}/.vscode/launch.json"
    echo "==> 已根据模板自动生成: ${REPO_ROOT}/.vscode/launch.json"
fi

{
    echo "repo_root=${REPO_ROOT}"
    echo "git_head=$(git rev-parse HEAD)"
    echo "git_describe=$(git describe --tags --long --dirty --always)"
    echo "python=$(python --version 2>&1)"
    echo "pip=$(python -m pip --version)"
    echo "compiler=$(${CXX:-c++} --version | sed -n '1p')"
    echo "detected_isa=${DETECTED_ISA}"
    echo "machine=$(uname -srmo)"
    echo
    echo "[cpu flags]"
    grep -m1 '^flags' /proc/cpuinfo || true
    echo
    echo "[git status]"
    git status --short
    echo
    echo "[installed packages]"
    python -m pip freeze --exclude-editable
} >"${VENV_PATH}/vllm-build-info.txt"

if [[ "${RUN_SMOKE_TEST}" == "1" ]]; then
    echo "==> [5/5] 运行 CPU 冒烟测试 (tiny-llama, 单进程调试通路)..."
    VLLM_TARGET_DEVICE=cpu \
    VLLM_CPU_KVCACHE_SPACE=1 \
    VLLM_CPU_OMP_THREADS_BIND=0-7 \
    python "${SCRIPT_DIR}/cpu_smoke.py" --preset tiny-llama --inproc
fi

echo
echo "============================================================"
echo "环境创建成功: ${VENV_PATH}"
echo "激活命令    : source ${VENV_PATH}/bin/activate"
echo "快速测试    : python ${SCRIPT_DIR}/cpu_smoke.py --preset tiny-llama --inproc"
echo "跑 Qwen2    : python ${SCRIPT_DIR}/cpu_smoke.py --preset qwen2 --inproc"
echo "跑 GPT-2    : python ${SCRIPT_DIR}/cpu_smoke.py --preset gpt2 --inproc"
echo "构建记录    : ${VENV_PATH}/vllm-build-info.txt"
echo "============================================================"
