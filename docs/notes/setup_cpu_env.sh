#!/usr/bin/env bash
# Recreate and verify a vLLM v0.6.1 CPU development environment.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv-vllm-0.6.1-cpu}"
MAX_JOBS="${MAX_JOBS:-8}"
RUN_SMOKE_TEST="${RUN_SMOKE_TEST:-1}"
LOCK_FILE="${SCRIPT_DIR}/requirements-cpu-py311-x86_64.lock.txt"
ONEDNN_COMMIT="66f0cb9eb66affd2da3bf5f8d897376f04aae6af"

if [[ "${VENV_DIR}" = /* ]]; then
    VENV_PATH="${VENV_DIR}"
else
    VENV_PATH="${REPO_ROOT}/${VENV_DIR}"
fi

cd "${REPO_ROOT}"

if [[ ! -f pyproject.toml || ! -f requirements-cpu.txt ]]; then
    echo "error: ${REPO_ROOT} is not the expected vLLM source tree" >&2
    exit 1
fi

if ! grep -q '^__version__ = "0\.6\.1' vllm/version.py; then
    echo "error: this script must be run from the vLLM v0.6.1 source tree" >&2
    exit 1
fi

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
    echo "error: this environment lock targets Linux x86_64" >&2
    exit 1
fi

if ! grep -Eqm1 -w 'avx2|avx512f' /proc/cpuinfo; then
    echo "error: the v0.6.1 CPU backend requires AVX2 or AVX512" >&2
    exit 1
fi

if [[ ! -f /usr/include/numa.h ]]; then
    echo "error: libnuma development headers are missing (/usr/include/numa.h)" >&2
    exit 1
fi

if ! command -v git >/dev/null; then
    echo "error: git is required to fetch the pinned oneDNN source" >&2
    exit 1
fi

"${PYTHON_BIN}" - <<'PY'
import sys

if sys.version_info[:2] != (3, 11):
    raise SystemExit(
        "The checked-in dependency lock requires Python 3.11; "
        f"got {sys.version.split()[0]}"
    )
PY

if [[ -e "${VENV_PATH}" ]]; then
    echo "error: ${VENV_PATH} already exists" >&2
    echo "Choose another VENV_DIR or remove it deliberately before retrying." >&2
    exit 1
fi

"${PYTHON_BIN}" -m venv "${VENV_PATH}"
# shellcheck disable=SC1091
source "${VENV_PATH}/bin/activate"

python -m pip install --upgrade "pip==24.2"

if [[ -f "${LOCK_FILE}" ]]; then
    python -m pip install \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r "${LOCK_FILE}"
else
    echo "warning: dependency lock is absent; resolving repository requirements" >&2
    python -m pip install \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements-build.txt \
        -r requirements-cpu.txt \
        "cmake==3.30.4" \
        "ninja==1.13.2" \
        "packaging==24.1" \
        "setuptools==75.1.0" \
        "wheel==0.44.0" \
        "numpy==1.26.4" \
        "torchvision==0.19.0+cpu" \
        "transformers==4.45.2" \
        "tokenizers==0.20.1"
fi

# v0.6.1 links its CPU extension to oneDNN, but its host installation
# documentation omits that dependency. Build the same oneDNN release used by
# Dockerfile.cpu into this disposable environment instead of requiring root.
ONEDNN_SRC="${VENV_PATH}/src/oneDNN"
git clone --filter=blob:none --no-checkout \
    https://github.com/oneapi-src/oneDNN.git "${ONEDNN_SRC}"
git -C "${ONEDNN_SRC}" fetch --depth 1 origin "${ONEDNN_COMMIT}"
git -C "${ONEDNN_SRC}" checkout --detach "${ONEDNN_COMMIT}"
cmake \
    -S "${ONEDNN_SRC}" \
    -B "${ONEDNN_SRC}/build" \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${VENV_PATH}" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DONEDNN_LIBRARY_TYPE=STATIC \
    -DONEDNN_BUILD_DOC=OFF \
    -DONEDNN_BUILD_EXAMPLES=OFF \
    -DONEDNN_BUILD_TESTS=OFF \
    -DONEDNN_BUILD_GRAPH=OFF \
    -DONEDNN_ENABLE_WORKLOAD=INFERENCE \
    -DONEDNN_ENABLE_PRIMITIVE=MATMUL
cmake --build "${ONEDNN_SRC}/build" \
    --target install \
    --parallel "${MAX_JOBS}"

# Editable extensions are written into the source tree and can survive a
# branch switch. Remove only generated build output before compiling v0.6.1.
rm -rf build
rm -f vllm/_C*.so vllm/_core_C*.so

VLLM_TARGET_DEVICE=cpu \
MAX_JOBS="${MAX_JOBS}" \
CPLUS_INCLUDE_PATH="${VENV_PATH}/include${CPLUS_INCLUDE_PATH:+:${CPLUS_INCLUDE_PATH}}" \
LIBRARY_PATH="${VENV_PATH}/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}" \
python -m pip install -e . --no-build-isolation --no-deps

VLLM_TARGET_DEVICE=cpu python - <<'PY'
from importlib.metadata import version

import torch
import vllm
import vllm._C
import vllm._core_C
from vllm.config import DeviceConfig

distribution_version = version("vllm")
assert distribution_version.startswith("0.6.1")
assert distribution_version.endswith("+cpu")
assert DeviceConfig("auto").device_type == "cpu"
print(f"vLLM: {vllm.__version__} ({distribution_version})")
print(f"PyTorch: {torch.__version__}")
print(f"device: {DeviceConfig('auto').device_type}")
print(f"extension: {vllm._C.__file__}")
PY

{
    echo "repo_root=${REPO_ROOT}"
    echo "git_head=$(git rev-parse HEAD)"
    echo "git_describe=$(git describe --tags --long --dirty --always)"
    echo "python=$(python --version 2>&1)"
    echo "pip=$(python -m pip --version)"
    echo "compiler=$(c++ --version | sed -n '1p')"
    echo "onednn_commit=${ONEDNN_COMMIT}"
    echo "machine=$(uname -srmo)"
    echo
    echo "[cpu flags]"
    grep -m1 '^flags' /proc/cpuinfo
    echo
    echo "[git status]"
    git status --short
    echo
    echo "[installed packages]"
    python -m pip freeze --exclude-editable
} >"${VENV_PATH}/vllm-build-info.txt"

if [[ "${RUN_SMOKE_TEST}" == "1" ]]; then
    VLLM_TARGET_DEVICE=cpu \
    VLLM_CPU_KVCACHE_SPACE=1 \
    VLLM_CPU_OMP_THREADS_BIND=0-7 \
    python "${SCRIPT_DIR}/cpu_smoke.py"
fi

echo
echo "Environment created at: ${VENV_PATH}"
echo "Activate with: source ${VENV_PATH}/bin/activate"
echo "Run smoke test: python ${SCRIPT_DIR}/cpu_smoke.py"
echo "Build record: ${VENV_PATH}/vllm-build-info.txt"
