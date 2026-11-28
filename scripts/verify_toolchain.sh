#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CUDA_ROOT="${1:-${CUDA_PATH:-/usr/local/cuda-13.5}}"
ARCH="${2:-sm_86}"

export PATH="${CUDA_ROOT}/bin:/usr/lib/wsl/lib:${HOME}/.local/bin:${PATH}"

cmake --version
ninja --version

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[!] nvidia-smi not found" >&2
    exit 1
fi
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader

if ! command -v nvcc >/dev/null 2>&1; then
    echo "[!] nvcc not found on PATH (checked ${CUDA_ROOT}/bin)" >&2
    exit 1
fi
echo "Using nvcc: $(command -v nvcc)"
nvcc --version

if ! command -v compute-sanitizer >/dev/null 2>&1; then
    echo "[!] compute-sanitizer not found" >&2
    exit 1
fi
compute-sanitizer --version

OUT_DIR="${REPO_ROOT}/build/smoke-wsl"
mkdir -p "${OUT_DIR}"

for cc in g++ clang++; do
    if ! command -v "${cc}" >/dev/null 2>&1; then
        echo "[!] Compiler ${cc} not found" >&2
        exit 1
    fi
    echo "=== Building hello.cu with ${cc} ==="
    BIN="${OUT_DIR}/hello_${cc}"
    nvcc -std=c++20 "-arch=${ARCH}" -ccbin "${cc}" "${REPO_ROOT}/tests/smoke/hello.cu" -o "${BIN}"
    "${BIN}"
done
