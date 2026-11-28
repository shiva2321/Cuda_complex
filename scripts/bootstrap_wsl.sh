#!/usr/bin/env bash
set -euo pipefail

PHASE="all"
CUDA_VERSION="13.5"
for arg in "$@"; do
    case "$arg" in
        --phase=*) PHASE="${arg#*=}" ;;
        *) CUDA_VERSION="$arg" ;;
    esac
done

CUDA_PKG_VER="${CUDA_VERSION//./-}"
CUDA_ROOT="/usr/local/cuda-${CUDA_VERSION}"
VENV_DIR="${HOME}/.venvs/cplx-cuda${CUDA_VERSION}"

run_system() {
    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    apt-get install -y --no-install-recommends \
        build-essential \
        clang \
        ninja-build \
        curl \
        ca-certificates \
        gnupg \
        wget \
        lsb-release

    if [[ ! -x "${CUDA_ROOT}/bin/nvcc" ]]; then
        # NVIDIA's wsl-ubuntu repo stops at 13.3; ubuntu2404 carries 13.5.
        # Install toolkit subpackages only (never `cuda` or drivers, to preserve WSL GPU passthrough).
        TMP_DEB="/tmp/cuda-keyring_1.1-1_all.deb"
        curl -fsSL -o "${TMP_DEB}" "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb"
        dpkg -i "${TMP_DEB}"
        rm -f "${TMP_DEB}"
        apt-get update
        apt-get install -y --no-install-recommends \
            "cuda-nvcc-${CUDA_PKG_VER}" \
            "cuda-cudart-dev-${CUDA_PKG_VER}" \
            "cuda-cccl-${CUDA_PKG_VER}" \
            "cuda-nvrtc-dev-${CUDA_PKG_VER}" \
            "cuda-sanitizer-${CUDA_PKG_VER}"
    fi
}

run_user() {
    if ! command -v uv >/dev/null 2>&1 && [[ ! -x "${HOME}/.local/bin/uv" ]]; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
    export PATH="${HOME}/.local/bin:${PATH}"

    if ! command -v cmake >/dev/null 2>&1 || [[ "$(cmake --version | head -n1 | awk '{print $3}')" != 4.* ]]; then
        uv tool install --force cmake
    fi

    mkdir -p "$(dirname "${VENV_DIR}")"
    if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
        uv venv --python 3.14 "${VENV_DIR}"
    fi
    uv pip install --python "${VENV_DIR}/bin/python" \
        numpy mpmath pytest hypothesis cupy-cuda13x cuda-python
    echo "[OK] WSL user environment ready: $(cmake --version | head -n1), venv=${VENV_DIR}"
}

case "${PHASE}" in
    system) run_system ;;
    user) run_user ;;
    all)
        if [[ "$(id -u)" -eq 0 ]]; then
            run_system
            run_user
        else
            sudo bash "$0" --phase=system "${CUDA_VERSION}"
            run_user
        fi
        ;;
    *)
        echo "Unknown phase: ${PHASE}" >&2
        exit 2
        ;;
esac
