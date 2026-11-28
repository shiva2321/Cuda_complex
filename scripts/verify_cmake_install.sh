#!/usr/bin/env bash
set -euo pipefail

export PATH="${HOME}/.local/bin:/usr/local/cuda-13.5/bin:/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

BUILD_DIR="/tmp/cplx-inst-build"
PREFIX_DIR="/tmp/cplx-prefix"
CONSUMER_DIR="/tmp/cplx-consumer"
CONSUMER_BUILD="/tmp/cplx-consumer-build"

cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCPLX_ARCHS=86
cmake --build "${BUILD_DIR}" -j
cmake --install "${BUILD_DIR}" --prefix "${PREFIX_DIR}"

mkdir -p "${CONSUMER_DIR}"
cat > "${CONSUMER_DIR}/CMakeLists.txt" << 'EOF'
cmake_minimum_required(VERSION 3.28)
project(cplx_consumer LANGUAGES CXX CUDA)
find_package(cplx 0.3 CONFIG REQUIRED)
add_executable(app main.cu)
target_link_libraries(app PRIVATE cplx::cplx cplx::ops)
EOF

cat > "${CONSUMER_DIR}/main.cu" << 'EOF'
#include <cplx/complex.hpp>
#include <cplx/c_api.h>
#include <cstdio>

__global__ void k(cplx::cfloat* out) {
    out[0] = cplx::sin(cplx::cfloat(1.0f, 2.0f));
}

int main() {
    cplx::cfloat* d = nullptr;
    if (cudaMalloc(&d, sizeof(cplx::cfloat)) != cudaSuccess) return 1;
    k<<<1, 1>>>(d);
    cplx::cfloat h{};
    if (cudaMemcpy(&h, d, sizeof(cplx::cfloat), cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
    cudaFree(d);
    if (!(h.re == h.re && h.im == h.im) || cplx_last_error() == nullptr) return 3;
    std::printf("CONSUMER_FIND_PACKAGE_OK: sin(1+2i)=(%.6f, %.6f)\n", h.re, h.im);
    return 0;
}
EOF

cmake -S "${CONSUMER_DIR}" -B "${CONSUMER_BUILD}" -G Ninja -DCMAKE_PREFIX_PATH="${PREFIX_DIR}" -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build "${CONSUMER_BUILD}" -j
LD_LIBRARY_PATH="${PREFIX_DIR}/lib" "${CONSUMER_BUILD}/app"
