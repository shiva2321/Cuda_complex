#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${1:-${HOME}/.cache/cplx-build/cuda13.5-wsl-gcc}"
BENCH_DIR="${2:-${HOME}/.cache/cplx-build/cuda13.5-wsl-bench}"
CUDA_ROOT="${3:-/usr/local/cuda-13.5}"

export PATH="${CUDA_ROOT}/bin:/usr/lib/wsl/lib:${HOME}/.local/bin:${PATH}"

UNIT_BINS=(
    test_type
    test_fp16_include_order
    test_arith
    test_parts
    test_expfam
    test_trig
    test_fast
    test_ops
    test_domains
    test_linalg
    test_guard_zones
)

TOOLS=(memcheck initcheck synccheck racecheck)

for tool in "${TOOLS[@]}"; do
    for bin in "${UNIT_BINS[@]}"; do
        exe="${BUILD_DIR}/tests/${bin}"
        echo "=== compute-sanitizer --tool ${tool} ${bin} ==="
        compute-sanitizer --tool "${tool}" --error-exitcode 1 "${exe}" >/dev/null
    done
    bench_exe="${BENCH_DIR}/bench/bench_ops"
    if [[ -x "${bench_exe}" ]]; then
        echo "=== compute-sanitizer --tool ${tool} bench_ops --selfcheck ==="
        compute-sanitizer --tool "${tool}" --error-exitcode 1 "${bench_exe}" --selfcheck >/dev/null
    fi
done

echo "SANITIZE_WSL_OK: all binaries clean across memcheck/initcheck/synccheck/racecheck"
