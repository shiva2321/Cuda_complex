# Final Verification & Done Checklist

Generated from observed commands and output files on this machine (`NVIDIA GeForce RTX 3060` 12 GB, `sm_86`, Driver `610.60`, CUDA `13.5.37`). Evidence levels follow [`docs/CLAIMS.md`](CLAIMS.md).

## Verified Passing Deliverables

- [x] **C++20 / CUDA Headers (`include/cplx/`):**
  - Core scalar headers: `<cplx/complex.hpp>`, `<cplx/type.hpp>`, `<cplx/arith.hpp>`, `<cplx/parts.hpp>`, `<cplx/classify.hpp>`, `<cplx/expfam.hpp>` (pure-FP32 `df32` `pow` for `f16`/`bf16`/`f32`, FP64 for `f64`), `<cplx/trig.hpp>`, `<cplx/fast.hpp>`, `<cplx/interop.hpp>`, `<cplx/detail/{config,fp_traits,backend}.hpp>` (`35` ops × `f16`/`bf16`/`f32`/`f64`).
  - Domain & extension headers: `<cplx/algebras.hpp>`, `<cplx/geometry.hpp>`, `<cplx/tensor.hpp>`, `<cplx/runtime.hpp>`, `<cplx/ops.hpp>`, `<cplx/c_api.h>`, and `<cplx/linalg.hpp>` (RAII `shared_ptr` handles, CUDA 13/12/11 search + `CUDA_PATH`, `exec_checked_bytes` overlap guard).
- [x] **CUDA & CMake Preset Suites (`25/25` execution lanes + `sm_75..sm_120` multi-arch):**
  - `cuda13.5-win` (MSVC 2022 + `nvcc 13.5` + `<windows.h>` no-`NOMINMAX`): **`25/25` CTest PASSED** (`5.06s`, [`reports/ci/win.json`](../reports/ci/win.json)).
  - `cuda13.5-wsl-gcc` (GCC + `nvcc 13.5`): **`25/25` CTest PASSED** (`7.46s`, [`reports/ci/wsl.json`](../reports/ci/wsl.json)).
  - `cuda13.5-wsl-clang` (Clang + `nvcc 13.5`): **`25/25` CTest PASSED** (`6.15s`, [`reports/ci/wsl.json`](../reports/ci/wsl.json)).
  - `cuda13.5-wsl-multiarch` (`sm_75;80;86;89;90;100;120`, `execute: false`): **`43/43` build steps PASS** ([`reports/ci/wsl.json`](../reports/ci/wsl.json)).
- [x] **`<cplx/linalg.hpp>` Runtime Execution & Device Guard-Zone Safety Tests:**
  - `test_linalg.exe` with `CPLX_REQUIRE_LINALG=1` and `cublas64_13.dll`/`cufft64_12.dll` (`torch/lib`): **`3/3` test cases, `153/153` assertions PASSED** (real cuBLAS complex GEMM, cuFFT 1D C2C roundtrip, `exec_checked` / `exec_checked_bytes` aliasing rejection).
  - `test_guard_zones.exe`: **`2/2` test cases, `35,736/35,736` assertions PASSED** (`0xDEADBEEF` poisoned guard zones before/after device buffers across sizes `{0, 1, 7, 17, 63, 257, 1021}` + 4 concurrent non-blocking CUDA streams; also caught and fixed a zero-size bug in `cplx_rotary_fwd`/`bwd`).
- [x] **Pure Host C++20 Support & IEEE Fast-Math Guard (No CUDA Headers):**
  - `g++ -std=c++20 -O2 -Wall -Wextra -Werror`: **`4,806` assertions PASSED** ([`reports/ci/wsl.json`](../reports/ci/wsl.json)).
  - `clang++ -std=c++20 -O2 -Wall -Wextra -Werror`: **`4,806` assertions PASSED** ([`reports/ci/wsl.json`](../reports/ci/wsl.json)).
  - MSVC `cl.exe /std:c++20 /O2 /W4 /WX`: **`4,806` assertions PASSED** ([`reports/ci/win.json`](../reports/ci/win.json)).
  - `-ffast-math` (GCC/Clang) & `/fp:fast` (MSVC) fail compilation cleanly with `"is not supported"`.
- [x] **Packaging (`pip install`), Portable Multi-Arch Fatbin+PTX, CPU Fallback & `cplx_torch` Python Suite (`torch 2.15.0+cu132`):**
  - Top-level [`pyproject.toml`](../pyproject.toml) + [`setup.py`](../setup.py) + `vswhere.exe` auto-discovery: `pip install --no-build-isolation --no-deps -e .` builds portable multi-arch (`sm_75;80;86;89;90;100;120` + `compute_120` PTX) `cplx_ops.dll` + Limited-ABI `_cplx_dlpack.pyd` on Windows (`rc=0`), and `scripts/build_python.py --archs portable` builds `libcplx_ops.so` + `_cplx_dlpack.abi3.so` on Linux (`rc=0`).
  - `pytest tests/python -v` (installed package, no `PYTHONPATH`): **`34 passed, 1 warning in 4.95s`** (PyTorch `ComplexHalf` `UserWarning`), covering all core CVNN ops, domain modules, `gpu_info()`, 8 WMMA `abs_flash` shapes + non-multiple fallback, 7 `ComplexLinear` precisions, 4 `ComplexSpectralConv2d` modes, full CPU fallback parity + autograd, zero-size, strided/conjugate views, and 4-stream CUDA isolation.
- [x] **16-Bit Exhaustive & Full Sampled Scalar Accuracy Suites (Including Pure-FP32 `df32` `pow`):**
  - [`reports/task14_exhaustive.json`](../reports/task14_exhaustive.json): `70` `(func, f16/bf16)` sweeps, `0` special mismatches, `cplx_harness check` exit `0`.
  - [`reports/final_full.json`](../reports/final_full.json) & [`docs/accuracy/final_full.md`](accuracy/final_full.md): `1,400` region rows, `0` special mismatches, `cplx_harness check` exit `0`.
  - Pure-FP32 `df32` `pow` / `pow_real` full sweep (`80/80` regions across `f16`/`bf16`/`f32`/`f64`, `100M` `f32` samples per region = `2B` `f32` points): `0` Annex G special mismatches, `max_err_u <= 1.763 u` (`f32`), `<= 1.997 u` (`f16`), `<= 1.0 u` (`bf16`), `CHECK_RC = 0`.
- [x] **PTXAS & Scalar + PyTorch / Domain Benchmarks (`RTX 3060`):**
  - [`docs/resources.md`](resources.md) & [`reports/bench/ptxas.txt`](../reports/bench/ptxas.txt): **`0` spill stores/loads across all `38` probed kernels (`sm_86`)**; `pow_f32` uses `29` registers (`8 B` `cmem[2]`).
  - `bench_ops --selfcheck`: `BENCH_SELFCHECK_OK: 410 benchmarks executed and finite` on both WSL Linux ([`reports/bench/baseline.json`](../reports/bench/baseline.json), [`docs/cost_table.md`](cost_table.md)) and Windows ([`reports/bench/bench_ops_rtx3060.json`](../reports/bench/bench_ops_rtx3060.json)); `cplx::pow(cfloat)` improved from `2.3036 ns/op` to `0.3265 ns/op` (Windows) / `0.3454 ns/op` (WSL) (`6.67x–7.06x` speedup).
  - All 4 PyTorch / competitor / domain benchmark suites re-run on portable wheel and recorded in [`docs/benchmarks.md`](benchmarks.md).
- [x] **Windows & WSL2 Python Verification Harness & CI Tests:**
  - Windows `.venv`: `pytest harness/tests scripts/test_ci.py scripts/test_compare_bench.py -v` -> **`126 passed, 0 failed`** (`thrust/exp/f64` Windows MSVC preprocessor fix verified).
  - WSL2 Ubuntu: `/home/asta/.venvs/cplx-cuda13.5/bin/pytest harness/tests/test_impls.py scripts/test_ci.py scripts/test_compare_bench.py -v` -> **`7 passed, 0 failed`**.

## Remaining Unverified / Environment-Blocked Items

- [ ] **NVIDIA Compute Sanitizer (`scripts/sanitize.sh`, `scripts/sanitize.ps1`):** `UNAUDITED` — Both Windows and WSL2 abort with `Error: Failed to initialize WDDM debugger interface. Please run EnableDebuggerInterface.bat as an administrator` (requires Admin elevation on the Windows host). Device buffer over-read/over-write and multi-stream races are partially covered by `test_guard_zones` (`35,736` assertions), not by full hardware sanitizer instrumentation.
- [ ] **Multi-Arch Runtime Outside `sm_86`, Older CUDA Lanes, `cufinufft`:** `UNAUDITED` — Physical GPU execution verified on `RTX 3060` (`sm_86`) + `CUDA 13.5` only (`sm_75, 80, 89, 90, 100, 120` + `compute_120` PTX compile/link-verified only); CUDA `12.9`/`13.0`/`13.2` lanes absent locally; `cufinufft 2.5.1` (Linux-only PyPI wheel) not benchmarked.
- [ ] **Integrity Kit (`.integrity/`):** Not installed in this repository; documentation completeness checks run via `harness/tests/test_docs.py`.
