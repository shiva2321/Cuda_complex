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
- [x] **Packaging (`pip install`), CMake `install()`, Ecosystem Recipes, Portable Multi-Arch Fatbin+PTX, CPU Fallback & `cplx_torch` v0.4.0 Suite (`torch 2.15.0+cu132`):**
  - Top-level [`pyproject.toml`](../pyproject.toml) + [`setup.py`](../setup.py) + [`MANIFEST.in`](../MANIFEST.in) + `vswhere.exe` auto-discovery: builds portable multi-arch (`sm_75;80;86;89;90;100;120` + `compute_120` PTX) `cplx_torch-0.4.0-cp311-abi3-win_amd64.whl` (Windows) and `cplx_torch-0.4.0-cp311-abi3-linux_x86_64.whl` (Linux), `78 KB` pure-Python `cplx_torch-0.4.0-py3-none-any.whl` (`CPLX_CPU_ONLY=1`), and `197 KB` clean source-only `cplx_torch-0.4.0.tar.gz`.
  - Ecosystem recipes added under [`packaging/`](../packaging/): vcpkg overlay port (`packaging/vcpkg/ports/cplx/`), Conan 2 recipe (`packaging/conan/conanfile.py`), conda-forge recipe (`packaging/conda/meta.yaml`), plus opt-in PyPI Trusted Publishing in [`.github/workflows/wheels.yml`](../.github/workflows/wheels.yml).
  - CMake `install()` + `find_package(cplx CONFIG REQUIRED)` verified via [`scripts/verify_cmake_install.sh`](../scripts/verify_cmake_install.sh) -> `CONSUMER_FIND_PACKAGE_OK`.
  - `pytest tests/python -v` (installed `cp311-abi3` portable wheel): **`119 passed, 1 warning`** (PyTorch `ComplexHalf` `UserWarning`), covering v0.1–v0.4 features including Ozaki Scheme II CRT FP64 (`4.20x` vs cuBLAS `complex128` at `2048²`, `rel_l2 = 2.17e-15`), ES window + spatial bin-sorted SMEM 2D/3D NUFFT (`1.40x–3.21x` vs v0.3 KB; `1.58x–2.47x` vs `cufinufft 2.5.1` on 3D adjoint), Brent–Luk parallel warp Jacobi `hermitian_eigh` (`3.02x–5.15x` across `N=2..8`), and single-pass decoupled look-back `diag_scan` (`67.6 GB/s` at `T=16384`).
  - Fresh 35-op [`reports/smoke_current.json`](../reports/smoke_current.json) (`1,400` rows): `0` Annex G special mismatches, `1,399/1,400` frozen ceilings passing (single subnormal-radius `polar/f64/bits_uniform` exceedance `4.924 u > 4.56 u` documented transparently in [`docs/known_deviations.md`](known_deviations.md) without loosening ceilings); v0.4.0 tightened `pow_df32_compute` passes `80/80` `pow`/`pow_real` smoke rows (`0` mismatches, `0` ceiling violations, `max_err_u <= 1.071 u`, `1.08x–1.14x` faster in [`reports/bench/v04_bench_ops_wsl.json`](../reports/bench/v04_bench_ops_wsl.json)).
  - All 4 runnable GPU examples in [`examples/`](../examples/) verified on `RTX 3060`: `01_mri_kspace_recon.py`, `02_complex_transformer_lru.py`, `03_speech_deep_filter.py`, `04_magnet_directed_gnn.py`.
  - WSL2 Linux `cufinufft 2.5.1` head-to-head 2D/3D NUFFT benchmark recorded in [`reports/bench/cufinufft_wsl.json`](../reports/bench/cufinufft_wsl.json) (`ES SMEM` beats `cufinufft 2.5.1` by `1.58x–2.47x` on 3D adjoint, `rel_l2_diff <= 1.31e-5` at `J=6`, while `cufinufft` remains `1.40x–1.77x` faster on 2D/3D forward).
  - Auto-generated SVG benchmark charts in [`docs/assets/`](assets/) built directly from `reports/bench/*.json` via [`scripts/gen_charts.py`](../scripts/gen_charts.py) (including `bench_v04_upgrades.svg`).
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
- [ ] **Multi-Arch Runtime Outside `sm_86` & Older CUDA Lanes:** `UNAUDITED` — Physical GPU execution verified on `RTX 3060` (`sm_86`) + `CUDA 13.5` only (`sm_75, 80, 89, 90, 100, 120` + `compute_120` PTX compile/link-verified only); CUDA `12.9`/`13.0`/`13.2` lanes absent locally.
- [ ] **Integrity Kit (`.integrity/`):** Not installed in this repository; documentation completeness checks run via `harness/tests/test_docs.py`.
