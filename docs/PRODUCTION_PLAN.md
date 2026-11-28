# `cplx` / `cplx_torch` Production-Readiness Engineering Plan

**Target Repository:** `E:\Cuda_Complex` -> push to `https://github.com/shiva2321/Cuda_complex.git`
**Goal:** Complete, production-ready, accurate, fast, safe, and cross-platform (`Windows` + `Linux`, NVIDIA `sm_75`–`sm_120` + PTX forward compatibility, plus graceful CPU fallback in Python) without shortcuts, fake numbers, or kernel/firmware-level driver overrides.

## Integrity & Scope Rules (Mandatory for Any Continuing Agent)
- Follow `GEMINI.md` literally: never fake numbers, never loosen thresholds/assertions to pass tests, never bypass UAC/WDDM/firmware/OS security boundaries (do NOT bundle or replicate `Zagitta/gpu-unlock` kernel/UEFI firmware overrides).
- Every number reported in docs or chat must come verbatim from a command/artifact run in-session.
- Prohibited docs/chat vocabulary unless rigorously proven at `CONTROLLED`/`GENERALIZES` with linked controls: `solves`, `learns`, `generalizes`, `emergent`, `autonomous`, `zero-cheat`, `state of the art`, `genuine`, `spontaneous`, `derived from first principles`, `natively`.
- Prohibited placeholders in `docs/` and `README.md` (enforced by `harness/tests/test_docs.py`): `TBD`, `TODO`, `FIXME`, `PLACEHOLDER`, `XXX`.

## Phase 1 — Discovery & Baseline Profiling
- [x] Confirm `git remote -v` / branch state and target remote `https://github.com/shiva2321/Cuda_complex.git`.
- [x] Profile `ComplexSpectralConv2d` (`fft2` vs `gather`/`bmm`/`scatter` vs `ifft2`, plus FP16 `rfft2`), `ComplexLinear` (`native`, `3m_f32`, `3m_tf32`, `3m_fp16`, `3m_fp16_fast` with `allow_fp16_reduced_precision_reduction=True`), `vsa.fhrr_multibind`, and `complex_attention` (`abs` vs `abs_simt` vs `abs_flash`).

## Phase 2 — Harness Fix, `linalg.hpp` Runtime Verification, and Safety/Guard-Zone Tests
- [x] Fix Windows `harness/src/cplx_harness/runtime.py` (`vswhere.exe` MSVC env + `-Xcompiler /Zc:preprocessor` + `-Xcompiler /Zc:__cplusplus` for `impl == "thrust"` on Windows). Verified `126 passed, 0 failed`.
- [x] Upgrade `include/cplx/linalg.hpp` (CUDA 13/12/11 search order + `CUDA_PATH` fallback + RAII `shared_ptr` handle + `exec_checked_bytes` byte-range aliasing check).
- [x] Add `tests/unit/test_linalg.cu` wired into `tests/CMakeLists.txt` (real `cublasGemmEx`, `cufftExecC2C` roundtrip, `exec_checked` / `exec_checked_bytes` aliasing rejection -> `153/153` assertions passed with `CPLX_REQUIRE_LINALG=1`).
- [x] Add `tests/unit/test_guard_zones.cu` wired into `tests/CMakeLists.txt` (poisoned `0xDEADBEEF` canary guard zones across `{0, 1, 7, 17, 63, 257, 1021}` + 4 concurrent CUDA streams -> `35,736/35,736` assertions passed; fixed zero-size bug in `cplx_rotary_fwd`/`bwd`).
- [x] Update `scripts/sanitize.ps1` and `scripts/sanitize.sh` to cover `test_ops`, `test_domains`, `test_linalg`, `test_guard_zones`; verified WSL `compute-sanitizer` honestly reports WDDM debugger interface requirement (`UNAUDITED`).

## Phase 3 — Core Performance & Accuracy Optimizations
- [x] **Default IEEE-safe `cplx::pow` (`f16`, `bf16`, `f32`) in `include/cplx/expfam.hpp`:** Pure-FP32 double-float (`df32`: `hi + lo` via `fmaf`) replacing hardware FP64 for `f16`/`bf16`/`f32` (keep FP64 for `f64`). Gate passed: `0` Annex G mismatches across all `80/80` regions (`2B` `f32` samples, `max_err_u <= 1.763 u`), `CHECK_RC = 0`, `0` PTXAS spills (`29` regs), `6.67x–7.06x` speedup in `bench_ops` (`2.3036 ns` -> `0.3265` Win / `0.3454` WSL ns).
- [x] **`vsa.fhrr_multibind` in `src/ops_wave_vsa_geom.cu`:** Vectorized `float4` (2× `cfloat`), 4× unrolled `K` loop, `__ldg` loads; saturates GDDR6 bandwidth (`0.93x` at `128x16x10k`, `1.00x–1.13x` at `64x{16,32}x4096`; documented honestly).
- [x] **Tensor-Core Flash Modulus Attention (`abs_flash`) in `src/ops_wave_vsa_geom.cu` & `python/cplx_torch/spectral.py`:** `nvcuda::wmma` TF32 FlashAttention-2 tiled kernel on `__CUDA_ARCH__ >= 800` (with exact SIMT `abs_simt` preserved and fallback on `sm_75` or non-multiple shapes), delivering `1.05x–1.13x` non-causal and `2.20x–2.86x` causal speedup over chunked cuBLAS `abs` (`6.13x–15.58x` over `abs_simt`) with `O(1)` VRAM.
- [x] **`ComplexLinear` & `ComplexSpectralConv2d`:** Added `3m_fp16_fast` / `fp16_fast`, `3m_f32` (`1.19x` faster than PyTorch IEEE FP32 at `1.386e-6` rel err), zero-overhead `native` fast path (`0.99x`), and `ComplexSpectralConv2d` 3M Tensor Core + optional `fft_fp16=True` (`1.19x` speedup on power-of-2 grids).

## Phase 4 — Cross-GPU Portability, CPU Fallback, and `pip install` Packaging
- [x] Add `python/cplx_torch/device.py` (`gpu_info()`, SM capability checks, Turing `sm_75` BF16 guard).
- [x] Add graceful pure-PyTorch CPU fallback (`python/cplx_torch/_cpu_fallback.py`) across all `cplx_torch` modules while keeping zero-copy CUDA `cplx_ops` fast path.
- [x] Multi-arch CUDA fatbins + PTX forward compatibility (`CPLX_ARCHS=portable`: `75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual` dynamically intersected with `nvcc --list-gpu-arch`) in `CMakeLists.txt`, `CMakePresets.json`, & `scripts/build_python.py`.
- [x] Replace hardcoded Visual Studio paths in `scripts/build_python.py` and `scripts/ci.py` with `vswhere.exe` auto-discovery.
- [x] Add top-level `pyproject.toml` + `setup.py` for real `pip install .` / `pip install -e .` (Limited-ABI `abi3` Python 3.11+ on Windows & Linux, plus `CPLX_CPU_ONLY=1` support).

## Phase 5 — Full Verification & Benchmarking
- [x] Windows C++ + CUDA CI (`scripts/ci.py --platform win --host` -> `25/25` CTest + host MSVC `/W4 /WX` PASS).
- [x] Windows Python harness (`pytest harness/tests scripts/test_ci.py scripts/test_compare_bench.py -v` -> `126 passed, 0 failed`).
- [x] `cplx_harness` accuracy sweeps on `pow` / `pow_real` (`f16`, `bf16`, `f32`, `f64` -> `80/80` regions `CHECK_RC=0`).
- [x] `bench_ops --selfcheck` and `bench_ops` on WSL (`reports/bench/baseline.json`) and Windows (`reports/bench/bench_ops_rtx3060.json`) + PTXAS check (`0` spills across `38` kernels).
- [x] Windows `pip install --no-build-isolation --no-deps -e .` + `pytest tests/python -v` -> `34 passed, 1 warning` (without `PYTHONPATH`).
- [x] All 4 Python benchmarks (`bench_vs_competitors.py`, `bench_cplx_torch.py`, `bench_domains.py`, `bench_ai_and_domains.py`).
- [x] WSL Linux CI (`scripts/ci.py --platform wsl --host` -> GCC `25/25`, Clang `25/25`, multiarch `43/43`, host GCC/Clang PASS), WSL portable `libcplx_ops.so` + `_cplx_dlpack.abi3.so` build (`rc=0`), WSL `pytest` (`7 passed`), and honest `compute-sanitizer` check.

## Phase 6 — Documentation Sync & GitHub Push
- [x] Update `README.md`, `docs/api.md`, `docs/setup.md`, `docs/how-to-verify.md`, `docs/benchmarks.md`, `docs/CLAIMS.md`, `docs/done-checklist.md`, `docs/numerics.md`, `docs/cost_table.md`, `docs/resources.md`.
- [x] Verify `test_docs.py` + link/completeness/vocab audit.
- [x] Clean temporary files, verify `.gitignore`, commit cleanly, and push (or hand off outward push if restricted by host hook) to `https://github.com/shiva2321/Cuda_complex.git`.
