# CudaComplex Project 1 (Foundation and Verification) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `cplx::complex<T>` (f16, bf16, f32, f64) with robust, documented algorithms for the complex function inventory, plus a harness that measures every function against arbitrary-precision references and gates regressions.

**Architecture:** A header-only C++20/CUDA library (`include/cplx/`) whose algorithms are written once over a small host/device math backend, and a Python harness (`harness/`) that JIT-compiles the same headers with NVRTC, runs bulk and exhaustive sweeps, and compares against mpmath (f64, sampled) or the validated f64 device implementation (f16/bf16/f32, bulk). C++ unit tests (doctest + CTest) cover layout, hygiene and host paths.

**Tech Stack:** CUDA 13.5 (lanes 13.2, 13.0, 12.9), C++20, MSVC 2022 / WSL2 Ubuntu 24.04 (GCC 13/14, Clang), CMake 4.x + Ninja, Python 3.14 in a `uv` venv (numpy, mpmath, pytest, hypothesis, cupy-cuda13x), doctest, Compute Sanitizer.

**Spec:** `docs/superpowers/specs/2026-11-26-foundation-and-verification-design.md` (approved). Background: `docs/research/2026-11-26-cuda-complex-research.md`. Executors read both.

## Global Constraints

- CUDA: develop on 13.5; lanes 13.5, 13.2, 13.0, plus 12.9 for project 1 only. 12.9-built sm_86 code runs on the RTX 3060; sm_70 is compile-only. Pascal (sm_60/61) is not promised.
- C++20 for host and device code, no C++23. Headers are header-only and NVRTC-compatible (use `cuda/std/...`, not host standard headers, in device paths).
- Windows host compiler: Visual Studio 2022 17.x. Linux: WSL2 Ubuntu 24.04 with GCC 13/14 plus one Clang lane (26.04 later if available).
- GPU targets on CUDA 13: sm_75, 80, 86, 89, 90, 100, 120 + PTX; add sm_70 on the 12.9 lane. Execution tests run only on the RTX 3060 (sm_86); other architectures are compile-checked only.
- Python: 3.14 primary, floor 3.11, in a fresh `uv` virtual environment (system Python 3.12 and torch 2.6 stay untouched). CMake 4.x with the CUDA language, Ninja.
- Type: `cplx::complex<T>` is standard-layout, trivially copyable `{T re, im}` aligned to `2*sizeof(T)` (4, 4, 8, 16 bytes). No exceptions, no `errno`, no global state, no dynamic allocation. Implicit widening only (f16 -> f32 -> f64, bf16 -> f32 -> f64); narrowing and f16<->bf16 are explicit, round-to-nearest-even by default.
- Never use `__half`/`__nv_bfloat16` operators or implicit conversions in library code; use intrinsics (`__half2float`, `__float2half_rn`, ...).
- Accurate by default. Error metric: normwise relative error in units of u (f16 2^-11, bf16 2^-8, f32 2^-24, f64 2^-53). Targets: basic arithmetic at most 2u; division and `sqrt` a few u; elementary functions about 4 to 8u away from singularities; `pow` conditioning-relative. A function that misses its target ships with a documented larger budget in `docs/known_deviations.md`, never silently.
- Explicit `fma` in algorithms so results do not depend on `-fmad`. Annex G special values; conjugation and odd/even symmetries bit-exact on device.
- Accuracy budgets are promises for device code only; host code is measured and reported, not gated.
- Licence Apache-2.0 is proposed (the user decides); package name `CudaComplex`, namespace `cplx` are placeholders.
- Conventions: commits are small and made by the executing agent (it appends the attribution trailer its harness requires). Shell is PowerShell on Windows. Tasks 1, 2 and 18 need the user's explicit yes in chat before any download or install.

## Review Focus

Input classes the spec implies but its tests would not otherwise exercise (the test for each is in the named task):
1. Builds that define `__CUDA_NO_HALF_OPERATORS__`, `__CUDA_NO_HALF_CONVERSIONS__`, `__CUDA_NO_HALF2_OPERATORS__`, `__CUDA_NO_BFLOAT16_CONVERSIONS__` (PyTorch-style): every header must still compile and behave identically. (Task 3)
2. Compiling without `-std=c++20` (nvcc defaults to C++14 under MSVC): must stop with one readable error naming C++20, not a wall of template errors. (Tasks 3 and 4)
3. `<windows.h>` included before our headers without `NOMINMAX`: must compile. (Task 3)
4. A 1024-thread block calling complex `asin`, `acos`, `pow` on `cdouble` under `__launch_bounds__(1024)`: must launch and return correct values, not fail with "too many resources". (Task 13)
5. Host builds with `-ffast-math` or `/fp:fast`: classification and special values silently break; must stop with a clear `#error`. (Task 17)

---

### Task 1: Repository scaffold and Windows toolchain (D1, Windows)

**Files:**
- Create: `.gitignore`, `scripts/bootstrap.ps1`, `scripts/verify_toolchain.ps1`, `scripts/lanes.json`, `tests/smoke/hello.cu`, `docs/setup.md`

**Interfaces:**
- Produces: `scripts/lanes.json`, schema `{"lanes":[{"name":"cuda13.5-win","cuda_root":"<path>","venv":".venv","execute":true}]}`, read by CMake presets and `scripts/ci.py`. `.venv` (Python 3.14) containing numpy, mpmath, pytest, hypothesis, cupy-cuda13x, cuda-python.

- [ ] **Step 1: Get the user's explicit yes in chat** for: a local `git init`, installing CUDA 13.5 subpackages (several GB), CMake, Ninja, and the `uv` venv. Do nothing else in this task before that yes.
- [ ] **Step 2: `git init -b main`**, write `.gitignore` (`build/`, `.venv*/`, `reports/runs/`, `__pycache__/`), commit the existing `docs/` as `docs: research and project 1 design`.
- [ ] **Step 3: Write the failing check.** `tests/smoke/hello.cu`: a kernel writes 42 to device memory; host copies back, asserts 42, prints device name and compute capability, then `OK`. `scripts/verify_toolchain.ps1` loads the VS 2022 environment (vswhere + `vcvars64.bat`), builds it with `nvcc -std=c++20 -arch=sm_86`, runs it. Run it. Expected: FAIL, `nvcc` not found.
- [ ] **Step 4: Implement `scripts/bootstrap.ps1`.** Download NVIDIA's CUDA 13.5 network installer and run it silently with subpackages `nvcc_13.5 cudart_13.5 cccl_13.5 nvrtc_13.5 nvrtc_dev_13.5 crt_13.5 visual_studio_integration_13.5` plus the Compute Sanitizer subpackage (read its exact name from the installer's component list; if it cannot be determined, install the full toolkit after checking at least 15 GB free on the target drive). Install CMake 4.x and Ninja (`winget` / pip). `uv venv --python 3.14 .venv` and install the packages above; if `cupy-cuda13x` has no cp314 wheel, use Python 3.13 and record that in `docs/setup.md`. Write the first lane into `scripts/lanes.json`.
- [ ] **Step 5: Run `scripts/verify_toolchain.ps1`.** Expected: output contains `RTX 3060`, `8.6` and `OK`. Also run `nvcc --version` (expect `release 13.5`) and `compute-sanitizer --version`.
- [ ] **Step 6: Commit** `build: windows toolchain bootstrap and verification`.

### Task 2: WSL2 Ubuntu 24.04 toolchain (D1, Linux)

**Files:** Create `scripts/bootstrap_wsl.ps1`, `scripts/bootstrap_wsl.sh`, `scripts/verify_toolchain.sh`; modify `scripts/lanes.json`, `docs/setup.md`.

**Interfaces:**
- Consumes: `tests/smoke/hello.cu`, `scripts/lanes.json` (Task 1).
- Produces: lanes `cuda13.5-wsl-gcc` and `cuda13.5-wsl-clang` in `lanes.json` with `"execute": true` if GPU passthrough works, else `false`.

- [ ] **Step 1: Get the user's explicit yes** (WSL2 install may need administrator rights and a reboot; several GB).
- [ ] **Step 2: Write `scripts/verify_toolchain.sh`** (builds `hello.cu` with nvcc using g++ and again with clang, runs both, runs `nvidia-smi`). Run it in WSL. Expected: FAIL, no distro or no nvcc.
- [ ] **Step 3: Implement the bootstrap.** `wsl --install -d Ubuntu-24.04`; inside, apt-install `build-essential clang cmake ninja-build`, the CUDA toolkit from NVIDIA's WSL-Ubuntu repository (toolkit only, no driver; confirm the exact package name, expected `cuda-toolkit-13-5`), and a `uv` venv with Python 3.14 and the Task 1 packages (`cupy-cuda13x` Linux wheel).
- [ ] **Step 4: Run `scripts/verify_toolchain.sh` in WSL.** Expected: `RTX 3060` and `OK` for both compilers. If GPU passthrough fails, set `"execute": false` for the Linux lanes and state in `docs/setup.md` that Linux lanes are compile-only.
- [ ] **Step 5: Commit** `build: wsl2 ubuntu toolchain and linux lanes`.

### Task 3: Type foundation (D3, part 1)

**Files:**
- Create: `CMakeLists.txt`, `CMakePresets.json`, `include/cplx/complex.hpp` (umbrella), `include/cplx/detail/config.hpp`, `include/cplx/detail/fp_traits.hpp`, `include/cplx/type.hpp`, `include/cplx/interop.hpp`, `tests/CMakeLists.txt`, `tests/unit/cuda_check.hpp`, `tests/unit/test_type.cu`, `tests/unit/hygiene/CMakeLists.txt`
- Modify: `docs/setup.md` (build commands)

**Interfaces:**
- Produces:
  - macros `CPLX_HD` (`__host__ __device__` under nvcc/NVRTC, else empty) and `CPLX_FI` (`CPLX_HD` + forced inline).
  - `config.hpp` `#error "CudaComplex requires C++20 (compile with -std=c++20)"` when the standard in use (`_MSVC_LANG` if defined, else `__cplusplus`) is below 202002L.
  - `cplx::detail::fp_traits<T>`: `using compute_t` (float for f16/bf16/f32, double for f64), `static constexpr int precision_bits` (11, 8, 24, 53), `static CPLX_FI compute_t to_compute(T)`, `static CPLX_FI T from_compute(compute_t)` (round-to-nearest-even).
  - `concept cplx::real_scalar<T>` (true for `__half`, `__nv_bfloat16`, `float`, `double`).
  - `template<real_scalar T> struct complex { T re; T im; }` with constexpr constructor `complex(T re = T(), T im = T())`; aliases `chalf`, `cbf16`, `cfloat`, `cdouble`.
  - `enum class round_mode { nearest_even, toward_zero, upward, downward }`; `template<real_scalar To, real_scalar From> CPLX_FI complex<To> complex_cast(complex<From>, round_mode = round_mode::nearest_even)`.
  - `real(z)`, `imag(z)`, `conj(z)`.
  - interop (`interop.hpp`): `from_cu`/`to_cu` (`cuFloatComplex`, `cuDoubleComplex`), `from_cuda_std`/`to_cuda_std`, `from_thrust`/`to_thrust`, host-only `from_std`/`to_std`.
  - CMake: INTERFACE target `cplx::cplx` with `cxx_std_20`; options `CPLX_ARCHS` and `CPLX_FLAG_CONFIG` (`default|nofma|ftz|fastmath` mapping to no flag, `--fmad=false`, `--ftz=true`, `--use_fast_math`); presets named after lanes in `lanes.json`.
  - test helpers: `CPLX_CUDA_CHECK(expr)` (aborts with file and line), RAII `DeviceBuffer<T>`.

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_type.cu` (doctest) with these assertions:
  - `static_assert(sizeof(chalf)==4 && alignof(chalf)==4)`, `cbf16` 4/4, `cfloat` 8/8, `cdouble` 16/16; `offsetof(cfloat, re)==0`, `offsetof(cfloat, im)==4`; standard-layout and trivially-copyable for all four.
  - Round trips (value `1.5 - 2.25i`) through every interop pair; a `memcpy` from a `std::complex<float>` into `cfloat` equals the source.
  - `cdouble d = cfloat{1.f,2.f};` compiles; `static_assert(!std::is_convertible_v<cdouble,cfloat>)` and `static_assert(std::is_constructible_v<cfloat,cdouble>)`; `complex_cast<float>(cdouble{1.0000001,0}).re == 1.0000001f`.
  - `static_assert(!requires { typename cplx::complex<int>; })`.
  - Hygiene (Review Focus 1, 2, 3), via `tests/unit/hygiene/CMakeLists.txt`: generate one translation unit per public header including only that header; build them (a) with the four `__CUDA_NO_*` macros defined, (b) on Windows lanes with `<windows.h>` included first and no `NOMINMAX`, (c) with `-std=c++17`, registered as CTest `WILL_FAIL` with `PASS_REGULAR_EXPRESSION "requires C\+\+20"`. Also a test that conversions work when `<cuda_fp16.h>` is included before and after our header.
- [ ] **Step 2: Run** `cmake --preset cuda13.5-win; cmake --build --preset cuda13.5-win; ctest --preset cuda13.5-win` Expected: FAIL, headers missing.
- [ ] **Step 3: Implement** the headers per Interfaces. Use `cuda/std/` type traits, `__half_raw`/`__nv_bfloat16_raw` intrinsics, and no `__half` operators.
- [ ] **Step 4: Run the same commands.** Expected: all tests PASS on sm_86.
- [ ] **Step 5: Commit** `feat: complex<T> type, conversions and interop with hygiene tests`.

### Task 4: Harness runtime (NVRTC JIT and bit codec)

**Files:**
- Create: `harness/pyproject.toml`, `harness/src/cplx_harness/{__init__,codec,runtime,functions}.py`, `harness/tests/{test_codec,test_runtime}.py`

**Interfaces:**
- Consumes: `include/cplx/` (Task 3), `.venv` (Task 1).
- Produces:
  - `DTYPES = ("f16","bf16","f32","f64")`.
  - `encode(dtype: str, z: np.ndarray) -> np.ndarray` (complex128 to unsigned bit patterns, shape `(n,2)`, uint16/uint16/uint32/uint64) and `decode(dtype: str, bits: np.ndarray) -> np.ndarray` (to complex128; signed zeros, infinities, NaN preserved); `encode_real`/`decode_real` for real-valued outputs (bf16 decode is `(bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)`).
  - `@dataclass(frozen=True) FuncSpec(name, arity, real_valued, exprs: dict[str,str])`, `FUNCS: dict[str, FuncSpec]`, where `exprs` maps an impl name (`cplx`, `cudastd`, `thrust`, `cucomplex`) to a C++ expression over `a`, `b` (initial entries: `conj`, `add`).
  - `build(impl: str, func: str, dtype: str, flags: Sequence[str] = ()) -> Callable[..., np.ndarray]`: JIT-compiles an elementwise kernel on bit-pattern arrays (CuPy `RawModule`, backend `nvrtc`, default options `-std=c++20 -I<repo>/include`; a `-std=` in `flags` replaces the default) and returns a callable taking bit arrays and returning a bit array. Raises `UnsupportedImpl` when an impl lacks the type.
  - `class NvrtcCompileError(RuntimeError)` carrying the compiler log.

- [ ] **Step 1: Write failing tests.** `test_codec.py`: for each dtype, `decode(d, encode(d, z))` equals `z` bit-for-bit for `[complex(-0.0,0.0), complex(np.inf,-np.inf), complex(np.nan,1.0), complex(1.0,-2.0)]` (compare signbits too); `decode("f16", encode("f16", np.array([1/3+0j])))` is `0.333251953125+0j`. `test_runtime.py`: `build("cplx","conj",d)` maps `1+2j` to `1-2j` for all four dtypes; `build("cplx","conj","f32",flags=("-std=c++17",))` raises `NvrtcCompileError` whose log contains `requires C++20` (Review Focus 2).
- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest harness/tests -v`. Expected: FAIL, module not found.
- [ ] **Step 3: Implement** codec and runtime as specified; the generated kernel is `extern "C" __global__ void k(const In* a, [const In* b,] Out* out, size_t n)` and builds `cplx::complex<T>` from raw bits with `__half_raw`/`__nv_bfloat16_raw` or `bit_cast`.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(harness): codec and NVRTC runtime`.

### Task 5: Arbitrary-precision oracle

**Files:** Create `harness/src/cplx_harness/oracle.py`, `harness/tests/test_oracle.py`.

**Interfaces:**
- Consumes: `FUNCS` names (Task 4).
- Produces: `reference(func: str, *args: complex, bits: int = 400) -> mpmath.mpc | mpmath.mpf` for the whole inventory (spec 5.2: arithmetic, `fma`, `rcp`, `norm`, `abs`, `arg`, `polar`, `proj`, `sgn`, `cis`, `exp`, `expm1`, `log`, `log10`, `log1p`, `pow`, `sqrt`, all trig/hyperbolic and inverses); `round_to(dtype: str, x) -> complex | float` (round to nearest even, subnormals, overflow to infinity, for all four dtypes).
- Signed-zero rule: mpmath has no `-0`, so when an input has imaginary part `+0` or `-0` on a branch cut, `reference` evaluates at imaginary part `+-2^-bits` and returns the result for that side.

- [ ] **Step 1: Write failing tests.** `reference("sqrt", complex(-1,-0.0))` is within 1e-60 of `-1j` and with `+0.0` of `+1j`; `reference("log", complex(-1,-0.0)).imag` is `-pi` within 1e-60; `reference("asin", complex(2,0.0)).imag > 0` and `< 0` for `-0.0`; `round_to("f16", mpf(65520))` is `inf`, `round_to("f16", mpf(1)/3) == 0.333251953125`. Cross-check against Python's `cmath` for sqrt, exp, log, log10, sin, cos, tan, sinh, cosh, tanh, asin, acos, atan, asinh, acosh, atanh on 200 random points with `0.1 <= |z| <= 10`: relative difference below 1e-13.
- [ ] **Step 2: Run** `pytest harness/tests/test_oracle.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** with `mpmath` at `bits` precision; apply the signed-zero rule only for the functions with cuts (`sqrt`, `log`, `log10`, `log1p`, `pow`, `asin`, `acos`, `atan`, `asinh`, `acosh`, `atanh`).
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(harness): mpmath oracle with signed-zero branch cuts`.

### Task 6: Special-value matrix (Annex G)

**Files:** Create `harness/src/cplx_harness/special_values.py`, `harness/tests/test_special_values.py`, `tests/unit/generated/special_values.inc` (generated, committed); modify `harness/src/cplx_harness/cli.py` (create it here with a `specials` and a `gen-special-table` subcommand).

**Interfaces:**
- Consumes: `build`, `decode` (Task 4).
- Produces: `SPECIAL_COMPONENTS = (-inf, -1.0, -0.0, 0.0, 1.0, inf, nan)`; `expected(func: str, *args: complex) -> Expect | None` (per-component: exact value, any-NaN, or infinity with sign; `None` where Annex G says nothing); `run_special_matrix(impl: str, func: str, dtype: str, flags=()) -> list[Mismatch]` over every combination of the seven values in each component (unary: 49 inputs; binary: 2401); `gen-special-table` writes `special_values.inc` (a C++ table the host tests include).

- [ ] **Step 1: Write failing tests.** For every function `cmath` supports, `expected` agrees with `cmath` on the full 7x7 grid (compare class: NaN / infinity with sign / zero with sign / finite; grid points where `cmath` raises an exception are skipped). Fixed cases: `expected("exp", (inf, 0.0))` is `(inf, 0.0)`; `expected("exp", (1.0, inf))` is NaN in both components; `expected("sqrt", (-inf, nan))` has NaN real part and infinite imaginary part; `run_special_matrix("cudastd","conj","f32") == []`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the table from C99/C++ Annex G (G.6) and the matrix runner; extend `FUNCS` with unary entries for the functions `cuda::std` provides so the runner can already be exercised against `cudastd`.
- [ ] **Step 4: Run** `pytest harness/tests/test_special_values.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(harness): annex g special-value matrix and generated table`.

### Task 7: Sampling regions and error metrics

**Files:** Create `harness/src/cplx_harness/{regions,metrics}.py`, `harness/tests/{test_regions,test_metrics}.py`.

**Interfaces:**
- Produces: `REGIONS: dict[str, str]` (name to description): `bits_uniform`, `unit_box`, `subnormal`, `near_underflow`, `near_overflow`, `real_axis`, `imag_axis`, `cut_neg_real` (re<0, im=+-0), `cut_imag_axis` (re=+-0, |im|>1), `near_unit_circle`. `sample(region: str, dtype: str, n: int, seed: int) -> np.ndarray` (complex128, every value exactly representable in `dtype`; `bits_uniform` draws bit patterns uniformly). `unit_roundoff(dtype) -> float`; `normwise_error_u(dtype, computed: complex, exact) -> float`; `ulp_error(dtype, computed: float, exact) -> float`.

- [ ] **Step 1: Write failing tests.** Determinism (same seed equal, other seed differs). `bits_uniform` f32 with n=100000 contains at least 90% of the 254 normal exponents. `unit_roundoff`: f16 `2**-11`, bf16 `2**-8`, f32 `2**-24`, f64 `2**-53`. `normwise_error_u("f64", complex(1+2**-52,0), mpc(1,0)) == 2.0`. `ulp_error("f32", 1+2**-23, mpf(1)) == 1.0`. `subnormal` f16 samples are all below `2**-14`; `near_overflow` f32 samples all above `1e37`; `cut_neg_real` always has negative real part and zero imaginary part of either sign (both signs occur).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** with numpy generators keyed by `(region, dtype, seed)`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(harness): sampling regions and error metrics`.

### Task 8: Sweep runner, reports and threshold gate

**Files:** Create `harness/src/cplx_harness/{runner,report,thresholds}.py`, `harness/tests/test_runner.py`, `thresholds/ceilings.json` (`{}`), `thresholds/targets.json` (`{}`), `docs/known_deviations.md` (header only); modify `cli.py`.

**Interfaces:**
- Consumes: `build`, `reference`, `round_to`, `sample`, `normwise_error_u`.
- Produces: `RegionResult(func, impl, dtype, region, n, max_err_u, p999_err_u, mean_err_u, worst_input, special_mismatches)`; `run_sampled(impl, func, dtype, region, n, seed, flags=()) -> RegionResult` (compares to mpmath, parallel over CPU cores); `RunMeta` (GPU name, driver, CUDA and NVRTC version, compiler, flags, git revision, date); `write_run(path, meta, results)`; `render_markdown(run_json, out_md)`; `check(run_json, ceilings_json) -> list[Violation]`; `check_targets(run_json, targets_json, deviations_md) -> list[str]` (every function/dtype whose ceiling exceeds its target must be named in `docs/known_deviations.md`); `SUITES = {"smoke": ..., "full": ...}` (smoke about 5 minutes: 2x10^4 samples per region; full at most 1 hour: 10^8 per region for f32 via the device reference of Task 14, 2x10^5 for f64 via mpmath); CLI `python -m cplx_harness run --suite smoke|full --impl cplx --out <path>`, `check`, `render`. Seeds are fixed in `SUITES`.

- [ ] **Step 1: Write failing tests** using the existing `cudastd` impl: `run_sampled("cudastd","conj","f32","bits_uniform",2000,seed=1)` has `max_err_u == 0.0`; the same call twice writes identical JSON apart from the date; `check` returns one `Violation` when `ceilings.json` sets `conj/f32/bits_uniform` to a negative number and none when it is 0; `check_targets` returns a message for a function whose ceiling exceeds its target and is not in `known_deviations.md`, and nothing after the name is added.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** as specified; per-sample errors use `reference`/`round_to` (the correctly rounded exact result is the comparison point); inputs where the exact result is zero are compared exactly.
- [ ] **Step 4: Run** `pytest harness/tests/test_runner.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(harness): sampled sweeps, reports and threshold gate`.

### Task 9: Baseline scorecard of existing implementations (D2)

**Files:** Create `harness/src/cplx_harness/impls.py`, `harness/tests/test_impls.py`, `docs/baseline/scorecard.md` (generated), `docs/baseline/findings.md`, `reports/baseline/` (JSON); modify `functions.py`, `cli.py`.

**Interfaces:**
- Consumes: all of Tasks 4 to 8.
- Produces: impl entries in `FUNCS[...].exprs` for `cudastd` (`cuda::std::`), `thrust`, `cucomplex` (`cuCmulf`, `cuCdivf`, `cuCabsf`, `cuCaddf`, `cuCsubf`, `cuConjf` and double variants), and a test-only `naive` impl (textbook formulas) used to validate the harness; CLI `python -m cplx_harness scorecard`.

- [ ] **Step 1: Write failing tests.** `build("cudastd","mul","f32")` on `(1+2j)*(3+4j)` gives `-5+10j`; `build("thrust","exp","f64")` and `build("cucomplex","div","f32")` compile; `build("cucomplex","mul","f16")` raises `UnsupportedImpl`. Harness self-check: `run_sampled("naive","div","f32","near_overflow",20000,seed=1).max_err_u` is above 1e6 or non-finite, and `run_special_matrix` on `naive` division reports at least one mismatch.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the impl templates; the scorecard command runs every available impl x function x dtype x region (smoke-sized) and renders `docs/baseline/scorecard.md`. Then write `docs/baseline/findings.md` by hand from the results: which existing behaviours miss the proposed targets, and the proposed starting ceilings for Tasks 10 to 13.
- [ ] **Step 4: Run** `pytest harness/tests/test_impls.py -v` and `python -m cplx_harness scorecard`. Expected: tests PASS, scorecard files written.
- [ ] **Step 5: Commit** `feat: baseline scorecard of existing complex implementations`.

### Task 10: Arithmetic and math backend (D3, part 2)

**Files:** Create `include/cplx/detail/backend.hpp`, `include/cplx/arith.hpp`, `tests/unit/test_arith.cu`; modify `include/cplx/complex.hpp`, `functions.py` (add `cplx` exprs), `thresholds/*.json`.

**Interfaces:**
- Produces:
  - `cplx::detail::math<C>` (C = float or double) with host and device bodies chosen by `__CUDA_ARCH__`: `fma`, `sqrt`, `ldexp`, `frexp`, `copysign`, `isnan`, `isinf`, `signbit`, `hypot`, `atan2`, `sincos`, `exp`, `log`, `sinh`, `cosh`; one implementation per algorithm above it.
  - `operator+ - * /` for `complex<T> x complex<T>`, `complex<T> x T`, `T x complex<T>`, unary `-`, members `+= -= *= /=`; `fma(complex<T> a, complex<T> b, complex<T> c)` (a*b+c) and `rcp(complex<T>)`.
  - Algorithms: multiply with Kahan's FMA form of `ac - bd` and `ad + bc` (`w = b*d; e = fma(-b,d,w); f = fma(a,c,-w); re = f + e`, with `w` formed by `__fmul_rn` so contraction cannot change it); division by Baudin-Smith (scaled, underflow-checked); f16/bf16 compute in float and round once.

- [ ] **Step 1: Write failing tests** (`test_arith.cu` on device, all four types): `(1+2i)*(3+4i) == (-5+10i)`; aliasing `z *= z` equals `z*z` and `z /= z` is `(1,0)` for `z=(3+4i)`; `cfloat{1e30f,1e30f} / cfloat{1e30f,1e30f} == (1,0)` and the same with `1e-30f`; `(1+0i)/(0+0i)` has an infinite component and `(0+0i)/(0+0i)` a NaN component, with no trap; Python: sampled sweeps per dtype for `add sub mul div fma rcp` in all regions finish under the ceilings written by this task, f32/f64 `mul` has `max_err_u <= 2.0`, and `run_special_matrix("cplx", f, d)` is empty for each of these functions and all four dtypes.
- [ ] **Step 2: Run** the CTest preset and `python -m cplx_harness run --suite smoke --impl cplx --funcs add,sub,mul,div,fma,rcp`. Expected: FAIL.
- [ ] **Step 3: Implement** as above; run the sweeps, freeze the measured ceilings and the targets into `thresholds/`, and list any function missing its target in `docs/known_deviations.md`.
- [ ] **Step 4: Run both commands.** Expected: PASS, `check` and `check_targets` clean.
- [ ] **Step 5: Commit** `feat: robust complex arithmetic over a host/device math backend`.

### Task 11: Parts, norms and classification

**Files:** Create `include/cplx/parts.hpp`, `include/cplx/classify.hpp`, `tests/unit/test_parts.cu`; modify `complex.hpp`, `functions.py`, `thresholds/*.json`.

**Interfaces:**
- Consumes: Task 10 backend and arithmetic.
- Produces: `norm(z)` (squared magnitude), `abs(z)` (scaled hypot), `arg(z)`, `polar(T r, T theta)`, `proj(z)`, `sgn(z)` (z/|z|, `sgn(0)=0`), `cis(T theta)` (unit phasor); `isfinite`, `isinf`, `isnan`, `isnormal` for `complex<T>`; `operator==`, `!=` with IEEE semantics.

- [ ] **Step 1: Write failing tests:** `abs(cfloat{3e30f,4e30f})` within 1u of `5e30f` (the naive `sqrt(re*re+im*im)` overflows in f32); `abs(cfloat{inf,nan}) == inf`; `arg(cfloat{-1.f,-0.f}) == -3.14159274f` and `+3.14159274f` for `+0.f`; `proj(cfloat{inf,-1.f})` is `(inf, -0.f)`; `sgn(cfloat{0,0}) == (0,0)`; `sgn(cdouble{3,4})` within 1u of `(0.6,0.8)`; `cis(0.f) == (1,0)`; `cfloat{NaN,1.f} == cfloat{NaN,1.f}` is false and `!=` is true; Python sweeps for `norm abs arg sgn cis` under their ceilings; special matrix for each.
- [ ] **Step 2: Run** CTest and `run --funcs norm,abs,arg,polar,proj,sgn,cis`. Expected: FAIL.
- [ ] **Step 3: Implement**; freeze ceilings and targets; record deviations.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: parts, norms, classification`.

### Task 12: Exponential family

**Files:** Create `include/cplx/expfam.hpp`, `tests/unit/test_expfam.cu`; modify `complex.hpp`, `functions.py`, `thresholds/*.json`.

**Interfaces:**
- Produces: `exp`, `expm1`, `log`, `log10`, `log1p`, `sqrt`, `pow(complex<T>, complex<T>)`, `pow(complex<T>, T)`. `sqrt`, `log1p` follow the `functional_algorithms` method (port to CUDA). `pow` budget is conditioning-relative, `k*(1+|w*log z|)*u`; f32 computes the logarithm in double; f64 `pow` is a stretch goal (document the budget it achieves).

- [ ] **Step 1: Write failing tests:** `sqrt(cfloat{-1.f,+0.f}) == (0,1)` and `(0,-1)` for `-0.f`; `log(cfloat{-1.f,+0.f}).im` is `+pi` (float), `-pi` for `-0.f`; `log(cfloat{0,0})` has real part `-inf`; `exp(cfloat{1000.f,0})` is `(inf,0)` not NaN; `expm1(cfloat{1e-20f,1e-20f})` within 1u of `(1e-20f,1e-20f)`; `log1p(cdouble{1e-20,0}) == (1e-20,0)`; Python: sweeps for the seven functions, with `pow` measured against its conditioning-scaled bound, and `run_special_matrix("cplx", f, d)` empty for each function and dtype.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement**; freeze ceilings; record deviations.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: exponential family`.

### Task 13: Trigonometric and hyperbolic functions

**Files:** Create `include/cplx/trig.hpp`, `tests/unit/test_trig.cu`; modify `complex.hpp`, `functions.py`, `thresholds/*.json`.

**Interfaces:**
- Produces: `sin cos tan sinh cosh tanh asin acos atan asinh acosh atanh` for all four types; `asin`/`acos`/`asinh`/`acosh` via the `functional_algorithms` method; avoid overflow in `sinh`/`cosh` intermediates for `tan`/`tanh`.

- [ ] **Step 1: Write failing tests:** `sin(cdouble{0,0}) == (0,0)` with signs preserved; `tan(cfloat{0.f,100.f}) == (0,1)` (naive form overflows to NaN); `asin(cdouble{2,+0.0}).im > 0` and `< 0` for `-0.0`; `atanh(cfloat{1,0}).re == +inf`; `acosh(cfloat{-2.f,0}).re > 0`; Review Focus 4: a kernel declared `__launch_bounds__(1024)` applying `asin`, `acos` and `pow` to a `cdouble` array of 1024 elements launches and matches the oracle within the ceilings; Python sweeps and special matrix for the twelve functions.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement**; freeze ceilings; record deviations.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: trigonometric and hyperbolic functions`.

### Task 14: Device reference and exhaustive 16-bit sweeps

**Files:** Create `harness/src/cplx_harness/{devref,exhaustive}.py`, `harness/tests/test_devref.py`; modify `runner.py` (suites use them), `cli.py`.

**Interfaces:**
- Consumes: `cplx` f64 implementation (Tasks 10 to 13, validated against mpmath), `build`.
- Produces: `run_devref(func, dtype, region, n, seed) -> RegionResult` (device kernel computes the f16/bf16/f32 result and the f64 `cplx` reference and reduces max error on the device; inputs whose result is tiny relative to the condition scale are flagged and re-run on mpmath); `run_exhaustive(func: str, dtype: str, chunk: int = 2**24) -> RegionResult` for unary functions over all 2^32 inputs of `chalf` and `cbf16`; CLI `python -m cplx_harness exhaustive --func F --dtype D`. For binary functions: exhaustive over one operand from a fixed hard set (the `cut_*`, `subnormal`, `near_overflow` samples) against all 2^32 of the other.

- [ ] **Step 1: Write failing tests:** `run_exhaustive("conj","f16")` has `n == 2**32` and `max_err_u == 0`; on 10^4 f32 samples of `mul`, per-sample errors from `run_devref` and `run_sampled` agree within 1e-6 u; flagged-input re-run catches a planted case where the f64 reference loses accuracy (cancellation near a zero of `cos`).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement**; wire `SUITES["full"]` f32/f16/bf16 runs to the device reference and exhaustive paths; run the full inventory for f16 and bf16 and record ceilings, targets and deviations.
- [ ] **Step 4: Run** `pytest harness/tests/test_devref.py -v` and `python -m cplx_harness run --suite full --impl cplx --dtypes f16,bf16`. Expected: PASS, `check` clean, wall time recorded in the report metadata.
- [ ] **Step 5: Commit** `feat(harness): device reference and exhaustive 16-bit sweeps`.

### Task 15: Benchmarks and cost table (D5)

**Files:** Create `bench/CMakeLists.txt`, `bench/bench_ops.cu`, `scripts/compare_bench.py`, `scripts/test_compare_bench.py`, `docs/cost_table.md` (generated), `docs/resources.md` (generated).

**Interfaces:**
- Produces: `bench_ops --json <path>` timing every operation in f32/f64/f16/bf16 for impls `cplx`, `cuComplex`, `cuda::std`, `thrust` in a memory-bound shape (2^26 elements) and a compute-bound shape (repeat loop), with CUDA events; a `--selfcheck` mode that first verifies equal outputs across impls on 1000 inputs; `scripts/compare_bench.py old.json new.json` exits non-zero when any operation is more than 10% slower; `docs/resources.md` lists registers, stack and spills per function from `ptxas -v`.

- [ ] **Step 1: Write failing test:** `test_compare_bench.py` feeds two synthetic JSON files (one op 11% slower) and expects exit code 1, and exit code 0 for 9% slower.
- [ ] **Step 2: Run** `pytest scripts/test_compare_bench.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the script and `bench_ops`; run the benchmarks on 13.5, render `docs/cost_table.md` and `docs/resources.md`.
- [ ] **Step 4: Run** the pytest and `bench_ops --selfcheck`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: benchmarks, cost table and resource report`.

### Task 16: Flag configurations and fast variants

**Files:** Create `include/cplx/fast.hpp`, `harness/src/cplx_harness/flags.py`, `tests/unit/test_fast.cu`, `docs/flags.md` (generated); modify `functions.py`, `cli.py`.

**Interfaces:**
- Produces: `FLAG_CONFIGS = {"default": [], "nofma": ["--fmad=false"], "ftz": ["--ftz=true"], "fastmath": ["--use_fast_math"]}`; namespace `cplx::fast` with same-named functions for those operations whose f32 micro-benchmark on sm_86 is at least 1.3x faster than the accurate version (decided from the `bench_ops` results of Task 15, my call); each carries its own measured error table.

- [ ] **Step 1: Write failing tests:** under `nofma` all arithmetic ceilings of Tasks 10 to 13 still hold; under `ftz` every violation falls in region `subnormal` or `near_underflow`; under `fastmath` violations are written to `docs/flags.md`; each `cplx::fast` function exists only if listed in `docs/flags.md` with a measured speedup.
- [ ] **Step 2: Run** `python -m cplx_harness run --suite smoke --impl cplx --flags nofma` and the same for `ftz`, `fastmath`. Expected: FAIL (no tables yet).
- [ ] **Step 3: Implement** `flags.py`, run the three configurations, write `docs/flags.md`, add the `fast` functions that qualify with their error tables.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: flag configuration tables and fast variants`.

### Task 17: Host support

**Files:** Create `tests/unit/test_host.cpp`, `tests/unit/host_fastmath/CMakeLists.txt`; modify `include/cplx/detail/config.hpp`, `detail/backend.hpp`, `tests/CMakeLists.txt`.

**Interfaces:**
- Consumes: `special_values.inc` (Task 6), host backend (Task 10).
- Produces: host-callable subset (every function for f32/f64; f16/bf16 arithmetic and conversions; f16/bf16 elementary functions through f32), compiled by MSVC, GCC and Clang without nvcc (CUDA headers on the include path for f16/bf16); `config.hpp` emits `#error "CudaComplex requires strict floating-point (disable -ffast-math or /fp:fast)"` when `__FAST_MATH__` or `_M_FP_FAST` is defined; a host accuracy report in `reports/host-<compiler>.json` (reported, not gated).

- [ ] **Step 1: Write failing tests:** `test_host.cpp` (doctest, host compiler only) runs the whole special-value table for `cfloat` and `cdouble` through the host functions; Review Focus 5: CTest compile-fail targets building a TU with `-ffast-math` (GCC/Clang) or `/fp:fast` (MSVC) with `PASS_REGULAR_EXPRESSION "requires strict floating-point"`.
- [ ] **Step 2: Run** CTest on the Windows MSVC lane. Expected: FAIL.
- [ ] **Step 3: Implement** the guard and any host-backend gaps the table exposes; add a host accuracy run that writes the report.
- [ ] **Step 4: Run** on Windows now; on the WSL lanes after Task 18. Expected: PASS.
- [ ] **Step 5: Commit** `feat: host support and fast-math guard`.

### Task 18: Sanitizer, local CI, hosted CI files and remaining lanes

**Files:** Create `scripts/ci.py`, `scripts/test_ci.py`, `scripts/sanitize.ps1`, `scripts/sanitize.sh`, `.github/workflows/compile.yml`; modify `scripts/lanes.json`, `CMakePresets.json`, `docs/setup.md`.

**Interfaces:**
- Consumes: lanes (Tasks 1, 2), all tests and suites.
- Produces: `python scripts/ci.py [--lane NAME] [--suite smoke|full] [--dry-run]`: per lane configures and builds, runs CTest, runs the Python harness (smoke on every execute-lane, full on 13.5) with `CUDA_PATH` set to the lane's toolkit and the lane's venv (CUDA 12 lanes use `cupy-cuda12x`), runs `scripts/sanitize.*` (`compute-sanitizer --tool memcheck|initcheck|synccheck --error-exitcode 1` over the C++ test binaries; `racecheck` only where a test uses shared memory), then `check`; exits non-zero on any failure. `compile.yml` builds compile-only lanes on hosted runners; it is written but cannot run until the repository is hosted (the user's decision).

- [ ] **Step 1: Get the user's explicit yes** to install the 13.2, 13.0 and 12.9 toolkit subpackages (disk) and to the extra venvs.
- [ ] **Step 2: Write failing tests** in `scripts/test_ci.py`: `ci.py --dry-run` prints a command plan covering every lane in `lanes.json`; a fake lane whose build command fails makes `ci.py` exit 1; `compile.yml` parses with `yaml.safe_load` and lists the compile-only lanes.
- [ ] **Step 3: Run** `pytest scripts/test_ci.py -v`. Expected: FAIL.
- [ ] **Step 4: Implement** `ci.py`, the sanitize scripts, `compile.yml`; install the extra toolkits via the Task 1 bootstrap pattern and add presets and lanes (13.2, 13.0, 12.9 with sm_70 added on 12.9).
- [ ] **Step 5: Run** `python scripts/ci.py`. Expected: every lane green (Linux lanes compile-only if WSL passthrough failed), zero sanitizer findings.
- [ ] **Step 6: Commit** `ci: lanes, sanitizer runs and local orchestration`.

### Task 19: Freeze budgets, documentation and final tables (D6)

**Files:** Create `README.md`, `docs/numerics.md`, `docs/api.md`, `docs/how-to-verify.md`, `docs/accuracy/` (generated), `harness/tests/test_docs.py`; modify `thresholds/ceilings.json`, `thresholds/targets.json`, `docs/known_deviations.md`.

**Interfaces:**
- Produces: the published accuracy tables (generated by `python -m cplx_harness render` from the full run on 13.5, carrying machine, driver, CUDA, compiler, flags, git revision); numerics guide (algorithms, sources, error bounds, flag behaviour, host caveats, sm_86-only execution statement); API reference for the inventory; how-to-verify for users.

- [ ] **Step 1: Write failing tests** in `test_docs.py`: every function in the spec 5.2 inventory appears in `docs/api.md` and in every dtype's accuracy table; every accuracy table has the metadata block; `check` and `check_targets` pass against the committed run.
- [ ] **Step 2: Run** `pytest harness/tests/test_docs.py -v`. Expected: FAIL.
- [ ] **Step 3: Run the full suite** on 13.5 (`python scripts/ci.py --lane cuda13.5-win --suite full`), freeze final ceilings, render the tables, write the documents by hand from the measured results.
- [ ] **Step 4: Verify the definition of done** from the spec section 7, item by item, and record the result in `docs/done-checklist.md`; note anything not met.
- [ ] **Step 5: Run** `pytest harness/tests -v`. Expected: PASS.
- [ ] **Step 6: Commit** `docs: numerics guide, api, accuracy tables and done checklist`.
