# Project 1 design: complex scalar foundation and verification harness

Date: 2026-11-26. Status: draft for approval. Working name of the package: **CudaComplex** (placeholder, C++ namespace `cplx`; the final name needs a PyPI/trademark availability check).

This is project 1 of 5 in the CudaComplex package. The overall plan and supporting research are in `docs/research/2026-11-26-cuda-complex-research.md` (evidence tags such as [verified], [vendor], [secondary] are used the same way here).

## 1. Intent and why

Researchers in AI, signal processing, imaging, simulation and physics use complex numbers on GPUs. The building blocks exist at every level (cuBLAS, cuFFT, libcu++, PyTorch), but the layer above them is thin: fused kernels, reduced-precision complex types, and above all *trustworthy numerics*. A GPU library for complex numbers is only as good as its scalar arithmetic and elementary functions, and users rarely check them. Known hazards include overflow in division, cancellation in multiplication, wrong branch cuts, lost signed zeros, and silent behaviour changes under `-ftz` or `-fmad`.

Project 1 builds the foundation that every later project inherits: a complex scalar type in four precisions with robust, documented algorithms, and a harness that *measures* its accuracy against arbitrary-precision references and fails the build when accuracy regresses. "Safe and reliable" is a property we prove with data here, not a claim in a README.

The package is general-purpose. The motivating AI model that started the conversation is proprietary and is not part of this design.

## 2. Goals

1. `cplx::complex<T>` for `T` in {`__half`, `__nv_bfloat16`, `float`, `double`}, usable in host and device code, from nvcc, NVRTC and (for the host-callable subset) MSVC/GCC/Clang.
2. A function inventory (section 5.2) implemented with the robust algorithms from the literature (Kahan/FMA multiply, Baudin-Smith division, scaled `hypot`, Annex G special-value rules, `functional_algorithms`-style complex `sqrt`/`asin`/`acos`/`log1p`).
3. A verification harness that, for every function x dtype x input region, reports measured error against an arbitrary-precision oracle, checks special values, and publishes the results as a table generated from real runs.
4. Documented behaviour under compiler flags: default, `-fmad=false`, `-ftz=true`, `--use_fast_math`.
5. A baseline scorecard of *existing* implementations (`cuComplex.h`, `cuda::std::complex`, `thrust::complex`) measured with the same harness, so we fix demonstrated problems and do not guess.
6. Micro-benchmarks that publish the cost of the accurate default relative to the existing implementations.
7. Accurate by default; opt-in named fast variants (section 5.4); a verify-mode foundation for later projects.

## 3. Non-goals and anti-goals

Non-goals for project 1:
- Arrays, tensors, strides, launch helpers, reductions, scans (project 2).
- BLAS, FFT, solvers, tensor-core GEMM (project 3). Fused neural-network kernels and gradients (project 4).
- Python package, C ABI, PyTorch/CuPy bindings, PyPI release (project 5). The harness uses Python internally, but it is test infrastructure, not a product.
- Correctly rounded results. We target bounded, documented error, not provable correct rounding.
- `long double`, `float128`, FP8/FP4, integer or quaternion types, AMD/HIP or SYCL back ends (keep code portable where it costs nothing; do not promise it).
- Multi-GPU, streams, memory management.

Anti-goals (the project failed even if the code "works" if any of these is true):
- An accuracy claim that no harness number backs.
- Tests that sample only "nice" numbers (random reals in [-1, 1]) and miss subnormals, overflow edges, infinities, NaNs, signed zeros and branch cuts.
- Results that silently change with a compiler flag without the documentation saying so.
- Headers that compile with only one compiler or one CUDA version.
- A default code path that is slower than needed for the sake of cleverness; the cost of every accuracy measure must be measured and published.

## 4. Constraints

Versions follow research doc section 15 (checked 2026-11-26) and the user's instruction to use the newest stable, widely used versions:

| Item | Decision |
|---|---|
| CUDA | Develop on **13.5**; CI lanes 13.5, 13.2 (what PyTorch 2.15 stable wheels use), 13.0 (oldest supported 13.x), plus **12.9** for project 1 only (agreed with the user; for Volta-era clusters). SASS built by 12.9 for sm_86 does run on the RTX 3060, so the 12.9 lane executes the smoke suite here; Volta (sm_70) code is compile-only because this machine has no Volta GPU. **Pascal (sm_60/61) is not promised** (my call: it would need extra half/bf16 fallbacks); if it happens to compile that is a bonus, not a claim |
| C++ standard | **C++20** (concepts for constraining templates; `std::bit_cast`-style bit work). No C++23 |
| Host compilers | Windows: Visual Studio 2022 17.x (installed). Linux: GCC 13/14 on Ubuntu 24.04 and the newest GCC on 26.04, plus one Clang lane. Linux lanes are built and tested in **WSL2 with Ubuntu 24.04** on this machine (decided by the user); the 26.04 lane is added later if it is available as a WSL distribution |
| GPU targets | Compile for sm_75, 80, 86, 89, 90, 100, 120 + PTX on CUDA 13; add sm_70 on the 12.9 lane. **Execution tests run only on the RTX 3060 (sm_86)**, for binaries built by every toolkit lane; other architectures are compile-checked only, and the docs must say so |
| Python (harness) | 3.14 primary, floor 3.11, in a fresh `uv` virtual environment (system Python 3.12 and PyTorch 2.6 stay untouched) |
| Build | CMake 4.x with the CUDA language, Ninja |
| Licence | Apache-2.0 proposed (the user decides) |
| Header-only | Library must be header-only and NVRTC-compatible (no includes that NVRTC cannot resolve; use `cuda/std/...` headers from libcu++, not the host standard library, in device paths) |

Hardware facts that limit testing: RTX 3060, 12 GB, sm_86; no bf16 hardware on sm_75 (emulated); FP64 runs at roughly 1/64 of FP32 rate, which slows f64 sweeps [secondary]. Disk: E: has about 62 GB free, so install only the toolkit subpackages that project 1 needs (nvcc, cudart, cccl, nvrtc, crt; the install guide lists silent-install names such as `nvcc_13.5` [verified]) instead of four full toolkits. The 13.5 and 12.9 lanes come first, 13.2 and 13.0 later. The real install sizes are to be measured.

## 5. Design

### 5.1 The type

- `cplx::complex<T>` is a standard-layout, trivially copyable struct `{T re, im}` aligned to `2*sizeof(T)` (4, 4, 8, 16 bytes). Size and member offsets are `static_assert`ed to match `float2`/`double2`/`cuComplex`, `std::complex<T>` and `cuda::std::complex<T>`. Our alignment is deliberately larger than `std::complex`'s on some platforms (for vectorised loads), so converting **by value** is always safe, while reinterpreting **pointers** requires buffers aligned to `alignof(cplx::complex<T>)` (documented; `cudaMalloc` allocations satisfy it). NumPy and PyTorch complex layouts match in size and offsets.
- *My call:* we own the type and the algorithms instead of wrapping `cuda::std::complex`. Reason: controlled algorithms and exhaustive verification are the point, and the behaviour of third-party half/bf16 complex is unreported [secondary]. Interop is by explicit conversions to and from `cuComplex`, `cuda::std::complex`, `thrust::complex` and `std::complex`.
- Template parameter constrained by a C++20 concept; unsupported `T` fails with a readable error.
- Conversions: implicit widening only (f16 -> f32 -> f64, bf16 -> f32 -> f64); narrowing and f16<->bf16 are explicit, round-to-nearest-even by default, with a rounding-mode argument.
- Trivial and `constexpr` where the toolchain allows; no exceptions, no `errno`, no global state, no dynamic allocation.

### 5.2 Function inventory

- Arithmetic: `+ - * /` (complex-complex and mixed with real scalars), unary minus, `+= -= *= /=`, `fma`, `rcp`.
- Parts and norms: `real`, `imag`, `conj`, `norm` (squared magnitude), `abs` (scaled hypot), `arg`, `polar`, `proj`, `sgn` (z/|z| with exact handling of 0), `cis` (the unit phasor e^{i*theta}).
- Exponential family: `exp`, `expm1`, `log`, `log10`, `log1p`, `pow` (complex-complex, complex-real), `sqrt`.
- Trigonometric and hyperbolic: `sin cos tan sinh cosh tanh` and inverses `asin acos atan asinh acosh atanh`.
- Classification: `isfinite isinf isnan isnormal`, comparison `==`/`!=` with IEEE semantics.
- Mixed precision: explicit conversions as above. No implicit mixed-precision arithmetic.

This is the C++ `<complex>` set plus the extras that practical code needs (`cis`, `sgn`, `rcp`, `fma`, `log1p`, `expm1`). Anything outside this list is out of scope.

### 5.3 Algorithms and accuracy policy

Algorithms per function are chosen by the builder from the literature; the design fixes the method and the measurement:

| Area | Method |
|---|---|
| Multiply | FMA-based Kahan form of `ad+bc` and `ac-bd`; explicit `fma` intrinsics so the result does not depend on the compiler's contraction setting. Normwise error bound 2u [secondary] |
| Divide | Baudin-Smith (scaled, underflow-checked) |
| `abs` | Scaled hypot, no spurious overflow |
| `sqrt`, `asin`, `acos`, `log1p`, `hypot`-family | Algorithms from `functional_algorithms` (about 3 ULP over the whole plane, validated against mpmath) [secondary]; the builder reads them and ports to CUDA |
| Exponential, trig | Compose from real device functions with the standard Annex G identities and branch-cut handling; avoid the cancellation-prone textbook formulas near the real and imaginary axes |
| f16 / bf16 | Compute in float (or double where needed), round once at the end. The harness measures how close this is to correctly rounded. Double rounding is a known risk and must be tested [secondary] |
| Special values | C99/C++ Annex G conventions for infinities, NaN, signed zeros, branch cuts. Conjugation symmetry `f(conj z) = conj f(z)` and odd/even symmetries must hold *bit-exactly* where the mathematics says so |

**Error metric.** Normwise relative error in units of the type's unit roundoff u: `|computed - exact| / |exact| / u`. Componentwise ULP error is also recorded where the exact component is representable and well-conditioned (on the real and imaginary axes, for example). Componentwise relative accuracy is impossible in general near zeros of a component, so it is not promised there.

**Budgets: two tiers (my call).** Each function and dtype has a *target* (what we try to reach) and a *ceiling* (the regression gate).
- Targets, planning values to be confirmed after the baseline run (D2): basic arithmetic at most 2u; division and `sqrt` at most a few u; elementary functions at most about 4 to 8u normwise away from singularities; `pow` is conditioning-relative (below).
- The ceiling is frozen in a version-controlled thresholds file from the measured error of the accepted implementation. CI fails when a function exceeds its ceiling.
- "Done" does **not** mean "ceiling equals whatever we measured". A function that misses its target after a reasonable algorithm effort ships with a larger, explicitly documented budget and is listed with the reason in a public "known deviations" table. It is never dropped silently and never shipped without a measured number. A target is only claimed if the harness shows it.
- `pow` (complex-complex): `exp(w*log z)` amplifies the error of `log z` by about `|w*log z|`, so its budget is conditioning-relative, roughly `k*(1+|w*log z|)*u`. f32 computes the logarithm in double internally. A flat few-u f64 `pow` needs a double-double logarithm; that is a stretch goal once a shared double-double core exists, not required for done.

### 5.4 Modes

- `cplx::accurate` (default): everything in this section.
- `cplx::fast` (opt-in, per call or by a type alias): documented relaxed behaviour, for example naive division, hardware-approximate sine/cosine, reduced special-value handling. Each fast variant ships with its own measured error table and an explicit statement of what it gives up. The 13.5 intrinsics `__sincos2pif` and friends are candidates [verified in the 13.5 notes]; they must be measured before use.
- A verify-mode entry point (reference comparison on a sample) is designed in project 2; project 1 only exposes the oracle hooks it will need.

### 5.5 Behaviour under compiler flags

The harness runs the full suite under each configuration and publishes a table per configuration:

| Configuration | Promise |
|---|---|
| Default (`-fmad=true`, FTZ off) | Full accuracy budgets and special-value conformance |
| `-fmad=false` | Same results within budget (our code uses explicit `fma`) |
| `-ftz=true`, `--use_fast_math` | Guarantees explicitly reduced; the harness shows exactly where, and the docs list it (subnormals flushed, fast division and sqrt). `functional_algorithms` notes that flush-to-zero sensitivity matters for several functions [secondary] |

### 5.6 Verification harness

Components:
1. **Reference oracle** (private test infrastructure, not shipped API, no stability promise; project 2 may reuse it but gets no stable interface from project 1. My call).
   - f16 and bf16 results: device reference in `double`, exhaustive.
   - f32 results: device reference in `double`, bulk samples (starting target 10^8 per function per region).
   - f64 results: mpmath at 100+ digits on a stratified sample (starting target 2x10^5 per function per region, run in parallel on the CPU). A device double-double reference is optional: build it only for functions where mpmath throughput limits coverage; it is not required for done.
   - Inputs where the double reference is ill-conditioned (result near zero relative to the condition number) are re-run with mpmath on the host.
   - Seeds and boundary sets are fixed and versioned, so "a regression fails CI" is deterministic. Two suites: **smoke** (about 5 minutes, every change) and **full** (target at most 1 hour on this machine, on demand and before releases). The sample counts are starting points the builder may adjust.
2. **Exhaustive sweeps for 16-bit types.** complex<f16> and complex<bf16> have 2^32 inputs, so every unary function is checked on every input on the GPU (a few seconds to minutes per function on this card) [inference, to confirm]. For binary operations, exhaustive over one operand from a hard set against all 2^32 of the other, plus stratified sampling.
3. **Stratified sampling for f32/f64.** Draw bit patterns uniformly, not values uniformly; add boundary sets (`+-0`, subnormals, smallest and largest normals, values near overflow, `+-inf`, NaN, `+-1`, multiples of pi, points on and near every branch cut and near each function's zeros and poles), cases from the literature (Hull et al., Kahan, Baudin-Smith failure cases), and property tests (conjugation symmetry bit-exact, `exp(log z) = z`, `sqrt(z)^2 = z` within budget, signed-zero propagation).
4. **Special-value matrix.** A table per function of expected outputs for every combination of {+-0, finite, +-inf, NaN} in each component, derived from Annex G, executed on device and host.
5. **Baseline scorecard (D2).** The same harness run against `cuComplex.h` helpers, `cuda::std::complex` and `thrust::complex` (f32, f64, and f16/bf16 where those exist). The results decide the budgets and which existing behaviours are demonstrably wrong. It also validates the harness itself: it must rediscover documented weaknesses, such as overflow in naive division.
6. **Reports.** Machine-readable JSON per run (machine, driver, CUDA, compiler, flags, git revision) plus a generated Markdown table committed to `docs/`. A thresholds file freezes the budgets; a regression fails CI.
7. **Dual execution paths.** Unit and property tests in C++ (CTest), and bulk sweeps from Python using NVRTC to JIT-compile the same headers. This also proves the headers are NVRTC-clean.
8. **Compute Sanitizer** (memcheck, initcheck, synccheck; racecheck where shared memory is used) over the harness kernels with a failing exit code.
9. **What "CI" means here (my call).** A local orchestration script that builds every toolchain lane and runs the smoke and full suites on this machine's GPU, plus hosted-CI workflow files (GitHub Actions YAML) for compile-only lanes. The hosted files are written but cannot be exercised until the repository is hosted, which is the user's decision. One thresholds file serves all toolkits; if toolkits differ beyond a ceiling (libdevice results can differ between versions), record the difference and widen once with an explanation. The smoke suite runs on sm_86 for every toolkit lane; the full suite runs on 13.5.

### 5.7 Benchmarks

Micro-benchmarks for each operation in f32 and f64 (and f16/bf16), memory-bound and compute-bound shapes, versus `cuComplex`, `cuda::std::complex`, `thrust::complex`, and accurate versus fast. Published as a cost table. Planning rule: no operation more than about 10% slower between commits without a recorded reason. Absolute targets are set after measurement.

### 5.8 Host support and header architecture (my call)

- Each algorithm is written once, against a small internal math backend (`fma`, `sqrt`, `ldexp`, `frexp`, `sincos`, `exp`, `log`, `hypot`, classification). Device backend: CUDA intrinsics and libdevice. Host backend: the host compiler's standard library. This keeps one implementation per algorithm and makes host support cheap.
- **What host execution guarantees:** it compiles with MSVC, GCC and Clang and passes the special-value matrix. Accuracy is *measured and reported* per host compiler but is **not a gate**, and bit-for-bit equality with the device is **not promised** (MSVC and glibc math libraries differ). The budgets in 5.3 are promises for device code only. Bit-exact symmetry tests (conjugation, odd/even) are gated on the device and reported on the host.
- f16 and bf16 on the host use the `cuda_fp16.h` / `cuda_bf16.h` host fallbacks and need the CUDA headers installed; there is no CUDA-free f16/bf16 path.
- Host-callable subset: every function in 5.2 for f32 and f64; f16/bf16 conversions and arithmetic; f16/bf16 elementary functions computed through f32.

## 6. Approaches considered

1. **Own the type and algorithms** (chosen, my call). Full control over algorithms, flags and half/bf16 behaviour; every function passes through one harness. Costs the most code and means we must keep up with Annex G ourselves.
2. **Wrap or inherit `cuda::std::complex<T>` and replace the weak functions.** Less code, standard-conforming interface. But behaviour can drift between CCCL versions (3.5.0 ships with CUDA 13.5), half/bf16 behaviour is unreported, and we would still need to test everything, so the saving is smaller than it looks.
3. **Fork `thrust::complex` / libcu++ complex.** Fast start, but a fork that drifts is worse than owning the code.
4. **Harness only (a public scorecard of existing libraries).** Valuable and cheap, and it is kept as deliverable D2, but it does not give users anything better to use.

The user picked the overall shape (header-only CUDA C++ core plus a Python-first layer, one kernel language, accurate by default). The choice among approaches 1 to 4 for this project is my call, to be reviewed together with this document.

## 7. Deliverables and definition of done

- **D1. Toolchain bootstrap.** A script and a short guide that reproduce the environment: CUDA 13.5 (13.2, 13.0 and 12.9 side by side when their lanes are added), Visual Studio 2022 Developer environment, CMake, Ninja, a `uv` environment with Python 3.14, and WSL2 with Ubuntu 24.04 and its toolchain (GCC, Clang, CMake, Ninja, CUDA for WSL). Installing needs several GB of downloads and requires the user's go-ahead.
- **D2. Baseline scorecard** of existing implementations, with findings.
- **D3. The header library** `cplx` with the inventory in 5.2, f16/bf16/f32/f64.
- **D4. The harness**, thresholds file, generated accuracy tables, CI (compile lanes everywhere, execution on sm_86).
- **D5. Benchmarks and cost table.**
- **D6. Documentation:** numerics guide (algorithms, sources, error bounds, flag behaviour), API reference, and "how to verify" for users.

Done means all of:
- Every inventory function x dtype passes the special-value matrix on sm_86 in the default configuration, and the `-fmad=false`, `-ftz=true` and fast-math configurations produce only the documented deviations.
- Exhaustive f16/bf16 unary sweeps and the f32/f64 stratified suites complete with every error under its frozen budget.
- Zero Compute Sanitizer findings.
- Headers compile with nvcc 13.5/13.2/13.0/12.9, NVRTC and MSVC (host subset). GCC and Clang on Linux are built and tested in WSL2 (Ubuntu 24.04), including running the smoke suite on the 3060 through WSL2 GPU passthrough. If passthrough turns out not to work, the Linux lanes are compile-only and the document says so.
- The smoke suite passes on sm_86 under all four toolkit lanes; the full suite passes under 13.5.
- The accuracy and cost tables are generated from a real run recorded with machine and version metadata.
- The baseline scorecard exists and its findings are reflected in the budgets.

## 8. Left to the builder

Package and namespace name, repository layout, C++ test framework (Catch2, GoogleTest or doctest), exact algorithm choice per function within the methods in 5.3, whether to use `hypothesis` or custom samplers, the JSON report schema, documentation tooling (Doxygen, Sphinx or MkDocs), the order of functions, and the final frozen budgets.

## 9. Open items that depend on the user or the machine

- Installing the toolchain needs several GB of downloads: the user's go-ahead is required before D1 runs.
- This folder is not a git repository. Version control is needed for the regression thresholds and CI; proposing `git init` locally, with any hosting or publishing decided by the user.
- Linux verification: **decided, WSL2 with Ubuntu 24.04** (user, 2026-11-26). The installation itself still waits for design approval and happens as part of D1 (several GB). GPU passthrough is supported on Windows 11 with the NVIDIA Windows driver but has not been checked on this machine; if it fails, the Linux lanes are compile-only.
- Licence (Apache-2.0 proposed) and the final package name.
- Facts still unverified (research doc "What I could not verify"): `cuComplex` and `thrust::complex` division and special-value behaviour (D2 settles it), exact MSVC support for CUDA 13.5 beyond the install guide, and whether GeForce parts get cuBLAS emulation (not needed for project 1).

## 10. Calls made after the design review

A reviewer who had not seen the conversation asked six questions. These are the calls I made (all marked "my call" above); the user can overrule any of them:
1. Budgets have a target and a frozen ceiling; a function that misses its target ships with a documented larger budget, never silently (5.3).
2. `pow` accuracy is conditioning-relative; a flat few-u f64 `pow` is a stretch goal (5.3).
3. The oracle is private test infrastructure; f64 is validated with mpmath on a stratified sample; a double-double reference is optional; smoke and full suites with fixed seeds (5.6).
4. Host code compiles and passes special-value checks; accuracy there is reported, not gated; one algorithm implementation over a host/device math backend (5.8).
5. "CI" is a local script plus unexercised hosted workflow files; 12.9-built sm_86 code runs on the 3060, so all four toolkit lanes run the smoke suite; only needed toolkit subpackages are installed (4, 5.6).
6. Volta (sm_70) is the oldest supported architecture on the 12.9 lane; Pascal is not promised (4).

Decided by the user: Linux is verified through WSL2 with Ubuntu 24.04 (section 9).
