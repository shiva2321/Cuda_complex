# CUDA complex-number package: research notes

Date: 2026-11-26. Status: research only, nothing built. No design approved yet.

How to read this: facts marked **[verified]** were read from a primary page or checked on this machine. **[vendor]** means NVIDIA's own benchmark. **[secondary]** means a third-party aggregator or a search summary. **[background]** means my own prior knowledge that I have not re-checked. Anything marked [background] or [secondary] should be confirmed by a test in our own harness before we rely on it.

---

## 0. TL;DR

1. Complex support on GPUs already exists at every layer (cuBLAS, cuFFT, CUTLASS, libcu++, PyTorch). The gap is not "complex doesn't work on GPU". The gaps are: fusion, reduced-precision complex, tensor-core use, numerical robustness, and safety around all of it.
2. The pointwise chain is the real AI bottleneck. Complex layers are mostly small elementwise and reduction ops (activations, whitening batch-norm, normalisation, scans), and PyTorch runs each as separate memory-bound kernels. `torch.compile` for complex is only experimental, opt-in, since 2.14.
3. Reduced precision is the weakest area. CUTLASS lists only cf32 and cf64. No complex f16, bf16 or tf32 rows. cuBLAS and cuFFT do have half-precision complex paths in places, but there is no complete, trustworthy story for complex bf16/fp16 training.
4. The 3M/Gauss trick is risky in low precision (catastrophic cancellation). complextorch has already demoted it to a reference path because native cfloat is as fast since PyTorch 2.1.
5. NVIDIA is moving fast on FP64/ZGEMM emulation with integer tensor cores (Ozaki-II and a new "2M" algorithm, CUDA 13.4.x). That matters for this GPU because its native FP64 is 1/64 rate. Whether cuBLAS enables it on a GeForce card is **unknown and must be measured**.
6. Do not rewrite cuBLAS, cuFFT or CUTLASS. Wrap them and add what is missing: robust scalar math, fused complex-NN kernels, a precision policy, a safe API, and a serious test oracle.
7. This machine has no CUDA toolkit installed, and the installed PyTorch is built for CUDA 12.4. Choosing the toolchain is a real design decision (see section 9).

---

## 1. This machine **[verified]**

| Item | Value |
|---|---|
| GPU | GeForce RTX 3060, 12 GB, compute capability 8.6 (sm_86), driver 610.60 |
| CPU / RAM | Ryzen 5 7600 (6c), 31.7 GB |
| Disk | E: has about 62 GB free |
| CUDA toolkit | **not installed** (`nvcc` missing) |
| Host compiler | Visual Studio 2022 **Community** with the C++ x64 toolset present; `cl` is not on PATH (needs a Developer prompt) |
| Build tools | no CMake, no Ninja, no clang/gcc; `git`, `uv`, `pip`, `winget` present |
| Python / torch | 3.12.10; torch 2.6.0+cu124, CUDA available (ships cuBLAS/cuDNN 12 DLLs only) |
| Workspace | E:\Cuda_Complex is empty, not a git repo |

Consequences:
- A CUDA toolkit has to be installed before anything compiles. Current is **13.5** (see section 15; it supersedes the 13.4.x figures elsewhere in this file). Neither the 13.4 Update 1 notes nor the 13.5 notes drop or deprecate Ampere **[verified]**. The cuFFT 13.0 notes dropped only pre-Turing GPUs **[verified]**.
- CUDA 13 on Windows lists MSVC 193x (VS 2022 17.x) and 195x (VS 2026) as supported host compilers (13.3 guide) **[secondary: search summary]**.
- PyTorch's `cpp_extension` refuses to build when the `nvcc` major version differs from the CUDA version torch was built with **[background]**. torch 2.6+cu124 therefore wants a CUDA 12.x toolkit, while CUDA 13.x needs a newer torch wheel. This is a decision for the design, not a detail.
- Peak numbers for this card, all third-party **[secondary]** and conflicting in places: FP32 ~12.7 TFLOPS; FP64 ~0.2 TFLOPS (1/64); FP16 tensor ~51 TFLOPS with FP16 accumulate, ~25 with FP32 accumulate; INT8 tensor ~102 TOPS (one source only). One of our first deliverables should be a measured roofline for this card.

---

## 2. Landscape: what already exists

| Layer | What it gives | Gaps / cautions |
|---|---|---|
| `cuComplex.h` (`cuFloatComplex` = `float2`) | C-style struct and helper functions, ubiquitous in old code | No operators, no half types. Division and special-value behaviour **[background]** need testing |
| `thrust::complex` / `cuda::std::complex` (libcu++, CCCL 3.4.3 in CUDA 13.4 **[verified]**) | `std::complex` semantics usable in device code. `__half` support needs CUDA toolkit 12.2+; bf16 support is indirect **[secondary]** | No `long double`, no complex literals. Performance of complex half/bf16 (packed `half2` paths) is unreported |
| cuBLAS | CGEMM/ZGEMM, 3M variants (`gemm3m`), complex Level-3; since 13.0 U2 opt-in FP64/ZGEMM emulation on INT8 tensor cores; Ozaki-II and 2M in 13.4.x **[vendor]** | Emulation: hardware floor and GeForce behaviour not stated on the NVIDIA blog page. Open cuBLAS 13.4 issues include wrong grouped/split-K results in some configs **[verified]** |
| cuFFT / cuFFTDx | Complex FFT in half, single, double. cuFFTDx allows fused FFT, pointwise op, inverse FFT in one kernel (45% to 3x faster than multi-kernel cuFFT in NVIDIA's examples) **[vendor]** | Half-precision cuFFT is power-of-two oriented **[background]** |
| CUTLASS 4.7.0 (2026-08-04) | Complex GEMM: cf32 TensorOp and cf64 TensorOp ("80+", i.e. Ampere and later), Gaussian-3M for cf64 only; complex conv only cf32 SIMT fprop **[verified]** | **No complex f16/bf16/tf32.** Planar-complex not in the functionality table. Complex support in the CuTe Python DSL not found |
| MatX (NVIDIA) | C++ tensor library over cuBLAS, cuFFT, CUB; `matxFp16Complex`, `matxBf16Complex` types **[secondary]** | Host support experimental. No independent complex benchmarks found |
| CuPy | `complex<float>` via `<cupy/complex.cuh>`; `translate_cucomplex` option; RawKernel ignores strides **[secondary]** | Useful as a fast prototyping path |
| PyTorch | `cfloat`/`cdouble`; autograd uses conjugate Wirtinger gradients; native matmul, fft, linalg **[verified]**. Not fully supported: quantization, JIT, sparse, distributed. Factory gaps: `linspace`, `logspace`, `arange` **[verified]** | `torch.compile` complex: experimental, opt-in since 2.14, stored planar (separate real and imag tensors), aliasing limits for `view_as_real`/`view_as_complex` **[verified]**. Autocast for complex: not documented; complex32 matmul: not found |
| torchcvnn, complextorch | Complex-valued layers on PyTorch (complex attention, ViT, activations, init) | No custom CUDA kernels found. complextorch says its Gauss path has had no speed advantage since PyTorch 2.1 **[secondary]** |
| Triton | Complex dtypes: no evidence found | Practical route is `view_as_real` with trailing dim 2 **[inference]** |
| TurboFNO (2025) | Fused FFT, truncation, CGEMM, zero-pad, iFFT kernel for Fourier neural operators; reports up to ~150% over PyTorch/cuBLAS/cuFFT **[secondary]** | Research code, A100-class |

Takeaway: the building blocks are strong; the integrated, trustworthy, reduced-precision, fused layer above them is missing.

---

## 3. Where complex workloads really hurt (the opportunity)

1. **Kernel-launch and memory-traffic overhead in complex layers.** A complex activation such as modReLU needs `abs`, `angle`/division, a bias, a ReLU, then a multiply. In eager PyTorch that is several kernels over the same data. Fusing is a large win and needs real complex support in the compiler or hand-written kernels.
2. **Complex normalisation is heavier than real.** Deep Complex Networks' complex batch norm whitens the 2x2 covariance of real and imaginary parts (needs per-channel statistics, a 2x2 inverse square root, running statistics) and introduces a complex-specific weight initialisation **[verified at abstract level; details from the paper]**. It is a natural fused-kernel target.
3. **Sequence models with complex diagonal recurrences** (LRU, S4-style) rely on a parallel scan over complex multiplies. Complex eigenvalues close to the unit circle are what make them work **[verified from abstracts]**, so scan kernels must be accurate as well as fast.
4. **Spectral layers** (FNO, FFT convolutions) repeat FFT, complex per-mode multiply, iFFT. cuFFTDx-style fusion is documented as a big win.
5. **Reduced precision.** The training world runs bf16/fp16 and TF32. There is no first-class complex equivalent in CUTLASS, and complex16 support elsewhere is partial.
6. **Domains that are natively complex:** wireless/RF (channel estimation, IQ data), radar, MRI, SAR, audio/STFT. Surveys in the results note that naively converting real architectures is not enough and that mainstream frameworks do not fully support complex models.
7. **Distributed and sparse complex** are documented gaps in PyTorch. Probably out of scope for a first version.

---

## 4. Numerical robustness (what "reliable" means for complex scalars)

The risks are well studied, so we can build against known algorithms.

| Operation | Hazard | Known remedy |
|---|---|---|
| Multiply | Naive `(ac - bd, ad + bc)` loses accuracy through cancellation; intermediate overflow | With FMA the normwise error bound improves from sqrt(5)u to 2u; Kahan's FMA form of `ad ± bc` gives better *componentwise* accuracy (Jeannerod, Kornerup, Louvet, Muller; Brent, Percival, Zimmermann) **[secondary: abstracts and slides]**. nvcc fuses `a*b - c*d` into FMA by default, which makes naive code asymmetric (`-fmad` matters) **[background]** |
| Divide | Naive `(ac+bd)/(c²+d²)` overflows and underflows | Smith's algorithm fails more often than expected; Baudin-Smith adds an underflow check and a scaled variant; a 2021 libgcc patch refines it further; LAPACK's `SLADIV` uses the Baudin-Smith algorithm **[secondary]** |
| `abs` | Overflow in `sqrt(a²+b²)` | `hypot`-style scaling **[background]** |
| `sqrt`, `exp`, `log`, `pow`, trig | Branch cuts, signed zero, infinities, NaN | C99 Annex G conventions (Kahan; Hull et al.) **[background]** |
| Inf/NaN | `inf * (0+0i)` style cases must recover consistently | Annex G recovery rules; note cuBLAS emulation exposes `CUBLAS_EMULATION_SPECIAL_VALUES_SUPPORT_MASK` for exactly this trade-off **[verified]** |
| GEMM via 3M/Gauss | Higham (1992): three real multiplies, five adds; stable enough to use but **worse than 4M**; the extra sums hurt in floating point, so libraries keep it opt-in **[secondary]** | In fp16/bf16 the `T3 - T1 - T2` cancellation is severe when real and imaginary parts have similar magnitude (EmuGEMM preprint) **[secondary]** |
| GEMM via 2M | NVIDIA's new algorithm: two real multiplies, for matrices with integer real and imaginary parts, which combines with Ozaki-II to give a floating-point ZGEMM in about twice a real GEMM **[vendor / arXiv 2609.05419]** | Specific to emulation, not for fp16/bf16 training |

Design implication: scalar math must be validated against a high-precision oracle across the whole input space, including subnormals, huge values, infinities, NaNs and signed zeros, not just random inputs.

---

## 5. Complex GEMM and tensor cores

| Strategy | Real GEMMs | Notes |
|---|---|---|
| 4M (naive) | 4 | Most accurate, simplest. What cuBLAS emulation uses **[secondary]** |
| 3M / Gauss | 3 | 25% fewer flops; weaker accuracy; only worth it where cancellation is controlled |
| 2M + Ozaki-II | 2 integer GEMMs, roughly | FP64-class results on INT8 tensor cores. Reported (vendor): ZGEMM ~5x over native on GB200; up to 23x for DGEMM on an RTX PRO 6000 Blackwell SE versus native FP64 **[vendor]** |
| TF32 / 3xTF32 | 4 (x3) | CUTLASS cf32 TensorOp ("80+") is the Ampere path for fp32-class accuracy |
| FP16/BF16 complex | 4 on real tensor cores | Needs a scaling and accumulation policy (fp32 accumulate on this card runs at half rate). Not provided by CUTLASS today |

On this GPU native FP64 is about 1/64 rate, so the integer-tensor-core route is interesting for any FP64 or complex128 workload. NVIDIA's 13.4 notes say Ozaki-II is added "for Ampere and newer", but the blog says nothing about GeForce parts **[verified]**. **First experiment: install CUDA 13.4.x, call `cublasZgemm` and measure with emulation on and off.** If cuBLAS already delivers it on sm_86, we wrap it, not reimplement it.

---

## 6. Memory layout

- **Interleaved (AoS, `float2`)**: matches `cuComplex`, `c10::complex`, cuFFT, cuBLAS. Allows 8-byte (float) or 16-byte (double) vector loads. Mixed real and imaginary ops need shuffles on SIMD.
- **Planar (SoA)**: separate real and imaginary arrays. Lets us use any real-valued kernel or tensor core unchanged, and `torch.compile`'s complex wrapper uses it deliberately **[verified]**. Costs conversions at boundaries, and breaks aliasing semantics (`view_as_real`).
- Proposed rule for brainstorming: *interleaved at API boundaries, planar internally where a kernel chain stays on-device and benefits*. Needs benchmark confirmation on this card.

---

## 7. Framework integration facts that constrain us

- PyTorch autograd returns the **conjugate Wirtinger derivative**; the negative is the steepest descent direction, so existing optimisers work. Optimiser semantics are defined as stepping the optimiser on `view_as_real(param)`. Any custom `autograd.Function` must follow this convention or silently train wrongly **[verified]**.
- `torch.compile` complex wrapper: enabled by `torch._functorch.config.enable_complex_wrapper`, a `ComplexTensor` subclass with planar storage **[verified]**.
- CuPy RawKernel/NVRTC compiles C++17 by default since CuPy 14 and can include libcu++ complex **[secondary]**.
- For Windows, a PyTorch C++/CUDA extension or a plain CMake library plus `nanobind`/`ctypes` are the realistic packaging options **[background]**.

---

## 8. Safety and testing practices

- **Oracle testing**: compare every device function against `mpmath` (arbitrary precision) and report max ULP and relative error per region. No source in my results covered this, so this comes from our own design practice **[inference]**.
- **Special-value matrix**: signed zeros, subnormals, +/-inf, NaN, overflow thresholds, branch-cut neighbourhoods, for every function and dtype.
- **Compute Sanitizer** (memcheck, racecheck for shared memory, initcheck, synccheck) in CI, with `--error-exitcode`; overhead ~30-70% per a 2026 fuzzing paper **[secondary]**. Racecheck covers shared memory only **[verified]**.
- **Determinism**: document which reductions and atomics are non-deterministic; offer a deterministic mode.
- **API safety**: RAII for device memory and streams, every CUDA call checked, shape/stride/dtype validation at the boundary, no hidden synchronisation, explicit alignment contracts, overflow-safe index math (`int64`).
- **Known upstream bug surface** worth regression-testing against: cuBLAS 13.4 grouped-GEMM/split-K wrong results in some configs; cuSOLVER complex symmetric `sytrf` previously treating input as Hermitian **[verified]**.

---

## 9. Toolchain decision (open)

| Option | Toolkit | torch | Pros | Cons |
|---|---|---|---|---|
| T1 | CUDA 12.4-12.9 | keep torch 2.6+cu124 | No torch change; Ampere fully supported | No Ozaki-II/2M emulation (13.4 only); older CCCL |
| T2 | CUDA 13.4.x | upgrade torch to a cu13x build | Newest cuBLAS, CCCL 3.4.3 | Larger change to the Python environment |
| T3 | Both side by side | per-env | Lets us compare emulation and keep torch working | Two toolchains to maintain |

Installing any of these is a setup step I would do only after you approve the design (several GB of downloads).

---

## 10. Candidate shape (preliminary, to be argued in the next step)

A layered package, built bottom-up so each layer is useful on its own:

1. **Core headers (C++/CUDA, header-only)**: robust complex scalar math for f16/bf16/f32/f64, vectorised load/store, elementwise, reductions, scan primitives, error-checked RAII runtime utilities.
2. **Verification harness**: mpmath oracle, ULP reports, special-value matrices, sanitizer CI. Built first, so every later kernel is born tested.
3. **Complex-NN kernel set**: fused activations, whitening batch/layer norm, attention pieces, diagonal-recurrence scan, spectral conv; forward and backward with correct Wirtinger gradients.
4. **Library bridges**: precision-policy wrapper over cuBLAS, cuFFT, CUTLASS (4M/3M/TF32/emulation), with verification mode.
5. **Python/PyTorch bindings** and packaging.

---

## 11. Open questions

1. Which workloads come first (models, domains, sizes, precisions)? This decides which layer gets built first.
2. Primary interface: Python/PyTorch users, C++ users, or both from day one?
3. fp64/complex128 needed, or fp32 and below only? (decides whether emulation matters)
4. Training, inference, or both? (decides how much backward-pass work)
5. Toolchain choice T1/T2/T3 above.
6. Licence and whether this is meant to be published.

---

## 12. Sources

- libcu++ complex: https://nvidia.github.io/cccl/libcudacxx/standard_api/numerics_library/complex.html
- thrust::complex: https://nvidia.github.io/cccl/thrust/api/structthrust_1_1complex.html
- CUTLASS functionality (4.7.0): https://docs.nvidia.com/cutlass/4.7.0/media/docs/cpp/functionality.html
- cuBLAS FP64/ZGEMM emulation blog (2026-11-13): https://developer.nvidia.com/blog/faster-scientific-simulations-with-new-fp64-algorithms-in-nvidia-cublas/
- 2M algorithm (Caday): https://arxiv.org/pdf/2609.05419 ; NVIDIA Research page: https://research.nvidia.com/publication/2026-06_2m-multiplication-algorithm-complex-matrices
- Ozaki-II complex via CRT: https://arxiv.org/html/2512.08321v2
- EmuGEMM (fused 3M, cancellation note): https://arxiv.org/pdf/2606.25453
- CUDA 13.4 Update 1 release notes: https://docs.nvidia.com/cuda/archive/13.4.2/cuda-toolkit-release-notes/index.html
- CUDA Windows installation guide: https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html
- Higham, stability of 3M: https://eprints.maths.manchester.ac.uk/348/
- Complex multiplication with FMA (Jeannerod et al.): https://www.ams.org/journals/mcom/2017-86-304/S0025-5718-2016-03123-3 ; Muller slides: https://perso.ens-lyon.fr/jean-michel.muller/Slides_Complex_Mult_Div_Japan.pdf
- Robust complex division (Baudin, Smith): https://arxiv.org/abs/1210.4539 ; libgcc patch: https://gcc.gnu.org/pipermail/gcc-patches/2021-March/567392.html
- PyTorch complex numbers: https://docs.pytorch.org/docs/main/complex_numbers.html ; torch.compile complex: https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_complex_number_support.html
- Deep Complex Networks: https://arxiv.org/abs/1705.09792
- Complex-valued NN theory and implementation: https://arxiv.org/pdf/2302.08286 ; survey: https://arxiv.org/pdf/2407.19258
- torchcvnn: https://github.com/torchcvnn/torchcvnn ; complextorch native vs Gauss: https://josiahwsmith10.github.io/complextorch/latest/concepts/native-vs-gauss.html
- Waveform generation with complex NNs (native vs block-matrix): https://arxiv.org/html/2603.11589
- LRU (complex diagonal recurrences): https://ar5iv.labs.arxiv.org/html/2303.06349
- TurboFNO: https://arxiv.org/abs/2504.11681
- cuFFTDx examples: https://docs.nvidia.com/cuda/cufftdx/examples.html
- MatX: https://nvidia.github.io/MatX
- CuPy user-defined kernels: https://docs.cupy.dev/en/latest/user_guide/kernel.html
- Compute Sanitizer: https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/
- RTX 3060 specs (third-party): https://hmc-tech.com/gpu/nvidia-geforce-rtx-3060 ; https://sysrqmts.com/gpus/compare/nvidia-geforce-rtx-3060-vs-nvidia-t400

### What I could not verify
- The PyTorch EU 2026 "Complex" slide deck: fetched as a PDF but no text could be extracted.
- Whether cuBLAS 13.4 enables Ozaki-II/2M on a GeForce sm_86 card.
- Triton's complex-type support, `torch.chalf` matmul coverage, complex autocast behaviour.
- Division and special-value behaviour of `cuComplex` and `thrust::complex` (to be settled by our harness).
- Exact MSVC versions for CUDA 13.4 (the release-notes page does not list them).

---

## 13. Addendum: research we can adopt, layer by layer

Added after the scope became "a general package". Almost all published speedups were measured on A100/H100/Blackwell cards. **None of them is a promise for an RTX 3060**; each needs a measurement here. Evidence tags as in the header.

| Layer | Technique | What it buys | Fit | Evidence |
|---|---|---|---|---|
| 1 Scalar math | `functional_algorithms` (P. Peterson): complex acos, asin, sqrt, hypot, log1p etc. designed for accuracy over the whole complex plane, about 3 ULP max vs mpmath; sensitive to denormal/flush-to-zero | Ready-made, validated algorithms and a validation method | Adopt the algorithms and the testing idea; port to CUDA. FTZ matters: GPU code is often built with `-ftz=true` | [secondary] https://pypi.org/project/functional-algorithms/ ; https://awesome.ecosyste.ms/projects/github.com%2Fpearu%2Fcomplex_function_validation |
| 1 | Kahan/FMA complex multiply; Baudin-Smith divide | 2u normwise bound; fewer overflow/underflow failures | Adopt | [secondary] see section 4 |
| 1 | RLIBM: correctly rounded float16/bfloat16 functions via LP-generated polynomials. Warning: computing in float and rounding to bf16 is not always correctly rounded (double rounding) | Per-input correctness for 16-bit types | Study; adopt where cheap | [secondary] https://arxiv.org/pdf/2007.05344 |
| 1 | **Exhaustive testing of 16-bit types**: complex<f16>/complex<bf16> unary functions have only 2^32 inputs, so every input can be checked on the GPU against a float64 (or double-double) device reference, with mpmath on samples | Proof-level coverage for small types | Our idea, to prototype | [inference] |
| 2 Reductions | Compensated sum and dot (Ogita, Rump, Oishi): twice-working-precision results. Dot2 ~11 instructions per element; GPU reductions are memory-bound, so some cost may be hidden | Accuracy of long complex sums and dot products | Offer as a named mode | [secondary] https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf |
| 2 | ExBLAS, OzBLAS, ReproBLAS: bitwise-reproducible, correctly rounded sums. Reported 4x to 8x slower than cuBLAS | Reproducibility | Offer as a "deterministic" mode | [secondary]; no complex-specific work found |
| 3 GEMM | Ootomo-Yokota error-corrected tensor-core GEMM (cuMpSGEMM, built on CUTLASS): FP32-accurate results from FP16/TF32 tensor cores; 51 and 33 TFLOP/s on A100, faster than cuBLAS SGEMM | Could lift complex fp32 GEMM onto tensor cores without losing accuracy | Candidate; complex extension is **not established** in the literature I found, so it would be new work | [secondary] https://arxiv.org/abs/2203.03341 |
| 3 | HCGEMM (Abdelfattah, Tomov, Dongarra, 2019): half-complex GEMM with FP32 accumulate; 1.7x to 7x over split-complex vendor path on V100 | Direct precedent for complex fp16 | Study; adopt the idea | [secondary] https://par.nsf.gov/servlets/purl/10190584 |
| 3 | 2M with Ozaki-II (cuBLAS 13.4.x) | complex128 on integer tensor cores | Wrap, after measuring on sm_86 | [vendor] section 5 |
| 3 FFT | cuFFT baseline; VkFFT (open, CUDA backend, Bluestein/Rader for odd sizes, half precision is storage-only); tcFFT (tensor-core half FFT, research code, 1.1x to 3.2x over cuFFT on old GPUs, 2021); newer "FFTs at target precision using lower-precision FFTs" (arXiv 2603.29129, 2026) | Arbitrary sizes; half-precision speed or accuracy | cuFFT first; others as options after benchmarks. One source says cuFFT wins on batched 1D | [secondary] https://github.com/DTolm/VkFFT ; https://arxiv.org/pdf/2104.11471 |
| 4 Fused | TurboFNO fused FFT-CGEMM-iFFT; cuFFTDx fused FFT-pointwise-iFFT | Fewer launches, less traffic | Later project | [secondary]/[vendor] sections 2 and 3 |

Where we would be doing **new work** (higher risk): error-corrected complex tensor-core GEMM, exhaustive 16-bit complex verification, and complex Ozaki-style schemes (a Dec 2025 paper notes complex Ozaki-II was still open outside NVIDIA's 2M).

## 14. Language and framework options

| Option | Kernel authoring? | Complex support | State | Proposed role |
|---|---|---|---|---|
| CUDA C++ (nvcc, CCCL, CUTLASS, cuFFTDx) | Yes, full control (tensor cores, PTX) | libcu++ / thrust complex, f16 from toolkit 12.2 | Mature | **The only language for correctness-critical kernels** |
| CUDA Python 1.0 (CUDA 13.3): `cuda.core` (runtime, launch, NVRTC), `cuda.compute` (CCCL sort/scan/reduce from Python), `cuda.coop` (block/warp primitives in Numba kernels), `cuda.tile` (cuTile DSL) | Host side yes; Tile DSL complex unknown | Complex in `cuda.compute`/`cuda.tile` not confirmed | New, stable 1.0 | Host/launch layer and JIT of our C++ headers |
| Numba-CUDA | Yes (Python) | Complex scalars in kernels (older doc) | Mature, limited control | User extension kernels only |
| Triton | Yes (Python) | No evidence of complex dtypes | n/a | Skip; planar workaround only |
| CuPy RawKernel / NVRTC | C++ strings | `complex<float>` via headers | Mature | Python glue |
| Julia CUDA.jl | Yes | Native Complex [background] | Mature [background] | Consumer of our C ABI (`ccall`) |
| Rust: NVIDIA CUDA Rust (cuda-oxide experimental alpha, pinned nightly; cutile-rs), cudarc host bindings | Experimental | Unknown | Early | Consumer of our C ABI only |
| Fortran, MATLAB, others | CUDA Fortran exists [background] | n/a | n/a | Consumers of a plain C ABI |

Proposal: one kernel language (CUDA C++) so every kernel passes through one verification harness; a stable `extern "C"` ABI as the common door; Python (nanobind + DLPack, NVRTC JIT) as the first and best wrapper; other languages are thin wrappers later. Sources: https://developer.nvidia.com/blog/cuda-python-1-0-stable-apis-one-foundation-full-platform-access/ ; https://developer.nvidia.com/blog/introducing-cuda-rust-two-tracks-for-writing-gpu-kernels/ ; https://nvidia.github.io/cuda-rust/appendix/ecosystem.html ; https://docs.cupy.dev/en/latest/user_guide/kernel.html

---

## 15. Version policy (checked 2026-11-26)

Rule: **develop on the newest, promise on the widest, and let our own test harness catch regressions.** New toolkits do ship bugs; the 13.5 notes list wrong-result issues in cuBLAS emulation (below).

Versions marked "local" come from `pip index` / `winget show` run on this machine today **[verified]**; "guide" means NVIDIA's CUDA 13.5 install guides (updated Nov 2026) **[verified]**.

| Component | Newest seen | What the wider ecosystem treats as stable | Proposed use |
|---|---|---|---|
| CUDA Toolkit | **13.5** (local winget; CCCL/Thrust/CUB/libcu++ 3.5.0; driver branch R620; no GPU architecture dropped or deprecated in the 13.5 notes) | **13.2**: PyTorch 2.15's stable wheels; 13.4 is only "experimental" there | Primary development: 13.5. Test lanes: 13.5, 13.2, and floor 13.0 |
| CUDA 12.x | 12.9 is the last that can target Pascal/Volta | PyTorch 2.15 dropped 12.x wheels; 2.14 still ships 12.6 | **Open question** (see the chat) |
| GPU floor with CUDA 13 | Turing, sm_75 | Pascal/Volta only via CUDA 12.x or earlier | Build for sm_75, 80, 86, 89, 90, 100, 120 plus PTX (list to re-check against 13.5 `nvcc`) |
| Driver | CUDA 13.x runs on drivers >= 580 | | Yours is 610.60, fine |
| Windows host compiler | Visual Studio 2026 18.x (MSVC 195x) and VS 2022 17.x (193x) both supported; guide lists C++14 default, 17, 20 | VS 2022 (installed here, 17.14 current in winget) | VS 2022 primary; VS 2026 as a later lane |
| Linux host compiler | GCC 6 to 16, Clang 7 to 22; nvcc checks the major version only; Ubuntu 22.04/24.04/26.04, RHEL/Rocky/Alma 8 to 10, Debian 13 (Debian 12 deprecated) | | Lanes: Ubuntu 24.04 (GCC 13/14) and Ubuntu 26.04 (newest GCC) plus one Clang lane |
| C++ standard | nvcc 13.4 docs list up to C++23 **[secondary]**, but the Windows guide stops at C++20; PyTorch 2.13 to 2.15 build as C++20; C++20 needs GCC >= 10 / Clang >= 11 | | **C++20** for host and device code; no C++23 |
| Python | 3.15 (python.org says final Oct 2026 **[secondary]**; not yet installable via winget/uv here); 3.14.10 via winget | 3.14 (supported to 2030); PyTorch 2.15 supports 3.11 to 3.15; 3.10 is end-of-life Oct 2026 | Primary 3.14; floor 3.11; 3.15 as a later lane |
| Build and Python tooling (local) | CMake 4.4.5, Ninja 1.13.2, nanobind 3.1.0, NumPy 2.5.5, mpmath 1.4.1, pytest 9.2.0, hypothesis 6.170, cuda-python 13.5.0, cuda-core 1.3.1, CuPy 14.2.0, JAX 0.12.1, PyTorch 2.15.0 | | Use latest for development; set minimums in the design |
| Rust | 1.100.0 (stable, 2026-11-12) | | Stable only. NVIDIA's cuda-oxide needs a pinned nightly, so it is not used. Rust is a C-ABI consumer |
| Julia | 1.13.4 (winget); CUDA.jl 6.3 seen Aug 2026 | Julia 1.12 had CUDA.jl load problems in 2025 threads | Consumer of the C ABI; pick versions when that wrapper is built |

### Findings that change the design
- **cuBLAS emulation still has known wrong-result bugs** (13.5 notes): Ozaki-II double-complex Level-3 can be wrong for nearly collinear vectors (since 13.4); fixed-point emulation can be wrong with different C/D leading dimensions or split-K (since 13.0 Update 2). This is direct support for "accurate by default, emulation opt-in, verify mode available".
- **cuFFT 13.5 known issue:** passing an input or output pointer as the work area can silently give wrong results. Our FFT wrapper must validate pointer aliasing itself.
- **New intrinsics in 13.5:** `__sin2pif`, `__cos2pif`, `__sincos2pif`. Likely useful for phase and rotation (unit-circle) work. Accuracy to be measured before use.
- **Emulation on GeForce is still unconfirmed:** the notes say "Ampere and newer" and name only the RTX PRO 6000 Blackwell Server Edition among RTX parts.
- **This machine's environment is far behind:** system Python 3.12.10 with torch 2.6.0+cu124, and local `uv` 0.11.22 versus 0.13.10 on winget. Plan: a fresh `uv`-managed virtual environment, so the system Python is untouched.
- Sources: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html ; https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html ; https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html ; https://github.com/pytorch/pytorch/blob/main/RELEASE.md ; https://devguide.python.org/versions/ ; https://blog.rust-lang.org/ ; https://juliagpu.org/post/2026-08-19-cuda_6.3/
