<div align="center">

# `cplx` & `cplx_torch`

**Strict C99 Annex G Complex Math for C++20/CUDA, Fused GPU Kernels, and a Full Complex-Valued PyTorch Stack**

[![C++20 / CUDA 20](https://img.shields.io/badge/C%2B%2B20%20%2F%20CUDA-20-76B900?style=flat-square&logo=nvidia&logoColor=white)](include/cplx/complex.hpp)
[![Python 3.11+ abi3](https://img.shields.io/badge/Python-3.11%2B%20Limited--ABI-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Architectures](https://img.shields.io/badge/CUDA%20Archs-sm__75%E2%80%93sm__120%20%2B%20PTX-0A7EA4?style=flat-square)](CMakeLists.txt)
[![Platforms](https://img.shields.io/badge/Platforms-Windows%20%7C%20Linux%20%7C%20CPU-4C566A?style=flat-square)](docs/setup.md)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue?style=flat-square)](LICENSE)

[Architecture](#architecture) •
[Why `cplx`?](#why-cplx--cplx_torch) •
[Benchmarks](#headline-benchmarks-rtx-3060) •
[Quick Start](#quick-start) •
[Module Map](#module-map) •
[Verification](#verification--honest-limitations) •
[Docs](#documentation)

</div>

---

Complex arithmetic on GPUs is surprisingly fragile: standard CUDA headers silently return `NaN`/`Inf` on representable inputs or omit `fp16`/`bf16` transcendentals, while PyTorch CUDA raises `NotImplementedError` or `RuntimeError` across core complex layers (`BatchNorm2d`, `LayerNorm`, `GroupNorm`, `Softmax`, `MaxPool2d`, `AvgPool2d`, `GELU`, `ComplexHalf` `Linear`, and `SDPA`).

**`Cuda_Complex`** addresses both ends of the stack in one cohesive repository — from bit-accurate scalar C++20/CUDA headers with **`0` Annex G mismatches** (`OBSERVED` on `sm_86`) up to **`pip install`-able PyTorch CUDA & CPU modules** backed by zero-copy DLPack kernels.

---

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Cuda_Complex 3-Layer C++20, CUDA, and PyTorch Architecture" width="100%"/>
</p>

| Layer | Deliverable | Key Design Choices |
|---|---|---|
| **1. `cplx`** | [`include/cplx/*.hpp`](include/cplx/) | Header-only C++20/CUDA; works in pure host C++20 without CUDA headers; rejects `-ffast-math` / `/fp:fast` on host builds; `0` PTXAS register spills across all `38` probed kernels (`sm_86`). |
| **2. `cplx_ops`** | [`src/*.cu`](src/), [`<cplx/c_api.h>`](include/cplx/c_api.h), [`<cplx/ops.hpp>`](include/cplx/ops.hpp) | Compiled C-ABI CUDA shared library (`CPLX_ARCHS=portable` emits `sm_75;80;86;89;90;100;120` SASS + `compute_120` PTX). |
| **3. `cplx_torch`** | [`python/cplx_torch/`](python/cplx_torch/), [`pyproject.toml`](pyproject.toml) | Standard `pip install` package; Python 3.11+ `abi3` DLPack bridge requires **no PyTorch C++ headers** and survives PyTorch/CUDA minor updates; automatic pure-PyTorch CPU fallback. |

---

## Why `cplx` & `cplx_torch`?

### 1. Scalar Accuracy vs Vendor C++ Complex Headers (`sm_86`, CUDA `13.5`)

Measured across `35` functions × `4` dtypes (`f16`, `bf16`, `f32`, `f64`) in [`docs/baseline/scorecard.md`](docs/baseline/scorecard.md) and [`docs/baseline/findings.md`](docs/baseline/findings.md):

| Library | Annex G Special Mismatches | Known Failure Modes (`OBSERVED` on `RTX 3060`) | `f16` / `bf16` Transcendentals |
|---|---|---|---|
| **`cuComplex`** | `656` (`mul`), `640` (`div`), `4` (`abs`) | Naive `ac - bd` & `hypot` overflow/underflow to `NaN`/`Inf` | None |
| **`thrust::complex`** | `656` (`mul`), `640` (`div`), `4` (`abs`), plus `pow`/`log`/`norm` | Missing overflow recovery & subnormal `norm` underflow (`1e7 u`) | None |
| **`cuda::std::complex`** (CCCL 3.5) | `64` (`mul`), `56` (`div`), `833` (`polar`), `117`/`336` (`pow`), `6` (`tan`/`tanh`), `2` (`acosh`) | Up to `1004.44 u` error on `exp(double)`; `div` `Inf` on representable quotients | None |
| **`cplx` (this repo)** | **`0` across all `35` ops × `4` dtypes** | Pure-FP32 `df32` `pow` (`max_err_u <= 1.763 u` across `2B` `f32` samples); opt-in [`<cplx/fast.hpp>`](include/cplx/fast.hpp) for finite-domain speed | **Full (`chalf`, `cbf16`)** |

### 2. Closing PyTorch `2.15.0+cu132` CUDA Complex Gaps

Audited directly on PyTorch `2.15.0+cu132` (`Python 3.12.10`, [`docs/benchmarks.md`](docs/benchmarks.md)):
- **Unsupported in PyTorch CUDA:** `F.max_pool2d`, `F.avg_pool2d`, `F.group_norm`, `F.layer_norm`, `F.softmax`, `F.gelu`, `F.linear` (`complex32`), `F.scaled_dot_product_attention` (`NotImplementedError`), `nn.BatchNorm2d` (cuDNN `RuntimeError`), and `torch.compile` on Windows (`TritonMissing` + TorchInductor warning that complex codegen is unsupported).
- **Competitor correctness bugs caught during parity auditing:** `torchcvnn 0.10.0` (`LayerNorm`/`RMSNorm` reduce across samples instead of features; `MaxPool2d` mis-indexes batch/channel planes), `complexPyTorch 0.4` (double-bias bug in `ComplexLinear`/`ComplexConv2d`; `ComplexAvgPool2d` and `ComplexDropout` crash on GPU), and `complextorch 2.1.1` (`CVSoftMax` splits Re/Im independently). Non-comparable variants are explicitly tagged in [`docs/benchmarks.md`](docs/benchmarks.md).

---

## Headline Benchmarks (`RTX 3060`)

All timings below are `OBSERVED` on `NVIDIA GeForce RTX 3060` 12 GB (`sm_86`), PyTorch `2.15.0+cu132`, `warmup=5`, `reps=20`, `seed=20261127` (or median CUDA event timings for v0.3.0 & WSL2 suites; [`reports/bench/`](reports/bench/)). Full tables with ±95% CIs and parity checks live in [`docs/benchmarks.md`](docs/benchmarks.md) and [`docs/cost_table.md`](docs/cost_table.md).

<p align="center">
  <img src="docs/assets/bench_cvnn_speedups.svg" alt="cplx_torch Speedups Across CVNN and Domain Kernels" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/bench_linear_pareto.svg" alt="ComplexLinear Latency vs Relative L2 Error Pareto Frontier" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/bench_v03_kernels.svg" alt="v0.3.0 New CUDA Kernels Speedups and Honest Crossover" width="100%"/>
</p>

### Selected Wins (`cplx_torch` vs PyTorch Eager & External Complex Libraries)

| Category | Operation (Shape) | `cplx_torch` | Baseline / Competitor | Speedup |
|---|---|---:|---|---:|
| **Activations** | `ModReLU` (`8M` `cfloat` fwd) | `0.426 ms` | `complextorch` `2.287 ms` / PyTorch `2.936 ms` / `torchcvnn` `3.204 ms` | **`5.37x–7.53x`** |
| **Normalization** | `BatchNorm2d` train (`16×64×128×128`, exact `2×2` Trabelsi) | `2.691 ms` | `complextorch` `14.697 ms` / `complexPyTorch` `20.439 ms` / `torchcvnn` `88.064 ms` | **`5.46x–32.72x`** |
| **Normalization** | `LayerNorm` (`64×512×256` fwd) | `0.651 ms` | `complextorch` `7.209 ms` (`max_abs_diff = 1.91e-6`) | **`11.08x`** |
| **Linear** | `ComplexLinear` (`2048×2048`: `3m_f32` / `3m_fp16`) | `8.239 ms` / `2.809 ms` | PyTorch IEEE FP32 `9.768 ms` (`rel_l2`: `1.39e-6` / `5.13e-4`) | **`1.19x` / `3.48x`** |
| **Conv2d** | `ComplexConv2d` (`32×64×64×64, k=3`, `3m_fp16`) | `2.709 ms` | `complextorch.gauss` `6.303 ms` / PyTorch `6.639 ms` (`rel_l2 = 2.93e-4`) | **`2.33x–2.45x`** |
| **Attention** | `complex_attention` `abs_flash_fp16` (`4×8×2048×64`, causal, `O(1)` VRAM) | `7.405 ms` fwd / `38.289 ms` fwd+bwd | Chunked cuBLAS `abs` `47.796 ms` fwd / `131.285 ms` fwd+bwd | **`6.45x` fwd / `3.43x` fwd+bwd** |
| **Attention** | `complex_attention` `real` Flash SDPA (`4×8×2048×64`) | `19.410 ms` | PyTorch eager `33.834 ms` / `complextorch` `41.026 ms` | **`1.74x–2.11x`** |
| **Sequence / SSM** | `diag_scan` & `ComplexLRUBlock` (`32×512×256`) | `0.342 ms` / `4.129 ms` | Eager loop `16.477 ms` / `complextorch.MambaBlock` `86.720 ms` | **`48.14x` / `21.00x`** |
| **Spectral 1D** | `spectral_filter_1d` fused SMEM (`64×64×256` / `512`) | `0.160 ms` / `0.316 ms` | `torch.fft` (`cuFFT` `fft+mul+ifft`) `0.231 ms` / `0.440 ms` | **`1.45x` / `1.39x`** |
| **MRI NUFFT 2D/3D** | `KbNufft2d` `J=6` / `KbNufft3d` interp & spread `J=4` | `2.493 ms` / `0.743 ms` & `1.418 ms` | `torchkbnufft` `11.555–34.157 ms` / eager 3D KB `23.130–26.423 ms` | **`4.64x–13.70x` (2D) / `18.63x–31.13x` (3D)** |
| **Batched Linalg** | `hermitian_eigh[warp]` (`B=4096`, `N=2` / `N=4` / `N=6`) | `0.063` / `0.260` / `0.688 ms` | `torch.linalg.eigh` (cuSOLVER) `0.367` / `0.662` / `0.961 ms` | **`5.79x` / `2.54x` / `1.40x`** |
| **Polar Quant** | `polar_quantize` (`polar8` / `polar16`, `4.19M cfloat`) | `0.182 ms` / `0.188 ms` | Eager PyTorch GPU `10.724 ms` / `4.556 ms` (`4x–8x` memory compression) | **`58.84x` / `24.18x`** |
| **VSA / HDC** | `fhrr_cosine_similarity` (`Q=256, N=4096, D=10k`, `fp32`/`bf16`) | `6.943 ms` / `4.823 ms` | `torchhd` `19.361 ms` (`diff`: `2.01e-7` / `2.66e-4`) | **`2.79x` / `4.01x`** |
| **Domain Kernels** | RF Memory Poly / SAR Backprojection / Quat Mul / Pauli Exp / Poincare Dist | `0.112–0.608 ms` | PyTorch eager baselines (`0.588–16.507 ms`) | **`7.32x–52.38x`** |
| **C++ Scalar** | `cplx::pow(cfloat)` pure-FP32 `df32` (Win / WSL) | `0.3265` / `0.3454 ns/op` | Prior FP64-intermediate `cplx::pow` (`2.3036 ns/op`) | **`6.67x–7.06x` speedup** |

### Honest Trade-Offs & Non-Wins

> [!IMPORTANT]
> Not every path beats PyTorch, `cufinufft`, cuSOLVER, or `cuda::std::complex`. Choose modes accordingly:
> - **Pre-planned `cufinufft 2.5.1` on Linux ([`reports/bench/cufinufft_wsl.json`](reports/bench/cufinufft_wsl.json)):** `2.0x–4.5x` faster than `cplx_ops` on 2D NUFFT and 3D Type-2 forward (`rel_l2_diff <= 8.97e-6` at `J=6`), while `cplx_ops` is **`1.07x–1.18x` faster** on 3D Type-1 adjoint, `3.5x–13.7x` faster than `torchkbnufft`, requires no planning step, and runs with PyTorch autograd on both Windows and Linux.
> - **`hermitian_eigh[warp]` for `N >= 8`:** `0.96x` (`N=8`) vs cuSOLVER `torch.linalg.eigh`; `backend="auto"` therefore routes `1 <= N <= 6` (`1.40x–5.79x`) to the warp kernel and delegates `N > 6` to cuSOLVER.
> - **Default `cplx::pow(cfloat)` (`0.3265–0.3454 ns/op`):** Still `8.68x–9.42x` slower than `cuda::std::pow` (`0.0367–0.0376 ns/op`) due to Annex G corner handling and `47`-bit reduction; use opt-in `cplx::fast::pow` (`0.0192–0.0238 ns/op`, `1.54x–1.96x` faster than `cudastd`) on finite domains.
> - **`score_mode="abs_simt"`:** `~5.6x–5.8x` slower than chunked cuBLAS `abs` (exact FP32 SIMT fallback); use `score_mode="abs_flash_fp16"` (`sm_75+`) or `"abs_flash_bf16"` / `"abs_flash"` (`sm_80+`) for WMMA Tensor Cores + `O(1)` VRAM.
> - **`ComplexSpectralConv2d`:** FP32 (`1.06x`) and `3m_bf16` with FP32 FFT (`0.99x`) are cuFFT-bound; `precision="3m_fp16", fft_fp16=True` recovers `1.19x` on power-of-2 grids.
> - **`vsa.fhrr_multibind`:** `0.93x` (~7% slower than `torch.prod`) at `128×16×10k` on GDDR6 bandwidth-saturated inputs.

---

## Quick Start

### Python (`cplx_torch`) — `pip install`

```bash
# Windows or Linux: builds portable multi-arch cplx_ops + Limited-ABI _cplx_dlpack
pip install --no-build-isolation --no-deps -e .

# Optional: build for a single local SM architecture for faster compilation
CPLX_ARCHS=86 pip install --no-build-isolation --no-deps -e .

# CPU-only install (no CUDA toolkit required; automatic pure-PyTorch fallback)
CPLX_CPU_ONLY=1 pip install --no-build-isolation --no-deps -e .
```

```python
import torch
import cplx_torch as ct

# Inspect active GPU SM capability, Tensor Core support, and loaded native library
print(ct.gpu_info())

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(16, 64, 128, 128, dtype=torch.cfloat, device=device)

bn = ct.ComplexBatchNorm2d(64).to(device)
conv = ct.ComplexConv2d(64, 64, 3, padding=1, precision="3m_fp16").to(device)
y = ct.cardioid(conv(bn(x)))

# O(1)-VRAM FP16 WMMA Flash Modulus Attention (fwd + tiled bwd; auto fallback on CPU)
q = k = v = torch.randn(4, 8, 512, 64, dtype=torch.cfloat, device=device, requires_grad=True)
attn_out = ct.complex_attention(q, k, v, score_mode="abs_flash_fp16", causal=True)

# End-to-end runnable GPU examples live in examples/:
#   examples/01_mri_kspace_recon.py       (2D & 3D NUFFT CG MRI reconstruction)
#   examples/02_complex_transformer_lru.py (LRU + SpectralFilter1d + abs_flash_fp16 + ComplexAdamW)
#   examples/03_speech_deep_filter.py     (STFT speech denoising + SI-SDR loss)
#   examples/04_magnet_directed_gnn.py    (Directed graph classification via MagNetConv)
```

### C++20 / CUDA (`cplx` & `cplx_ops`)

```cpp
#include <cplx/complex.hpp>
#include <cplx/fast.hpp>     // optional: finite-domain accelerated f32 math
#include <cplx/algebras.hpp> // optional: split_complex, dual_complex, quaternion, dual_quaternion
#include <cplx/geometry.hpp> // optional: Mobius, Poincare disk, CP^1 Fubini-Study, Bloch sphere
#include <cplx/interop.hpp>  // optional: cuComplex / cuda::std::complex / thrust / std::complex

__global__ void example(const cplx::cfloat* in, cplx::cfloat* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        cplx::cfloat z = in[i];
        out[i] = cplx::sin(z) + cplx::pow(z, 2.5f);
    }
}
```

```cmake
# Installed package (after `cmake --install`) or in-tree `add_subdirectory(Cuda_Complex)`
find_package(cplx CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE cplx::cplx cplx::ops) # omit cplx::ops for header-only
```

```bash
# Pure host C++20 without any CUDA toolkit installed
g++ -std=c++20 -O2 -Iinclude my_app.cpp -o my_app
```

---

## Module Map

| Area | C++ Headers (`include/cplx/`) | Python Modules (`cplx_torch.*`) |
|---|---|---|
| **Core Math & Types** | `complex.hpp`, `type.hpp`, `arith.hpp`, `parts.hpp`, `classify.hpp`, `expfam.hpp`, `trig.hpp`, `fast.hpp`, `interop.hpp` | `device` (`gpu_info`, SM guards), `_loader`, `_cpu_fallback`, `_custom_ops` (`torch.library.custom_op`), `cupy_api` (zero-copy CuPy DLPack) |
| **CVNN Core** | `c_api.h`, `ops.hpp`, `tensor.hpp`, `runtime.hpp`, `linalg.hpp` | `functional`, `nn` (`ComplexLinear`, `ComplexConv{1,2}d`, `ComplexBatchNorm{1,2}d`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `ModMaxPool2d`, `ComplexLRUBlock`, `ComplexTransformerBlock`), `init`, `optim` (`ComplexAdamW`), `losses`, `quant` (`polar_quantize`, `ComplexPolarQuantLinear`) |
| **Spectral & Attention** | `ops_wave_vsa_geom.cu` (`spectral_{gather,scatter}_2d`, `attn_abs_{fwd_lse,bwd}` FP16/BF16/TF32 WMMA) | `spectral` (`ComplexSpectralConv{1,2}d`, `spectral_filter_1d`, `ComplexSpectralFilter1d`, `ComplexAttention`, `complex_attention`) |
| **Wave Optics & VSA** | `ops_wave_vsa_geom.cu` (`cis`, `angular_spectrum`, `greens_3d`, `fhrr_*`) | `wave` (ASM propagation, Helmholtz Green's 3D), `vsa` (FHRR & HRR hypervectors) |
| **Geometry & Linalg** | `algebras.hpp`, `geometry.hpp`, `ops_domains_ext.cu` (`hermitian_eigh`) | `geometry` (Mobius, Cayley, Poincare disk, CP^1/CP^n Fubini-Study, Quaternions, Split/Dual Complex), `gnn` (`MagNetConv`), `linalg` (`hermitian_eigh`, `unitary_polar_project`) |
| **Scientific & Signal** | `ops_domains_ext.cu` (`nufft{2,3}d_*`, `sar_bp_2d`, `hermitian_gram_solve`, `rf_memory_poly`, `quantum_*`, `deep_filter_2d`) | `mri` (`KbNufft2d`, `KbNufft3d`, SENSE), `radar` (SAR backprojection, Capon MVDR, MUSIC), `comms` (MIMO MMSE, RF memory polynomial), `quantum` (statevector gates, Pauli exp), `audio` (Deep Filtering, cIRM, STFT) |

---

## Verification & Honest Limitations

All evidence claims and exact artifacts are tracked in [`docs/CLAIMS.md`](docs/CLAIMS.md) and [`docs/done-checklist.md`](docs/done-checklist.md):

- **Verified (`IMPLEMENTED` / `OBSERVED` on `RTX 3060`, CUDA `13.5`):**
  - **C++/CUDA CI (`25/25` CTest per lane):** `cuda13.5-win` (MSVC 2022), `cuda13.5-wsl-gcc` (GCC 13), `cuda13.5-wsl-clang` (Clang 18), `cuda13.5-wsl-multiarch` (`sm_75;80;86;89;90;100;120`, `43/43` build steps), and external CMake `find_package(cplx CONFIG REQUIRED)` round-trip ([`scripts/verify_cmake_install.sh`](scripts/verify_cmake_install.sh) -> `CONSUMER_FIND_PACKAGE_OK`).
  - **Host-only C++20 (`4,806` assertions × 3 compilers):** MSVC `/W4 /WX`, GCC & Clang `-Wall -Wextra -Werror`, with compile-time `-ffast-math` / `/fp:fast` rejection.
  - **Runtime `linalg.hpp` & safety guard zones:** `test_linalg` (`153/153` assertions with real `cublas64_13.dll` + `cufft64_12.dll` + aliasing rejection) and `test_guard_zones` (`35,736/35,736` device `0xDEADBEEF` canary & 4-stream concurrency assertions).
  - **Python, `opcheck`, `cufinufft`, examples & verification harness:** `pytest tests/python -v` (**`90 passed`** on installed portable `cp311-abi3` wheel, covering CUDA + CPU fallback including exact `split_gelu` parity + FP64 `complex128` norms + FP16/BF16/TF32 WMMA `abs_flash` fwd+bwd + `torch.library.opcheck` + 3D NUFFT + `hermitian_eigh` + polar quantization + fused 1D spectral filter + `cupy_api` + 4-stream isolation), Linux portable `libcplx_ops.so` + `_cplx_dlpack.abi3.so` build (`rc=0`), WSL2 `cufinufft 2.5.1` head-to-head benchmark ([`reports/bench/cufinufft_wsl.json`](reports/bench/cufinufft_wsl.json)), fresh 35-op `reports/smoke_current.json` (`0` special mismatches, `1,399/1,400` ceilings; `polar/f64/bits_uniform` subnormal radius documented in [`docs/known_deviations.md`](docs/known_deviations.md)), all 4 runnable GPU examples in [`examples/`](examples/), Windows harness **`126 passed`**, WSL2 harness **`7 passed`**, docs audit **`7 passed`**.
- **Explicitly `UNAUDITED` / Environment-Blocked:**
  - **CUDA Compute Sanitizer (`memcheck`/`initcheck`/`synccheck`/`racecheck`):** Aborts on this Windows WDDM host & WSL2 without Administrator `EnableDebuggerInterface.bat` (tracked honestly as `UNAUDITED` in [`docs/CLAIMS.md`](docs/CLAIMS.md)).
  - **Non-`sm_86` physical GPUs & older CUDA toolkits:** `sm_75, 80, 89, 90, 100, 120` + `compute_120` PTX are compile/link-verified only; CUDA `12.9`/`13.0`/`13.2` lanes were not executed locally.

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/api.md`](docs/api.md) | Complete C++ (`<cplx/*>`) and Python (`cplx_torch.*`) API reference |
| [`docs/benchmarks.md`](docs/benchmarks.md) | RTX 3060 PyTorch `2.15.0+cu132`, competitor audit, speedups, and non-wins |
| [`docs/CLAIMS.md`](docs/CLAIMS.md) | Claim ledger (`IMPLEMENTED` / `OBSERVED` / `REFUTED` / `UNAUDITED`) |
| [`docs/setup.md`](docs/setup.md) | Windows, Linux/WSL2 CUDA `13.5`, `pip install`, portable multi-arch, and CPU-only setup |
| [`docs/how-to-verify.md`](docs/how-to-verify.md) | Exact CTest, host C++20, `pytest`, benchmark, harness, and sanitizer commands |
| [`docs/numerics.md`](docs/numerics.md) | Widening promotion, round-to-odd, pure-FP32 `df32` `pow`, Baudin-Smith/Kahan/Hull math |
| [`docs/cost_table.md`](docs/cost_table.md) | Scalar C++ micro-benchmark table ([`reports/bench/baseline.json`](reports/bench/baseline.json)) |
| [`docs/resources.md`](docs/resources.md) | PTXAS register & spill table (`0` spills across all `38` kernels on `sm_86`) |
| [`docs/accuracy/final_full.md`](docs/accuracy/final_full.md) | Full sampled scalar accuracy report (`200k` `f16/bf16/f64`, `100M` `f32` per region) |
| [`docs/done-checklist.md`](docs/done-checklist.md) | Verified deliverables and remaining environment-blocked items |

---

## License

Licensed under the [GNU General Public License v3.0](LICENSE).
