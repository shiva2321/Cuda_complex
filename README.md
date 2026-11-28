<div align="center">

<h1>Cuda_Complex</h1>

<p><strong>Strict C99 Annex G Complex Math for C++20/CUDA, Fused Multi-Arch GPU Kernels, and a Complete Complex-Valued PyTorch &amp; CuPy Stack</strong></p>

<p>
  <img src="https://img.shields.io/badge/C%2B%2B20%20%2F%20CUDA-20-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="" height="20" />
  <img src="https://img.shields.io/badge/Python-3.11%2B%20cp311--abi3-3776AB?style=flat-square&logo=python&logoColor=white" alt="" height="20" />
  <img src="https://img.shields.io/badge/CUDA%20Archs-sm__75%E2%80%93sm__120%20%2B%20PTX-0A7EA4?style=flat-square" alt="" height="20" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20%7C%20Linux%20%7C%20CPU-4C566A?style=flat-square" alt="" height="20" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square" alt="" height="20" />
</p>

<p>
  <a href="#quick-start">Quick Start</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#why-this-stack">Why This Stack</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#runnable-examples">Examples</a> ·
  <a href="#module-map">Module Map</a> ·
  <a href="#verification">Verification</a> ·
  <a href="#documentation">Docs</a>
</p>

</div>

---

Standard CUDA complex headers (`cuComplex`, `thrust::complex`, `cuda::std::complex`) fail Annex G corner cases and omit half-precision transcendentals, while stock PyTorch CUDA raises `NotImplementedError` or `RuntimeError` across core complex neural layers (norms, pooling, softmax, GELU, half-precision linear, and SDPA).

**Cuda_Complex** unifies both layers in one repository: header-only C++20/CUDA math (`cplx`), a portable C-ABI CUDA kernel library (`cplx_ops`), and a `pip install`-able PyTorch/CuPy package (`cplx_torch`) backed by a zero-copy `cp311-abi3` DLPack bridge with full CPU parity.

| Pillar | What You Get | Measured Evidence (`RTX 3060`, `sm_86`) |
|---|---|---|
| **Scalar C++20 / CUDA (`cplx`)** | `35` ops × `f16`/`bf16`/`f32`/`f64`, pure-FP32 `df32` `pow`, opt-in `<cplx/fast.hpp>`, pure host C++20 | **`0` Annex G special mismatches** across all `35 × 4` pairs; **`0` PTXAS spills** (`38` kernels); `pow` `<= 1.07 u` |
| **PyTorch CVNNs (`cplx_torch`)** | Activations, Trabelsi `2×2` norms, 3M + **Ozaki-II INT8-TC FP64** Linear, WMMA `abs_flash`, **decoupled look-back `diag_scan`**, `polar_quantize` | **`4.20x`** FP64 `complex128` Linear (`rel_l2 = 2.17e-15`), **`2.3x–58.8x`** across CVNN ops (`OBSERVED`) |
| **Scientific & Signal Domains** | **ES bin-sorted SMEM** + KB 2D/3D NUFFT, **Brent–Luk warp `eigh`** (`N<=8`), SAR, MIMO, RF DPD, Quantum, VSA, Audio, `MagNetConv` | **`2.47x` vs `cufinufft 2.5.1`** (3D adjoint), **`3.02x–5.15x`** vs cuSOLVER `eigh`, **`3.5x–52.4x`** vs eager/`torchkbnufft` |
| **Zero-Lock-In Packaging** | Prebuilt `cp311-abi3` Win/Linux CUDA & CPU wheels (GitHub Releases), `find_package(cplx)`, vcpkg/Conan/conda recipes | **`119/119`** Python tests (CUDA + CPU + `opcheck`), `25/25` CTest × 3 toolchains, `find_package` pass |

---

## Quick Start

### 1. Install (`cplx_torch` — Python 3.11+)

Prebuilt portable multi-arch wheels (`sm_75..sm_120` + `compute_120` PTX) and CPU-only wheels are published on [GitHub Releases (`v0.4.0`)](https://github.com/shiva2321/Cuda_complex/releases/tag/v0.4.0):

```bash
# Prebuilt Windows CUDA wheel (Python 3.11–3.14, sm_75..sm_120 + PTX)
pip install https://github.com/shiva2321/Cuda_complex/releases/download/v0.4.0/cplx_torch-0.4.0-cp311-abi3-win_amd64.whl

# Prebuilt Linux x86_64 CUDA wheel (Python 3.11–3.14, sm_75..sm_120 + PTX)
pip install https://github.com/shiva2321/Cuda_complex/releases/download/v0.4.0/cplx_torch-0.4.0-cp311-abi3-linux_x86_64.whl

# Prebuilt pure-Python CPU wheel (no CUDA toolkit required; full CPU parity fallback)
pip install https://github.com/shiva2321/Cuda_complex/releases/download/v0.4.0/cplx_torch-0.4.0-py3-none-any.whl

# Or build directly from source (editable / custom SM architecture)
pip install --no-build-isolation --no-deps -e .
CPLX_ARCHS=86 pip install --no-build-isolation --no-deps -e .
```

C++ ecosystem packaging recipes are also provided in [`packaging/`](packaging/): CMake `find_package(cplx CONFIG REQUIRED)`, vcpkg overlay port (`packaging/vcpkg/ports/cplx/`), Conan 2 (`packaging/conan/conanfile.py`), and conda-forge (`packaging/conda/meta.yaml`). Automated PyPI Trusted Publishing is configured in [`.github/workflows/wheels.yml`](.github/workflows/wheels.yml).

### 2. PyTorch Complex CVNN & `O(1)`-VRAM Flash Modulus Attention

```python
import torch
import cplx_torch as ct

print(ct.gpu_info())  # active SM capability, Tensor Core support, and loaded native binary

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(16, 64, 128, 128, dtype=torch.cfloat, device=device)

bn = ct.ComplexBatchNorm2d(64).to(device)                          # exact 2x2 Trabelsi whitening
conv = ct.ComplexConv2d(64, 64, 3, padding=1, precision="3m_fp16").to(device)
y = ct.cardioid(conv(bn(x)))

# O(1)-VRAM FP16 WMMA Flash Modulus Attention (forward + tiled backward; CPU fallback automatic)
q = k = v = torch.randn(4, 8, 512, 64, dtype=torch.cfloat, device=device, requires_grad=True)
attn_out = ct.complex_attention(q, k, v, score_mode="abs_flash_fp16", causal=True)
```

### 3. Zero-Copy CuPy Interop (`cupy_api`)

```python
import cupy as cp
from cplx_torch import cupy_api as cpa

z = (cp.random.randn(4096, 1024) + 1j * cp.random.randn(4096, 1024)).astype(cp.complex64)
y = cpa.cardioid(z)                         # runs cplx_ops directly via DLPack (zero copy)
w, v = cpa.hermitian_eigh(A_small_batch)    # warp-parallel batched 2x2..6x6 Hermitian eigensolver
```

### 4. C++20 / CUDA (`cplx` & `cplx_ops`)

```cpp
#include <cplx/complex.hpp>
#include <cplx/fast.hpp>      // optional: finite-domain accelerated f32 transcendentals
#include <cplx/algebras.hpp>  // optional: quaternion, dual_quaternion, split/dual complex
#include <cplx/geometry.hpp>  // optional: Mobius, Poincare disk, CP^1 Fubini-Study, Bloch sphere
#include <cplx/interop.hpp>   // optional: cuComplex / cuda::std::complex / thrust / std::complex

__global__ void kernel(const cplx::cfloat* in, cplx::cfloat* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = cplx::sin(in[i]) + cplx::pow(in[i], 2.5f);
}
```

```cmake
# Installed via `cmake --install` or added with `add_subdirectory(Cuda_Complex)`
find_package(cplx CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE cplx::cplx cplx::ops) # omit cplx::ops for header-only
```

```bash
# Pure host C++20 without any CUDA toolkit installed
g++ -std=c++20 -O2 -Iinclude my_app.cpp -o my_app
```

---

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Cuda_Complex 3-Layer C++20, CUDA, and PyTorch Architecture" width="100%"/>
</p>

| Layer | Location | Key Design Properties |
|---|---|---|
| **1. `cplx`** | [`include/cplx/*.hpp`](include/cplx/) | Header-only C++20/CUDA; builds in pure host C++20 without CUDA headers; rejects `-ffast-math` / `/fp:fast`; `0` PTXAS register spills across all `38` probed kernels (`sm_86`). |
| **2. `cplx_ops`** | [`src/*.cu`](src/), [`c_api.h`](include/cplx/c_api.h), [`ops.hpp`](include/cplx/ops.hpp) | Stable C-ABI shared CUDA library (`CPLX_ARCHS=portable` emits `sm_75;80;86;89;90;100;120` SASS + `compute_120` PTX); exported as CMake target `cplx::ops`. |
| **3. `cplx_torch`** | [`python/cplx_torch/`](python/cplx_torch/), [`pyproject.toml`](pyproject.toml) | Zero-copy `cp311-abi3` DLPack C extension requiring **no PyTorch C++ headers**; registered `torch.library.custom_op` ops (`opcheck`-verified); pure-PyTorch CPU fallback with FP64 `complex128` norm parity. |

---

## Why This Stack

### 1. Scalar Accuracy vs Vendor C++ Complex Libraries (`sm_86`, CUDA `13.5`)

Measured across `35` functions × `4` dtypes (`f16`, `bf16`, `f32`, `f64`) in [`docs/baseline/scorecard.md`](docs/baseline/scorecard.md) and [`docs/baseline/findings.md`](docs/baseline/findings.md):

| Library | Annex G Special Mismatches | Observed Failure Modes (`RTX 3060`) | `f16` / `bf16` Transcendentals |
|---|---|---|---|
| **`cuComplex`** | `656` (`mul`), `640` (`div`), `4` (`abs`) | Naive `ac - bd` & `hypot` overflow/underflow to `NaN`/`Inf` | None |
| **`thrust::complex`** | `656` (`mul`), `640` (`div`), `4` (`abs`), plus `pow`/`log`/`norm` | Missing overflow recovery & subnormal `norm` underflow (`1e7 u`) | None |
| **`cuda::std::complex`** (CCCL 3.5) | `64` (`mul`), `56` (`div`), `833` (`polar`), `117`/`336` (`pow`), `6` (`tan`/`tanh`), `2` (`acosh`) | Up to `1004.44 u` error on `exp(double)`; `div` `Inf` on representable quotients | None |
| **`cplx` (this repo)** | **`0` across all `35` ops × `4` dtypes** | Pure-FP32 `df32` `pow` (`max_err_u <= 1.763 u` over `2B` `f32` samples); opt-in [`<cplx/fast.hpp>`](include/cplx/fast.hpp) | **Full (`chalf`, `cbf16`)** |

### 2. Closing Stock PyTorch `2.15.0+cu132` CUDA Complex Gaps

Audited directly on PyTorch `2.15.0+cu132` (`Python 3.12.10`, [`reports/bench/competitor_comparison.json`](reports/bench/competitor_comparison.json)):

- **Missing in stock PyTorch CUDA:** `F.max_pool2d`, `F.avg_pool2d`, `F.group_norm`, `F.layer_norm`, `F.softmax`, `F.gelu`, `F.linear` (`complex32`), `F.scaled_dot_product_attention` (`NotImplementedError`), `nn.BatchNorm2d` (cuDNN `RuntimeError`), and `torch.compile` on Windows (`TritonMissing` + TorchInductor warning that complex codegen is unsupported).
- **Competitor correctness bugs isolated during parity checks:** `torchcvnn 0.10.0` (`LayerNorm`/`RMSNorm` reduce across samples instead of feature axes; `MaxPool2d` mis-indexes batch/channel planes), `complexPyTorch 0.4` (double-bias bug in `ComplexLinear`/`ComplexConv2d`; `ComplexAvgPool2d` and `ComplexDropout` crash on GPU), and `complextorch 2.1.1` (`CVSoftMax` applies independent Re/Im softmax). Non-comparable variants are explicitly tagged in [`docs/benchmarks.md`](docs/benchmarks.md).

---

## Benchmarks

All measurements below are `OBSERVED` on an `NVIDIA GeForce RTX 3060` 12 GB (`sm_86`) with PyTorch `2.15.0+cu132`, `warmup=5`, `reps=20`, `seed=20261127` (or median CUDA event timings for the v0.3.0 & WSL2 suites).

<p align="center">
  <img src="docs/assets/bench_v04_upgrades.svg" alt="v0.4.0 Algorithmic Upgrades: Ozaki-II FP64, ES SMEM NUFFT, and Brent-Luk Warp eigh" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/bench_cvnn_speedups.svg" alt="cplx_torch Speedups Across CVNN and Domain Kernels" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/bench_linear_pareto.svg" alt="ComplexLinear Latency vs Relative L2 Error Pareto Frontier" width="100%"/>
</p>

### Selected Highlights (`cplx_torch` vs PyTorch Eager & External Complex Libraries)

| Category | Operation (Shape) | `cplx_torch` | Baseline / Competitor | Speedup |
|---|---|---:|---|---:|
| **FP64 Tensor Cores** | `ComplexLinear` (`2048²`, `ozaki_fp64`, `complex128`) | `91.066 ms` | PyTorch/cuBLAS `complex128` `382.861 ms` (`rel_l2 = 2.17e-15`) | **`4.20x`** |
| **Activations** | `ModReLU` (`8M` `cfloat` fwd) | `0.426 ms` | `complextorch` `2.287 ms` / PyTorch `2.936 ms` / `torchcvnn` `3.204 ms` | **`5.37x–7.53x`** |
| **Normalization** | `BatchNorm2d` train (`16×64×128²`, exact `2×2`) | `2.691 ms` | `complextorch` `14.697 ms` / `complexPyTorch` `20.439 ms` / `torchcvnn` `88.064 ms` | **`5.46x–32.72x`** |
| **Normalization** | `LayerNorm` (`64×512×256` fwd) | `0.651 ms` | `complextorch` `7.209 ms` (`max_abs_diff = 1.91e-6`) | **`11.08x`** |
| **Linear & Conv2d** | `ComplexLinear` (`2048²`: `3m_f32` / `3m_fp16`) | `8.239` / `2.809 ms` | PyTorch IEEE FP32 `9.768 ms` (`rel_l2`: `1.39e-6` / `5.13e-4`) | **`1.19x` / `3.48x`** |
| **Attention** | `abs_flash_fp16` (`4×8×2048×64`, causal, `O(1)` VRAM) | `7.405` / `38.289 ms` | Chunked cuBLAS `abs` `47.796` fwd / `131.285 ms` fwd+bwd | **`6.45x` fwd / `3.43x` fwd+bwd** |
| **Sequence / SSM** | `diag_scan` & `ComplexLRUBlock` (`32×512×256`) | `0.342` / `4.129 ms` | Eager loop `16.477 ms` / `complextorch.MambaBlock` `86.720 ms` | **`48.14x` / `21.00x`** |
| **MRI NUFFT 2D/3D** | `EsNufft2d` `J=6` / `EsNufft3dAdjoint` `J=6` (WSL2) | `0.964` / `2.751 ms` | v0.3 `KbNufft` `2.484` / `6.335 ms`; `cufinufft 2.5.1` 3D adj `6.788 ms` | **`2.58x` vs KB / `2.47x` vs `cufinufft`** |
| **Batched Linalg** | `hermitian_eigh[brent_luk]` (`B=4096`, `N=2 / 4 / 6 / 8`) | `0.069 / 0.144 / 0.269 / 0.417 ms` | `torch.linalg.eigh` (cuSOLVER) `0.353 / 0.599 / 0.933 / 1.258 ms` | **`5.15x / 4.15x / 3.46x / 3.02x`** |
| **Quant & Spectral** | `polar_quantize` (`polar8`) / `spectral_filter_1d` (`L=256`) | `0.182` / `0.160 ms` | Eager GPU `10.724 ms` / `torch.fft` (`cuFFT`) `0.231 ms` | **`58.84x` / `1.45x`** |
| **Domain & Scalar** | RF Memory Poly / SAR BP / `cplx::pow(cfloat)` `df32` | `0.112` / `0.582 ms` / `0.306 ns` | Eager GPU `5.859` / `16.507 ms` / prior FP64-path `pow` `2.304 ns` | **`52.38x` / `28.35x` / `7.54x`** |

Every chart is auto-generated from [`reports/bench/`](reports/bench/) via [`scripts/gen_charts.py`](scripts/gen_charts.py); full ±95% CIs and parity checks live in [`docs/benchmarks.md`](docs/benchmarks.md) and [`docs/cost_table.md`](docs/cost_table.md).

<details>
<summary><strong>Expand v0.3.0 Kernel Speedup & Honest Crossover Chart (<code>bench_v03_kernels.svg</code>)</strong></summary>

<p align="center">
  <img src="docs/assets/bench_v03_kernels.svg" alt="v0.3.0 CUDA Kernels Speedups and Honest Crossover" width="100%"/>
</p>

</details>

> [!IMPORTANT]
> **Honest Trade-Offs & Non-Wins** — Not every path beats PyTorch, `cufinufft`, cuSOLVER, or `cuda::std::complex`:
> - **Pre-planned `cufinufft 2.5.1` on Linux ([`reports/bench/cufinufft_wsl.json`](reports/bench/cufinufft_wsl.json)):** With v0.4.0 bin-sorted SMEM `EsNufft`, `cplx_ops` is **`1.58x–2.47x` faster** than `cufinufft 2.5.1` on 3D Type-1 adjoint and within `7%–17%` on 2D adjoint (`rel_l2 <= 1.31e-5` at `J=6`), while pre-planned `cufinufft` remains `1.40x–1.77x` faster on 2D/3D Type-2 forward due to its fused in-place cuFFT plan vs our CuPy `fftshift/ifftshift` wrapper.
> - **`hermitian_eigh[warp]` for `N > 8`:** v0.4.0 Brent–Luk round-robin warp Jacobi now wins **`3.02x–5.15x`** across `2 <= N <= 8` (`backend="auto"` routes `1 <= N <= 8` to the warp kernel and delegates `N > 8` to cuSOLVER `torch.linalg.eigh`).
> - **Ozaki-II INT8-TC FP64 (`precision="ozaki_fp64"`):** Breaks even around `512×512` (`1.12x`) and reaches `4.20x` at `2048×2048` on consumer GPUs (`1:64` FP64:FP32 ratio); on tiny matrices or H100/B200 with high-rate hardware FP64 Tensor Cores, standard `precision="native"` is preferred.
> - **Default `cplx::pow(cfloat)` (`0.3055–0.3193 ns/elem` WSL):** Still `~7.6x` slower than `cuda::std::pow` (`0.0419 ns/elem`, which fails `117`/`336` Annex G checks) due to Annex G corner handling and compensated `df32` reduction; use opt-in `cplx::fast::pow` (`0.0192–0.0238 ns/elem`) on finite domains.
> - **`score_mode="abs_simt"`:** `~5.6x–5.8x` slower than chunked cuBLAS `abs` (exact FP32 SIMT fallback); prefer `"abs_flash_fp16"` (`sm_75+`) or `"abs_flash_bf16"` / `"abs_flash"` (`sm_80+`).
> - **`ComplexSpectralConv2d` & `vsa.fhrr_multibind`:** FP32 (`1.06x`) and `3m_bf16` with FP32 FFT (`0.99x`) are cuFFT-bound (`3m_fp16` + `fft_fp16=True` recovers `1.19x`); `fhrr_multibind` is `0.93x` vs `torch.prod` at `128×16×10k` on GDDR6 bandwidth-saturated tensors.

---

## Runnable Examples

All 4 self-contained scripts in [`examples/`](examples/) run end-to-end on CUDA (`RTX 3060`) or CPU fallback:

| Example | What It Demonstrates | Command |
|---|---|---|
| [`01_mri_kspace_recon.py`](examples/01_mri_kspace_recon.py) | 2D golden-angle radial & 3D stack-of-stars MRI Conjugate Gradient reconstruction via `KbNufft2d` / `KbNufft3d` | `python examples/01_mri_kspace_recon.py` |
| [`02_complex_transformer_lru.py`](examples/02_complex_transformer_lru.py) | Hybrid sequence model combining `ComplexLRUBlock`, `ComplexSpectralFilter1d`, `abs_flash_fp16` Transformer, and `ComplexAdamW` | `python examples/02_complex_transformer_lru.py` |
| [`03_speech_deep_filter.py`](examples/03_speech_deep_filter.py) | STFT complex speech denoising with `ComplexDeepFilter`, `ComplexConv2d`, `si_sdr_loss`, and `multi_resolution_stft_loss` | `python examples/03_speech_deep_filter.py` |
| [`04_magnet_directed_gnn.py`](examples/04_magnet_directed_gnn.py) | Directed-graph node classification using the Hermitian `magnetic_laplacian` and `MagNetConv` | `python examples/04_magnet_directed_gnn.py` |

---

## Module Map

| Area | C++ Headers (`include/cplx/`) | Python Modules (`cplx_torch.*`) |
|---|---|---|
| **Core Math & Runtime** | `complex.hpp`, `type.hpp`, `arith.hpp`, `parts.hpp`, `classify.hpp`, `expfam.hpp`, `trig.hpp`, `fast.hpp`, `interop.hpp` | `device` (`gpu_info`, SM guards), `_loader`, `_cpu_fallback`, `_custom_ops` (`torch.library.custom_op`), `cupy_api` |
| **CVNN Layers** | `c_api.h`, `ops.hpp`, `tensor.hpp`, `runtime.hpp`, `linalg.hpp` | `functional`, `nn` (`ComplexLinear`, `ComplexConv{1,2}d`, `ComplexBatchNorm{1,2}d`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `ModMaxPool2d`, `ComplexLRUBlock`, `ComplexTransformerBlock`), `init`, `optim` (`ComplexAdamW`), `losses`, `quant` (`polar_quantize`, `ComplexPolarQuantLinear`) |
| **Spectral & Attention** | `ops_wave_vsa_geom.cu` (`spectral_{gather,scatter}_2d`, `attn_abs_{fwd_lse,bwd}` FP16/BF16/TF32 WMMA) | `spectral` (`ComplexSpectralConv{1,2}d`, `spectral_filter_1d`, `ComplexSpectralFilter1d`, `ComplexAttention`, `complex_attention`) |
| **Wave Optics & VSA** | `ops_wave_vsa_geom.cu` (`cis`, `angular_spectrum`, `greens_3d`, `fhrr_*`) | `wave` (ASM propagation, Helmholtz Green's 3D), `vsa` (FHRR & HRR hypervectors) |
| **Geometry & Linalg** | `algebras.hpp`, `geometry.hpp`, `ops_domains_ext.cu` (`hermitian_eigh`) | `geometry` (Mobius, Cayley, Poincare disk, `CP^1`/`CP^n` Fubini-Study, Quaternions, Split/Dual Complex), `gnn` (`MagNetConv`), `linalg` (`hermitian_eigh`, `unitary_polar_project`) |
| **Scientific & Signal** | `ops_domains_ext.cu` (`nufft{2,3}d_*`, `sar_bp_2d`, `hermitian_gram_solve`, `rf_memory_poly`, `quantum_*`, `deep_filter_2d`) | `mri` (`KbNufft2d`, `KbNufft3d`, SENSE), `radar` (SAR backprojection, Capon MVDR, MUSIC), `comms` (MIMO MMSE, RF DPD), `quantum` (statevector gates, Pauli exp), `audio` (Deep Filtering, cIRM, STFT) |

---

## Verification

All claims, controls, and artifact paths are tracked in [`docs/CLAIMS.md`](docs/CLAIMS.md) and [`docs/done-checklist.md`](docs/done-checklist.md):

| Suite / Area | Level | Measured Result (`RTX 3060`, CUDA `13.5`) |
|---|---|---|
| **C++/CUDA CTest (`3` toolchains + multi-arch)** | `IMPLEMENTED` | **`25/25`** on `cuda13.5-win` (MSVC 2022), `cuda13.5-wsl-gcc` (GCC 13), `cuda13.5-wsl-clang` (Clang 18); `43/43` Ninja steps on `sm_75..120`; external `find_package(cplx)` -> `CONSUMER_FIND_PACKAGE_OK` ([`verify_cmake_install.sh`](scripts/verify_cmake_install.sh)). |
| **Pure Host C++20 & Fast-Math Guard** | `IMPLEMENTED` | **`4,806` assertions × 3 compilers** (MSVC `/W4 /WX`, GCC & Clang `-Wall -Wextra -Werror`); `-ffast-math` / `/fp:fast` cleanly rejected at compile time. |
| **Dynamic `linalg.hpp` & Canary Guard Zones** | `IMPLEMENTED` | `test_linalg`: **`153/153`** assertions (`cublas64_13.dll` + `cufft64_12.dll` + aliasing guard); `test_guard_zones`: **`35,736/35,736`** `0xDEADBEEF` canary & 4-stream concurrency assertions. |
| **Python `cplx_torch` & Wheel Packaging** | `IMPLEMENTED` | **`119 passed`** (`pytest tests/python -v` on portable `cp311-abi3-win_amd64` build): CUDA + CPU parity (`split_gelu < 1e-6`, FP64 `complex128` norms `< 1e-13`), Ozaki-II INT8-TC FP64, ES SMEM 2D/3D NUFFT, Brent–Luk warp `eigh` (`N=2..8`), decoupled look-back `diag_scan`, WMMA `abs_flash` fwd+bwd, `torch.library.opcheck`, `polar_quantize`, `cupy_api`, 4-stream isolation; release artifacts include `cp311-abi3-win_amd64.whl`, `cp311-abi3-linux_x86_64.whl`, `78 KB` CPU `py3-none-any.whl`, and `197 KB` source-only `.tar.gz`. |
| **Scalar Accuracy & Verification Harness** | `OBSERVED` | Fresh 35-op [`reports/smoke_current.json`](reports/smoke_current.json): **`0` special mismatches**, `1,399/1,400` ceilings (single subnormal-radius `polar/f64/bits_uniform` exceedance `4.924 u > 4.56 u` documented in [`docs/known_deviations.md`](docs/known_deviations.md) without loosening ceilings); `[88, 103]`/`[709, 745]` `exp`/`sin`/`cos` band tested in [`test_expfam.cu`](tests/unit/test_expfam.cu); Windows harness **`126 passed`**, WSL2 **`7 passed`**, docs/CI **`7 passed`**. |
| **CUDA Compute Sanitizer (`memcheck`/`initcheck`/`synccheck`/`racecheck`)** | `IMPLEMENTED` | **`44/44` clean (`0` errors, `0` race hazards)** across all `11` CUDA test binaries (including `test_linalg` with live cuBLAS/cuFFT and `test_guard_zones`) via [`scripts/sanitize.ps1`](scripts/sanitize.ps1) (`SANITIZE_WIN_OK`). |
| **Non-`sm_86` Hardware & CUDA 12.9/13.0/13.2** | `UNAUDITED` | `sm_75, 80, 89, 90, 100, 120` + `compute_120` PTX are compile/link-verified only; physical execution verified on `RTX 3060` (`sm_86`) + CUDA `13.5` only. |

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

Licensed under the [Apache License 2.0](LICENSE).
