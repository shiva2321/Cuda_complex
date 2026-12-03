<div align="center">

<h1>Cuda_Complex</h1>

<p><strong>Strict C99 Annex G Complex Math for C++20/CUDA and a Complete Complex-Valued PyTorch &amp; CuPy Stack</strong></p>

<p>
  <img src="https://img.shields.io/badge/C%2B%2B20%20%2F%20CUDA-20-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="" height="20" />
  <img src="https://img.shields.io/badge/Python-3.11%2B%20cp311--abi3-3776AB?style=flat-square&logo=python&logoColor=white" alt="" height="20" />
  <img src="https://img.shields.io/badge/CUDA%20Archs-sm__75%E2%80%93sm__120%20%2B%20PTX-0A7EA4?style=flat-square" alt="" height="20" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20%7C%20Linux%20%7C%20CPU-4C566A?style=flat-square" alt="" height="20" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square" alt="" height="20" />
</p>

<p>
  <a href="#installation">Install</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#why-cuda_complex">Why Cuda_Complex</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#capabilities">Capabilities</a> ·
  <a href="#verification">Verification</a> ·
  <a href="#documentation">Docs</a>
</p>

</div>

---

**Cuda_Complex** provides complex arithmetic and neural/scientific primitives across three unified layers:

1. **`cplx`** — Header-only C++20/CUDA scalar math (`35` ops × `f16`/`bf16`/`f32`/`f64`, `0` Annex G special mismatches), hypercomplex algebras, and geometry.
2. **`cplx_ops`** — Portable multi-arch C-ABI CUDA kernels (`sm_75..sm_120` + PTX) with `44/44` clean Compute Sanitizer checks.
3. **`cplx_torch`** — Drop-in PyTorch & CuPy complex layers backed by a zero-copy `cp311-abi3` DLPack bridge and pure-PyTorch CPU fallback.

---

## Installation

### Python (`cplx_torch`, Python 3.11–3.14)

```bash
# Install from PyPI (prebuilt cp311-abi3 CUDA wheels for Windows & Linux manylinux_2_35+, plus CPU fallback)
pip install cplx-torch
```

<details>
<summary><strong>Source builds, custom GPU archs, GitHub Release wheels, and C++ package recipes</strong></summary>

```bash
# Editable build from source (auto-discovers MSVC & CUDA; portable multi-arch fatbin + PTX)
pip install --no-build-isolation --no-deps -e .

# Faster single-architecture local build (e.g., RTX 30xx Ampere sm_86)
CPLX_ARCHS=86 pip install --no-build-isolation --no-deps -e .

# Pure-Python CPU-only install (no CUDA toolkit required; full CPU parity)
CPLX_CPU_ONLY=1 pip install --no-build-isolation --no-deps -e .
```

- **Prebuilt Release Wheels (`SHA256SUMS.txt` verified):** [GitHub Releases](https://github.com/shiva2321/Cuda_complex/releases)
- **CMake (`cplx::cplx` & `cplx::ops`):**
  ```cmake
  find_package(cplx CONFIG REQUIRED)
  target_link_libraries(my_target PRIVATE cplx::cplx cplx::ops) # omit cplx::ops for header-only
  ```
- **Pure Host C++20 (no CUDA toolkit needed):**
  ```bash
  g++ -std=c++20 -O2 -Iinclude my_app.cpp -o my_app
  ```
- **Package Manager Recipes (`packaging/`):** [vcpkg port](packaging/vcpkg/ports/cplx/), [Conan 2 recipe](packaging/conan/conanfile.py), and [conda-forge recipe](packaging/conda/meta.yaml).

</details>

---

## Quick Start

### PyTorch CVNN & `O(1)`-VRAM Flash Modulus Attention

```python
import torch
import cplx_torch as ct

print(ct.gpu_info())  # active SM architecture, Tensor Core flags, loaded native binary

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(16, 64, 128, 128, dtype=torch.cfloat, device=device)

bn = ct.ComplexBatchNorm2d(64).to(device)                          # exact 2x2 Trabelsi whitening
conv = ct.ComplexConv2d(64, 64, 3, padding=1, precision="3m_fp16").to(device)
y = ct.cardioid(conv(bn(x)))

# O(1)-VRAM FP16 WMMA Flash Modulus Attention (forward + tiled backward)
q = k = v = torch.randn(4, 8, 512, 64, dtype=torch.cfloat, device=device, requires_grad=True)
attn_out = ct.complex_attention(q, k, v, score_mode="abs_flash_fp16", causal=True)
```

<details>
<summary><strong>More Examples: CuPy Zero-Copy Interop, C++20/CUDA Kernels, and 4 Runnable End-to-End Scripts</strong></summary>

#### Zero-Copy CuPy Interop (`cupy_api`)

```python
import cupy as cp
from cplx_torch import cupy_api as cpa

z = (cp.random.randn(4096, 1024) + 1j * cp.random.randn(4096, 1024)).astype(cp.complex64)
y = cpa.cardioid(z)                         # runs cplx_ops directly via DLPack (zero copy)
w, v = cpa.hermitian_eigh(A_small_batch)    # Brent-Luk parallel warp Jacobi for 2x2..8x8
```

#### Header-Only C++20 / CUDA (`<cplx/complex.hpp>`)

```cpp
#include <cplx/complex.hpp>
#include <cplx/fast.hpp>      // optional: finite-domain accelerated f32 transcendentals
#include <cplx/algebras.hpp>  // optional: quaternion, dual_quaternion, split/dual complex
#include <cplx/geometry.hpp>  // optional: Mobius, Poincare disk, CP^1 Fubini-Study, Bloch sphere

__global__ void kernel(const cplx::cfloat* in, cplx::cfloat* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = cplx::sin(in[i]) + cplx::pow(in[i], 2.5f);
}
```

#### Runnable GPU/CPU Scripts (`examples/`)

| Example | Application | Run |
|---|---|---|
| [`01_mri_kspace_recon.py`](examples/01_mri_kspace_recon.py) | 2D radial & 3D stack-of-stars MRI Conjugate Gradient recon (`KbNufft2d` / `KbNufft3d`) | `python examples/01_mri_kspace_recon.py` |
| [`02_complex_transformer_lru.py`](examples/02_complex_transformer_lru.py) | Hybrid `ComplexLRUBlock` + `ComplexSpectralFilter1d` + `abs_flash_fp16` Transformer | `python examples/02_complex_transformer_lru.py` |
| [`03_speech_deep_filter.py`](examples/03_speech_deep_filter.py) | STFT speech denoising (`ComplexDeepFilter`, `si_sdr_loss`, `multi_resolution_stft_loss`) | `python examples/03_speech_deep_filter.py` |
| [`04_magnet_directed_gnn.py`](examples/04_magnet_directed_gnn.py) | Directed-graph classification (`magnetic_laplacian` & `MagNetConv`) | `python examples/04_magnet_directed_gnn.py` |

</details>

---

## Why `Cuda_Complex`

### 1. Fixing Vendor CUDA Complex Corners (`sm_86`, CUDA `13.5`)

Audited across `35` functions × `4` dtypes (`f16`, `bf16`, `f32`, `f64`) in [`docs/baseline/scorecard.md`](docs/baseline/scorecard.md):

| Library | Annex G Special Mismatches | Observed Issues (`RTX 3060`) | `f16` / `bf16` |
|---|---|---|---|
| **`cuComplex`** | `656` (`mul`), `640` (`div`), `4` (`abs`) | Overflow/underflow to `NaN`/`Inf` in `mul`, `div`, `hypot` | None |
| **`thrust::complex`** | `656` (`mul`), `640` (`div`), `4` (`abs`) + `pow`/`log`/`norm` | Missing overflow recovery; `1e7 u` subnormal `norm` underflow | None |
| **`cuda::std::complex`** | `64` (`mul`), `56` (`div`), `833` (`polar`), `117`/`336` (`pow`), `6` (`tan`/`tanh`) | Up to `1004.44 u` error on `exp(double)` | None |
| **`cplx` (this repo)** | **`0` across all `35 × 4` ops/dtypes** | Pure-FP32 `df32` `pow` (`<= 1.071 u`); `0` PTXAS register spills | **Full** |

### 2. Filling Stock PyTorch `2.15.0+cu132` CUDA Complex Gaps

Audited directly against PyTorch `2.15.0+cu132` and existing Python CVNN libraries ([`reports/bench/competitor_comparison.json`](reports/bench/competitor_comparison.json)):

- **Stock PyTorch CUDA raises `NotImplementedError` or `RuntimeError`** on complex `F.layer_norm`, `F.group_norm`, `nn.BatchNorm2d`, `F.softmax`, `F.gelu`, `F.max_pool2d`, `F.avg_pool2d`, `complex32` `F.linear`, `scaled_dot_product_attention`, and Windows `torch.compile`.
- **Competitor correctness bugs caught during parity tests** (`torchcvnn 0.10.0` norm axis & pooling indexing bugs, `complexPyTorch 0.4` double-bias bug & GPU crashes, `complextorch 2.1.1` independent Re/Im softmax) are fixed and documented in [`docs/benchmarks.md`](docs/benchmarks.md).

---

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Cuda_Complex 3-Layer C++20, CUDA, and PyTorch Architecture" width="100%"/>
</p>

- **Layer 1 — `cplx` ([`include/cplx/`](include/cplx/)):** Header-only C++20/CUDA scalar math (`-ffast-math` / `/fp:fast` rejected at compile time) with `0` register spills across `38` probed kernels on `sm_86`.
- **Layer 2 — `cplx_ops` ([`src/`](src/), [`c_api.h`](include/cplx/c_api.h)):** Stable C-ABI shared CUDA library compiled with portable multi-arch fatbin (`sm_75..sm_120` + `compute_120` PTX) and exported via `cplx::ops`.
- **Layer 3 — `cplx_torch` ([`python/cplx_torch/`](python/cplx_torch/)):** Zero-copy `cp311-abi3` DLPack C extension requiring no PyTorch C++ headers, `torch.library.custom_op` registration (`opcheck`-verified), and full CPU parity (`complex128` norms `< 1e-13`).

---

## Benchmarks

All numbers below are `OBSERVED` on an `NVIDIA GeForce RTX 3060` 12 GB (`sm_86`) with PyTorch `2.15.0+cu132` (median CUDA event timings, `n=20`; `n=10` for `2048²` FP64). Full ±95% CIs live in [`docs/benchmarks.md`](docs/benchmarks.md) and [`docs/cost_table.md`](docs/cost_table.md).

<p align="center">
  <img src="docs/assets/bench_v04_upgrades.svg" alt="v0.4.0 Algorithmic Upgrades: Ozaki-II FP64, ES SMEM NUFFT, and Brent-Luk Warp eigh" width="100%"/>
</p>

### Selected Highlights (`cplx_torch` & `cplx` vs Baselines)

| Category | Workload | `cplx` / `cplx_torch` | Baseline / Competitor | Speedup |
|---|---|---:|---|---:|
| **FP64 Tensor Cores** | `ComplexLinear` (`2048²`, `ozaki_fp64`, `complex128`) | `91.07 ms` | cuBLAS `complex128` (`382.86 ms`, `rel_l2=2.17e-15`) | **`4.20x`** |
| **Attention (`O(1)` VRAM)** | `abs_flash_fp16` (`4×8×2048×64`, causal) | `7.41` / `38.29 ms` | Chunked cuBLAS `abs` (`47.80` / `131.29 ms`) | **`6.45x` fwd / `3.43x` bwd** |
| **Normalization** | `BatchNorm2d` train (`16×64×128²`, exact `2×2`) | `2.69 ms` | `complextorch` (`14.70 ms`) / `torchcvnn` (`88.06 ms`) | **`5.46x–32.72x`** |
| **Normalization** | `LayerNorm` (`64×512×256` fwd) | `0.65 ms` | `complextorch` (`7.21 ms`, `max_diff=1.91e-6`) | **`11.08x`** |
| **Sequence / SSM** | `diag_scan` (decoupled), `selective_complex_scan`, `ComplexLRUBlock` | `0.34` / `0.33` / `4.13 ms` | Eager loop (`16.48 ms`) / eager gate+scan (`1.64 ms`) / `complextorch` (`86.72 ms`) | **`48.14x` / `4.97x` / `21.00x`** |
| **Training (v0.5)** | `ComplexAdamW` (multi-tensor) & depthwise `ComplexConv1d` (`k=4`) | `1.21` / `0.16 ms` | Eager `ComplexAdamW` (`25.72 ms`) / PyTorch `F.conv1d(c64)` (`1.78 ms`) | **`21.23x` / `10.81x`** |
| **MRI NUFFT 2D/3D** | `EsNufft2d` & `EsNufft3dAdjoint` (`J=6`, WSL2) | `0.96` / `2.75 ms` | v0.3 `KbNufft` (`2.48`/`6.34 ms`); `cufinufft 2.5.1` (`6.79 ms` 3D adj) | **`2.58x` vs KB / `2.47x` vs `cufinufft`** |
| **Batched Linalg** | `hermitian_eigh[brent_luk]` (`B=4096`, `N=2..8`) | `0.069–0.417 ms` | cuSOLVER `torch.linalg.eigh` (`0.353–1.258 ms`) | **`3.02x–5.15x`** |
| **Activations & Quant** | `ModReLU` (`8M`) / `polar_quantize` (`polar8`) | `0.43` / `0.18 ms` | PyTorch eager (`2.94` / `10.72 ms`) | **`6.90x` / `58.84x`** |
| **Domain & Scalar** | RF DPD / SAR BP / `cplx::pow(cfloat)` `df32` | `0.11` / `0.58 ms` / `0.306 ns` | Eager GPU (`5.86` / `16.51 ms`) / prior `pow` (`2.30 ns`) | **`52.38x` / `28.35x` / `7.54x`** |

<details>
<summary><strong>Additional Auto-Generated Benchmark Charts (CVNN Suite, Linear Pareto, and v0.3.0 Kernels)</strong></summary>

<p align="center">
  <img src="docs/assets/bench_cvnn_speedups.svg" alt="cplx_torch Speedups Across CVNN and Domain Kernels" width="100%"/>
</p>
<p align="center">
  <img src="docs/assets/bench_linear_pareto.svg" alt="ComplexLinear Latency vs Relative L2 Error Pareto Frontier" width="100%"/>
</p>
<p align="center">
  <img src="docs/assets/bench_v03_kernels.svg" alt="v0.3.0 CUDA Kernels Speedups and Honest Crossover" width="100%"/>
</p>

</details>

> [!IMPORTANT]
> **Honest Trade-Offs & Non-Wins (`RTX 3060`, `sm_86`)**
> - **Pre-planned `cufinufft 2.5.1` (WSL2):** Faster on 2D NUFFT & 3D forward (`1.40x–1.77x`), while `EsNufft` wins `1.58x–2.47x` on 3D adjoint ([`cufinufft_wsl.json`](reports/bench/cufinufft_wsl.json)).
> - **Ozaki-II INT8-TC FP64:** Beats consumer cuBLAS `complex128` for `>= 512²` (`4.20x` at `2048²`); use `precision="native"` on small matrices or data-center FP64 GPUs.
> - **Default IEEE-safe `cplx::pow(cfloat)` (`0.306 ns`):** Still `~7.6x` slower than `cuda::std::pow` (`117`/`336` Annex G mismatches); use opt-in `cplx::fast::pow` (`0.019–0.024 ns`) on finite domains.
> - **Other bandwidth/cuFFT-bound paths:** Prefer `abs_flash_fp16`/`bf16` over exact SIMT `abs_simt`; `ComplexSpectralConv2d` needs `3m_fp16` + `fft_fp16=True` (`1.19x`) to beat cuFFT overhead; `vsa.fhrr_multibind` (`0.93x`) is GDDR6-bound.

---

## Capabilities

| Domain | C++ / CUDA (`include/cplx/`, `src/`) | Python (`cplx_torch.*`) |
|---|---|---|
| **Core & Algebras** | `complex.hpp`, `expfam.hpp`, `trig.hpp`, `fast.hpp`, `algebras.hpp`, `geometry.hpp` | `functional`, `geometry` (Mobius, Poincare, `CP^1`/`CP^n`, Quat, Split/Dual), `cupy_api` |
| **CVNN & Sequence** | `ops_pointwise.cu`, `ops_norm_scan.cu`, `ops_cvnn.cu` (Ozaki-II, decoupled scan) | `nn` (`BatchNorm`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `3M`/`ozaki_fp64` Linear, `LRU`), `optim`, `quant` |
| **Attention & Spectral** | `ops_wave_vsa_geom.cu` (WMMA `abs_flash` fwd+bwd, `spectral_{gather,scatter}`) | `spectral` (`ComplexAttention`, `ComplexSpectralConv{1,2}d`, `ComplexSpectralFilter1d`), `wave`, `vsa` |
| **MRI, Radar, Comms, Audio, Q** | `ops_domains_ext.cu` (ES SMEM & KB NUFFT, SAR BP, Brent–Luk `eigh`, RF DPD, Audio, Q) | `mri`, `radar` (`SAR`, Capon/MUSIC), `comms` (MIMO/DPD), `audio` (DeepFilter/cIRM), `quantum`, `gnn`, `linalg` |

---

## Verification

Full evidence ledger and reproducible commands live in [`docs/CLAIMS.md`](docs/CLAIMS.md) and [`docs/done-checklist.md`](docs/done-checklist.md):

| Check | Level | Result (`RTX 3060`, CUDA `13.5`) |
|---|---|---|
| **C++/CUDA CTest (`3` toolchains)** | `IMPLEMENTED` | **`25/25`** on MSVC 2022, WSL2 GCC 13, WSL2 Clang 18; `43/43` multi-arch (`sm_75..120`); `find_package(cplx)` pass |
| **Host C++20 & Guard Zones** | `IMPLEMENTED` | **`4,806` assertions × 3 compilers** (strict `-Werror` / `/WX`, fast-math rejected); `test_linalg` `153/153`; `test_guard_zones` `35,736/35,736` |
| **NVIDIA Compute Sanitizer** | `IMPLEMENTED` | **`44/44` clean** (`memcheck`, `initcheck`, `synccheck`, `racecheck`) across all `11` CUDA binaries via [`scripts/sanitize.ps1`](scripts/sanitize.ps1) |
| **Python `cplx_torch` Suite** | `IMPLEMENTED` | **`159/159` passed** (`cp311-abi3` build): CUDA + CPU parity, `opcheck`, fused `ComplexAdamW`, depthwise `ComplexConv1d`, `selective_complex_scan`, Ozaki-II FP64, ES NUFFT, Brent–Luk `eigh`, CuPy, NaN/OOB safety |
| **Scalar Accuracy & Harness** | `OBSERVED` | **`0` special mismatches** (`35 × 4`); `80/80` `pow`/`pow_real` pass (`<= 1.071 u`); `1,399/1,400` in [`smoke_current.json`](reports/smoke_current.json) + `exp_overflow_band` (`307/308`) |
| **Non-`sm_86` GPUs & CUDA < 13.5** | `UNAUDITED` | `sm_75, 80, 89, 90, 100, 120` + `compute_120` PTX compile/link-verified only; Linux CI adds CUDA `12.8` build in [`wheels.yml`](.github/workflows/wheels.yml) |

---

## Documentation

| Guide | Covers | Reference | Covers |
|---|---|---|---|
| [`docs/api.md`](docs/api.md) | Complete C++ & Python API | [`docs/benchmarks.md`](docs/benchmarks.md) | Competitor audit, ±95% CIs & non-wins |
| [`docs/setup.md`](docs/setup.md) | Windows, Linux/WSL2, `pip` & CPU setup | [`docs/cost_table.md`](docs/cost_table.md) | Scalar C++ micro-benchmarks (`baseline.json`) |
| [`docs/how-to-verify.md`](docs/how-to-verify.md) | Exact CTest, `pytest`, harness & sanitizer cmds | [`docs/resources.md`](docs/resources.md) | PTXAS register & spill counts (`0` spills) |
| [`docs/numerics.md`](docs/numerics.md) | Promotion, round-to-odd, `df32` `pow` math | [`docs/accuracy/final_full.md`](docs/accuracy/final_full.md) | Full sampled scalar accuracy report |
| [`docs/CLAIMS.md`](docs/CLAIMS.md) | Claim ledger (`IMPLEMENTED` / `OBSERVED` / `UNAUDITED`) | [`docs/done-checklist.md`](docs/done-checklist.md) | Verified deliverables & open gaps |

---

## License

Licensed under the [Apache License 2.0](LICENSE).
