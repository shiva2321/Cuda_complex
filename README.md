# `cplx`, `cplx_ops`, and `cplx_torch`: C++20/CUDA Complex Math & GPU PyTorch Primitives

This repository contains three integrated layers:
1. **`cplx` (`include/cplx/*.hpp`):** Header-only C++20 complex arithmetic, C99 Annex G transcendental math (`__half` / `__nv_bfloat16` / `float` / `double`), hypercomplex algebras (`split_complex`, `dual_complex`, `quaternion`, `dual_quaternion`), complex/hyperbolic geometry, RAII CUDA runtime & dynamic `cuBLAS`/`cuFFT` wrappers (`<cplx/linalg.hpp>`), and pure C++20 host execution (without requiring CUDA headers).
2. **`cplx_ops` (`src/*.cu`, `<cplx/c_api.h>`, `<cplx/ops.hpp>`):** Compiled CUDA shared library (`cplx_ops.dll` / `libcplx_ops.so`) built with portable multi-architecture fatbins + PTX forward compatibility (`sm_75;80;86;89;90;100;120` + `compute_120` PTX via `CPLX_ARCHS=portable`), implementing fused CVNN, normalization, WMMA Tensor-Core Flash modulus attention, parallel diagonal scan, MRI NUFFT, SAR radar, MIMO/RF DPD, VSA, quantum, and audio kernels.
3. **`cplx_torch` (`python/cplx_torch/`, `pyproject.toml`):** Standard `pip install` PyTorch package backed by a Limited-ABI (`abi3`, Python 3.11+) DLPack C bridge (`_cplx_dlpack`) with automatic CPU fallback when tensors reside on CPU or no CUDA toolkit is installed, exposing `17` modules including runtime GPU capability queries (`device.gpu_info()`), complex neural networks, transformers/LRUs, FNO spectral ops, wave optics, VSA/HDC, hyperbolic/quaternion geometry, MagNet GNNs, MRI NUFFT, radar, wireless/RF, quantum statevectors, and speech/audio filtering.

> [!NOTE]
> All evidence claims are tracked in [`docs/CLAIMS.md`](docs/CLAIMS.md). CUDA Compute Sanitizer (`memcheck`/`initcheck`/`synccheck`/`racecheck`) remains `UNAUDITED` on this Windows WDDM host (requires Administrator `EnableDebuggerInterface.bat`), while [`tests/unit/test_guard_zones.cu`](tests/unit/test_guard_zones.cu) exercises `35,736` device guard-zone canary and 4-stream concurrency assertions (`IMPLEMENTED`). Multi-architecture SASS/PTX execution outside `sm_86` is compile/link-verified only (`UNAUDITED` on non-`sm_86` physical GPUs).

---

## Why `cplx` & `cplx_torch`?

### 1. Scalar Accuracy & Throughput vs Vendor C++ Complex Headers (`sm_86`, CUDA `13.5`)
Baseline evaluation ([`docs/baseline/scorecard.md`](docs/baseline/scorecard.md), [`docs/baseline/findings.md`](docs/baseline/findings.md)) measured Annex G conformance and range errors on NVIDIA GeForce RTX 3060:
- `cuComplex` and `thrust::complex` produce `NaN`/`Inf` errors on `mul`, `div`, `abs`, and `pow` (`656` Annex G mismatches per dtype on `mul`, `640` on `div`, `4` on `abs`, plus `thrust::pow`/`pow_real`/`norm`/`log`).
- `cuda::std::complex` (CCCL 3.5) produces `64` mismatches on `mul`, `56` on `div`, `833` on `polar`, `117`/`336` on `pow`/`pow_real`, `6` on `tan`/`tanh`, `2` on `acosh`, up to `1004.44 u` error on `exp(double)`, and lacks `__half`/`__nv_bfloat16` transcendental support.
- `cplx` achieves **`0` Annex G special-value mismatches** across all `35` functions × `4` dtypes (`OBSERVED` on `RTX 3060`), compiles cleanly under MSVC `/W4 /WX` and GCC/Clang `-Wall -Wextra -Werror`, rejects `-ffast-math` / `/fp:fast` on host builds, and exposes opt-in [`<cplx/fast.hpp>`](include/cplx/fast.hpp) (`1.30x–18.54x` in [`docs/cost_table.md`](docs/cost_table.md)).
- **Pure-FP32 double-float `cplx::pow` (`f16`, `bf16`, `f32`):** Default IEEE-safe `cplx::pow` for 16-bit and 32-bit types computes in pure-FP32 double-float (`df32`, zero hardware FP64), achieving `0` Annex G mismatches and `max_err_u <= 1.763 u` across `2B` `f32` samples (`<= 1.997 u` on `f16`, `<= 1.0 u` on `bf16`) at **`0.3265 ns/op`** (Windows [`bench_ops_rtx3060.json`](reports/bench/bench_ops_rtx3060.json)) / **`0.3454 ns/op`** (WSL [`baseline.json`](reports/bench/baseline.json)) — a **`6.67x–7.06x` speedup** over the earlier FP64 intermediate path (`2.3036 ns/op`). It remains `8.68x–9.42x` slower than `cudastd` (`0.0376` / `0.0367 ns/op`) due to Annex G corner handling and `47`-bit reduction; opt-in `cplx::fast::pow(cfloat)` runs at `0.0192` / `0.0238 ns/op` (`1.54x–1.96x` faster than `cudastd`).

### 2. PyTorch `2.15.0+cu132` CUDA Gaps & Consumer-Hardware Results (`RTX 3060`)
On PyTorch `2.15.0+cu132` CUDA (`Python 3.12.10`):
- **Unsupported in PyTorch CUDA:** `max_pool2d`, `avg_pool2d`, `group_norm`, `layer_norm`, `softmax`, `gelu`, `ComplexHalf` `F.linear`, `sdpa` (`NotImplementedError`), `nn.BatchNorm2d` (cuDNN `RuntimeError`), and `torch.compile` on Windows (`TritonMissing` + PyTorch warning: *"Torchinductor does not support code generation for complex operators. Performance may be worse than eager."*).
- **Verified wins (`OBSERVED`, [`docs/benchmarks.md`](docs/benchmarks.md)):**
  - `3.30x–7.53x` on complex activations (`ModReLU`, `Cardioid`, `zReLU`, `split_GELU`)
  - `4.09x–32.72x` on exact `2x2` Trabelsi `BatchNorm2d`/`LayerNorm`/`RMSNorm`/`GroupNorm` vs `complextorch`/`complexPyTorch`/`torchcvnn`
  - `1.19x` (`3m_f32` IEEE FP32) to **`3.48x`** (`3m_fp16` Tensor Core) on `ComplexLinear` (`2048x2048`) vs PyTorch IEEE `FP32`
  - `2.24x–2.45x` (`3m_bf16`/`3m_fp16` `Conv2d`) vs `complextorch.gauss` / PyTorch
  - `1.66x–2.11x` on Flash real-score attention (`score_mode="real"`) vs eager / `complextorch`
  - **`1.05x–1.13x` (non-causal) / `2.20x–2.86x` (causal)** on WMMA Tensor-Core Flash modulus attention (`score_mode="abs_flash"`) vs chunked cuBLAS `abs` (`6.13x–15.58x` faster than `abs_simt`) with **`O(1)` VRAM**
  - `21.00x` on `ComplexLRUBlock` vs `complextorch.MambaBlock` (`48.14x` on `diag_scan` vs eager loop)
  - `3.51x–13.70x` on 2D NUFFT vs `torchkbnufft` with lower DFT error (`7.44e-6` vs `7.15e-4` at `J=6`)
  - `2.79x`/`4.01x` on FHRR cosine similarity vs `torchhd`, and `2.16x–52.38x` across SAR, RF DPD, MIMO, Wave, Geometry, and Quantum kernels.
- **Explicit non-wins / caveats (`OBSERVED`):**
  - `score_mode="abs_simt"` (exact FP32 SIMT fallback, `O(1)` VRAM) is `~5.6x–5.8x` slower than chunked Tensor Core `abs` (use `score_mode="abs_flash"` on `sm_80+` instead).
  - `ComplexSpectralConv2d` in FP32 (`1.06x`) and `3m_bf16` with FP32 FFT (`0.99x`) is cuFFT-bound; enabling `precision="3m_fp16", fft_fp16=True` on power-of-2 grids yields `1.19x`.
  - `vsa.fhrr_multibind` (`0.93x` at `128x16x10k`) is ~7% slower than PyTorch `torch.prod` on GDDR6 bandwidth-saturated tensors.
  - `ComplexLinear(..., precision="3m_fp16_fast")` matches `3m_fp16` mean latency on RTX 3060 (`2.821 ms` vs `2.809 ms`, median `2.637 ms` vs `2.847 ms`) because consumer GeForce stock drivers govern FP16-accumulate uplift by shape/architecture.

---

## Quick Start

### C++20 / CUDA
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

CMake (`CMake >= 3.28`, C++20 / CUDA 20; defaults to `-DCPLX_ARCHS=portable` multi-arch fatbin + PTX):
```cmake
add_subdirectory(cuda_complex)
target_link_libraries(my_target PRIVATE cplx::cplx cplx::ops) # omit cplx::ops if header-only
```

Pure host C++20 compilation (no CUDA toolkit required):
```bash
g++ -std=c++20 -O2 -Iinclude my_app.cpp -o my_app
```

### Python `cplx_torch` (`pip install`)
```bash
# Editable install (builds portable multi-arch cplx_ops + Limited-ABI _cplx_dlpack automatically)
pip install --no-build-isolation -e .

# CPU-only install (no CUDA toolkit required; pure-PyTorch fallback runs on CPU)
CPLX_CPU_ONLY=1 pip install --no-build-isolation -e .
```
```python
import torch
import cplx_torch as ct

print(ct.gpu_info())  # SM capability, BF16/WMMA support, loaded native backend

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(16, 64, 128, 128, dtype=torch.cfloat, device=device)
bn = ct.ComplexBatchNorm2d(64).to(device)
conv = ct.ComplexConv2d(64, 64, 3, padding=1, precision="3m_fp16").to(device)
y = ct.cardioid(conv(bn(x)))
```

---

## Documentation Index

- [`docs/api.md`](docs/api.md) — Complete C++ (`<cplx/*>`) and Python (`cplx_torch.*`) API reference
- [`docs/benchmarks.md`](docs/benchmarks.md) — RTX 3060 PyTorch `2.15.0+cu132`, external CVNN/domain competitor benchmarks, and slowdowns
- [`docs/CLAIMS.md`](docs/CLAIMS.md) — Claim ledger (`IMPLEMENTED` / `OBSERVED` / `REFUTED` / `UNAUDITED`)
- [`docs/setup.md`](docs/setup.md) — Windows, Linux/WSL2 CUDA `13.5`, `pip install`, portable multi-arch, and CPU-only setup
- [`docs/how-to-verify.md`](docs/how-to-verify.md) — CTest (`25/25`), host C++20, Python `pytest` (`34` tests), benchmark, harness (`126` tests), and sanitizer commands
- [`docs/done-checklist.md`](docs/done-checklist.md) — Verified checks, known caveats, and unverified/blocked items
- [`docs/numerics.md`](docs/numerics.md) — Scalar precision promotion, round-to-odd, pure-FP32 `df32` `pow`, Baudin-Smith/Kahan/Hull algorithms, flag tradeoffs
- [`docs/accuracy/final_full.md`](docs/accuracy/final_full.md) — Full sampled scalar accuracy report (`200k` `f16/bf16/f64`, `100M` `f32` per region)
- [`docs/known_deviations.md`](docs/known_deviations.md) — Documented subnormal / `normwise_error_u` bounds
- [`docs/flags.md`](docs/flags.md) — Compiler flag sensitivity (`default`, `--fmad=false`, `--ftz=true`, `--use_fast_math`)
- [`docs/resources.md`](docs/resources.md) — PTXAS register usage and stack/spill report (`sm_86`, `0` spills across all `38` kernels)
- [`docs/cost_table.md`](docs/cost_table.md) — Scalar C++ micro-benchmark table ([`reports/bench/baseline.json`](reports/bench/baseline.json))
- [`docs/PRODUCTION_PLAN.md`](docs/PRODUCTION_PLAN.md) — End-to-end production-readiness engineering checklist
