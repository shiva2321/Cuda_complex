# Benchmarks & Competitor Audit (`RTX 3060`, PyTorch `2.15.0+cu132`)

All measurements below are `OBSERVED` results recorded from benchmark scripts on this machine (`NVIDIA GeForce RTX 3060` 12 GB, `sm_86`, compute capability `[8, 6]`) using the portable multi-arch `cplx_torch` wheel (`cplx-torch 0.2.0`). Every PyTorch and competitor comparison ran back-to-back in the same script (`warmup=5`, `reps=20`, `seed=20261127` unless noted) and reports `mean_ms ± ci95_ms`. Non-comparable variants and slowdowns are called out explicitly.

Sources:
- Competitor & PyTorch 2.15 audit: [`reports/bench/competitor_comparison.json`](../reports/bench/competitor_comparison.json) ([`bench/bench_vs_competitors.py`](../bench/bench_vs_competitors.py))
- Core `cplx_torch` vs eager speedups: [`reports/bench/cplx_torch_speedups.json`](../reports/bench/cplx_torch_speedups.json) ([`bench/bench_cplx_torch.py`](../bench/bench_cplx_torch.py))
- Domain modules vs eager/baselines: [`reports/bench/domains_speedups.json`](../reports/bench/domains_speedups.json) ([`bench/bench_domains.py`](../bench/bench_domains.py)) & [`reports/bench/ai_and_domains_speedups.json`](../reports/bench/ai_and_domains_speedups.json) ([`bench/bench_ai_and_domains.py`](../bench/bench_ai_and_domains.py))
- C++ `<cplx/*.hpp>` scalar kernels: [`reports/bench/bench_ops_rtx3060.json`](../reports/bench/bench_ops_rtx3060.json) (Windows native `bench_ops`, `410` records) & [`docs/cost_table.md`](cost_table.md) (generated from WSL [`reports/bench/baseline.json`](../reports/bench/baseline.json))

---

## 1. PyTorch `2.15.0+cu132` CUDA Complex Support Audit

Tested on CUDA (`Python 3.12.10`, `torch 2.15.0+cu132`, CUDA runtime `13.2`):

| PyTorch CUDA Op | Status | Observed Behavior |
|---|---|---|
| `F.rms_norm`, `F.dropout`, `F.dropout2d`, `F.linear` (`cfloat` fwd/bwd), `F.conv2d` (`complex32`, `cfloat` fwd/bwd) | Supported | Executes directly |
| `F.max_pool2d`, `F.avg_pool2d`, `F.group_norm`, `F.layer_norm`, `F.softmax`, `F.gelu` (`cfloat`) | **Unsupported** | `NotImplementedError` |
| `nn.BatchNorm2d` (`cfloat`) | **Unsupported** | `RuntimeError: getCudnnDataTypeFromScalarType() not supported for ComplexFloat` |
| `F.linear` (`complex32` / `ComplexHalf`) | **Unsupported** | `NotImplementedError: "addmm_cuda" not implemented for 'ComplexHalf'` |
| `F.scaled_dot_product_attention` (`cfloat`) | **Unsupported** | `NotImplementedError: "host_softmax" not implemented for 'ComplexFloat'` |
| `torch.compile` (`cfloat`) | **Unsupported** | `TritonMissing: Cannot find a working triton installation` + PyTorch warning: `Torchinductor does not support code generation for complex operators. Performance may be worse than eager.` |

---

## 2. Competitor Non-Comparable Implementations & Observed Bugs

Tested package versions: `torchcvnn 0.10.0`, `complextorch 2.1.1`, `complexPyTorch 0.4`, `torchkbnufft 1.5.2`, `torchhd 5.8.4` (`torch-hd`). (`cufinufft 2.5.1` ships Linux `manylinux` wheels only on PyPI and was not tested on Windows.)

- **`torchcvnn 0.10.0`:**
  - `LayerNorm` and `RMSNorm` reduce across samples instead of `normalized_shape` features (`LayerNorm` `max_abs_diff = 1.794` vs `cplx_torch` / spec), and `LayerNorm(..., elementwise_affine=False)` crashes with `TypeError: bmm(): argument 'input' (position 1) must be Tensor, not NoneType` (**NON-COMPARABLE**).
  - `MaxPool2d` (`z.flatten()[indices]`) indexes per-plane indices across batch/channel dims (`max_abs_diff = 5.909` vs reference `ModMaxPool2d`).
  - `TransformerEncoderLayer` uses Post-norm LayerNorm/ReLU/GELU whereas `ComplexTransformerBlock` uses Pre-norm RMSNorm + SwiGLU (layout differs).
- **`complexPyTorch 0.4`:**
  - `ComplexLinear` (`rel_l2_err = 2.198e-2`) and `ComplexConv2d` (`rel_l2_err = 4.366e-2`) apply bias twice (double-bias bug vs PyTorch `F.linear`/`F.conv2d`).
  - `NaiveComplexBatchNorm2d` (`5.747 ms`) applies independent real/imaginary BatchNorm rather than `2x2` Trabelsi covariance whitening (**NON-COMPARABLE**).
  - `ComplexAvgPool2d` crashes (`TypeError: avg_pool2d() got an unexpected keyword argument 'dilation'`).
  - `ComplexDropout` crashes on GPU (`RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!`).
- **`complextorch 2.1.1`:**
  - `CVSoftMax` (`0.724 ms`) applies separate softmax to Re and Im parts instead of modulus/phase-preserving softmax (**NON-COMPARABLE**).
  - `S4DBlock` (`8.289 ms`) uses LTI FFT convolution, which is **NON-COMPARABLE** to time-varying selective/diagonal scans like `cplx_torch.ComplexLRUBlock` and `complextorch.MambaBlock`.
  - `RMSNorm` affine uses a `2x2` matrix per feature whereas `ComplexRMSNorm` uses a real or complex vector per feature (`elementwise_affine=False` matches to `5.960e-7`).

---

## 3. Head-to-Head GPU Benchmarks vs External Libraries

### Activations, Normalization, Pooling, Dropout, Softmax (`cfloat`)

| Operation (Shape) | `cplx_torch` (ms) | Competitors / PyTorch (ms) | `cplx_torch` Speedup | Parity / Notes |
|---|---:|---|---:|---|
| `modrelu` (`8M` fwd) | `0.426 ±0.006` | `complextorch` `2.287 ±0.104`, `pytorch_eager` `2.936 ±0.115`, `torchcvnn` `3.204 ±0.116` | `5.37x–7.53x` | `max_abs_diff <= 1.390e-6` |
| `modrelu` (`2M` fwd+bwd) | `0.832 ±0.045` | `complextorch` `2.744 ±0.126`, `pytorch_eager` `3.021 ±0.099`, `torchcvnn` `3.564 ±0.108` | `3.30x–4.28x` | Backward grads included |
| `cardioid` (`8M` fwd) | `0.426 ±0.020` | `torchcvnn` `1.871 ±0.055`, `complextorch` `1.912 ±0.066`, `pytorch_eager` `2.426 ±0.076` | `4.39x–5.70x` | `max_abs_diff <= 7.997e-7` |
| `zrelu` (`8M` fwd) | `0.422 ±0.009` | `torchcvnn` `1.453 ±0.075`, `complextorch` `1.574 ±0.072` | `3.44x–3.73x` | — |
| `split_gelu` (`8M` fwd) | `0.417 ±0.004` | `complextorch` `1.002 ±0.008`, `torchcvnn` `1.515 ±0.075` | `2.40x–3.64x` | — |
| `BatchNorm2d` train (`16x64x128x128` fwd) | `2.691 ±0.029` | `complextorch` `14.697 ±0.058`, `complexPyTorch` `20.439 ±0.127`, `torchcvnn` `88.064 ±0.163` | `5.46x–32.72x` | Exact `2x2` Trabelsi whitening |
| `BatchNorm2d` train (`8x64x64x64` fwd+bwd) | `2.194 ±0.038` | `complextorch` `8.975 ±0.137`, `complexPyTorch` `11.209 ±0.122`, `torchcvnn` `41.266 ±0.183` | `4.09x–18.81x` | — |
| `BatchNorm2d` eval (`16x64x128x128` fwd) | `2.059 ±0.031` | `complextorch` `11.656 ±0.050`, `torchcvnn` `14.556 ±0.118`, `complexPyTorch` `16.418 ±0.143` | `5.66x–7.97x` | — |
| `LayerNorm` (`64x512x256` fwd) | `0.651 ±0.020` | `complextorch` `7.209 ±0.083` (`torchcvnn` `45.927` non-comparable) | `11.08x` | No-affine `max_abs_diff = 1.908e-6` |
| `LayerNorm` (`16x256x256` fwd+bwd) | `0.609 ±0.050` | `complextorch` `4.769 ±0.086` | `7.83x` | — |
| `RMSNorm` (`64x512x256` fwd) | `0.437 ±0.010` (aff) / `0.435 ±0.023` (no-aff) | `complextorch` `3.860 ±0.098` (2x2 aff) / `1.513 ±0.081` (no-aff); `torchcvnn` `44.818` non-comp | `3.47x` (no-aff) / `8.83x` (aff variant) | No-affine `max_abs_diff = 5.960e-7` |
| `GroupNorm` (`16x64x64x64, g=8` fwd) | `0.453 ±0.014` | `complextorch` `3.138 ±0.098` | `6.93x` | — |
| `ModMaxPool2d` (`16x64x128x128` fwd) | `0.640 ±0.009` | `complextorch` `2.430 ±0.111`, `complexPyTorch` `4.415 ±0.096`, `torchcvnn` `2.026 ±0.081` (buggy) | `3.80x–6.90x` | `diff = 0.0` vs `complextorch`; `torchcvnn` wrong (`5.909`) |
| `ModMaxPool2d` (`8x32x64x64` fwd+bwd) | `0.439 ±0.043` | `complextorch` `0.421 ±0.052`, `torchcvnn` `0.716 ±0.053`, `complexPyTorch` `1.664 ±0.126` | `0.96x–3.79x` | Tie vs `complextorch` within CI95 on small `8x32x64x64` |
| `AvgPool2d` (`16x64x128x128` fwd) | `0.553 ±0.014` | `complextorch` `2.180 ±0.096`, `torchcvnn` `7.918 ±0.117` (`complexPyTorch` crashes) | `3.95x–14.33x` | — |
| `Dropout` (`8M` train) | `0.435 ±0.011` | `torchcvnn` `0.835 ±0.005`, `complextorch` `1.187 ±0.085` (`complexPyTorch` crashes) | `1.92x–2.73x` | — |
| `PhaseSoftMax` / `MagSoftMax` (`2048x2048`) | `0.338 ±0.022` / `0.225 ±0.007` | `complextorch` `1.194 ±0.093` / `0.479 ±0.009` (`CVSoftMax` `0.724` non-comp) | `3.53x` / `2.13x` | `diff = 1.397e-9` / `9.313e-10` |

### Linear, Conv2d, Attention, Transformer & SSMs

| Operation (Shape / Variant) | `cplx_torch` (ms) | Reference / Competitor (ms) | Ratio & `rel_l2_err` / Notes |
|---|---:|---|---|
| `Linear` (`2048x2048` IEEE FP32 `native` / `3m_f32`) | `9.871 ±0.107` / **`8.239 ±0.105`** | `pytorch_ieee_fp32` `9.768 ±0.133`, `complextorch.gauss` `9.207 ±0.110`, `complexPyTorch` `11.530` (buggy `rel_l2=2.198e-2`) | `native`: `0.99x` parity (`rel_l2=0`); **`3m_f32`: `1.19x` faster than PyTorch IEEE FP32** (`rel_l2=1.386e-6`) |
| `Linear` (`2048x2048` Tensor Core `tf32_4m` / `3m_tf32`) | `6.539 ±0.081` / **`5.272 ±0.067`** | `pytorch_tf32` `5.749 ±0.066` | `3m_tf32`: `1.09x` vs PyTorch TF32, `1.85x` vs IEEE FP32 (`rel_l2 = 4.215e-4`) |
| `Linear` (`2048x2048` Tensor Core `bf16_4m` / `3m_bf16` / `3m_fp16` / `3m_fp16_fast`) | `3.604` / `2.956` / **`2.809 ±0.101`** / `2.821 ±0.107` | `pytorch_ieee_fp32` `9.768 ±0.133` | **`2.71x–3.48x`** vs IEEE FP32 (`rel_l2`: `2.913e-3` / `4.102e-3` / `5.133e-4` / `5.133e-4`; `3m_fp16_fast` median `2.637 ms`) |
| `Conv2d` (`32x64x64x64, k=3`, `3m_bf16` / `3m_fp16`) | `2.815 ±0.095` / **`2.709 ±0.101`** | `complextorch.gauss` `6.303 ±0.080`, `pytorch_cfloat` `6.639 ±0.146`, `complexPyTorch` `8.928` (buggy `4.366e-2`) | **`2.24x–2.45x`** vs `gauss`/PyTorch (`rel_l2 = 4.152e-3` / `2.926e-4`) |
| `Attention` `real` score (`16x8x512x64` / `4x8x2048x64`) | **`5.070 ±0.075`** / **`19.410 ±0.107`** | `pytorch_eager` `8.417` / `33.834`; `complextorch` `10.393` / `41.026` | **`1.66x / 1.74x`** vs eager; **`2.05x / 2.11x`** vs `complextorch` (`diff <= 6.137e-7`) |
| `Attention` `abs_flash` WMMA (`16x8x512x64` / `4x8x2048x64`) | **`8.191`** (`3.901` causal) / **`32.058`** (`13.017` causal) | `abs` chunked cuBLAS: `8.597` / `36.091`; `abs_simt`: `50.225` / `202.789` | **`1.05x / 1.13x`** non-causal & **`2.20x / 2.77x`** causal vs chunked cuBLAS (**`6.13x–15.58x` faster than `abs_simt`**, `O(1)` VRAM) |
| `TransformerBlock` (`8x256x256` eval) | `3.115 ±0.162` (`bf16_3m`) / `3.634 ±0.108` (`fp32`) | `complextorch` `4.555 ±0.057`, `torchcvnn` `14.654 ±0.171` | `1.25x–1.46x` vs `complextorch` (`4.03x–4.70x` vs `torchcvnn`; layout differs) |
| `diag_scan` (`32x512x256`) | **`0.342 ±0.019`** | `pytorch_eager_loop` `16.477 ±0.324` (`n=5`), `complextorch.S4D.recurrence` `50.008 ±0.880` (`n=3`) | **`48.14x`** vs eager loop |
| `ComplexLRUBlock` (`32x512x256`) | **`4.129 ±0.108`** | `complextorch.MambaBlock` `86.720 ±2.607` (`n=3`), `S4DBlock` `8.289 ±0.057` (LTI FFT non-comp) | **`21.00x`** vs `MambaBlock` |

### MRI 2D NUFFT (`1x8x256x256, M=65536`) & VSA FHRR (`D=10000`)

| Benchmark | `cplx_torch` (ms) | Competitor (ms) | Speedup & Accuracy |
|---|---:|---|---|
| `KbNufft2d` fwd `J=4` | `1.547 ±0.064` | `torchkbnufft` table `5.435 ±0.071` / spmat `15.369 ±0.110` | **`3.51x`** / **`9.93x`** (`64x64` DFT `rel_l2`: `5.993e-4` vs `9.874e-4`) |
| `KbNufft2d` fwd `J=6` | `2.493 ±0.065` | `torchkbnufft` table `11.555 ±0.058` / spmat `34.157 ±0.134` | **`4.64x`** / **`13.70x`** (`64x64` DFT `rel_l2`: **`7.443e-6`** vs `7.145e-4`) |
| `KbNufft2dAdjoint` `J=4` | `2.574 ±0.101` | `torchkbnufft` table `10.931 ±0.356` / spmat `16.945 ±0.104` | **`4.25x`** / **`6.58x`** |
| `KbNufft2dAdjoint` `J=6` | `4.177 ±0.126` | `torchkbnufft` table `21.502 ±0.278` / spmat `34.982 ±0.358` | **`5.15x`** / **`8.37x`** |
| `fhrr_cosine_similarity` (`Q=256, N=4096`) | `6.943 ±0.086` (`fp32`) / `4.823 ±0.085` (`bf16`) | `torchhd` `19.361 ±0.067` | **`2.79x`** (`fp32`, `diff=2.012e-7`) / **`4.01x`** (`bf16`, `diff=2.659e-4`) |
| `fhrr_bundle_normalize` (`256x64`) | `4.281 ±0.065` | `torchhd` `4.682 ±0.087` | `1.09x` (`diff=1.434e-4`) |
| `fhrr_bind` (`4096`) | `2.986 ±0.062` | `torchhd` `2.978 ±0.062` | `1.00x` (parity) |

---

## 4. Domain Kernels & Additional `cplx_torch` Speedups (`PyTorch 2.15.0+cu132`)

From [`reports/bench/cplx_torch_speedups.json`](../reports/bench/cplx_torch_speedups.json), [`reports/bench/domains_speedups.json`](../reports/bench/domains_speedups.json), and [`reports/bench/ai_and_domains_speedups.json`](../reports/bench/ai_and_domains_speedups.json):

| Benchmark | Baseline (ms) | `cplx_torch` (ms) | Speedup |
|---|---:|---:|---:|
| `comms_rf_mem_poly_32x32k_5x4` | `5.859` | `0.112` | **`52.38x`** |
| `radar_sar_bp_256x256_512p` | `16.507` | `0.582` | **`28.35x`** |
| `diag_scan_64x512x256_cfloat` | `13.787` | `0.632` | **`21.80x`** |
| `geom_quat_mul_4M` | `11.077` | `0.608` | **`18.23x`** |
| `layernorm_whitening_64x512x256_cfloat` | `6.169` | `0.594` | **`10.38x`** |
| `mri_nufft2d_interp_4x65536_J4` | `3.395` | `0.337` | **`10.08x`** |
| `quantum_pauli_exp_20q` | `0.588` | `0.067` | **`8.78x`** |
| `geom_poincare_dist_matrix_2048x2048` | `1.492` | `0.204` | **`7.32x`** |
| `modrelu_cfloat_8M` / `modrelu_chalf_8M` | `3.007` / `1.613` | `0.432` / `0.247` | **`6.96x`** / **`6.54x`** |
| `wave_greens_3d_2048x4096` | `2.884` | `0.443` | **`6.51x`** |
| `cvnn_softmax_2048x2048` | `1.491` | `0.320` | **`4.67x`** |
| `quantum_gate_1q_20q` | `0.354` | `0.085` | **`4.17x`** |
| `cvnn_mod_maxpool2d_16x64x128x128` | `2.434` | `0.635` | **`3.83x`** |
| `vsa_fhrr_cos_sim_bf16_256x1024x10k` | `5.378` | `1.463` | **`3.67x`** |
| `cvnn_linear_2048_3m_bf16_vs_cfloat` | `9.859` | `2.809` | **`3.51x`** |
| `cvnn_batchnorm2d_16x64x128x128` | `8.550` | `2.574` | **`3.32x`** |
| `cvnn_mod_swiglu_4M` | `0.998` | `0.326` | **`3.06x`** |
| `attn_complex_abs_flash_causal_8x8x512x64` | `5.501` | `1.924` | **`2.86x`** |
| `geom_mobius_4M` | `1.617` | `0.615` | **`2.63x`** |
| `comms_mimo_mmse_4096x8x8` | `0.346` | `0.147` | **`2.35x`** |
| `cvnn_conv2d_3m_bf16_vs_cfloat` (`16x64x128x128`) | `11.999` | `5.194` | **`2.31x`** |
| `wave_asm_kspace_16x512x512` | `0.527` | `0.244` | **`2.16x`** |
| `vsa_fhrr_frac_power_256x10k` | `0.459` | `0.233` | **`1.97x`** |
| `vsa_hrr_bind_256x10k` | `0.856` | `0.619` | **`1.38x`** |
| `attn_complex_abs_flash_8x8x512x64` | `5.552` | `4.048` | **`1.37x`** |
| `vsa_fhrr_bundle_norm_128x16x10k` | `0.744` | `0.567` | **`1.31x`** |
| `spectral_conv2d_16x64x256x256_3m_fp16_fft16` | `12.324` | `10.315` | **`1.19x`** |
| `audio_deep_filter_8x256x257_5x3` | `1.019` | `0.879` | `1.16x` |
| **`spectral_conv2d_16x64x256x256_cfloat` / `_3m_bf16`** | `12.563` / `12.355` | `11.879` / `12.436` | **`1.06x` / `0.99x` (FP32 cuFFT-bound)** |
| **`vsa_fhrr_multibind_128x16x10k`** | `0.530` | `0.570` | **`0.93x` (~7% slower than `torch.prod`)** |

---

## 5. C++ Scalar `<cplx/*.hpp>` Throughput (`RTX 3060`, `sm_86`)

From [`reports/bench/bench_ops_rtx3060.json`](../reports/bench/bench_ops_rtx3060.json) (`410` records, Windows) alongside [`docs/cost_table.md`](cost_table.md) (WSL [`reports/bench/baseline.json`](../reports/bench/baseline.json)):
- **Wins in default IEEE-safe `cplx` (`f32`):** `exp` (`0.0181` vs `cudastd` `0.0204` Win / `0.0246` WSL ns/op), `sin` (`0.0218` vs `0.0243` Win / `0.0217` vs `0.0284` WSL), `cos` (`0.0217` vs `0.0225` Win / `0.0265` WSL), `tan` (`0.0228` vs `0.0260` Win / `0.0257` WSL), `div` (`0.0216` vs `0.0262` Win / `0.0215` vs `0.0230` WSL), plus `f64 exp` (`0.5687` vs `0.6580` Win / `0.5788` vs `0.6640` WSL) and full `f16`/`bf16` support (`0.0085–0.0488` ns/op outside `pow`, where `cudastd` provides no complex trig/exp).
- **Pure-FP32 `df32` `pow` (`f16`/`bf16`/`f32`):** Default IEEE-safe `cplx::pow(cfloat)` dropped from `2.3036 ns/op` to **`0.3265 ns/op`** (Windows) / **`0.3454 ns/op`** (WSL) — a **`6.67x–7.06x` speedup** with `0` hardware FP64 instructions, `0` PTXAS spills (`29` registers), and `0` Annex G mismatches (`max_err_u <= 1.763 u`). It remains **`8.68x–9.42x`** slower than `cudastd` (`0.0376` / `0.0367 ns/op`, which has `117`/`336` Annex G mismatches).
- **Opt-in `cplx::fast` recovery (`f32`):** `cplx::fast::pow(cfloat)` runs at **`0.0192 ns/op`** (Windows) / **`0.0238 ns/op`** (WSL) (**`14.51x–17.01x` faster than `cplx`, `1.54x–1.96x` faster than `cudastd`**); all `21` `cplx::fast` entries clear `>= 1.30x` vs `cplx` and beat `cudastd` across `div`, `abs`, `exp`, `sin`, `cos`, `tan`, `asin`, `acos`, and `atan` (`0.0187` vs `0.0267` Win).

---

## 6. Explicit Summary of Where `cplx` / `cplx_torch` Loses or Ties

1. **`complex_attention(..., score_mode="abs_simt")`** (`50.225` / `202.789 ms`) is `~5.6x–5.8x` slower than chunked Tensor Core (`score_mode="abs"`) because it runs exact FP32 SIMT without Tensor Cores; use `score_mode="abs_flash"` on `sm_80+` instead (`1.05x–2.86x` faster than chunked/eager with `O(1)` VRAM).
2. **`ComplexSpectralConv2d`** in FP32 (`1.06x`) or `3m_bf16` with FP32 FFT (`0.99x`) gives minimal gain because 2D cuFFT dominates; `precision="3m_fp16", fft_fp16=True` recovers `1.19x` on power-of-2 grids.
3. **`vsa.fhrr_multibind`** (`0.93x` at `128x16x10k`) is ~7% slower than PyTorch `torch.prod` when GDDR6 bandwidth is already saturated.
4. **`ComplexLinear(..., precision="native")`** (`9.871 ms` vs `9.768 ms`) and **`ModMaxPool2d` (`8x32x64x64` fwd+bwd)** (`0.439 ms` vs `complextorch` `0.421 ms`) tie within CI95; **`3m_fp16_fast`** (`2.821 ms` mean, `2.637 ms` median) matches `3m_fp16` (`2.809 ms`) on RTX 3060 at `2048x2048`.
5. **Default IEEE-safe `cplx::pow(cfloat)`** (`0.3265–0.3454 ns/op`) is `8.68x–9.42x` slower than `cuda::std::complex` unless using `cplx::fast::pow` (`0.0192–0.0238 ns/op`).
