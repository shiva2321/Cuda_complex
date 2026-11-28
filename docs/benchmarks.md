# Benchmarks & Competitor Audit (`RTX 3060`, PyTorch `2.15.0+cu132`)

All measurements below are `OBSERVED` results recorded from benchmark scripts on this machine (`NVIDIA GeForce RTX 3060` 12 GB, `sm_86`, compute capability `[8, 6]`) using the portable multi-arch `cplx_torch` wheel (`cplx-torch 0.3.0`). Every PyTorch and competitor comparison ran back-to-back in the same script (`warmup=5`, `reps=20`, `seed=20261127` unless noted) and reports `mean_ms ± ci95_ms` (or `median_ms` for v0.3.0 & WSL2 suites). Non-comparable variants and slowdowns are called out explicitly.

Sources:
- Competitor & PyTorch 2.15 audit: [`reports/bench/competitor_comparison.json`](../reports/bench/competitor_comparison.json) ([`bench/bench_vs_competitors.py`](../bench/bench_vs_competitors.py))
- Core `cplx_torch` vs eager speedups: [`reports/bench/cplx_torch_speedups.json`](../reports/bench/cplx_torch_speedups.json) ([`bench/bench_cplx_torch.py`](../bench/bench_cplx_torch.py))
- Domain modules vs eager/baselines: [`reports/bench/domains_speedups.json`](../reports/bench/domains_speedups.json) ([`bench/bench_domains.py`](../bench/bench_domains.py)) & [`reports/bench/ai_and_domains_speedups.json`](../reports/bench/ai_and_domains_speedups.json) ([`bench/bench_ai_and_domains.py`](../bench/bench_ai_and_domains.py))
- v0.3.0 kernels (`abs_flash` FP16/BF16 fwd+bwd, 3D NUFFT, `hermitian_eigh`, polar quantization, fused SMEM 1D spectral filter): [`reports/bench/v03_speedups.json`](../reports/bench/v03_speedups.json) ([`bench/bench_v03.py`](../bench/bench_v03.py))
- WSL2 Linux `cufinufft 2.5.1` head-to-head 2D/3D NUFFT: [`reports/bench/cufinufft_wsl.json`](../reports/bench/cufinufft_wsl.json) ([`bench/bench_cufinufft_wsl.py`](../bench/bench_cufinufft_wsl.py))
- C++ `<cplx/*.hpp>` scalar kernels: [`reports/bench/bench_ops_rtx3060.json`](../reports/bench/bench_ops_rtx3060.json) (Windows native `bench_ops`, `410` records) & [`docs/cost_table.md`](cost_table.md) (generated from WSL [`reports/bench/baseline.json`](../reports/bench/baseline.json))

<p align="center">
  <img src="assets/bench_cvnn_speedups.svg" alt="cplx_torch CVNN and Domain Speedups" width="100%"/>
</p>
<p align="center">
  <img src="assets/bench_linear_pareto.svg" alt="ComplexLinear Latency vs Relative L2 Error Pareto Frontier" width="100%"/>
</p>
<p align="center">
  <img src="assets/bench_v03_kernels.svg" alt="v0.3.0 CUDA Kernels Speedups and Crossover" width="100%"/>
</p>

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

## 5. v0.3.0 Kernels & WSL2 Linux `cufinufft 2.5.1` Head-to-Head (`RTX 3060`)

### 5.1 v0.3.0 CUDA Kernels ([`reports/bench/v03_speedups.json`](../reports/bench/v03_speedups.json), median CUDA event ms)

| Operation | Shape | Baseline (ms) | `cplx_torch` (ms) | Speedup |
|---|---|---:|---:|---:|
| `complex_attention[abs_flash_fp16]` fwd (causal) | `4x8x512x64` / `4x8x2048x64` | `3.097` / `47.796` (`abs` chunked) | `0.528` / `7.405` | **`5.86x` / `6.45x`** (`O(1)` VRAM) |
| `complex_attention[abs_flash_bf16]` fwd (causal) | `4x8x512x64` / `4x8x2048x64` | `3.097` / `47.796` (`abs` chunked) | `0.571` / `8.205` | **`5.42x` / `5.83x`** (`O(1)` VRAM) |
| `complex_attention[abs_flash]` TF32 fwd (causal) | `4x8x512x64` / `4x8x2048x64` | `3.097` / `47.796` (`abs` chunked) | `0.964` / `14.344` | **`3.21x` / `3.33x`** (`O(1)` VRAM) |
| `complex_attention[abs_flash_fp16]` fwd+bwd (causal) | `4x8x512x64` / `4x8x2048x64` | `7.936` / `131.285` (`abs` chunked) | `3.616` / `38.289` | **`2.19x` / `3.43x`** (tiled bwd) |
| `complex_attention[abs_flash_bf16]` fwd+bwd (causal) | `4x8x512x64` / `4x8x2048x64` | `7.936` / `131.285` (`abs` chunked) | `3.607` / `43.665` | **`2.20x` / `3.01x`** (tiled bwd) |
| `complex_attention[abs_flash]` TF32 fwd+bwd (causal) | `4x8x512x64` / `4x8x2048x64` | `7.936` / `131.285` (`abs` chunked) | `4.739` / `59.244` | **`1.67x` / `2.22x`** (tiled bwd) |
| `kb_nufft_3d_interp` / `kb_nufft_3d_spread` (`J=4`) | `B=4, grid=64^3, M=32768` | `23.130` / `26.423` (eager KB) | `0.743` / `1.418` | **`31.13x` / `18.63x`** (end-to-end `1.417`/`2.135 ms`) |
| `polar_quantize` (`polar8` / `polar16` / `phase8`) | `4096x1024` (`4.19M cfloat`, `G=64`) | `10.724` / `4.556` / `2.935` | `0.182` / `0.188` / `0.175` | **`58.84x` / `24.18x` / `16.76x`** |
| `polar_dequantize` (`polar8` / `polar16` / `phase8`) | `4096x1024` (`4.19M cfloat`, `G=64`) | `2.659` / `0.888` / `0.601` | `0.163` / `0.171` / `0.184` | **`16.33x` / `5.19x` / `3.27x`** |
| `hermitian_eigh[warp]` (`N=2` / `N=4` / `N=6`) | `B=4096` `cfloat` | `0.367` / `0.662` / `0.961` (`torch.linalg.eigh`) | `0.063` / `0.260` / `0.688` | **`5.79x` / `2.54x` / `1.40x`** |
| **`hermitian_eigh[warp]` (`N=8`)** | `B=4096` `cfloat` | `1.251` (`torch.linalg.eigh`) | `1.299` | **`0.96x` (`backend="auto"` uses cuSOLVER for `N > 6`)** |
| `spectral_filter_1d` (`L=64` / `128` / `256` / `512` / `1024`) | `64x64xL` `cfloat` | `0.105` / `0.131` / `0.231` / `0.440` / `0.880` (cuFFT) | `0.077` / `0.112` / `0.160` / `0.316` / `0.777` | **`1.37x` / `1.17x` / `1.45x` / `1.39x` / `1.13x`** |

### 5.2 WSL2 Linux Head-to-Head: `cplx_ops` (KB & v0.4.0 ES SMEM) vs `cufinufft 2.5.1` ([`reports/bench/cufinufft_wsl.json`](../reports/bench/cufinufft_wsl.json))

Measured on WSL2 Ubuntu (`RTX 3060`, `cupy 14.2.0`, `cufinufft 2.5.1`, pre-planned `cufinufft.Plan` objects, median ms over `n=25` reps):

| Transform & Tolerance / Width | Shape | v0.3 KB (ms) | v0.4 ES SMEM (ms) | `cufinufft 2.5.1` (ms) | Ratio (`cf / ES`) | ES `rel_l2_diff` vs `cufinufft` |
|---|---|---:|---:|---:|---:|---:|
| `nufft2d_fwd` (`eps=1e-4` / `J=4`) | `B=8, 256x256, M=65536` | `1.275` | `0.857` | **`0.514`** | `0.60x` (`cf` `1.67x` faster) | `1.00e-3` |
| `nufft2d_adj` (`eps=1e-4` / `J=4`) | `B=8, 256x256, M=65536` | `1.918` | `1.259` | **`1.174`** | `0.93x` (within `7%`) | `1.00e-3` |
| `nufft2d_fwd` (`eps=1e-6` / `J=6`) | `B=8, 256x256, M=65536` | `2.484` | `0.964` | **`0.544`** | `0.56x` (`cf` `1.77x` faster) | **`1.15e-5`** |
| `nufft2d_adj` (`eps=1e-6` / `J=6`) | `B=8, 256x256, M=65536` | `3.794` | `2.082` | **`1.725`** | `0.83x` (`cf` `1.21x` faster) | **`1.15e-5`** |
| `nufft3d_fwd` (`eps=1e-4` / `J=4`) | `B=4, 32x32x32, M=32768` | `1.198` | `0.731` | **`0.482`** | `0.66x` (`cf` `1.52x` faster) | `1.29e-3` |
| `nufft3d_adj` (`eps=1e-4` / `J=4`) | `B=4, 32x32x32, M=32768` | `1.639` | **`1.081`** | `1.705` | **`1.58x`** (`cplx` faster) | `1.29e-3` |
| `nufft3d_fwd` (`eps=1e-6` / `J=6`) | `B=4, 32x32x32, M=32768` | `3.223` | `0.947` | **`0.678`** | `0.72x` (`cf` `1.40x` faster) | **`1.31e-5`** |
| `nufft3d_adj` (`eps=1e-6` / `J=6`) | `B=4, 32x32x32, M=32768` | `6.335` | **`2.751`** | `6.788` | **`2.47x`** (`cplx` faster) | **`1.31e-5`** |

**Interpretation:** Replacing global-atomic Kaiser–Bessel spreading with v0.4.0 Exponential-of-Semicircle (`ES`) + spatial bin-sorted shared-memory tiles speeds up `cplx_ops` by `1.5x–3.4x` over v0.3.0 KB, beats `cufinufft 2.5.1` by **`1.58x–2.47x`** on 3D Type-1 adjoint, and closes 2D adjoint to within `7%–17%` of `cufinufft`. Pre-planned `cufinufft` remains `1.40x–1.77x` faster on 2D/3D Type-2 forward due to its fused in-place cuFFT plan vs our CuPy `fftshift/ifftshift` wrapper.

### 5.3 v0.4.0 Algorithmic Upgrades ([`reports/bench/v04_speedups.json`](../reports/bench/v04_speedups.json))

Measured on `RTX 3060` (`sm_86`, PyTorch `2.15.0+cu132`, median CUDA event timing over `n=20` reps; `n=10` for `2048²` FP64):

| Upgrade & Workload | `cplx_torch` v0.4.0 (ms) | Baseline (ms) | Speedup | Accuracy / Throughput |
|---|---:|---:|---:|---|
| **Ozaki-II INT8-TC FP64** (`complex_linear`, `512×512`) | **`5.502`** | `6.187` (cuBLAS `complex128`) | **`1.12x`** | `rel_l2 = 7.15e-16` |
| **Ozaki-II INT8-TC FP64** (`complex_linear`, `1024×1024`) | **`18.674`** | `48.294` (cuBLAS `complex128`) | **`2.59x`** | `rel_l2 = 1.55e-15` |
| **Ozaki-II INT8-TC FP64** (`complex_linear`, `2048×2048`) | **`91.066`** | `382.861` (cuBLAS `complex128`) | **`4.20x`** | `rel_l2 = 2.17e-15` |
| **ES SMEM 2D NUFFT** (`J=4` / `J=6` fwd, `8×256²`, `M=65k`) | **`1.048` / `1.144`** | `1.470` / `2.575` (v0.3 KB) | **`1.40x` / `2.25x`** | 32-pt Gauss–Legendre ES deapo |
| **ES SMEM 2D NUFFT Adj** (`J=4` / `J=6`, `8×256²`, `M=65k`) | **`1.679` / `2.048`** | `2.634` / `4.247` (v0.3 KB) | **`1.57x` / `2.07x`** | Zero global-atomic contention |
| **ES SMEM 3D NUFFT** (`J=4` / `J=6` fwd, `4×32³`, `M=32k`) | **`0.790` / `1.058`** | `1.394` / `3.394` (v0.3 KB) | **`1.77x` / `3.21x`** | `8×8×8` brick SMEM cache |
| **ES SMEM 3D NUFFT Adj** (`J=4` / `J=6`, `4×32³`, `M=32k`) | **`1.313` / `3.040`** | `2.086` / `6.206` (v0.3 KB) | **`1.59x` / `2.04x`** | `2.47x` vs `cufinufft` on WSL2 |
| **Brent–Luk Warp `eigh`** (`B=4096`, `N=2 / 4 / 6 / 8`) | **`0.069 / 0.144 / 0.269 / 0.417`** | `0.353 / 0.599 / 0.933 / 1.258` (cuSOLVER) | **`5.15x / 4.15x / 3.46x / 3.02x`** | `auto` covers `1 <= N <= 8` |
| **Decoupled Look-Back `diag_scan`** (`B=4, D=64, T=4096 / 16384`) | **`1.275` / `1.489`** | Single-pass multi-block | — | `19.7` / **`67.6 GB/s`** effective |

---

## 6. C++ Scalar `<cplx/*.hpp>` Throughput (`RTX 3060`, `sm_86`)

From [`reports/bench/bench_ops_rtx3060.json`](../reports/bench/bench_ops_rtx3060.json) (`410` records, Windows), [`reports/bench/v04_bench_ops_wsl.json`](../reports/bench/v04_bench_ops_wsl.json) (`410` records, WSL2 v0.4.0), and [`docs/cost_table.md`](cost_table.md):
- **Wins in default IEEE-safe `cplx` (`f32`):** `exp` (`0.0181` vs `cudastd` `0.0204` Win / `0.0246` WSL ns/op), `sin` (`0.0218` vs `0.0243` Win / `0.0217` vs `0.0284` WSL), `cos` (`0.0217` vs `0.0225` Win / `0.0265` WSL), `tan` (`0.0228` vs `0.0260` Win / `0.0257` WSL), `div` (`0.0216` vs `0.0262` Win / `0.0215` vs `0.0230` WSL), plus `f64 exp` (`0.5687` vs `0.6580` Win / `0.5788` vs `0.6640` WSL) and full `f16`/`bf16` support (`0.0085–0.0488` ns/op outside `pow`, where `cudastd` provides no complex trig/exp).
- **Pure-FP32 `df32` `pow` (`f16`/`bf16`/`f32`):** In v0.4.0, streamlining the compensated polynomial tail lowered `cplx::pow(cfloat)` further to **`0.3055 ns/elem`** (`mem`) / **`0.3193 ns/elem`** (`cmp`) on WSL2 (`1.08x–1.14x` faster than v0.3.0 `0.3454 ns/op` and **`7.2x`** faster than the original FP64 path `2.3036 ns/op`) with `0` Annex G mismatches and `max_err_u <= 1.071 u`. It remains `~7.6x` slower than `cudastd` (`0.0419 ns/elem` `cmp`, which fails `117`/`336` Annex G checks).
- **Opt-in `cplx::fast` recovery (`f32`):** `cplx::fast::pow(cfloat)` runs at **`0.0192 ns/op`** (Windows) / **`0.0238 ns/op`** (WSL) (**`13.4x–17.0x` faster than `cplx`, `1.54x–1.96x` faster than `cudastd`**); all `21` `cplx::fast` entries clear `>= 1.30x` vs `cplx` and beat `cudastd` across `div`, `abs`, `exp`, `sin`, `cos`, `tan`, `asin`, `acos`, and `atan` (`0.0187` vs `0.0267` Win).

---

## 7. Explicit Summary of Where `cplx` / `cplx_torch` Loses or Ties

1. **Pre-planned `cufinufft 2.5.1` on Linux:** `1.40x–1.77x` faster than v0.4.0 `EsNufft` on 2D/3D Type-2 forward and `1.07x–1.21x` faster on 2D adjoint (`cplx_ops` wins `1.58x–2.47x` on 3D adjoint and `3.5x–13.7x` vs `torchkbnufft`).
2. **`hermitian_eigh[warp]` for `N > 8`:** Warp-register Jacobi covers `1 <= N <= 8` (`3.02x–5.15x` speedup over cuSOLVER via Brent–Luk round-robin parallelism); `backend="auto"` delegates `N > 8` to cuSOLVER `torch.linalg.eigh`.
3. **Ozaki-II INT8-TC FP64 on small matrices (`M, N, K < 512`) or data-center FP64 GPUs:** On consumer GPUs (`RTX 3060` 1:64 FP64:FP32 ratio), Ozaki-II breaks even around `512×512` (`1.12x`) and reaches `4.20x` at `2048×2048`; on tiny matrices or H100/B200 with high-throughput hardware FP64 Tensor Cores, standard `precision="native"` is preferred.
4. **`complex_attention(..., score_mode="abs_simt")`** (`50.225` / `202.789 ms`) is `~5.6x–5.8x` slower than chunked Tensor Core (`score_mode="abs"`) because it runs exact FP32 SIMT without Tensor Cores; use `score_mode="abs_flash_fp16"` (`5.86x–6.45x` fwd, `2.19x–3.43x` fwd+bwd) or `"abs_flash_bf16"` / `"abs_flash"` instead.
5. **`ComplexSpectralConv2d`** in FP32 (`1.06x`) or `3m_bf16` with FP32 FFT (`0.99x`) gives minimal gain because 2D cuFFT dominates; `precision="3m_fp16", fft_fp16=True` recovers `1.19x` on power-of-2 grids.
6. **`vsa.fhrr_multibind`** (`0.93x` at `128x16x10k`) is ~7% slower than PyTorch `torch.prod` when GDDR6 bandwidth is already saturated.
7. **`ComplexLinear(..., precision="native")`** (`9.871 ms` vs `9.768 ms`) and **`ModMaxPool2d` (`8x32x64x64` fwd+bwd)** (`0.439 ms` vs `complextorch` `0.421 ms`) tie within CI95; **`3m_fp16_fast`** (`2.821 ms` mean, `2.637 ms` median) matches `3m_fp16` (`2.809 ms`) on RTX 3060 at `2048x2048`.
8. **Default IEEE-safe `cplx::pow(cfloat)`** (`0.3055–0.3193 ns/elem`) is `~7.6x` slower than `cuda::std::complex` unless using `cplx::fast::pow` (`0.0192–0.0238 ns/elem`).
