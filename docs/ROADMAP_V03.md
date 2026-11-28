# `cplx` / `cplx_torch` v0.3.0 Engineering Roadmap

Persistent step-by-step plan for the v0.3.0 release milestone. Every item follows `GEMINI.md` integrity rules: zero fake numbers, zero threshold loosening, real GPU execution & verification, and honest reporting of any non-win or hardware/privilege limit.

## 1. Documentation Visuals & Packaging Infrastructure
- [x] Fix `README.md` architecture diagram so text is large, crisp, and readable on GitHub ([`docs/assets/architecture.svg`](assets/architecture.svg)).
- [x] Add CMake `install()` rules (`cplxConfig.cmake`, `cplxConfigVersion.cmake`, `cplxTargets.cmake`) in `CMakeLists.txt` + `cmake/cplxConfig.cmake.in`; verified real `cmake --install` + external `find_package(cplx CONFIG REQUIRED)` consumer build (`scripts/verify_cmake_install.sh` -> `CONSUMER_FIND_PACKAGE_OK`).
- [x] Upgrade `.github/workflows/` with full CI (`compile.yml` covering Linux/Windows C++20 host + CUDA portable multi-arch + CMake install check) and prebuilt Python 3.11+ `abi3` wheel release workflow (`wheels.yml`).

## 2. WMMA Flash Modulus Attention v2 (`abs_flash`: FP16/BF16 + Tiled Backward)
- [x] Extend `cplx_attn_abs_fwd_lse` in `src/ops_wave_vsa_geom.cu` to output log-sum-exp `L [B, H, Q]` and support **FP16 (`16x16x16`, `sm_75+`) / BF16 (`16x16x16`, `sm_80+`) / TF32 (`16x16x8`, `sm_80+`) WMMA** tiles.
- [x] Implement `cplx_attn_abs_bwd` tiled FlashAttention-2 backward kernel (`dQ, dK, dV` recomputing `P_ij` from saved `L` with `O(1)` VRAM) + C ABI (`include/cplx/c_api.h`) + DLPack bridge (`python/csrc/cplx_dlpack.c`) + PyTorch autograd (`python/cplx_torch/spectral.py`).
- [x] Verify forward + backward gradients against PyTorch autograd across causal/non-causal, TF32/FP16/BF16, `D=64` & `D=128`, non-multiple `S=65`; benchmarked in `reports/bench/v03_speedups.json` (`5.68x` fwd, `3.31x` fwd+bwd at `4x8x2048x64` FP16).

## 3. PyTorch `torch.library.custom_op` + `register_fake` Integration
- [x] Add `python/cplx_torch/_custom_ops.py` registering core `cplx_ops` kernels under `cplx_torch::*` (`modrelu`, `cardioid`, `zrelu`, `split_gelu`, `spectral_filter_1d`) with `@torch.library.custom_op`, `@register_fake`, and `@register_autograd`.
- [x] Verify with `torch.library.opcheck` (`test_schema`, `test_autograd_registration`, `test_faketensor`) on both CPU and CUDA.

## 4. 3D MRI NUFFT (`KbNufft3d` / `KbNufft3dAdjoint`) & Linux `cufinufft` Benchmark
- [x] Implement fused 3D Kaiser-Bessel NUFFT interpolation (`cplx_nufft3d_interp`) and adjoint spreading (`cplx_nufft3d_spread`) CUDA kernels in `src/ops_domains_ext.cu` + C ABI + DLPack bridge + CPU fallback + `KbNufft3d` / `KbNufft3dAdjoint` in `python/cplx_torch/mri.py`.
- [x] Verify 3D NUFFT accuracy against exact 3D DFT oracle (`rel_l2_err < 5e-4` at `J=6`) and autograd adjoint parity; benchmarked `32.12x` interp / `18.47x` spread vs eager KB.
- [x] Install & benchmark `cufinufft 2.5.1` inside WSL2 Ubuntu (`bench/bench_cufinufft_wsl.py` -> `reports/bench/cufinufft_wsl.json`), closing `C14` honestly (`rel_l2_diff <= 8.97e-6` at `J=6`; `cufinufft` `2.0x–4.5x` faster on 2D & 3D fwd, `cplx_ops` `1.07x–1.18x` faster on 3D adjoint).

## 5. Batched Small-Matrix Hermitian `eigh`, Polar Quantization, & First-Class CuPy API
- [x] Implement warp-cooperative batched Hermitian eigendecomposition (`cplx_hermitian_eigh`, Cyclic Jacobi for `1 <= N <= 16`) in `src/ops_domains_ext.cu` + `python/cplx_torch/linalg.py` (`hermitian_eigh`, `unitary_polar_project`). Verified `V @ diag(w) @ V^H == A`, `V^H V == I`, autograd, and benchmarked (`5.70x` at `N=2`, `2.52x` at `N=4`, `1.40x` at `N=6`; `backend="auto"` delegates `N > 6` to cuSOLVER).
- [x] Implement fused polar/phase-amplitude quantization (`cplx_polar_quantize`, `cplx_polar_dequantize`: `polar8`, `polar16`, `phase8`) in `src/ops_domains_ext.cu` + `python/cplx_torch/quant.py` (`polar_quantize`, `polar_dequantize`, `ComplexPolarQuantLinear`). Verified CUDA/CPU parity, SNR, and throughput (`3.64x–21.91x`).
- [x] Add first-class zero-copy CuPy wrapper `python/cplx_torch/cupy_api.py` (importable without PyTorch); tested with real `cupy-cuda13x`.

## 6. Fused Shared-Memory FFT Spectral Block
- [x] Implement fused shared-memory radix-2 1D FFT + spectral multiply + iFFT CUDA kernel (`cplx_spectral_filter_1d_fused`) for `L in {32, 64, 128, 256, 512, 1024}` eliminating intermediate global-memory round-trips + `spectral_filter_1d` / `ComplexSpectralFilter1d`.
- [x] Verified exact parity (`atol <= 2e-5`) and autograd vs `torch.fft.ifft(torch.fft.fft(x) * h)`; benchmarked honestly against cuFFT (`1.12x–1.44x` for `L=128..1024`, `0.83x` at `L=64`).

## 7. End-to-End Examples, Auto-Generated Benchmark SVG Charts, Full Verification & Push
- [x] Add & run all 4 end-to-end GPU examples in `examples/`:
  - `01_mri_kspace_recon.py` (`2D PSNR=25.84 dB`, `3D PSNR=26.42 dB`)
  - `02_complex_transformer_lru.py` (`abs_flash_fp16`, `85,056 complex tokens/s`, loss `3.72 -> 0.36`)
  - `03_speech_deep_filter.py` (`ComplexDeepFilter`, SI-SDR `0.20 dB -> 7.64 dB`, `+7.44 dB`)
  - `04_magnet_directed_gnn.py` (`MagNetConv`, `||L_q - L_q^H||_inf = 0.00e+00`, held-out test acc `93.8%`)
- [x] Add `scripts/gen_charts.py` generating crisp SVG benchmark charts in `docs/assets/` directly from `reports/bench/*.json` (zero hardcoded numbers), embedded in `README.md` & `docs/benchmarks.md`.
- [x] Re-run full verification (Windows & WSL CI, portable builds, `pytest tests/python`, `test_docs.py`), update all docs & `CLAIMS.md`, commit cleanly, and push to GitHub.
