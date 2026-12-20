# Public API Reference

This project exposes two API tiers:
1. **C++20 / CUDA (`include/cplx/*.hpp` & `<cplx/c_api.h>`)** — header-only complex math, hypercomplex algebras, complex geometry, RAII CUDA runtime helpers, optional dynamic `cuBLAS`/`cuFFT` wrappers, and C++/C bindings to `cplx_ops`.
2. **Python (`python/cplx_torch/`)** — autograd-enabled PyTorch modules and functional ops backed by `cplx_ops` via zero-copy DLPack (`_cplx_dlpack` Limited-ABI extension).

---

## Part 1: C++20 & CUDA Headers (`include/cplx/`)

### Header Inventory

| Header | Contents | Standalone | CUDA Required |
|---|---|---|---|
| [`<cplx/complex.hpp>`](../include/cplx/complex.hpp) | Umbrella core math header (`type`, `arith`, `parts`, `classify`, `expfam`, `trig`; excludes `fast`, `interop`, `algebras`, `geometry`, `ops`, `runtime`, `linalg`) | Yes | No |
| [`<cplx/type.hpp>`](../include/cplx/type.hpp) | `complex<T>`, aliases (`chalf`, `cbf16`, `cfloat`, `cdouble`), `real()`, `imag()`, `conj()`, `complex_cast` | Yes | No (`f16`/`bf16` need CUDA headers) |
| [`<cplx/arith.hpp>`](../include/cplx/arith.hpp) | Unary `+`/`-`, binary `+`, `-`, `*`, `/`, compound assignments, mixed complex-scalar ops, `fma`, `rcp` | Yes | No |
| [`<cplx/parts.hpp>`](../include/cplx/parts.hpp) | `norm`, `abs`, `arg`, `polar`, `cis`, `proj`, `sgn` | Yes | No |
| [`<cplx/classify.hpp>`](../include/cplx/classify.hpp) | `isfinite`, `isinf`, `isnan`, `isnormal`, `operator==`, `operator!=` | Yes | No |
| [`<cplx/expfam.hpp>`](../include/cplx/expfam.hpp) | `exp`, `expm1`, `log`, `log10`, `log1p`, `sqrt`, `pow` | Yes | No |
| [`<cplx/trig.hpp>`](../include/cplx/trig.hpp) | `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `asin`, `acos`, `atan`, `asinh`, `acosh`, `atanh` | Yes | No |
| [`<cplx/fast.hpp>`](../include/cplx/fast.hpp) | Opt-in `cplx::fast` (`>= 1.30x` `f32` speedup ops for well-conditioned finite inputs) | Yes | No |
| [`<cplx/interop.hpp>`](../include/cplx/interop.hpp) | Zero-cost conversions with `cuComplex`, `cuda::std::complex`, `thrust::complex`, `std::complex` | Yes | Conditional |
| [`<cplx/algebras.hpp>`](../include/cplx/algebras.hpp) | `split_complex<T>`, `boost_rotor`, `dual<T>`, `dual_complex<T>`, `quaternion<T>`, `slerp`, `dual_quaternion<T>` | Yes | No |
| [`<cplx/geometry.hpp>`](../include/cplx/geometry.hpp) | `cplx::geom`: Mobius/Riemann sphere, Cayley maps, Poincare disk, CP^1 Fubini-Study, Bloch vector | Yes | No |
| [`<cplx/tensor.hpp>`](../include/cplx/tensor.hpp) | `dtype_traits<T>`, `tensor_view<T>`, `planar_view<T>`, `to_desc()` for `cplx_c_api` | Yes | Conditional (`__half`/`__nv_bfloat16`) |
| [`<cplx/runtime.hpp>`](../include/cplx/runtime.hpp) | `cuda_error`, `CPLX_CUDA_CHECK`, `cuda_stream`, `cuda_event`, `device_buffer<T>` | Yes | Yes |
| [`<cplx/c_api.h>`](../include/cplx/c_api.h) | Pure C ABI (`cplx_dtype_t`, `cplx_tensor_desc_t`, all `cplx_*` kernel entrypoints) | Yes | Runtime DLL/SO |
| [`<cplx/ops.hpp>`](../include/cplx/ops.hpp) | Header-only C++ wrappers (`cplx::ops::*`) throwing `std::runtime_error` on non-zero `c_api.h` status | Yes | Yes (`cplx::ops`) |
| [`<cplx/linalg.hpp>`](../include/cplx/linalg.hpp) | Dynamic `dlopen`/`LoadLibraryA` loaders `cplx::linalg::cublas_api` and `cufft_api` (RAII `shared_ptr`, CUDA 13/12/11 + `CUDA_PATH`, `exec_checked_bytes` overlap guard; `IMPLEMENTED`) | Yes | Yes |

Internal implementation details live in [`include/cplx/detail/config.hpp`](../include/cplx/detail/config.hpp), [`fp_traits.hpp`](../include/cplx/detail/fp_traits.hpp), and [`backend.hpp`](../include/cplx/detail/backend.hpp).

### Core Types & Concepts (`<cplx/type.hpp>`, `<cplx/detail/fp_traits.hpp>`)

```cpp
namespace cplx {
enum class round_mode : std::uint8_t { nearest_even, toward_zero, upward, downward };

template <typename T>
concept real_scalar = /* __half, __nv_bfloat16 (when CUDA FP16/BF16 headers active), */ float, double;

template <real_scalar T>
struct complex {
    T re;
    T im;
    constexpr T real() const noexcept;
    constexpr T imag() const noexcept;
};

using cfloat  = complex<float>;
using cdouble = complex<double>;
#if CPLX_HAS_CUDA_FP16
using chalf   = complex<__half>;         // 4-byte aligned, CUDA / CUDA-header builds
#endif
#if CPLX_HAS_CUDA_BF16
using cbf16   = complex<__nv_bfloat16>;  // 4-byte aligned, CUDA / CUDA-header builds
#endif
}
```

- **Implicit widening:** `chalf` / `cbf16` convert implicitly to `cfloat` and `cdouble`; `cfloat` converts implicitly to `cdouble`.
- **Explicit narrowing & cross-16-bit:** `cdouble -> cfloat`, `cfloat -> chalf/cbf16`, `chalf <-> cbf16` require `static_cast` or `cplx::complex_cast<To>(z, mode)` with optional `cplx::round_mode`.

### Default Annex G Math Operations (`namespace cplx`)

- **Arithmetic (`<cplx/arith.hpp>`):** `+z`, `-z`, `a + b`, `a - b`, `a * b`, `a / b`, `+=`, `-=`, `*=`, `/=` (both complex-complex and complex-scalar), `cplx::fma(a, b, c)`, `cplx::rcp(z)`.
- **Parts & classification (`<cplx/parts.hpp>`, `<cplx/classify.hpp>`):** `cplx::real(z)`, `cplx::imag(z)`, `cplx::conj(z)`, `cplx::norm(z)`, `cplx::abs(z)`, `cplx::arg(z)`, `cplx::polar(rho, theta)`, `cplx::cis(theta)`, `cplx::proj(z)`, `cplx::sgn(z)`, `cplx::isfinite(z)`, `cplx::isinf(z)`, `cplx::isnan(z)`, `cplx::isnormal(z)`, `==`, `!=`.
- **Exponentials & roots (`<cplx/expfam.hpp>`):** `exp`, `expm1`, `log`, `log10`, `log1p`, `sqrt`, `pow(z, w)`, `pow(z, real_p)`, `pow(real_x, w)`.
- **Trig & hyperbolic (`<cplx/trig.hpp>`):** `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `asin`, `acos`, `atan`, `asinh`, `acosh`, `atanh`.

### Opt-in Fast Namespace (`<cplx/fast.hpp>`, `namespace cplx::fast`)

Contains strictly the `20` complex functions (across `21` benchmark entries including real-exponent `pow`) clearing `>= 1.30x` `f32` compute speedup over default `cplx::` on RTX 3060 (`sm_86`, [`docs/cost_table.md`](cost_table.md)):
- **Basic:** `fast::div`, `fast::rcp`, `fast::abs`
- **Exp/Log/Pow:** `fast::exp`, `fast::log`, `fast::log10`, `fast::log1p`, `fast::pow(z, w)`, `fast::pow(z, p)`, `fast::pow(x, w)`
- **Trig/Hyp & Inverses:** `fast::sin`, `fast::cos`, `fast::tan`, `fast::sinh`, `fast::cosh`, `fast::tanh`, `fast::asin`, `fast::acos`, `fast::atan`, `fast::asinh`, `fast::acosh`, `fast::atanh`

> [!WARNING]
> `cplx::fast` omits overflow/underflow scaling, Kahan error compensation, and C99 Annex G `Inf`/`NaN` boundary recovery. Use only on well-conditioned finite inputs bounded away from branch cuts, poles, overflow, and subnormals.

### Hypercomplex Algebras & Complex Geometry (`<cplx/algebras.hpp>`, `<cplx/geometry.hpp>`)

- **`<cplx/algebras.hpp>` (`namespace cplx`):**
  - `split_complex<T>` (`j^2 = +1`, `norm2() = x^2 - y^2`), `exp(split_complex)`, `boost_rotor(rapidity)`
  - `dual<T>` and `dual_complex<T>` (`eps^2 = 0`, `+ - * /`, plus `exp`, `log`, `sin`, `cos`, `sqrt` on `dual_complex`)
  - `quaternion<T>` (`identity`, `conj`, `norm2`, `norm`, `normalized`, `+ - *`, `inverse`, `rotate_vec3`), `slerp(q0, q1, t)`
  - `dual_quaternion<T>` (`from_rotation_translation`, `*`, `transform_point`)
- **`<cplx/geometry.hpp>` (`namespace cplx::geom`):**
  - Conformal / Riemann sphere: `mobius_matrix<T>`, `mobius_eval(a, b, c, d, z)` (power-of-2 rescaled), `cross_ratio(z1, z2, z3, z4)`, `to_riemann_sphere`, `from_riemann_sphere`, `cayley_disk_to_uhp`, `cayley_uhp_to_disk`, `joukowsky`
  - Poincare disk (curvature `-c`): `poincare_add`, `poincare_dist`, `poincare_gyr`, `poincare_exp`, `poincare_log`, `poincare_parallel_transport`
  - Projective / Qubit: `fubini_study_cp1_dist`, `bloch_vector`

### Tensor Descriptors, CUDA Runtime, `cplx_ops`, and `linalg.hpp`

- **`<cplx/tensor.hpp>` & `<cplx/c_api.h>`:** `cplx::tensor_view<T>` (`contiguous_1d`, `contiguous_2d`, `contiguous_3d`, `numel`, `is_contiguous`, `is_aligned`, `to_desc()`), `cplx::planar_view<T>`, `cplx::dtype_traits<T>`, and C enum `cplx_dtype_t` (`F16`, `BF16`, `F32`, `F64`, `CHALF`, `CBF16`, `CFLOAT`, `CDOUBLE`, `I32`, `U8`). Note `CPLX_MAX_RANK` / `k_max_tensor_rank = 8`.
- **`<cplx/runtime.hpp>`:** RAII wrappers `cplx::cuda_stream`, `cplx::cuda_event`, `cplx::device_buffer<T>`, and `CPLX_CUDA_CHECK(expr)` throwing `cplx::cuda_error`.
- **`<cplx/ops.hpp>` (`namespace cplx::ops`):** Typed `tensor_view` wrappers around `cplx_ops` for `modrelu_{fwd,bwd}`, `cardioid_{fwd,bwd}`, `zrelu_{fwd,bwd}`, `crelu_{fwd,bwd}`, `rotary_{fwd,bwd}`, `layernorm_{fwd,bwd}`, `rmsnorm_{fwd,bwd}`, `diag_scan_{fwd,bwd}`, `split_to_planar`, `combine_4m`, `spectral_gather_2d`, `spectral_scatter_2d`, `attn_abs_fwd`, `cis`, `angular_spectrum_fwd`, `greens_3d_fwd`, `fhrr_bundle_norm`, `fhrr_multibind`, `fhrr_power`, `mobius_eval`, `poincare_dist_matrix`, `fubini_study_cp1_matrix`, `quat_mul`, `quat_rotate`, `split_gelu_{fwd,bwd}`, `mod_silu_{fwd,bwd}`, `mod_tanh_{fwd,bwd}`, `mod_swiglu_fwd`, `dropout_{fwd,bwd}`, `softmax_fwd`, `split_3m`, `combine_3m`, `nufft2d_interp`, `nufft2d_spread`, `sar_bp_2d`, `hermitian_gram_solve`, `quantum_gate_1q`, `quantum_gate_2q`, and `quantum_pauli_exp`. (Additional C ABI functions in [`c_api.h`](../include/cplx/c_api.h): `cplx_attn_abs_fwd_lse`, `cplx_attn_abs_bwd`, `cplx_nufft3d_interp`, `cplx_nufft3d_spread`, `cplx_hermitian_eigh`, `cplx_polar_quantize`, `cplx_polar_dequantize`, `cplx_spectral_filter_1d_fused`, `cplx_rf_memory_poly_*`, `cplx_deep_filter_2d_*`, `cplx_batch_norm_*`, `cplx_group_norm_*`, `cplx_mod_maxpool2d_*`, `cplx_avgpool2d_*`, `cplx_softmax_bwd`, `cplx_mod_swiglu_bwd`, `cplx_poincare_add`, `cplx_quat_slerp`, `cplx_split_*`, `cplx_dual_complex_exp`, `cplx_row_norm`.)
- **`<cplx/linalg.hpp>` (`namespace cplx::linalg`):** `cublas_api::try_load()` (`gemm_ex`) and `cufft_api::try_load()` (`exec_checked` / `exec_checked_bytes` rejecting overlapping `work_area` with `in`/`out`, RAII `shared_ptr` cleanup, CUDA 13/12/11 + `CUDA_PATH` search). Runtime verified in [`tests/unit/test_linalg.cu`](../tests/unit/test_linalg.cu) (`153/153` assertions with `CPLX_REQUIRE_LINALG=1`).

### Interoperability & Compiler Requirements

- **`<cplx/interop.hpp>`:** `from_cu`/`to_cu`, `from_cuda_std`/`to_cuda_std`, `from_thrust`/`to_thrust` (guarded against `<windows.h>` `min`/`max` macros), `from_std`/`to_std` (host-only).
- **Minimum standard:** C++20 (`__cplusplus >= 202002L` or MSVC `_MSVC_LANG >= 202002L`; MSVC CUDA builds require `/Zc:__cplusplus` and `/Zc:preprocessor`, enabled automatically via CMake target `cplx::cplx`).
- **Host IEEE-754 enforcement:** Host C++ translation units compiling with `-ffast-math` or `/fp:fast` fail compilation with `#error`.
- **No-CUDA host mode:** Compiling `.cpp` without CUDA headers exposes `cfloat`, `cdouble`, math ops, `fast`, `algebras`, `geometry`, and `std::complex` interop. Defining `-DCPLX_DISABLE_CUDA_TYPES` forces host-only mode.

---

## Part 2: Python `cplx_torch` API (`python/cplx_torch/`)

All ops accept PyTorch complex tensors (`torch.complex32`, `torch.complex64`, `torch.complex128`) as well as planar-pair `bfloat16` tensors shaped `(..., 2)` (`cbf16`), which `is_cbf16()` / `is_complex_like()` handle throughout [`functional.py`](../python/cplx_torch/functional.py) and [`nn.py`](../python/cplx_torch/nn.py). On CUDA tensors with `cplx_ops` loaded, ops dispatch zero-copy through `_cplx_dlpack`; on CPU tensors (or CPU-only installs via `CPLX_CPU_ONLY=1`), ops fall back automatically to pure-PyTorch implementations in [`_cpu_fallback.py`](../python/cplx_torch/_cpu_fallback.py). Inspect runtime hardware capabilities via [`device.py`](../python/cplx_torch/device.py) (`gpu_info()`, `supports_bf16_tensor_cores()`, `supports_wmma_flash_attention()`), or check the native shared library via `cplx_torch.load_native()`.

### Core Neural Network Modules & Functional Ops (`nn`, `functional`, `init`, `optim`, `losses`, `device`)

- **Linear & Convolutions (`precision` dispatch):**
  - `ComplexLinear` / `complex_linear(x, weight, bias=None, precision="auto")`
  - `ComplexConv1d` / `complex_conv1d`, `ComplexConv2d` / `complex_conv2d`, `ComplexDepthwiseConv2d`, `ComplexConvTranspose2d` / `complex_conv_transpose2d`
  - **Precision options:**
    - `"auto"`: for `complex_linear`, routes `complex32` -> 4M `fp16`, `cbf16` -> 4M `bf16` (guarded on `sm_75` Turing without BF16 Tensor Cores), `cfloat`/`cdouble` -> `torch.nn.functional.linear`. For `complex_conv1d`/`conv2d`/`conv_transpose2d`, routes `complex32` -> 3M `fp16`, `cbf16` -> 3M `bf16`, `cfloat`/`cdouble` -> `torch.nn.functional.conv*`.
    - `"native"`: calls PyTorch `F.linear` / `F.conv*` directly (note: `complex_linear(..., precision="native")` raises `TypeError` on `complex32` and `cbf16`).
    - Explicit Tensor Core `4M`: `"fp16"`, `"f16"`, `"fp16_fast"` (enables `allow_fp16_reduced_precision_reduction`), `"bf16"`, `"tf32"`, `"f32"`.
    - Explicit Gauss `3M` (~25% fewer GEMMs): `"3m_fp16"`, `"3m_f16"`, `"3m_fp16_fast"`, `"3m_bf16"`, `"3m_tf32"`, `"3m_f32"` (scoped `allow_tf32=False` IEEE FP32 Gauss 3M).
  - `ComplexCayleyLinear` / `cayley_unitary(skew_matrix, eps=1e-6)`: unitary transform `(I - A)(I + A)^{-1}`.
  - Low-level tensor helpers: `split_to_planar`, `combine_4m`, `split_3m`, `combine_3m`.
- **Activations, Dropout, Softmax, Pooling:**
  - `ComplexModReLU` / `modrelu`, `ComplexCardioid` / `cardioid`, `ComplexZReLU` / `zrelu`, `ComplexCReLU` / `crelu`, `ComplexGELU` / `split_gelu`, `ComplexSiLU` / `mod_silu`, `ComplexModTanh` / `mod_tanh`, `ComplexSwiGLU` / `mod_swiglu`
  - `ComplexDropout` / `complex_dropout`, `ComplexDropout2d` / `complex_dropout2d`
  - `ComplexSoftmax` / `complex_softmax(z, dim=-1, tau=1.0, phase_preserve=True, eps=1e-12)` (`phase_preserve=False` returns real `float32` probabilities)
  - `ComplexModMaxPool2d` / `mod_max_pool2d`, `ComplexAvgPool2d` / `complex_avg_pool2d`, `ComplexAdaptiveAvgPool2d` / `complex_adaptive_avg_pool2d`
- **Normalization & Sequence Blocks (`nn`, `functional`):**
  - `ComplexBatchNorm1d`, `ComplexBatchNorm2d` / `complex_batch_norm` (`2x2` Trabelsi covariance whitening)
  - `ComplexGroupNorm` / `complex_group_norm`, `ComplexInstanceNorm2d` / `complex_instance_norm`
  - `ComplexLayerNorm` / `complex_layernorm` (`[D, 3]` whitening `gamma`, complex `beta`)
  - `ComplexRMSNorm` / `complex_rmsnorm` (real or complex per-feature `gamma`)
  - `ComplexRotary` / `rotary(z, cos_t, sin_t)`
  - `complex_diag_scan(a, u, h0=None, t_inner=False)` and `ComplexLRUBlock` (Linear Recurrent Unit over `[B, T, D]` or `[B, D, T]`)
  - `ComplexTransformerBlock(d_model, num_heads, ffn_dim=None, score_mode="real", dropout=0.0, precision="auto")`
- **Initialization, Optimizer, Losses:**
  - [`init.py`](../python/cplx_torch/init.py): `complex_kaiming_normal_`, `complex_xavier_normal_`, `complex_xavier_uniform_`, `complex_unitary_` (supports both complex dtypes and `cbf16`)
  - [`optim.py`](../python/cplx_torch/optim.py): `ComplexAdamW(..., phase_equivariant=True)` (tracks scalar Wirtinger `|g|^2` second moment when `phase_equivariant=True`, supporting `complex32`/`64`/`128` and `cbf16`)
  - [`losses.py`](../python/cplx_torch/losses.py): `complex_mse_loss`, `phase_aware_loss`, `si_sdr_loss`, `multi_resolution_stft_loss`

### Domain Modules

| Module | Key Public Classes & Functions |
|---|---|
| [`spectral.py`](../python/cplx_torch/spectral.py) | `spectral_gather_2d`, `spectral_scatter_2d`, `spectral_filter_1d` (fused shared-memory Radix-2 FFT-mul-IFFT for `L in {32..1024}` on CUDA), `ComplexSpectralFilter1d`, `ComplexSpectralConv1d`, `ComplexSpectralConv2d(..., precision="cfloat", fft_fp16=False)`, `ComplexAttention`, `complex_attention(q, k, v, score_mode="real", causal=False, scale=None)` where `score_mode` is `"real"` (Flash SDPA), `"abs"` (chunked Tensor Core `\|Q K^H\|`), `"abs_flash"` (TF32 WMMA Flash fwd + tiled bwd, `sm_80+`), `"abs_flash_fp16"` (FP16 `16x16x16` WMMA Flash fwd + tiled bwd, `sm_75+`), `"abs_flash_bf16"` (BF16 `16x16x16` WMMA Flash fwd + tiled bwd, `sm_80+`), or `"abs_simt"` (exact FP32 SIMT `O(1)` workspace) |
| [`linalg.py`](../python/cplx_torch/linalg.py) | `hermitian_eigh(A, max_sweeps=15, backend="auto")` (warp-cooperative Cyclic Jacobi kernel for small matrices `1 <= N <= 6` in `"auto"` or up to `16` with `backend="warp"`, cuSOLVER fallback for larger `N`), `unitary_polar_project(W, eps=1e-6)` |
| [`quant.py`](../python/cplx_torch/quant.py) | `polar_quantize(z, group_size=64, mode="polar8"|"polar16"|"phase8")`, `polar_dequantize`, `ComplexPolarQuantLinear` (weight-only polar quantization, `from_complex_linear()`) |
| [`_custom_ops.py`](../python/cplx_torch/_custom_ops.py) | `register_custom_ops()` (auto-called on import): registers `torch.ops.cplx_torch.{modrelu, cardioid, zrelu, split_gelu, spectral_filter_1d}` with `register_fake` and `register_autograd` (verified with `torch.library.opcheck`) |
| [`cupy_api.py`](../python/cplx_torch/cupy_api.py) | First-class zero-copy CuPy DLPack wrapper (importable without PyTorch): `modrelu`, `cardioid`, `zrelu`, `cis`, `angular_spectrum`, `fhrr_bundle`, `fhrr_multibind`, `poincare_dist_matrix`, `hermitian_eigh`, `spectral_filter_1d`, `polar_quantize`, `polar_dequantize` |
| [`wave.py`](../python/cplx_torch/wave.py) | `cis(angles, cycles=False, fast=False, dtype=torch.complex64)`, `wavenumber_grid_2d`, `angular_spectrum_propagate`, `AngularSpectrumLayer`, `helmholtz_greens_3d` |
| [`vsa.py`](../python/cplx_torch/vsa.py) | FHRR: `fhrr_bind`, `fhrr_unbind`, `fhrr_bundle`, `fhrr_multibind`, `fhrr_fractional_power`, `fhrr_row_norm`, `fhrr_dot_similarity`, `fhrr_cosine_similarity(..., use_bf16=False)`, `fhrr_cleanup`; HRR: `hrr_bind`, `hrr_unbind` |
| [`geometry.py`](../python/cplx_torch/geometry.py) | `mobius`, `poincare_add`, `poincare_dist_matrix`, `fubini_study_cp1_matrix`, `fubini_study_cpn_matrix`, `cayley_to_uhp`, `cayley_to_disk`, `quat_mul`, `quat_rotate`, `quat_slerp`, `split_mul`, `split_exp`, `dual_complex_exp` |
| [`gnn.py`](../python/cplx_torch/gnn.py) | `magnetic_laplacian(edge_index, num_nodes, edge_weight=None, q=0.25, norm=True, dense=False, dtype=torch.complex64)`, `MagNetConv` |
| [`mri.py`](../python/cplx_torch/mri.py) | `default_kb_beta`, `kb_apodization_2d`, `kb_nufft_2d_interp`, `kb_nufft_2d_spread`, `KbNufft2d`, `KbNufft2dAdjoint`, `kb_apodization_3d`, `kb_nufft_3d_interp`, `kb_nufft_3d_spread`, `KbNufft3d`, `KbNufft3dAdjoint`, `sense_combine` |
| [`radar.py`](../python/cplx_torch/radar.py) | `sar_backprojection_2d`, `range_doppler_compress`, `sample_covariance`, `capon_mvdr_spectrum`, `music_pseudospectrum` |
| [`comms.py`](../python/cplx_torch/comms.py) | `mimo_mmse_equalize` (`1 <= K <= 16` fused warp-parallel Cholesky kernel), `ofdm_channel_ls`, `rf_memory_polynomial`, `RFMemoryPolynomial` |
| [`quantum.py`](../python/cplx_torch/quantum.py) | `hadamard`, `cnot_gate`, `rz_gate`, `ry_gate`, `apply_gate_1q`, `apply_gate_2q`, `apply_cnot`, `pauli_expectation`, `ParameterizedQuantumCircuit` |
| [`audio.py`](../python/cplx_torch/audio.py) | `complex_deep_filter`, `ComplexDeepFilter`, `estimate_cirm`, `apply_cirm`, `stft_complex`, `istft_complex` |
| [`special.py`](../python/cplx_torch/special.py) | `wofz` (Faddeeva), `erf`, `erfc`, `erfcx`, `loggamma`, `gamma` for complex arguments; pure PyTorch, differentiable, CPU/CUDA. Measured vs SciPy: `wofz`/`erf`/`erfc` rel. error `<= ~3e-13` (complex128, `|z| <= 40`); `gamma` `<= 1e-9` on `|Re z|,|Im z| <= 5` (error grows with `|z|`); `loggamma` imaginary part is correct only modulo `2*pi`. |
