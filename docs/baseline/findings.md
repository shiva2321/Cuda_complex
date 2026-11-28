# Baseline Scorecard Findings

Measured against [`reports/baseline/scorecard.json`](../../reports/baseline/scorecard.json) (`suite = smoke`, `N = 20,000` per region per dtype) on NVIDIA GeForce RTX 3060 (`sm_86`), CUDA runtime `13020`, NVRTC `13.5`, `compile_failures = 0`, `1,980` scored `(impl, func, dtype, region)` rows (`1,980` total rows in [`scorecard.md`](scorecard.md); special-value breakdown in [`special_values.md`](special_values.md)).

## Summary of Measured Deficiencies

### 1. `naive` (`f32`, `f64`)
- **`mul`**: `max_err_u = Inf` in `bits_uniform` (`f32`, `f64`) from intermediate `a*c - b*d` / `a*d + b*c` overflow when components span large exponents (`e.g.` `|z| ~ 1e32`), plus **`656`** Annex G special-value mismatches per dtype.
- **`div`**: `max_err_u = Inf` in `bits_uniform` (`f32`, `f64`) from unscaled `c*c + d*d` overflow/underflow, plus **`640`** Annex G special-value mismatches per dtype.
- **`abs`**: `max_err_u = Inf` in `bits_uniform` (`f32` e.g. `2.2168e24 + 101.63j -> inf`; `f64` e.g. `1.598e259 + 9.72e-267j -> inf`) and **`4`** Annex G special-value mismatches (`abs(+-inf + nan*j) = nan` instead of `+inf`).

### 2. `cuComplex` (`f32`, `f64`)
- **`mul`**: `max_err_u = Inf` in `bits_uniform` (`f32`, `f64`), plus **`656`** Annex G special-value mismatches per dtype.
- **`div`**: `max_err_u = Inf` in `bits_uniform` (`f32`, `f64`), plus **`640`** Annex G special-value mismatches per dtype (`e.g.` `(-inf - 0j) / (-1 - 0j) = inf + nan*j`).
- **`abs`**: **`4`** Annex G special-value mismatches (`abs(+-inf + nan*j) = nan` instead of `+inf`) in both `f32` and `f64`. Subnormal error reflects subnormal rounding granularity relative to `|y| * u`.

### 3. `thrust::complex` (`f32`, `f64`)
- **`mul`**: `max_err_u = Inf` in `bits_uniform` (`f32`, `f64`) on overflow without Annex G infinity recovery, plus **`656`** Annex G special-value mismatches per dtype.
- **`div`**: `max_err_u = Inf` in `bits_uniform` (`f32`, `f64`), plus **`640`** Annex G special-value mismatches per dtype (`f32`, `f64`).
- **`norm`**: `max_err_u = 16777216.0` (`real_axis`, `f32`) and `9007199254740992.0` (`real_axis`, `f64`) where squaring small components flushes to subnormal/zero, plus **`4`** Annex G special-value mismatches (`norm(+-inf + nan*j) = nan` instead of `+inf`).
- **`log` / `log10`**: `max_err_u = Inf` in `near_overflow` for `f64` (`log(-3.323e307 + 1.783e308j) = inf + 1.755j` instead of `709.79 + 1.755j` due to internal `|z|` overflow), plus **`4`** Annex G special-value mismatches each in `f32` and `f64` (`log(-inf + nan*j) = nan + nan*j` instead of `inf + nan*j`).
- **`exp`**: `max_err_u = 23.35 u` (`bits_uniform`, `f32`; `2.94 u` in `f64`).
- **`cos` / `cosh`**: `max_err_u = Inf` in `bits_uniform` for `f64` (sign flip of `Inf` on huge inputs such as `1.199e228 + 1432.36j`).
- **`pow` / `pow_real`**: `max_err_u = Inf` in `bits_uniform` (`f32`, `f64`), plus **`133`** (`pow`) / **`679`** (`pow_real`) special-value mismatches per dtype.

### 4. `cuda::std::complex` (`f16`, `bf16`, `f32`, `f64`)
- **`div`**: **`56`** Annex G special-value mismatches per dtype (`e.g.` `(-inf - 0j) / (-1 - 0j) = inf + nan*j`), plus **`Inf`** error in `bits_uniform` across all four dtypes on representable quotients such as `(6.336e-15 - 3.109e38j) / (-5.591e30 - 3.605e27j)` in `f32` returning `35860.76 + inf*j` instead of `35860.76 + 55613828.64j` (single-sided `logb` scaling leaves normalized denominator component up to `< 2`, overflowing numerator product before `scalbn`).
- **`mul`**: `max_err_u = Inf` in `bits_uniform` across all four dtypes (`e.g.` `nan - inf*j` in `f32` `bits_uniform`), plus **`64`** Annex G special-value mismatches per dtype.
- **`polar`**: `max_err_u = Inf` (`nan + nan*j`) across all four dtypes and **`833`** special-value mismatches per dtype (`cuda::std::polar` returns `NaN` whenever `rho < 0`).
- **`norm`**: `max_err_u = 2048.0` (`f16`), `256.0` (`bf16`), `4194304.0` (`f32`), `3072401343.80` (`f64`) in `bits_uniform` when small inputs square into underflow.
- **`exp`**: `max_err_u = 9.54 u` (`cut_neg_real`, `f32`) and **`1004.44 u`** (`real_axis`, `f64`; `791.14 u` on `bits_uniform` `-547.99 - 1.32e-302j` where CCCL `cuda::std::exp(double)` uses software range reduction instead of libdevice `exp`).
- **`tan` / `tanh`**: `max_err_u = 272.66 u` (`tan`, `f32` `real_axis`), `391.74 u` (`tanh`, `f32` `subnormal`), `5185.62 u` (`tan`, `f64` `subnormal`), `162.69 u` (`tanh`, `f64` `subnormal`), plus **`6`** Annex G special-value mismatches each per dtype (`tan(+-inf +- 0j) -> nan +- 0j`, `tanh(+-0 +- inf*j) -> +-0 + nan*j` instead of `nan + nan*j`).
- **`acosh`**: **`2`** Annex G special-value mismatches per dtype (`acosh(-0 + nan*j)` and `acosh(nan*j)` returning `nan + i*pi/2` instead of `nan + nan*j`).
- **`pow` / `pow_real`**: `max_err_u = Inf` in `bits_uniform` across all four dtypes, plus **`117`** (`pow`) / **`336`** (`pow_real`) special-value mismatches per dtype.

## Implications & Initial Targets for `cplx::complex`
1. **Dispatch real elementary operations on device to CUDA libdevice / device intrinsics (`::exp`, `::log`, `::hypot`, `::atan2`, etc.)** for `float`/`double` rather than `cuda::std::*` software fallbacks so `exp` avoids `1004 u` range-reduction error on `f64`.
2. **Use Kahan FMA multiplication (`__fmul_rn` / `__dmul_rn` / exact widening for `f16`/`bf16`) and Annex G `Inf`-recovery** so `mul` avoids cancellation and spurious `NaN`s.
3. **Implement Baudin-Smith scaled division** scaling both numerator and denominator (`f16`/`bf16` computed in `float`), eliminating `cudastd`'s single-sided `logb` overflow and all `56`/`640` Annex G mismatches.
4. **Prevent `log`/`tan`/`tanh`/`asin`/`acos`/`asinh`/`acosh` overflow and branch-cut bugs** via scaled `hypot`/`log1p`, identity forms avoiding `sinh`/`cosh` overflow in `tan`/`tanh`, `functional_algorithms` algebraic formulas, and full Annex G special-value guards (`0` special mismatches target across the entire inventory).
5. **Handle subnormal `norm`/`abs` expectations realistically**: subnormal rounding steps exceed `|y| * u` in `normwise_error_u`; check ULP accuracy on subnormals while targeting `0` special mismatches and `<= 2-8 u` on normal interior regions.
