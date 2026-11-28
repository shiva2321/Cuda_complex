# Numerical Architecture and Error Analysis

`cplx` is designed for strict C99 Annex G complex edge-case semantics alongside high GPU throughput across `__half` (`f16`), `__nv_bfloat16` (`bf16`), `float` (`f32`), and `double` (`f64`).

## 1. Type Representation and Widening Promotion

- **Storage types:** `cplx::complex<T>` stores `{T re; T im;}` with standard layout, trivial copyability, and matching size/alignment for `cuFloatComplex` (`8B`), `cuDoubleComplex` (`16B`), `half2`/`__nv_bfloat162` (`4B`).
- **Narrow 16-bit promotion:** Both `__half` (`11` significand bits) and `__nv_bfloat16` (`8` significand bits) promote to `compute_t = float` (`24` bits) inside arithmetic and elementary functions (`include/cplx/detail/fp_traits.hpp`). This gives 13–16 guard bits against intermediate overflow/underflow (`f16` range is only `[-65504, 65504]`) and rounds back cleanly via hardware `__float2half_rn` / `__float2bfloat16_rn` (or explicit `round_mode`).
- **Double-to-float round-to-odd (`double_to_float_rto`):** Narrowing `double -> __half` or `double -> __nv_bfloat16` routes through IEEE-754 round-to-odd in `float` before narrowing to `f16`/`bf16`, eliminating double-rounding errors across all four rounding modes (`nearest_even`, `toward_zero`, `upward`, `downward`). For 16-bit complex `mul` and `fma`, `round_to_odd_sum_f32` preserves exact overflow boundaries and midpoints from compensated `two_sum` pairs.
- **Bit-exact negation:** `negate_scalar_exact` flips the IEEE sign bit directly instead of computing `0 - x`, preserving signed zero (`+0.0` vs `-0.0`) and `NaN` sign bits across all scalar types.

## 2. Device Backend Dispatch vs. `cuda::std::complex`

Baseline measurements ([`docs/baseline/findings.md`](baseline/findings.md)) showed `cuda::std::exp(double)` incurring up to `1004.44 u` error on `real_axis` due to software range reduction. In [`include/cplx/detail/backend.hpp`](../include/cplx/detail/backend.hpp), `cplx::detail::math<C>` dispatches device calls directly to CUDA libdevice / hardware math (`::exp`, `::log`, `::hypot`, `::atan2`, `::fma`, `::scalbn`, `::ilogb`, etc.) when `__CUDA_ARCH__` is defined, and falls back to ISO C++ `<cmath>` on host targets.

## 3. Arithmetic & Norms (`arith.hpp`, `parts.hpp`)

- **Multiplication (`mul_compute`):** Uses hardware-fused Kahan two-product error compensation (`p = a*c; e = fma(a, c, -p)`) so catastrophic cancellation in `ac - bd` and `ad + bc` does not destroy accuracy when products cancel near zero. When finite inputs overflow into non-finite intermediate terms, Annex G `Inf` recovery (`copysign(inf, ...)` when either factor is infinite or finite overflow triggers recovery rescaling with `scalbn(..., -k)` / `+2k` if finite representation still exists) guarantees `0` special-value mismatches and prevents spurious `NaN`s (`a*inf` vs `inf*nan`).
- **Division (`div_compute`, `rcp`):** Implements Baudin-Smith reciprocal scaling rather than naive `(ac+bd)/(c^2+d^2)` or `cuda::std::`'s single-sided `logb` scaling (which failed with `Inf` error on representable quotients like `(6.336e-15 - 3.109e38j) / (-5.591e30 - 3.605e27j)` in `f32`). Both `(a, b)` and `(c, d)` are power-of-two scaled (`scalbn`, guard against shift overflow on tiny compensated residuals) plus Kahan FMA error terms and full Annex G `Inf`/`0`/`NaN` boundary handling.
- **Norm & Abs (`norm`, `abs`):** `abs` delegates to IEEE-754 `hypot(x, y)` (avoiding `naive`/`cuComplex` `|z| ~ 1e32` overflow and `abs(+-inf + nan*j)` `NaN` bugs). `norm` scales subnormal inputs below `norm_lo()` via `ilogb`/`scalbn` before `fma(sx, sx, sy*sy)`, eliminating `thrust`/`cuda::std` `1e7 u` underflow loss while matching `+-inf` rules.

## 4. Exponential, Logarithmic & Power Functions (`expfam.hpp`)

- **Dynamic extended exponential (`exp_extended_split`):** `exp(x + iy)` computes `e^x * (cos y + i sin y)` for `|x| <= overflow_thresh`. Beyond normal `exp` range (`x > 88.0f` / `709.0`) where small `|sin y|` or `|cos y|` keeps `e^x * cos y` representable up to `overflow_cap` (`200.0f` in `float`, `1465.0` in `double`), `exp_extended_split` uses exact binary32/binary64 `ln2_hi + ln2_lo` with Kahan `two_prod`/`two_sum` double-word range reduction (`x - k*ln2`) and `fma(e, w_lo, e)`. Note that the harness's `near_overflow` region samples near `max_finite` (`~1e38` / `~1e308`) where `exp` overflows trivially; accuracy in the actual critical `[88, 103]` (`f32`) / `[709, 745]` (`f64`) band is directly verified by the `1,280`-point band scan in [`tests/unit/test_expfam.cu`](../tests/unit/test_expfam.cu) (`<= 4.0 u` in `f32`, `<= 6.0 u` in `f64`).
- **Compensated `expm1`, `log`, `log1p`, `sqrt`:**
  - `expm1`: `fma(expm1(x), cos(y), -2 * sin(y/2)^2) + i * exp(x) * sin(y)` eliminates cancellation for small `x, y`.
  - `log` / `log1p`: Uses `two_prod` + `two_sum` FMA expansion around the unit circle (`|z| ~ 1`) and near `z = 0`, preventing loss of significance in `log(|z|^2)` and `log1p(2x + x^2 + y^2)`.
  - `sqrt`: Scales operands outside `[safe_lo(), safe_hi()]` before half-angle `sqrt(0.5 * (|z| + |x|))` and handles zero/subnormal inputs without division by zero.
- **Power (`pow`):** For `f16`, `bf16`, and `f32`, `pow_df32_compute` evaluates `z^w = exp(w * log(z))` in pure-FP32 double-float (`df32`: `hi + lo` via `fmaf`, ~47-bit significand, zero hardware FP64) with overflow-safe `2^-10` exponent prescaling, 3-word Cody-Waite `pi/2` reduction, `df32` Taylor `exp`/`sin`/`cos`, and explicit subnormal/underflow tiny-angle exponent tracking (`ke + tiny_pi_exp`) so `exp(pr) * sin(pi)` stays exact even when `exp(pr)` overflows. Across all `60` `f16`/`bf16`/`f32` regions (`2B` `f32` samples), this achieves `0` Annex G mismatches and `max_err_u <= 1.763 u` (`f32`) / `<= 1.997 u` (`f16`) / `<= 1.0 u` (`bf16`), speeding up `cplx::pow(cfloat)` by `6.67x–7.06x` (`2.3036 ns/op` -> `0.3265 ns/op` Windows / `0.3454 ns/op` WSL) with `0` PTXAS spills (`29` registers). For `f64`, `pow_double_compute` uses IEEE `double` precision. Callers wanting maximum throughput over Annex G corners can opt into [`cplx::fast::pow`](../include/cplx/fast.hpp) (`0.0192–0.0238 ns/op`; see [`docs/cost_table.md`](cost_table.md)).

## 5. Trigonometric & Hyperbolic Functions (`trig.hpp`)

- All 12 functions share `sinh_compute`/`cosh_compute`/`tanh_compute` and the Hull `hull_asin_kernel`:
  - `tan`/`tanh` use single-angle `sincos(y)` double-angle identities (`(c + s)(c - s)`, `2*s*c`) and decaying `u = exp(-2*|x|)` beyond `|x| >= 1`, completely preventing intermediate `sinh`/`cosh` overflow (`cuda::std::` suffered `391 u`–`5185 u` and `6` special mismatches here).
  - `hull_asin_kernel` uses overflow thresholds `trig_quad_bound` (`2^60` in `f32`, `2^500` in `f64`), underflow-safe `ay * (ay / (s + (1 - ax)))` near `|x| = 1`, and threshold switching between `asin(ax/a)` and `atan2(ax, d)` across all branch cuts (`0` Annex G mismatches across exhaustive `f16`/`bf16` and `f32`/`f64` matrices).

## 6. Compiler Flag Tradeoffs & `cplx::fast`

See [`docs/flags.md`](flags.md) and [`docs/cost_table.md`](cost_table.md):
- **`--fmad=false` (`nofma`):** Negligible effect on worst-case error (`0` special mismatches across the entire flag suite).
- **`--ftz=true` (`ftz`):** Flushes `f32` and `bf16` subnormals to zero, causing `10^7 u` / `Inf` errors in `f32`/`bf16` subnormal regions.
- **`--use_fast_math`:** Breaks Annex G special-value conformance on `tan/f32` (`4` mismatches) and degrades `acos/f32` (`6.548e+04 u`) and `f16` trig/exp globally.
- **Opt-in `<cplx/fast.hpp>` (`cplx::fast::*`):** Replaces global `--use_fast_math` with scoped device-intrinsic algorithms for the `20` operations (`21` benchmark entries) verified at `>= 1.30x` `f32` compute speedup on RTX 3060 (`1.30x` on `log`, `1.54x` on `exp`, `1.60x–2.27x` on trig/div/abs/inverses, `14.51x–18.54x` on `pow`/`pow_real` vs pure-FP32 `df32` `cplx::pow` in [`docs/cost_table.md`](cost_table.md)).
- **Host fast-math guard:** Non-NVCC host builds compiling with `-ffast-math` or `/fp:fast` fail at compile time in [`include/cplx/detail/config.hpp`](../include/cplx/detail/config.hpp).
