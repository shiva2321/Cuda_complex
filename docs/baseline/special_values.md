# Baseline Annex G Special-Value Conformance

Generated from [`reports/baseline/scorecard.json`](../../reports/baseline/scorecard.json) (`NVIDIA GeForce RTX 3060`, CUDA runtime `13020`, NVRTC `13.5`, `2026-11-26T19:09:20Z`, `1,980` scored rows, `0` compile failures) using the expanded non-vacuous [`cplx_harness.special_values`](../../harness/src/cplx_harness/special_values.py) matrix covering all `35` functions.

Values list special-value mismatches per `(func, impl, dtype)` (`0` = passes all tested special-value rules; `—` = function or dtype not supported by that implementation).

| Func | Impl | `f16` | `bf16` | `f32` | `f64` |
|---|---|---:|---:|---:|---:|
| `abs` | `cucomplex` | — | — | 4 | 4 |
| `abs` | `naive` | — | — | 4 | 4 |
| `acosh` | `cudastd` | 2 | 2 | 2 | 2 |
| `div` | `cucomplex` | — | — | 640 | 640 |
| `div` | `cudastd` | 56 | 56 | 56 | 56 |
| `div` | `naive` | — | — | 640 | 640 |
| `div` | `thrust` | — | — | 640 | 640 |
| `log` | `thrust` | — | — | 4 | 4 |
| `log10` | `thrust` | — | — | 4 | 4 |
| `mul` | `cucomplex` | — | — | 656 | 656 |
| `mul` | `cudastd` | 64 | 64 | 64 | 64 |
| `mul` | `naive` | — | — | 656 | 656 |
| `mul` | `thrust` | — | — | 656 | 656 |
| `norm` | `thrust` | — | — | 4 | 4 |
| `polar` | `cudastd` | 833 | 833 | 833 | 833 |
| `pow` | `cudastd` | 117 | 117 | 117 | 117 |
| `pow` | `thrust` | — | — | 133 | 133 |
| `pow_real` | `cudastd` | 336 | 336 | 336 | 336 |
| `pow_real` | `thrust` | — | — | 679 | 679 |
| `tan` | `cudastd` | 6 | 6 | 6 | 6 |
| `tanh` | `cudastd` | 6 | 6 | 6 | 6 |

All other `(func, impl, dtype)` pairs in `reports/baseline/scorecard.json` (and all `35` functions × `4` dtypes in `cplx`) scored `0` special-value mismatches.
