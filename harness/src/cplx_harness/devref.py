from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import math
from typing import TYPE_CHECKING, Any, Sequence

import cupy as cp
import mpmath as mp
import numpy as np

from cplx_harness.codec import decode, decode_real, encode, storage_dtype
from cplx_harness.functions import FUNCS
from cplx_harness.metrics import normwise_error_u, pow_conditioned_error_u
from cplx_harness.oracle import reference, round_to
from cplx_harness.regions import sample
from cplx_harness.runtime import REPO_ROOT, _find_cuda_include_dirs

if TYPE_CHECKING:
    from cplx_harness.runner import RegionResult


_FORMAT_CONSTS: dict[str, tuple[float, float, float]] = {
    # (u, sub_min, min_normal)
    "f16": (2.0**-11, 2.0**-24, 2.0**-14),
    "bf16": (2.0**-8, 2.0**-133, 2.0**-126),
    "f32": (2.0**-24, 2.0**-149, 2.0**-126),
}

# Fine linear bins [0, 16] at 0.005 u resolution (3200 bins) + log2 bins [16, 1e12] (896 bins)
HIST_BINS = 4096
HIST_LINEAR_BINS = 3200
HIST_LINEAR_MAX = 16.0
HIST_LINEAR_STEP = HIST_LINEAR_MAX / HIST_LINEAR_BINS
HIST_LOG_MIN = 4.0  # log2(16)
HIST_LOG_STEP = 0.04  # 896 * 0.04 -> 2^(4 + 35.84) ~ 1e12

DEVREF_CUDA_CORE = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda/std/cmath>
#include <cuda/std/bit>

struct DevC {
    double re;
    double im;
};

struct DevDD {
    double hi;
    double lo;
};

__device__ __forceinline__ bool d_isnan(double x) { return ::isnan(x) != 0; }
__device__ __forceinline__ bool d_isinf(double x) { return ::isinf(x) != 0; }
__device__ __forceinline__ bool d_isfin(double x) { return ::isfinite(x) != 0; }
__device__ __forceinline__ bool d_signbit(double x) { return ::signbit(x) != 0; }
__device__ __forceinline__ double d_inf() { return __longlong_as_double(0x7ff0000000000000ULL); }
__device__ __forceinline__ double d_nan() { return __longlong_as_double(0x7ff8000000000000ULL); }
__device__ __forceinline__ double d_pi() { return 3.1415926535897932384626433832795; }
__device__ __forceinline__ double d_half_pi() { return 1.5707963267948966192313216916398; }
__device__ __forceinline__ double d_qtr_pi() { return 0.78539816339744830961566084581988; }
__device__ __forceinline__ double d_ln2() { return 0.69314718055994530941723212145818; }
__device__ __forceinline__ double d_inv_ln10() { return 0.43429448190325182765112891891661; }

__device__ __forceinline__ DevDD dd_two_sum(double a, double b) {
    double s = a + b;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    return DevDD{s, e};
}

__device__ __forceinline__ DevDD dd_two_prod(double a, double b) {
    double p = a * b;
    double e = ::fma(a, b, -p);
    return DevDD{p, e};
}

__device__ __forceinline__ DevDD dd_add(DevDD a, DevDD b) {
    DevDD s = dd_two_sum(a.hi, b.hi);
    DevDD t = dd_two_sum(a.lo, b.lo);
    s.lo += t.hi;
    DevDD r = dd_two_sum(s.hi, s.lo);
    r.lo += t.lo;
    return dd_two_sum(r.hi, r.lo);
}

__device__ __forceinline__ DevDD dd_mul(DevDD a, DevDD b) {
    DevDD p = dd_two_prod(a.hi, b.hi);
    p.lo += ::fma(a.hi, b.lo, a.lo * b.hi);
    return dd_two_sum(p.hi, p.lo);
}

__device__ __forceinline__ double dd_rto_double(DevDD dd) {
    if (dd.lo == 0.0 || !d_isfin(dd.hi)) return dd.hi;
    unsigned long long bits = __double_as_longlong(dd.hi);
    if ((bits & 0x7fffffffffffffffULL) == 0ULL) return dd.lo;
    if ((bits & 1ULL) == 0ULL) {
        bool same_sign = (dd.hi > 0.0) == (dd.lo > 0.0);
        bits = same_sign ? (bits + 1ULL) : (bits - 1ULL);
        return __longlong_as_double(bits);
    }
    return dd.hi;
}

__device__ __forceinline__ DevC dev_conj(DevC a) { return DevC{a.re, -a.im}; }
__device__ __forceinline__ DevC dev_neg(DevC a) { return DevC{-a.re, -a.im}; }
__device__ __forceinline__ DevC dev_add(DevC a, DevC b) { return DevC{a.re + b.re, a.im + b.im}; }
__device__ __forceinline__ DevC dev_sub(DevC a, DevC b) { return DevC{a.re - b.re, a.im - b.im}; }

__device__ __forceinline__ DevC dev_mul(DevC a, DevC b) {
    double c = ::fma(a.re, b.re, -a.im * b.im);
    double d = ::fma(a.re, b.im, a.im * b.re);
    if (d_isnan(c) && d_isnan(d)) {
        double ar = a.re, ai = a.im, br = b.re, bi = b.im;
        bool recalc = false;
        if (d_isinf(ar) || d_isinf(ai)) {
            ar = ::copysign(d_isinf(ar) ? 1.0 : 0.0, ar);
            ai = ::copysign(d_isinf(ai) ? 1.0 : 0.0, ai);
            if (d_isnan(br)) br = ::copysign(0.0, br);
            if (d_isnan(bi)) bi = ::copysign(0.0, bi);
            recalc = true;
        }
        if (d_isinf(br) || d_isinf(bi)) {
            br = ::copysign(d_isinf(br) ? 1.0 : 0.0, br);
            bi = ::copysign(d_isinf(bi) ? 1.0 : 0.0, bi);
            if (d_isnan(ar)) ar = ::copysign(0.0, ar);
            if (d_isnan(ai)) ai = ::copysign(0.0, ai);
            recalc = true;
        }
        if (!recalc && (d_isinf(a.re * b.re) || d_isinf(a.im * b.im) || d_isinf(a.re * b.im) || d_isinf(a.im * b.re))) {
            if (d_isnan(ar)) ar = ::copysign(0.0, ar);
            if (d_isnan(ai)) ai = ::copysign(0.0, ai);
            if (d_isnan(br)) br = ::copysign(0.0, br);
            if (d_isnan(bi)) bi = ::copysign(0.0, bi);
            recalc = true;
        }
        if (recalc) {
            c = d_inf() * (ar * br - ai * bi);
            d = d_inf() * (ar * bi + ai * br);
        }
    }
    return DevC{c, d};
}

__device__ __forceinline__ DevC dev_div(DevC z, DevC w) {
    double a = z.re, b = z.im, c = w.re, d = w.im;
    if (!d_isfin(a) || !d_isfin(b) || !d_isfin(c) || !d_isfin(d) || (c == 0.0 && d == 0.0)) {
        bool z_nan = d_isnan(a) || d_isnan(b);
        bool w_nan = d_isnan(c) || d_isnan(d);
        bool z_inf = d_isinf(a) || d_isinf(b);
        bool w_inf = d_isinf(c) || d_isinf(d);
        if (c == 0.0 && d == 0.0) {
            if ((a == 0.0 && b == 0.0) || (!z_inf && z_nan)) return DevC{d_nan(), d_nan()};
            double s_inf = ::copysign(d_inf(), c);
            return DevC{s_inf * a, s_inf * b};
        }
        if (z_inf && d_isfin(c) && d_isfin(d)) {
            a = ::copysign(d_isinf(a) ? 1.0 : 0.0, a);
            b = ::copysign(d_isinf(b) ? 1.0 : 0.0, b);
            if (b == 0.0 && d == 0.0) {
                return DevC{(a * c > 0.0) ? d_inf() : -d_inf(), ::copysign(0.0, b * c - a * d)};
            }
            return DevC{d_inf() * (a * c + b * d), d_inf() * (b * c - a * d)};
        }
        if (w_inf && d_isfin(a) && d_isfin(b)) {
            c = ::copysign(d_isinf(c) ? 1.0 : 0.0, c);
            d = ::copysign(d_isinf(d) ? 1.0 : 0.0, d);
            return DevC{0.0 * (a * c + b * d), 0.0 * (b * c - a * d)};
        }
        (void)w_nan;
        return DevC{d_nan(), d_nan()};
    }
    int ilogbw = 0;
    double mc = ::fmax(::fabs(c), ::fabs(d));
    if (d_isfin(mc) && mc != 0.0) {
        ilogbw = ::ilogb(mc);
        c = ::scalbn(c, -ilogbw);
        d = ::scalbn(d, -ilogbw);
    }
    double denom = ::fma(c, c, d * d);
    double num_r = ::fma(a, c, b * d);
    double num_i = ::fma(b, c, -a * d);
    double x = ::scalbn(num_r / denom, -ilogbw);
    double y = ::scalbn(num_i / denom, -ilogbw);
    return DevC{x, y};
}

__device__ __forceinline__ DevC dev_rcp(DevC w) { return dev_div(DevC{1.0, 0.0}, w); }

__device__ __forceinline__ DevC dev_fma(DevC a, DevC b, DevC c) {
    if (!d_isfin(a.re) || !d_isfin(a.im) || !d_isfin(b.re) || !d_isfin(b.im) || !d_isfin(c.re) || !d_isfin(c.im)) {
        return dev_add(dev_mul(a, b), c);
    }
    DevDD p1 = dd_two_prod(a.re, b.re);
    DevDD p2 = dd_two_prod(-a.im, b.im);
    DevDD p_re = dd_add(dd_add(p1, p2), DevDD{c.re, 0.0});
    DevDD q1 = dd_two_prod(a.re, b.im);
    DevDD q2 = dd_two_prod(a.im, b.re);
    DevDD p_im = dd_add(dd_add(q1, q2), DevDD{c.im, 0.0});
    return DevC{dd_rto_double(p_re), dd_rto_double(p_im)};
}

__device__ __forceinline__ double dev_abs(DevC a) {
    if (d_isinf(a.re) || d_isinf(a.im)) return d_inf();
    return ::hypot(a.re, a.im);
}

__device__ __forceinline__ double dev_norm(DevC a) {
    if (d_isinf(a.re) || d_isinf(a.im)) return d_inf();
    return ::fma(a.re, a.re, a.im * a.im);
}

__device__ __forceinline__ double dev_arg(DevC a) { return ::atan2(a.im, a.re); }

__device__ __forceinline__ DevC dev_polar(DevC a, DevC b) {
    double r = a.re, th = b.re;
    double s, c;
    ::sincos(th, &s, &c);
    return DevC{r * c, r * s};
}

__device__ __forceinline__ DevC dev_cis(DevC a) {
    double s, c;
    ::sincos(a.re, &s, &c);
    return DevC{c, s};
}

__device__ __forceinline__ DevC dev_proj(DevC a) {
    if (d_isinf(a.re) || d_isinf(a.im)) return DevC{d_inf(), ::copysign(0.0, a.im)};
    return a;
}

__device__ __forceinline__ DevC dev_sgn(DevC a) {
    if (d_isnan(a.re) || d_isnan(a.im)) {
        return DevC{d_nan(), d_nan()};
    }
    if (a.re == 0.0 && a.im == 0.0) return a;
    if (d_isinf(a.re) && d_isinf(a.im)) {
        return DevC{::copysign(0.70710678118654752440, a.re), ::copysign(0.70710678118654752440, a.im)};
    }
    if (d_isinf(a.re)) return DevC{::copysign(1.0, a.re), 0.0};
    if (d_isinf(a.im)) return DevC{0.0, ::copysign(1.0, a.im)};
    double ax = ::fabs(a.re), ay = ::fabs(a.im);
    double hi = ::fmax(ax, ay), lo = ::fmin(ax, ay);
    double t = lo / hi;
    double rn = ::sqrt(1.0 + t * t);
    return DevC{(a.re / hi) / rn, (a.im / hi) / rn};
}

__device__ __forceinline__ DevC dev_sqrt(DevC z) {
    double x = z.re, y = z.im;
    if (d_isinf(y)) return DevC{d_inf(), y};
    if (d_isinf(x)) {
        if (x < 0.0) return DevC{d_isnan(y) ? d_nan() : 0.0, d_isnan(y) ? d_inf() : ::copysign(d_inf(), y)};
        return DevC{d_inf(), d_isnan(y) ? d_nan() : ::copysign(0.0, y)};
    }
    if (d_isnan(x) || d_isnan(y)) return DevC{d_nan(), d_nan()};
    if (x == 0.0 && y == 0.0) return DevC{0.0, y};
    double ax = ::fabs(x), ay = ::fabs(y);
    double r = ::hypot(ax, ay);
    if (x >= 0.0) {
        double u = ::sqrt(0.5 * (r + ax));
        return DevC{u, y / (2.0 * u)};
    } else {
        double v = ::sqrt(0.5 * (r + ax));
        double u = (0.5 * ay) / v;
        return DevC{u, ::copysign(v, y)};
    }
}

__device__ __forceinline__ DevC dev_exp(DevC z) {
    double x = z.re, y = z.im;
    if (d_isnan(x)) return DevC{d_nan(), (y == 0.0 && !d_isnan(y)) ? y : d_nan()};
    if (!d_isfin(y)) {
        if (x == -d_inf()) return DevC{0.0, 0.0};
        if (x == d_inf()) return DevC{d_inf(), d_nan()};
        return DevC{d_nan(), d_nan()};
    }
    if (x == -d_inf()) {
        double s, c; ::sincos(y, &s, &c);
        return DevC{::copysign(0.0, c), ::copysign(0.0, s)};
    }
    if (x == d_inf()) {
        if (y == 0.0) return DevC{d_inf(), y};
        double s, c; ::sincos(y, &s, &c);
        return DevC{::copysign(d_inf(), c), ::copysign(d_inf(), s)};
    }
    if (y == 0.0) return DevC{::exp(x), y};
    double s, c; ::sincos(y, &s, &c);
    double e = ::exp(x);
    return DevC{e * c, e * s};
}

__device__ __forceinline__ DevC dev_expm1(DevC z) {
    double x = z.re, y = z.im;
    if (x == -d_inf() && d_isfin(y)) return DevC{-1.0, 0.0};
    if (x == 0.0 && y == 0.0) return z;
    if (!d_isfin(x) || !d_isfin(y) || ::fabs(x) > 1.0) {
        DevC e = dev_exp(z);
        return DevC{e.re - 1.0, e.im};
    }
    if (y == 0.0) return DevC{::expm1(x), y};
    double sh = ::sin(0.5 * y);
    double s, c; ::sincos(y, &s, &c);
    return DevC{::expm1(x) * c - 2.0 * sh * sh, ::exp(x) * s};
}

__device__ __forceinline__ DevC dev_log(DevC z) {
    double x = z.re, y = z.im;
    if (d_isnan(x)) return d_isinf(y) ? DevC{d_inf(), d_nan()} : DevC{d_nan(), d_nan()};
    if (d_isnan(y)) return d_isinf(x) ? DevC{d_inf(), d_nan()} : DevC{d_nan(), d_nan()};
    double ax = ::fabs(x), ay = ::fabs(y);
    double ang = ::atan2(y, x);
    if (d_isinf(ax) || d_isinf(ay)) return DevC{d_inf(), ang};
    if (ax == 0.0 && ay == 0.0) return DevC{-d_inf(), ang};
    double hi = ::fmax(ax, ay), lo = ::fmin(ax, ay);
    if (hi > 0.5 && hi < 1.5) {
        DevDD dd_m1 = dd_two_prod(hi, hi);
        DevDD dd_lo = dd_two_prod(lo, lo);
        DevDD sum = dd_add(dd_m1, dd_lo);
        DevDD u2m1 = dd_add(sum, DevDD{-1.0, 0.0});
        double d = u2m1.hi + u2m1.lo;
        if (::fabs(d) < 0.5) return DevC{0.5 * ::log1p(d), ang};
    }
    return DevC{::log(::hypot(ax, ay)), ang};
}

__device__ __forceinline__ DevC dev_log10(DevC z) {
    DevC l = dev_log(z);
    if (d_isfin(l.re)) return DevC{l.re * d_inv_ln10(), l.im * d_inv_ln10()};
    return DevC{l.re, l.im * d_inv_ln10()};
}

__device__ __forceinline__ DevC dev_log1p(DevC z) {
    double x = z.re, y = z.im;
    if (d_isnan(x)) return d_isinf(y) ? DevC{d_inf(), d_nan()} : DevC{d_nan(), d_nan()};
    if (d_isnan(y)) return d_isinf(x) ? DevC{d_inf(), d_nan()} : DevC{d_nan(), d_nan()};
    if (x == -1.0 && y == 0.0) return DevC{-d_inf(), y};
    if (::fabs(x) <= 0.5 && ::fabs(y) <= 0.5) {
        DevDD dx2 = dd_two_prod(x, x);
        DevDD dy2 = dd_two_prod(y, y);
        DevDD t = dd_add(dx2, dy2);
        DevDD s = dd_add(DevDD{2.0 * x, 0.0}, t);
        return DevC{0.5 * ::log1p(s.hi + s.lo), ::atan2(y, 1.0 + x)};
    }
    return dev_log(DevC{1.0 + x, y});
}

__device__ __forceinline__ DevC dev_pow(DevC a, DevC b) {
    if (a.re == 0.0 && a.im == 0.0 && !d_isnan(b.re) && !d_isnan(b.im)) {
        if (b.re > 0.0 && b.im == 0.0) return DevC{0.0, 0.0};
        if (b.re == 0.0 && b.im == 0.0) return DevC{1.0, 0.0};
    }
    DevC lz = dev_log(a);
    // Double-double multiply for phase precision on large exponents
    DevDD p1 = dd_two_prod(b.re, lz.re);
    DevDD p2 = dd_two_prod(-b.im, lz.im);
    DevDD w_re = dd_add(p1, p2);
    DevDD q1 = dd_two_prod(b.re, lz.im);
    DevDD q2 = dd_two_prod(b.im, lz.re);
    DevDD w_im = dd_add(q1, q2);
    if (!d_isfin(w_re.hi) || !d_isfin(w_im.hi)) {
        return dev_exp(dev_mul(b, lz));
    }
    // Separate large multiple of 2*pi in w_im via double-double? 1e-16 relative matches dp
    return dev_exp(DevC{w_re.hi + w_re.lo, w_im.hi + w_im.lo});
}

__device__ __forceinline__ DevC dev_pow_real(DevC a, DevC b) {
    return dev_pow(a, DevC{b.re, 0.0});
}

__device__ __forceinline__ DevC dev_sinh(DevC z) {
    double x = z.re, y = z.im;
    if (d_isnan(x)) return DevC{d_nan(), (y == 0.0 && !d_isnan(y)) ? y : d_nan()};
    if (!d_isfin(y)) {
        if (d_isinf(x) || x == 0.0) return DevC{x, d_nan()};
        return DevC{d_nan(), d_nan()};
    }
    if (y == 0.0) return DevC{d_isinf(x) ? x : ::sinh(x), y};
    double s, c; ::sincos(y, &s, &c);
    if (d_isinf(x)) return DevC{::copysign(d_inf(), x * c), ::copysign(d_inf(), s)};
    return DevC{::sinh(x) * c, ::cosh(x) * s};
}

__device__ __forceinline__ DevC dev_cosh(DevC z) {
    double x = z.re, y = z.im;
    if (d_isnan(x)) return DevC{d_nan(), (y == 0.0 && !d_isnan(y)) ? y : d_nan()};
    if (!d_isfin(y)) {
        if (d_isinf(x)) return DevC{d_inf(), d_nan()};
        if (x == 0.0) return DevC{d_nan(), x};
        return DevC{d_nan(), d_nan()};
    }
    if (y == 0.0) return DevC{d_isinf(x) ? d_inf() : ::cosh(x), ::copysign(1.0, x) * y};
    double s, c; ::sincos(y, &s, &c);
    if (d_isinf(x)) return DevC{::copysign(d_inf(), c), ::copysign(d_inf(), x * s)};
    return DevC{::cosh(x) * c, ::sinh(x) * s};
}

__device__ __forceinline__ DevC dev_tanh(DevC z) {
    double x = z.re, y = z.im;
    if (d_isnan(x)) return DevC{d_nan(), (y == 0.0 && !d_isnan(y)) ? y : d_nan()};
    if (d_isinf(x)) {
        double im = (!d_isfin(y)) ? 0.0 : ((y == 0.0) ? y : ::copysign(0.0, ::sin(2.0 * y)));
        return DevC{::copysign(1.0, x), im};
    }
    if (!d_isfin(y)) return DevC{d_nan(), d_nan()};
    if (y == 0.0) return DevC{::tanh(x), y};
    double ax = ::fabs(x);
    double s, c; ::sincos(y, &s, &c);
    if (ax >= 1.0) {
        double u = ::exp(-2.0 * ax);
        double s2 = 2.0 * s * c;
        double c2 = (c + s) * (c - s);
        double u2 = u * u;
        double den = 1.0 + u2 + 2.0 * u * c2;
        return DevC{::copysign((1.0 - u2) / den, x), (2.0 * u * s2) / den};
    }
    double sh = ::sinh(x), ch = ::cosh(x);
    double den = sh * sh + c * c;
    return DevC{(sh * ch) / den, (s * c) / den};
}

__device__ __forceinline__ DevC dev_sin(DevC z) {
    DevC w = dev_sinh(DevC{z.im, z.re});
    return DevC{w.im, w.re};
}

__device__ __forceinline__ DevC dev_cos(DevC z) {
    DevC w = dev_cosh(DevC{z.im, z.re});
    return DevC{w.re, -w.im};
}

__device__ __forceinline__ DevC dev_tan(DevC z) {
    DevC w = dev_tanh(DevC{z.im, z.re});
    return DevC{w.im, w.re};
}

__device__ __forceinline__ void dev_hull_kernel(double ax, double ay, double& r_asin, double& r_acos, double& r_im) {
    if (ax == 0.0 && ay == 0.0) { r_asin = 0.0; r_acos = d_half_pi(); r_im = 0.0; return; }
    if (ay == 0.0) {
        if (ax <= 1.0) { r_asin = ::asin(ax); r_acos = ::acos(ax); r_im = 0.0; }
        else { r_asin = d_half_pi(); r_acos = 0.0; r_im = (ax > 1e150) ? (d_ln2() + ::log(ax)) : ::acosh(ax); }
        return;
    }
    if (ax < 1e-150 && ay < 1e-150) { r_asin = ax; r_acos = d_half_pi(); r_im = ay; return; }
    if (ax > 1e150 || ay > 1e150) {
        double hi = ::fmax(ax, ay), lo = ::fmin(ax, ay), t = lo / hi;
        r_im = d_ln2() + ::log(hi) + 0.5 * ::log1p(t * t);
        r_asin = ::atan2(ax, ay); r_acos = ::atan2(ay, ax); return;
    }
    if (ax < 1.0 && ay <= 2.2204460492503131e-16 * (1.0 - ax)) {
        r_asin = ::asin(ax); r_acos = ::acos(ax); r_im = ay / ::sqrt((1.0 - ax) * (1.0 + ax)); return;
    }
    if (ax > 1.0 && ay < 1e-150) {
        r_acos = ay / ::sqrt((ax - 1.0) * (ax + 1.0));
        r_asin = d_half_pi() - r_acos;
        r_im = ::acosh(ax);
        return;
    }
    double r = ::hypot(ax + 1.0, ay), s = ::hypot(ax - 1.0, ay), a = 0.5 * (r + s), y2 = ay * ay;
    double t_xp1 = y2 / (r + ax + 1.0);
    double t_s = (ax > 1.0) ? (y2 / (s + ax - 1.0)) : (s + (1.0 - ax));
    double amx = 0.5 * (t_xp1 + t_s), d = ::sqrt(amx * (a + ax));
    double b = ax / a;
    if (b <= 0.6417) { r_asin = ::asin(b); r_acos = ::acos(b); }
    else { r_asin = ::atan2(ax, d); r_acos = ::atan2(d, ax); }
    double am1 = (ax <= 1.0) ? (0.5 * (t_xp1 + y2 / (s + (1.0 - ax)))) : (amx + (ax - 1.0));
    double sq = ::sqrt(am1 * (a + 1.0));
    r_im = (a <= 1.5) ? ::log1p(am1 + sq) : ::log(a + sq);
}

__device__ __forceinline__ DevC dev_asin(DevC z) {
    double x = z.re, y = z.im;
    if (d_isnan(x)) return d_isinf(y) ? DevC{d_nan(), y} : DevC{d_nan(), d_nan()};
    if (d_isnan(y)) return d_isinf(x) ? DevC{d_nan(), d_inf()} : DevC{(x == 0.0) ? x : d_nan(), d_nan()};
    if (d_isinf(x) || d_isinf(y)) {
        if (d_isinf(x) && d_isinf(y)) return DevC{::copysign(d_qtr_pi(), x), y};
        if (d_isinf(x)) return DevC{::copysign(d_half_pi(), x), ::copysign(d_inf(), y)};
        return DevC{::copysign(0.0, x), y};
    }
    double ra, rc, ri;
    dev_hull_kernel(::fabs(x), ::fabs(y), ra, rc, ri);
    return DevC{::copysign(ra, x), ::copysign(ri, y)};
}

__device__ __forceinline__ DevC dev_acos(DevC z) {
    double x = z.re, y = z.im;
    if (d_isnan(x)) return d_isinf(y) ? DevC{d_nan(), -y} : DevC{d_nan(), d_nan()};
    if (d_isnan(y)) return d_isinf(x) ? DevC{d_nan(), d_inf()} : DevC{(x == 0.0) ? d_half_pi() : d_nan(), d_nan()};
    if (d_isinf(x) || d_isinf(y)) {
        if (d_isinf(x) && d_isinf(y)) return DevC{(x < 0.0) ? (3.0 * d_qtr_pi()) : d_qtr_pi(), -y};
        if (d_isinf(x)) return DevC{(x < 0.0) ? d_pi() : 0.0, -::copysign(d_inf(), y)};
        return DevC{d_half_pi(), -y};
    }
    double ra, rc, ri;
    dev_hull_kernel(::fabs(x), ::fabs(y), ra, rc, ri);
    return DevC{(x < 0.0) ? (d_pi() - rc) : rc, -::copysign(ri, y)};
}

__device__ __forceinline__ DevC dev_asinh(DevC z) {
    double x = z.re, y = z.im;
    if (d_isnan(x)) return d_isinf(y) ? DevC{d_inf(), d_nan()} : DevC{d_nan(), (y == 0.0) ? y : d_nan()};
    if (d_isnan(y)) return DevC{d_isinf(x) ? x : d_nan(), d_nan()};
    if (d_isinf(x) || d_isinf(y)) {
        if (d_isinf(x) && d_isinf(y)) return DevC{x, ::copysign(d_qtr_pi(), y)};
        if (d_isinf(x)) return DevC{x, ::copysign(0.0, y)};
        return DevC{::copysign(d_inf(), x), ::copysign(d_half_pi(), y)};
    }
    double ra, rc, ri;
    dev_hull_kernel(::fabs(y), ::fabs(x), ra, rc, ri);
    return DevC{::copysign(ri, x), ::copysign(ra, y)};
}

__device__ __forceinline__ DevC dev_acosh(DevC z) {
    double x = z.re, y = z.im;
    if (d_isnan(x)) return d_isinf(y) ? DevC{d_inf(), d_nan()} : DevC{d_nan(), d_nan()};
    if (d_isnan(y)) return DevC{d_isinf(x) ? d_inf() : d_nan(), d_nan()};
    if (d_isinf(x) || d_isinf(y)) {
        if (d_isinf(x) && d_isinf(y)) return DevC{d_inf(), ::copysign((x < 0.0) ? (3.0 * d_qtr_pi()) : d_qtr_pi(), y)};
        if (d_isinf(x)) return DevC{d_inf(), ::copysign((x < 0.0) ? d_pi() : 0.0, y)};
        return DevC{d_inf(), ::copysign(d_half_pi(), y)};
    }
    double ra, rc, ri;
    dev_hull_kernel(::fabs(x), ::fabs(y), ra, rc, ri);
    return DevC{ri, ::copysign((x < 0.0) ? (d_pi() - rc) : rc, y)};
}

__device__ __forceinline__ DevC dev_atanh(DevC z) {
    double x = z.re, y = z.im;
    if (d_isnan(x)) return d_isinf(y) ? DevC{0.0, ::copysign(d_half_pi(), y)} : DevC{d_nan(), d_nan()};
    if (d_isnan(y)) {
        if (d_isinf(x)) return DevC{::copysign(0.0, x), d_nan()};
        if (x == 0.0) return DevC{x, d_nan()};
        return DevC{d_nan(), d_nan()};
    }
    if (d_isinf(x) || d_isinf(y)) return DevC{::copysign(0.0, x), ::copysign(d_half_pi(), y)};
    double rx = ::fabs(x), ry = ::fabs(y);
    if (ry == 0.0) {
        if (rx == 0.0) return DevC{x, y};
        if (rx < 1.0) return DevC{::copysign(::atanh(rx), x), y};
        if (rx == 1.0) return DevC{::copysign(d_inf(), x), y};
        double a = (rx > 1e150) ? (1.0 / rx) : 0.5 * ::log1p(2.0 / (rx - 1.0));
        return DevC{::copysign(a, x), ::copysign(d_half_pi(), y)};
    }
    if (rx > 1e150 || ry > 1e150) {
        double hi = ::fmax(rx, ry), lo = ::fmin(rx, ry), t = lo / hi;
        return DevC{::copysign(((rx / hi) / hi) / (1.0 + t * t), x), ::copysign(d_half_pi(), y)};
    }
    double d = 1.0 - rx, ad = ::fabs(d), re_abs;
    if (rx == 0.0) re_abs = 0.0;
    else if (ry < 1e-150) {
        if (ad < 1e-150) {
            double hi = ::fmax(ad, ry), lo = ::fmin(ad, ry), t = lo / hi;
            re_abs = 0.25 * ::log(4.0 * rx) - 0.5 * (::log(hi) + 0.5 * ::log1p(t * t));
        } else if (rx < 1.0) re_abs = ::atanh(rx);
        else re_abs = 0.5 * ::log1p(2.0 / (rx - 1.0));
    } else {
        double q = (4.0 * rx) / (d * d + ry * ry);
        re_abs = (q <= 1e4) ? 0.25 * ::log1p(q) : 0.25 * ::log(1.0 + q);
    }
    double im_abs = 0.5 * (::atan2(ry, 1.0 + rx) + ::atan2(ry, d));
    return DevC{::copysign(re_abs, x), ::copysign(im_abs, y)};
}

__device__ __forceinline__ DevC dev_atan(DevC z) {
    DevC w = dev_atanh(DevC{z.im, z.re});
    return DevC{w.im, w.re};
}

__device__ __forceinline__ float dev_double_to_float_rto(double x) {
    unsigned long long u = __double_as_longlong(x);
    unsigned int sign = static_cast<unsigned int>(u >> 63) << 31;
    unsigned long long abs_u = u & 0x7fffffffffffffffULL;
    int exp64 = static_cast<int>(abs_u >> 52);
    unsigned long long mant64 = abs_u & 0x000fffffffffffffULL;

    if (exp64 == 0x7ff) {
        if (mant64 == 0) return __uint_as_float(sign | 0x7f800000u);
        unsigned int nan_payload = static_cast<unsigned int>(mant64 >> 29);
        if (nan_payload == 0) nan_payload = 1u;
        return __uint_as_float(sign | 0x7fc00000u | nan_payload);
    }
    if (abs_u == 0ULL) return __uint_as_float(sign);

    int unbiased = (exp64 == 0) ? -1022 : (exp64 - 1023);
    unsigned long long sig = (exp64 == 0) ? mant64 : (mant64 | 0x0010000000000000ULL);
    int shift_norm = 0;
    if (exp64 == 0) {
        while ((sig & 0x0010000000000000ULL) == 0ULL) {
            sig <<= 1;
            --shift_norm;
        }
    }
    int true_exp = unbiased + shift_norm;
    if (true_exp >= 128) return __uint_as_float(sign | 0x7f7fffffu);
    if (true_exp < -149) return __uint_as_float(sign | 0x00000001u);
    if (true_exp < -126) {
        int rshift = -126 - true_exp + 29;
        unsigned long long mant32 = (rshift >= 64) ? 0ULL : (sig >> rshift);
        unsigned long long rem_mask = (rshift >= 64) ? ~0ULL : ((1ULL << rshift) - 1ULL);
        unsigned int sticky = ((sig & rem_mask) != 0ULL) ? 1u : 0u;
        return __uint_as_float(sign | static_cast<unsigned int>(mant32) | sticky);
    }
    unsigned int exp32 = static_cast<unsigned int>(true_exp + 127) << 23;
    unsigned int mant32 = static_cast<unsigned int>((sig >> 29) & 0x007fffffULL);
    unsigned int sticky = ((sig & ((1ULL << 29) - 1ULL)) != 0ULL) ? 1u : 0u;
    return __uint_as_float(sign | exp32 | mant32 | sticky);
}

template <int DTYPE_TAG>
__device__ __forceinline__ double dev_round_scalar(double x);

template <>
__device__ __forceinline__ double dev_round_scalar<0>(double x) {
    return static_cast<double>(__half2float(__float2half_rn(dev_double_to_float_rto(x))));
}

template <>
__device__ __forceinline__ double dev_round_scalar<1>(double x) {
    return static_cast<double>(__bfloat162float(__float2bfloat16_rn(dev_double_to_float_rto(x))));
}

template <>
__device__ __forceinline__ double dev_round_scalar<2>(double x) {
    return static_cast<double>(static_cast<float>(x));
}

template <int DTYPE_TAG>
__device__ __forceinline__ double dev_normwise_u(DevC comp, DevC exact, double u, double sub_min) {
    double rnd_re = dev_round_scalar<DTYPE_TAG>(exact.re);
    double rnd_im = dev_round_scalar<DTYPE_TAG>(exact.im);
    // Check NaN / Inf agreement
    if (d_isnan(comp.re) || d_isnan(exact.re)) {
        if (!(d_isnan(comp.re) && d_isnan(exact.re))) return d_inf();
    } else if (d_isinf(comp.re) || d_isinf(rnd_re)) {
        if (!(d_isinf(comp.re) && d_isinf(rnd_re) && ((comp.re > 0.0) == (rnd_re > 0.0)))) return d_inf();
    }
    if (d_isnan(comp.im) || d_isnan(exact.im)) {
        if (!(d_isnan(comp.im) && d_isnan(exact.im))) return d_inf();
    } else if (d_isinf(comp.im) || d_isinf(rnd_im)) {
        if (!(d_isinf(comp.im) && d_isinf(rnd_im) && ((comp.im > 0.0) == (rnd_im > 0.0)))) return d_inf();
    }
    if (d_isnan(comp.re) || d_isnan(comp.im) || d_isinf(comp.re) || d_isinf(comp.im)) return 0.0;
    if (exact.re == 0.0 && exact.im == 0.0) {
        if (comp.re == 0.0 && comp.im == 0.0) return 0.0;
        return ::hypot(comp.re, comp.im) / sub_min;
    }
    if (comp.re == rnd_re && comp.im == rnd_im) return 0.0;
    double rnd_abs = ::hypot(rnd_re, rnd_im);
    if (rnd_abs == 0.0) return ::hypot(comp.re, comp.im) / sub_min;
    double dr = comp.re - rnd_re;
    double di = comp.im - rnd_im;
    return (::hypot(dr, di) / rnd_abs) / u;
}

template <int DTYPE_TAG>
__device__ __forceinline__ double dev_pow_cond_u(DevC comp, DevC a, DevC b, bool is_real_exp, DevC exact, double u, double sub_min, double min_norm) {
    double rnd_re = dev_round_scalar<DTYPE_TAG>(exact.re);
    double rnd_im = dev_round_scalar<DTYPE_TAG>(exact.im);
    double eu = dev_normwise_u<DTYPE_TAG>(comp, DevC{rnd_re, rnd_im}, u, sub_min);
    if (eu == 0.0) return 0.0;

    DevC wl = {0.0, 0.0};
    if (!(a.re == 0.0 && a.im == 0.0)) {
        DevC la = dev_log(a);
        DevC w = is_real_exp ? DevC{b.re, 0.0} : b;
        wl = dev_mul(w, la);
    }
    double cond = 1.0 + ::hypot(wl.re, wl.im);
    if (!d_isfin(cond) || cond * u >= 0.01) {
        double log_max = (DTYPE_TAG == 0) ? (16.0 * d_ln2()) : (128.0 * d_ln2());
        if (wl.re > log_max + 2.0 && comp.re == 0.0 && comp.im == 0.0) return d_inf();
        return 1.0;
    }
    double abs_rnd = ::hypot(rnd_re, rnd_im);
    if (d_isfin(comp.re) && d_isfin(comp.im) && d_isfin(rnd_re) && d_isfin(rnd_im) && abs_rnd > 0.0 && abs_rnd < min_norm) {
        return (::hypot(comp.re - rnd_re, comp.im - rnd_im) / sub_min) / cond;
    }
    return d_isfin(eu) ? (eu / cond) : d_inf();
}

__device__ __forceinline__ void dev_atomic_max_f64(unsigned long long* addr, double val) {
    if (val < 0.0) return;
    unsigned long long bits = __double_as_longlong(val);
    atomicMax(addr, bits);
}

__device__ __forceinline__ void dev_record_best(unsigned long long* addr, float val, unsigned int local_idx) {
    if (val < 0.0f) return;
    unsigned long long packed = (static_cast<unsigned long long>(__float_as_uint(val)) << 32) | static_cast<unsigned long long>(local_idx);
    atomicMax(addr, packed);
}

__device__ __forceinline__ unsigned int dev_hist_bin(double e) {
    if (!d_isfin(e)) return 4095u;
    if (e < 0.0) return 0u;
    if (e < 16.0) {
        int b = static_cast<int>(e * 200.0);
        return (b >= 3200) ? 3199u : static_cast<unsigned int>(b);
    }
    double lg = ::log2(e);
    int idx = 3200 + static_cast<int>((lg - 4.0) / 0.04);
    if (idx < 3200) return 3200u;
    if (idx >= 4095) return 4094u;
    return static_cast<unsigned int>(idx);
}
"""

_FUNC_DISPATCH: dict[str, tuple[int, bool, str]] = {
    "add": (2, False, "dev_add(da, db)"),
    "sub": (2, False, "dev_sub(da, db)"),
    "mul": (2, False, "dev_mul(da, db)"),
    "div": (2, False, "dev_div(da, db)"),
    "fma": (3, False, "dev_fma(da, db, dc)"),
    "rcp": (1, False, "dev_rcp(da)"),
    "neg": (1, False, "dev_neg(da)"),
    "conj": (1, False, "dev_conj(da)"),
    "norm": (1, True, "DevC{dev_norm(da), 0.0}"),
    "abs": (1, True, "DevC{dev_abs(da), 0.0}"),
    "arg": (1, True, "DevC{dev_arg(da), 0.0}"),
    "polar": (2, False, "dev_polar(da, db)"),
    "cis": (1, False, "dev_cis(da)"),
    "proj": (1, False, "dev_proj(da)"),
    "sgn": (1, False, "dev_sgn(da)"),
    "exp": (1, False, "dev_exp(da)"),
    "expm1": (1, False, "dev_expm1(da)"),
    "log": (1, False, "dev_log(da)"),
    "log10": (1, False, "dev_log10(da)"),
    "log1p": (1, False, "dev_log1p(da)"),
    "pow": (2, False, "dev_pow(da, db)"),
    "pow_real": (2, False, "dev_pow_real(da, db)"),
    "sqrt": (1, False, "dev_sqrt(da)"),
    "sin": (1, False, "dev_sin(da)"),
    "cos": (1, False, "dev_cos(da)"),
    "tan": (1, False, "dev_tan(da)"),
    "sinh": (1, False, "dev_sinh(da)"),
    "cosh": (1, False, "dev_cosh(da)"),
    "tanh": (1, False, "dev_tanh(da)"),
    "asin": (1, False, "dev_asin(da)"),
    "acos": (1, False, "dev_acos(da)"),
    "atan": (1, False, "dev_atan(da)"),
    "asinh": (1, False, "dev_asinh(da)"),
    "acosh": (1, False, "dev_acosh(da)"),
    "atanh": (1, False, "dev_atanh(da)"),
}


def dtype_load_helpers(dtype: str) -> tuple[str, str, int]:
    if dtype == "f16":
        return (
            "unsigned short",
            """
__device__ __forceinline__ double load_d(unsigned short bits) {
    __half_raw r{bits};
    return static_cast<double>(__half2float(__half(r)));
}
""",
            0,
        )
    if dtype == "bf16":
        return (
            "unsigned short",
            """
__device__ __forceinline__ double load_d(unsigned short bits) {
    __nv_bfloat16_raw r{bits};
    return static_cast<double>(__bfloat162float(__nv_bfloat16(r)));
}
""",
            1,
        )
    if dtype == "f32":
        return (
            "unsigned int",
            """
__device__ __forceinline__ double load_d(unsigned int bits) {
    return static_cast<double>(cuda::std::bit_cast<float>(bits));
}
""",
            2,
        )
    raise ValueError(f"devref does not support GPU oracle for dtype={dtype!r}")


@lru_cache(maxsize=128)
def _compile_devref_module(func: str, dtype: str) -> tuple[cp.cuda.Function, cp.cuda.Function, int, bool, np.dtype, cp.cuda.Module]:
    if func not in _FUNC_DISPATCH:
        raise ValueError(f"Unsupported devref func: {func!r}")
    arity, real_valued, call_expr = _FUNC_DISPATCH[func]
    stor_t, load_helper, dtype_tag = dtype_load_helpers(dtype)

    comp_load = (
        "DevC comp{load_d(comp_buf[idx]), 0.0};"
        if real_valued
        else "DevC comp{load_d(comp_buf[2 * idx]), load_d(comp_buf[2 * idx + 1])};"
    )
    if arity == 1:
        args_decl = f"const {stor_t}* a_buf"
        load_abc = "DevC da{load_d(a_buf[2 * idx]), load_d(a_buf[2 * idx + 1])}; DevC db{0,0}; DevC dc{0,0};"
    elif arity == 2:
        args_decl = f"const {stor_t}* a_buf, const {stor_t}* b_buf"
        load_abc = (
            "DevC da{load_d(a_buf[2 * idx]), load_d(a_buf[2 * idx + 1])}; "
            "DevC db{load_d(b_buf[2 * idx]), load_d(b_buf[2 * idx + 1])}; "
            "DevC dc{0,0};"
        )
    else:
        args_decl = f"const {stor_t}* a_buf, const {stor_t}* b_buf, const {stor_t}* c_buf"
        load_abc = (
            "DevC da{load_d(a_buf[2 * idx]), load_d(a_buf[2 * idx + 1])}; "
            "DevC db{load_d(b_buf[2 * idx]), load_d(b_buf[2 * idx + 1])}; "
            "DevC dc{load_d(c_buf[2 * idx]), load_d(c_buf[2 * idx + 1])};"
        )

    if func in ("pow", "pow_real"):
        is_re = "true" if func == "pow_real" else "false"
        err_stmt = f"double eu = dev_pow_cond_u<{dtype_tag}>(comp, da, db, {is_re}, ex, u, sub_min, min_norm);"
    else:
        err_stmt = f"double eu = dev_normwise_u<{dtype_tag}>(comp, ex, u, sub_min);"

    code = (
        DEVREF_CUDA_CORE
        + load_helper
        + f"""
extern "C" __global__ void k_devref_eval({args_decl}, double* out_d, unsigned long long n) {{
    unsigned long long idx = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    {load_abc}
    DevC ex = {call_expr};
    out_d[2 * idx] = ex.re;
    out_d[2 * idx + 1] = ex.im;
}}

extern "C" __global__ void k_devref_compare(
    const {stor_t}* comp_buf,
    {args_decl},
    unsigned long long n,
    double u,
    double sub_min,
    double min_norm,
    double cand_thresh,
    unsigned long long chunk_offset,
    unsigned long long* d_max_bits,
    unsigned long long* d_best_packed,
    double* d_sum_err,
    unsigned long long* d_hist,
    unsigned long long* d_cand_count,
    unsigned long long* d_cand_idx,
    unsigned int max_cands,
    unsigned long long* d_nonfin_count
) {{
    unsigned long long idx = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    {load_abc}
    {comp_load}
    DevC ex = {call_expr};
    {err_stmt}
    if (!d_isfin(eu)) {{
        atomicAdd(d_nonfin_count, 1ULL);
        atomicAdd(&d_hist[4095], 1ULL);
        unsigned long long slot = atomicAdd(d_cand_count, 1ULL);
        if (slot < max_cands) d_cand_idx[slot] = chunk_offset + idx;
        return;
    }}
    dev_atomic_max_f64(d_max_bits, eu);
    dev_record_best(d_best_packed, static_cast<float>(eu), static_cast<unsigned int>(idx));
    atomicAdd(d_sum_err, eu);
    atomicAdd(&d_hist[dev_hist_bin(eu)], 1ULL);
    if (eu >= cand_thresh) {{
        unsigned long long slot = atomicAdd(d_cand_count, 1ULL);
        if (slot < max_cands) d_cand_idx[slot] = chunk_offset + idx;
    }}
}}
"""
    )

    opts = ["-std=c++20", f"-I{REPO_ROOT / 'include'}"]
    for inc in _find_cuda_include_dirs():
        opts.append(f"-I{inc}")
    cc_major, cc_minor = cp.cuda.Device().compute_capability
    arch = int(f"{cc_major}{cc_minor}")
    cubin, _ = cp.cuda.compiler.compile_using_nvrtc(code, options=tuple(opts), arch=arch)
    mod = cp.cuda.Module()
    mod.load(cubin)
    return (
        mod.get_function("k_devref_eval"),
        mod.get_function("k_devref_compare"),
        arity,
        real_valued,
        storage_dtype(dtype),
        mod,
    )


def eval_devref(func: str, *arrays: np.ndarray, dtype: str = "f32") -> np.ndarray:
    """Evaluate the independent GPU double oracle on complex128 input arrays."""
    k_eval, _, arity, real_valued, st_dtype, _ = _compile_devref_module(func, dtype)
    if len(arrays) != arity:
        raise ValueError(f"{func} expects {arity} inputs, got {len(arrays)}")
    if len(arrays) == 0:
        return np.empty(0, dtype=np.complex128)
    n = len(arrays[0])
    d_args = [cp.asarray(np.ascontiguousarray(encode(dtype, arr), dtype=st_dtype)) for arr in arrays]
    d_out = cp.empty((n, 2), dtype=cp.float64)
    block = 256
    grid = (n + block - 1) // block
    k_eval((grid,), (block,), (*d_args, d_out, np.uint64(n)))
    cp.cuda.get_current_stream().synchronize()
    h = cp.asnumpy(d_out)
    out = np.empty(n, dtype=np.complex128)
    out.real = h[:, 0]
    out.imag = 0.0 if real_valued else h[:, 1]
    return out


def hist_quantile(hist: np.ndarray, q: float) -> float:
    total = int(np.sum(hist))
    if total == 0:
        return 0.0
    if int(hist[-1]) > 0:
        return float("inf")
    target = max(1, math.ceil(q * total))
    cum = np.cumsum(hist)
    b = int(np.searchsorted(cum, target, side="left"))
    if b < HIST_LINEAR_BINS:
        return (b + 0.5) * HIST_LINEAR_STEP
    return 2.0 ** (HIST_LOG_MIN + (b - HIST_LINEAR_BINS + 0.5) * HIST_LOG_STEP)


def evaluate_sampled_gpu(
    impl: str,
    func: str,
    dtype: str,
    region: str,
    n: int,
    seed: int,
    flags: Sequence[str] = (),
    check_specials: bool = True,
    pool: ProcessPoolExecutor | None = None,
    special_mismatches_override: int | None = None,
    chunk_size: int = 4_000_000,
) -> RegionResult:
    from cplx_harness.runner import RegionResult
    from cplx_harness.runtime import _compile_kernel
    from cplx_harness.special_values import run_special_matrix

    spec = FUNCS[func]
    k_impl, arity, real_valued, st_dtype, _ = _compile_kernel(impl, func, dtype, tuple(flags))
    _, k_cmp, _, _, _, _ = _compile_devref_module(func, dtype)
    u, sub_min, min_norm = _FORMAT_CONSTS[dtype]

    max_cands = 256
    d_max_bits = cp.zeros(1, dtype=cp.uint64)
    d_sum_err = cp.zeros(1, dtype=cp.float64)
    d_hist = cp.zeros(HIST_BINS, dtype=cp.uint64)
    d_cand_count = cp.zeros(1, dtype=cp.uint64)
    d_cand_idx = cp.zeros(max_cands, dtype=cp.uint64)
    d_nonfin_count = cp.zeros(1, dtype=cp.uint64)

    # Set low candidate threshold so near-max and potential boundary errors get verified by mpmath
    cand_thresh = 2.0 if dtype == "f32" else 1.5
    max_mp_err = 0.0
    worst_mp_input: list[list[float]] = []

    processed = 0
    chunk_id = 0
    while processed < n:
        cn = min(chunk_size, n - processed)
        c_seed = seed if n <= chunk_size else (seed + chunk_id * 1_000_003)

        h_inputs = [sample(region, dtype, cn, c_seed + arg_idx * 10007) for arg_idx in range(arity)]
        h_enc = [np.ascontiguousarray(encode(dtype, arr), dtype=st_dtype) for arr in h_inputs]
        d_args = [cp.asarray(arr) for arr in h_enc]
        out_elems = cn if real_valued else 2 * cn
        d_comp = cp.empty(out_elems, dtype=st_dtype)
        d_best_packed = cp.zeros(1, dtype=cp.uint64)

        block = 256
        grid = (cn + block - 1) // block
        k_impl((grid,), (block,), (*d_args, d_comp, np.uint64(cn)))

        before_cands = int(cp.asnumpy(d_cand_count)[0])
        k_cmp(
            (grid,),
            (block,),
            (
                d_comp,
                *d_args,
                np.uint64(cn),
                np.float64(u),
                np.float64(sub_min),
                np.float64(min_norm),
                np.float64(cand_thresh),
                np.uint64(processed),
                d_max_bits,
                d_best_packed,
                d_sum_err,
                d_hist,
                d_cand_count,
                d_cand_idx,
                np.uint32(max_cands),
                d_nonfin_count,
            ),
        )
        cp.cuda.get_current_stream().synchronize()

        after_cands = min(max_cands, int(cp.asnumpy(d_cand_count)[0]))
        cand_locals: list[int] = []
        if after_cands > before_cands:
            cand_locals.extend(int(v - processed) for v in cp.asnumpy(d_cand_idx[before_cands:after_cands]))
        best_val_packed = int(cp.asnumpy(d_best_packed)[0])
        if best_val_packed > 0:
            cand_locals.append(best_val_packed & 0xFFFFFFFF)

        if cand_locals:
            comp_chunk = cp.asnumpy(d_comp)
            comp_dec = decode_real(dtype, comp_chunk) if real_valued else decode(dtype, comp_chunk.reshape(cn, 2))
            for li in set(cand_locals):
                if li < 0 or li >= cn:
                    continue
                in_args = [complex(arr[li]) for arr in h_inputs]
                comp_v = float(comp_dec[li]) if real_valued else complex(comp_dec[li])
                try:
                    ex = reference(func, *in_args)
                except (ValueError, ZeroDivisionError):
                    continue
                if func in ("pow", "pow_real"):
                    e_mp = pow_conditioned_error_u(
                        dtype, comp_v, in_args[0], in_args[1], ex, is_real_exp=(func == "pow_real")
                    )
                else:
                    rnd = round_to(dtype, ex)
                    if ex == 0:
                        c_comp = complex(comp_v)
                        e_mp = 0.0 if c_comp == 0 else normwise_error_u(dtype, c_comp, ex)
                    else:
                        c_comp = complex(comp_v)
                        c_rnd = complex(rnd)
                        if (
                            c_comp == c_rnd
                            and math.isfinite(c_comp.real)
                            and math.isfinite(c_comp.imag)
                        ):
                            e_mp = 0.0
                        else:
                            e_mp = normwise_error_u(dtype, comp_v, rnd)
                if not math.isfinite(e_mp):
                    max_mp_err = float("inf")
                    worst_mp_input = [[float(arr[li].real), float(arr[li].imag)] for arr in h_inputs]
                elif math.isfinite(max_mp_err) and e_mp >= max_mp_err:
                    max_mp_err = e_mp
                    worst_mp_input = [[float(arr[li].real), float(arr[li].imag)] for arr in h_inputs]

        processed += cn
        chunk_id += 1

    hist = cp.asnumpy(d_hist)
    gpu_max_bits = cp.asnumpy(d_max_bits)[0]
    gpu_max = float(np.frombuffer(np.uint64(gpu_max_bits).tobytes(), dtype=np.float64)[0])
    nonfin_cnt = int(cp.asnumpy(d_nonfin_count)[0])
    sum_err = float(cp.asnumpy(d_sum_err)[0])

    if not math.isfinite(max_mp_err):
        max_err = float("inf")
        p999_err = float("inf")
        mean_err = float("inf")
    elif nonfin_cnt > 0 and int(cp.asnumpy(d_cand_count)[0]) > max_cands:
        max_err = float("inf")
        p999_err = float("inf")
        mean_err = float("inf")
    else:
        max_err = max_mp_err if worst_mp_input else gpu_max
        p999_err = hist_quantile(hist, 0.999)
        mean_err = sum_err / max(1, n)

    if not worst_mp_input and n > 0:
        # Retrieve first sample of chunk 0 as deterministic fallback when max_err == 0
        arr0 = [sample(region, dtype, 1, seed + arg_idx * 10007) for arg_idx in range(arity)]
        worst_mp_input = [[float(a[0].real), float(a[0].imag)] for a in arr0]

    if special_mismatches_override is not None:
        spec_mismatches = special_mismatches_override
    else:
        spec_mismatches = len(run_special_matrix(impl, func, dtype, flags=flags)) if check_specials else 0

    return RegionResult(
        func=func,
        impl=impl,
        dtype=dtype,
        region=region,
        n=n,
        max_err_u=max_err,
        p999_err_u=p999_err,
        mean_err_u=mean_err,
        worst_input=worst_mp_input,
        special_mismatches=spec_mismatches,
    )
