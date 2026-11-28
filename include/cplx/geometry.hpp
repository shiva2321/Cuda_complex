#pragma once

/**
 * Header-only host+device complex geometry primitives built on overflow-safe
 * cplx scalar arithmetic:
 *   - Conformal & Mobius transformations on C / Riemann sphere
 *   - Poincare disk hyperbolic geometry (Mobius add, distance, gyration, exp/log, parallel transport)
 *   - Complex projective space (CP^1 / CP^n Fubini-Study distance) and Bloch sphere map
 */

#include <cplx/complex.hpp>
#include <cplx/detail/config.hpp>
#include <cmath>

namespace cplx::geom {

namespace detail {

template <real_scalar T>
[[nodiscard]] inline CPLX_HD T real_hypot(T a, T b) noexcept {
    if constexpr (sizeof(T) == 4) {
        return ::hypotf(a, b);
    } else if constexpr (sizeof(T) == 8) {
        return ::hypot(a, b);
    } else {
        return static_cast<T>(::hypotf(static_cast<float>(a), static_cast<float>(b)));
    }
}

template <real_scalar T>
[[nodiscard]] inline CPLX_HD T real_atanh(T a) noexcept {
    if constexpr (sizeof(T) == 4) {
        return ::atanhf(a);
    } else if constexpr (sizeof(T) == 8) {
        return ::atanh(a);
    } else {
        return static_cast<T>(::atanhf(static_cast<float>(a)));
    }
}

template <real_scalar T>
[[nodiscard]] inline CPLX_HD T real_tanh(T a) noexcept {
    if constexpr (sizeof(T) == 4) {
        return ::tanhf(a);
    } else if constexpr (sizeof(T) == 8) {
        return ::tanh(a);
    } else {
        return static_cast<T>(::tanhf(static_cast<float>(a)));
    }
}

template <real_scalar T>
[[nodiscard]] inline CPLX_HD T real_atan(T a) noexcept {
    if constexpr (sizeof(T) == 4) {
        return ::atanf(a);
    } else if constexpr (sizeof(T) == 8) {
        return ::atan(a);
    } else {
        return static_cast<T>(::atanf(static_cast<float>(a)));
    }
}

}  // namespace detail

// =========================================================================
// 1. Conformal / Mobius / Riemann sphere geometry
// =========================================================================

template <real_scalar T>
struct mobius_matrix {
    complex<T> a, b, c, d;

    [[nodiscard]] constexpr CPLX_FI mobius_matrix operator*(const mobius_matrix& rhs) const noexcept {
        return mobius_matrix{
            a * rhs.a + b * rhs.c,
            a * rhs.b + b * rhs.d,
            c * rhs.a + d * rhs.c,
            c * rhs.b + d * rhs.d,
        };
    }
};

template <real_scalar T>
[[nodiscard]] inline CPLX_HD T max_abs_component(complex<T> z) noexcept {
    const T ar = z.re < T(0) ? -z.re : z.re;
    const T ai = z.im < T(0) ? -z.im : z.im;
    return ar > ai ? ar : ai;
}

template <real_scalar T>
[[nodiscard]] inline CPLX_HD complex<T> scale_pow2(complex<T> z, int exp_shift) noexcept {
    if constexpr (sizeof(T) == 4) {
        return complex<T>(::ldexpf(z.re, exp_shift), ::ldexpf(z.im, exp_shift));
    } else if constexpr (sizeof(T) == 8) {
        return complex<T>(::ldexp(z.re, exp_shift), ::ldexp(z.im, exp_shift));
    } else {
        return complex<T>(
            static_cast<T>(::ldexpf(static_cast<float>(z.re), exp_shift)),
            static_cast<T>(::ldexpf(static_cast<float>(z.im), exp_shift)));
    }
}

template <real_scalar T>
[[nodiscard]] inline CPLX_HD complex<T> mobius_eval(
    complex<T> a, complex<T> b, complex<T> c, complex<T> d, complex<T> z) noexcept {
    // Power-of-2 rescale of (a, b, c, d) preserves ratio exactly and eliminates intermediate overflow.
    T m = max_abs_component(a);
    const T mb = max_abs_component(b); if (mb > m) m = mb;
    const T mc = max_abs_component(c); if (mc > m) m = mc;
    const T md = max_abs_component(d); if (md > m) m = md;
    if (m > T(0) && (m - m) == T(0)) {
        const int shift = (sizeof(T) == 4) ? -::ilogbf(static_cast<float>(m)) : -::ilogb(static_cast<double>(m));
        a = scale_pow2(a, shift);
        b = scale_pow2(b, shift);
        c = scale_pow2(c, shift);
        d = scale_pow2(d, shift);
    }
    if (max_abs_component(z) > T(1)) {
        const complex<T> inv_z = complex<T>(T(1), T(0)) / z;
        return (a + b * inv_z) / (c + d * inv_z);
    }
    return (a * z + b) / (c * z + d);
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> cross_ratio(
    complex<T> z1, complex<T> z2, complex<T> z3, complex<T> z4) noexcept {
    // ((z1 - z3) / (z1 - z4)) * ((z2 - z4) / (z2 - z3)) avoids premature product overflow
    return ((z1 - z3) / (z1 - z4)) * ((z2 - z4) / (z2 - z3));
}

// Inverse stereographic projection C -> S^2 (unit sphere in R^3; infinity -> (0, 0, 1))
template <real_scalar T>
inline CPLX_HD void to_riemann_sphere(complex<T> z, T& X, T& Y, T& Z) noexcept {
    const T r = cplx::abs(z);
    if (!(r < T(1e18))) {
        X = T(0);
        Y = T(0);
        Z = T(1);
        return;
    }
    const T r2 = r * r;
    const T inv = T(1) / (T(1) + r2);
    X = (T(2) * z.re) * inv;
    Y = (T(2) * z.im) * inv;
    Z = (r2 - T(1)) * inv;
}

template <real_scalar T>
[[nodiscard]] inline CPLX_HD complex<T> from_riemann_sphere(T X, T Y, T Z) noexcept {
    const T denom = T(1) - Z;
    return complex<T>(X / denom, Y / denom);
}

// Cayley transform: Poincare disk D <-> Upper Half-Plane H (w = i * (1 + z) / (1 - z))
template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> cayley_disk_to_uhp(complex<T> z) noexcept {
    const complex<T> one(T(1), T(0));
    const complex<T> i_unit(T(0), T(1));
    return i_unit * ((one + z) / (one - z));
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> cayley_uhp_to_disk(complex<T> w) noexcept {
    const complex<T> i_unit(T(0), T(1));
    return (w - i_unit) / (w + i_unit);
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> joukowsky(complex<T> z) noexcept {
    return z + (complex<T>(T(1), T(0)) / z);
}

// =========================================================================
// 2. Poincare Disk Hyperbolic Geometry (D = {z in C : sqrt(c) * |z| < 1})
// =========================================================================

// Mobius addition on D with curvature -c (c > 0): (u + v) / (1 + c * conj(u) * v)
template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> poincare_add(complex<T> u, complex<T> v, T c = T(1)) noexcept {
    const complex<T> one(T(1), T(0));
    const complex<T> uv = cplx::conj(u) * v;
    const complex<T> denom = one + complex<T>(c * uv.re, c * uv.im);
    return (u + v) / denom;
}

// Exact hyperbolic distance on Poincare disk with curvature -c
template <real_scalar T>
[[nodiscard]] inline CPLX_HD T poincare_dist(complex<T> u, complex<T> v, T c = T(1)) noexcept {
    const T sc = (sizeof(T) == 4) ? ::sqrtf(static_cast<float>(c)) : ::sqrt(static_cast<double>(c));
    const complex<T> diff = poincare_add(-u, v, c);
    const T norm_scaled = cplx::abs(diff) * sc;
    const T limit = (sizeof(T) == 4) ? T(1.0f - 1e-6f) : T(1.0 - 1e-12);
    const T clamped = norm_scaled < limit ? norm_scaled : limit;
    return (T(2) / sc) * detail::real_atanh(clamped);
}

// Thomas precession gyration gyr[u, v]w in C (unit phase factor preserving inner product)
template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> poincare_gyr(
    complex<T> u, complex<T> v, complex<T> w, T c = T(1)) noexcept {
    const complex<T> uv = cplx::conj(u) * v;
    const complex<T> a(T(1) + c * uv.re, c * uv.im);
    // gyr[u, v]w = (a / conj(a)) * w = (a^2 / |a|^2) * w -> zero division overflow via cplx::operator/
    return (a / cplx::conj(a)) * w;
}

template <real_scalar T>
[[nodiscard]] inline CPLX_HD complex<T> poincare_exp(complex<T> x, complex<T> v, T c = T(1)) noexcept {
    const T sc = (sizeof(T) == 4) ? ::sqrtf(static_cast<float>(c)) : ::sqrt(static_cast<double>(c));
    const T vn = cplx::abs(v);
    if (vn <= T(0)) return x;
    const T x_r = cplx::abs(x);
    const T x2 = x_r * x_r;
    const T lambda_half = T(1) / (T(1) - c * x2);  // lambda_x / 2 = 1 / (1 - c|x|^2)
    const T arg = sc * lambda_half * vn;
    const T scale = detail::real_tanh(arg) / (sc * vn);
    const complex<T> step(v.re * scale, v.im * scale);
    return poincare_add(x, step, c);
}

template <real_scalar T>
[[nodiscard]] inline CPLX_HD complex<T> poincare_log(complex<T> x, complex<T> y, T c = T(1)) noexcept {
    const T sc = (sizeof(T) == 4) ? ::sqrtf(static_cast<float>(c)) : ::sqrt(static_cast<double>(c));
    const complex<T> m = poincare_add(-x, y, c);
    const T mn = cplx::abs(m);
    if (mn <= T(0)) return complex<T>(T(0), T(0));
    const T limit = (sizeof(T) == 4) ? T(1.0f - 1e-6f) : T(1.0 - 1e-12);
    const T clamped = (sc * mn) < limit ? (sc * mn) : limit;
    const T x_r = cplx::abs(x);
    const T one_minus_cx2 = T(1) - c * (x_r * x_r);
    const T factor = (one_minus_cx2 / sc) * (detail::real_atanh(clamped) / mn);
    return complex<T>(m.re * factor, m.im * factor);
}

template <real_scalar T>
[[nodiscard]] inline CPLX_HD complex<T> poincare_parallel_transport(
    complex<T> x, complex<T> y, complex<T> v, T c = T(1)) noexcept {
    const T x_r = cplx::abs(x);
    const T y_r = cplx::abs(y);
    const T ratio = (T(1) - c * x_r * x_r) / (T(1) - c * y_r * y_r);
    const complex<T> rot = poincare_gyr(y, -x, v, c);
    return complex<T>(rot.re * ratio, rot.im * ratio);
}

// =========================================================================
// 3. Complex Projective CP^1 (Fubini-Study) & SU(2) Bloch sphere
// =========================================================================

// Overflow-safe Fubini-Study geodesic distance on CP^1 = Riemann sphere in affine coords z in C
template <real_scalar T>
[[nodiscard]] inline CPLX_HD T fubini_study_cp1_dist(complex<T> z1, complex<T> z2) noexcept {
    // Exact stable formula: atan2(|z1 - z2|, |1 + conj(z1) * z2|) avoids acos precision loss near 0!
    const complex<T> num = z1 - z2;
    const complex<T> den = complex<T>(T(1), T(0)) + cplx::conj(z1) * z2;
    const T an = cplx::abs(num);
    const T ad = cplx::abs(den);
    if constexpr (sizeof(T) == 4) {
        return ::atan2f(an, ad);
    } else {
        return ::atan2(static_cast<double>(an), static_cast<double>(ad));
    }
}

template <real_scalar T>
inline CPLX_HD void bloch_vector(complex<T> alpha, complex<T> beta, T& sx, T& sy, T& sz) noexcept {
    const complex<T> ab = alpha * cplx::conj(beta);
    const T na = cplx::abs(alpha);
    const T nb = cplx::abs(beta);
    const T norm2 = na * na + nb * nb;
    const T inv = (norm2 > T(0)) ? (T(1) / norm2) : T(1);
    sx = (T(2) * ab.re) * inv;
    sy = (-T(2) * ab.im) * inv;
    sz = (na * na - nb * nb) * inv;
}

}  // namespace cplx::geom
