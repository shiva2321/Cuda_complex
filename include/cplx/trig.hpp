#pragma once

#include <cplx/detail/backend.hpp>
#include <cplx/detail/config.hpp>
#include <cplx/detail/fp_traits.hpp>
#include <cplx/expfam.hpp>
#include <cplx/type.hpp>

namespace cplx {
namespace detail {

template <typename C>
CPLX_HD inline void sinh_compute(C x, C y, C& out_re, C& out_im) noexcept {
    using M = math<C>;
    if (M::is_nan(x)) {
        out_re = M::quiet_nan();
        out_im = (y == C(0) && !M::is_nan(y)) ? y : M::quiet_nan();
        return;
    }
    if (!M::is_finite(y)) {
        if (M::is_inf(x) || x == C(0)) {
            out_re = x;
            out_im = M::quiet_nan();
        } else {
            out_re = M::quiet_nan();
            out_im = M::quiet_nan();
        }
        return;
    }
    if (y == C(0)) {
        out_re = M::is_inf(x) ? x : M::sinh(x);
        out_im = y;
        return;
    }
    C s{}, c{};
    M::sincos(y, s, c);
    if (M::is_inf(x)) {
        out_re = M::copysign(M::infinity(), M::mul_rn(x, c));
        out_im = M::copysign(M::infinity(), s);
        return;
    }
    const C ax = M::fabs(x);
    if (ax <= exp_params<C>::overflow_thresh()) {
        out_re = M::sinh(x) * c;
        out_im = M::cosh(x) * s;
        return;
    }
    if (ax > exp_params<C>::overflow_cap()) {
        out_re = M::copysign(M::infinity(), M::mul_rn(x, c));
        out_im = M::copysign(M::infinity(), s);
        return;
    }
    int k = 0;
    const C e = exp_extended_split(ax, k);
    out_re = M::scalbn(M::copysign(e, x) * c, k - 1);
    out_im = M::scalbn(e * s, k - 1);
}

template <typename C>
CPLX_HD inline void cosh_compute(C x, C y, C& out_re, C& out_im) noexcept {
    using M = math<C>;
    if (M::is_nan(x)) {
        out_re = M::quiet_nan();
        out_im = (y == C(0) && !M::is_nan(y)) ? y : M::quiet_nan();
        return;
    }
    if (!M::is_finite(y)) {
        if (M::is_inf(x)) {
            out_re = M::infinity();
            out_im = M::quiet_nan();
        } else if (x == C(0)) {
            out_re = M::quiet_nan();
            out_im = x;
        } else {
            out_re = M::quiet_nan();
            out_im = M::quiet_nan();
        }
        return;
    }
    if (y == C(0)) {
        out_re = M::is_inf(x) ? M::infinity() : M::cosh(x);
        out_im = M::mul_rn(M::copysign(C(1), x), y);
        return;
    }
    C s{}, c{};
    M::sincos(y, s, c);
    if (M::is_inf(x)) {
        out_re = M::copysign(M::infinity(), c);
        out_im = M::copysign(M::infinity(), M::mul_rn(x, s));
        return;
    }
    const C ax = M::fabs(x);
    if (ax <= exp_params<C>::overflow_thresh()) {
        out_re = M::cosh(x) * c;
        out_im = M::sinh(x) * s;
        return;
    }
    if (ax > exp_params<C>::overflow_cap()) {
        out_re = M::copysign(M::infinity(), c);
        out_im = M::copysign(M::infinity(), M::mul_rn(x, s));
        return;
    }
    int k = 0;
    const C e = exp_extended_split(ax, k);
    out_re = M::scalbn(e * c, k - 1);
    out_im = M::scalbn(M::copysign(e, x) * s, k - 1);
}

template <typename C>
CPLX_HD inline void tanh_compute(C x, C y, C& out_re, C& out_im) noexcept {
    using M = math<C>;
    if (M::is_nan(x)) {
        out_re = M::quiet_nan();
        out_im = (y == C(0) && !M::is_nan(y)) ? y : M::quiet_nan();
        return;
    }
    if (M::is_inf(x)) {
        out_re = M::copysign(C(1), x);
        if (!M::is_finite(y)) {
            out_im = M::copysign(C(0), C(1));
        } else if (y == C(0)) {
            out_im = y;
        } else {
            out_im = M::copysign(C(0), M::sin(C(2) * y));
        }
        return;
    }
    if (!M::is_finite(y)) {
        out_re = M::quiet_nan();
        out_im = M::quiet_nan();
        return;
    }
    if (y == C(0)) {
        out_re = M::tanh(x);
        out_im = y;
        return;
    }
    const C ax = M::fabs(x);
    C s{}, c{};
    M::sincos(y, s, c);
    if (ax >= C(1)) {
        const C u = M::exp(C(-2) * ax);
        const C s2 = C(2) * s * c;
        const C c2 = (c + s) * (c - s);
        const C u2 = M::mul_rn(u, u);
        const C den = C(1) + u2 + C(2) * u * c2;
        out_re = M::copysign((C(1) - u2) / den, x);
        out_im = (C(2) * u * s2) / den;
        return;
    }
    const C sh = M::sinh(x);
    const C ch = M::cosh(x);
    const C den = sh * sh + c * c;
    out_re = (sh * ch) / den;
    out_im = (s * c) / den;
}

template <typename C>
struct trig_quad_bound;

template <>
struct trig_quad_bound<float> {
    CPLX_FI static float hi() noexcept { return 0x1.0p60f; }
};

template <>
struct trig_quad_bound<double> {
    CPLX_FI static double hi() noexcept { return 0x1.0p500; }
};

template <typename C>
CPLX_HD inline void hull_asin_kernel(C ax, C ay, C& r_asin, C& r_acos, C& r_im) noexcept {
    using M = math<C>;
    const C quad_hi = trig_quad_bound<C>::hi();
    if (ax == C(0) && ay == C(0)) {
        r_asin = C(0);
        r_acos = M::half_pi();
        r_im = C(0);
        return;
    }
    if (ay == C(0)) {
        if (ax <= C(1)) {
            r_asin = M::asin(ax);
            r_acos = M::acos(ax);
            r_im = C(0);
        } else {
            r_asin = M::half_pi();
            r_acos = C(0);
            r_im = (ax > quad_hi) ? (M::ln2() + M::log(ax)) : M::acosh(ax);
        }
        return;
    }
    if (ax < M::norm_lo() && ay < M::norm_lo()) {
        r_asin = ax;
        r_acos = M::half_pi();
        r_im = ay;
        return;
    }
    if (ax > quad_hi || ay > quad_hi) {
        const C hi = M::fmax(ax, ay);
        const C lo = M::fmin(ax, ay);
        const C t = lo / hi;
        r_im = M::ln2() + M::log(hi) + C(0.5) * M::log1p(t * t);
        r_asin = M::atan2(ax, ay);
        r_acos = M::atan2(ay, ax);
        return;
    }
    if (ax < C(1) && ay <= M::epsilon() * (C(1) - ax)) {
        r_asin = M::asin(ax);
        r_acos = M::acos(ax);
        r_im = ay / M::sqrt((C(1) - ax) * (C(1) + ax));
        return;
    }
    if (ax > C(1) && ay < M::norm_lo()) {
        const C denom = M::sqrt((ax - C(1)) * (ax + C(1)));
        r_acos = ay / denom;
        r_asin = M::half_pi() - r_acos;
        r_im = M::acosh(ax);
        return;
    }

    const C xm1 = ax - C(1);
    const C xp1 = ax + C(1);
    const C r = M::hypot(xp1, ay);
    const C s = M::hypot(xm1, ay);
    const C a = C(0.5) * (r + s);

    // amx = a - ax >= 0 without squaring subnormal ay before dividing
    const C t_xp1 = ay * (ay / (r + xp1));
    const C t_s = (ax > C(1)) ? (ay * (ay / (s + xm1))) : (s + (C(1) - ax));
    const C amx = C(0.5) * (t_xp1 + t_s);
    const C apx = a + ax;
    const C d = M::sqrt(amx * apx);

    const C b = ax / a;
    if (b <= C(0.6417)) {
        r_asin = M::asin(b);
        r_acos = M::acos(b);
    } else {
        r_asin = M::atan2(ax, d);
        r_acos = M::atan2(d, ax);
    }

    // a_minus_1 = a - 1 >= 0 without cancellation or subnormal underflow
    const C am1 = (ax <= C(1)) ? (C(0.5) * (t_xp1 + ay * (ay / (s + (C(1) - ax))))) : (amx + xm1);
    const C sq = M::sqrt(am1 * (a + C(1)));
    r_im = (a <= C(1.5)) ? M::log1p(am1 + sq) : M::log(a + sq);
}

template <typename C>
CPLX_HD inline void asin_compute(C x, C y, C& out_re, C& out_im) noexcept {
    using M = math<C>;
    if (M::is_nan(x)) {
        if (M::is_inf(y)) {
            out_re = M::quiet_nan();
            out_im = y;
        } else {
            out_re = M::quiet_nan();
            out_im = M::quiet_nan();
        }
        return;
    }
    if (M::is_nan(y)) {
        if (M::is_inf(x)) {
            out_re = M::quiet_nan();
            out_im = M::infinity();
        } else {
            out_re = (x == C(0)) ? x : M::quiet_nan();
            out_im = M::quiet_nan();
        }
        return;
    }
    if (M::is_inf(x) || M::is_inf(y)) {
        if (M::is_inf(x) && M::is_inf(y)) {
            out_re = M::copysign(M::quarter_pi(), x);
            out_im = y;
        } else if (M::is_inf(x)) {
            out_re = M::copysign(M::half_pi(), x);
            out_im = M::copysign(M::infinity(), y);
        } else {
            out_re = M::copysign(C(0), x);
            out_im = y;
        }
        return;
    }
    C r_asin{}, r_acos{}, r_im{};
    hull_asin_kernel(M::fabs(x), M::fabs(y), r_asin, r_acos, r_im);
    out_re = M::copysign(r_asin, x);
    out_im = M::copysign(r_im, y);
}

template <typename C>
CPLX_HD inline void acos_compute(C x, C y, C& out_re, C& out_im) noexcept {
    using M = math<C>;
    if (M::is_nan(x)) {
        if (M::is_inf(y)) {
            out_re = M::quiet_nan();
            out_im = -y;
        } else {
            out_re = M::quiet_nan();
            out_im = M::quiet_nan();
        }
        return;
    }
    if (M::is_nan(y)) {
        if (M::is_inf(x)) {
            out_re = M::quiet_nan();
            out_im = M::infinity();
        } else {
            out_re = (x == C(0)) ? M::half_pi() : M::quiet_nan();
            out_im = M::quiet_nan();
        }
        return;
    }
    if (M::is_inf(x) || M::is_inf(y)) {
        if (M::is_inf(x) && M::is_inf(y)) {
            out_re = (x < C(0)) ? (C(3) * M::quarter_pi()) : M::quarter_pi();
            out_im = -y;
        } else if (M::is_inf(x)) {
            out_re = (x < C(0)) ? M::pi() : C(0);
            out_im = -M::copysign(M::infinity(), y);
        } else {
            out_re = M::half_pi();
            out_im = -y;
        }
        return;
    }
    C r_asin{}, r_acos{}, r_im{};
    hull_asin_kernel(M::fabs(x), M::fabs(y), r_asin, r_acos, r_im);
    out_re = (x < C(0)) ? (M::pi() - r_acos) : r_acos;
    out_im = -M::copysign(r_im, y);
}

template <typename C>
CPLX_HD inline void asinh_compute(C x, C y, C& out_re, C& out_im) noexcept {
    using M = math<C>;
    if (M::is_nan(x)) {
        if (M::is_inf(y)) {
            out_re = M::infinity();
            out_im = M::quiet_nan();
        } else {
            out_re = M::quiet_nan();
            out_im = (y == C(0)) ? y : M::quiet_nan();
        }
        return;
    }
    if (M::is_nan(y)) {
        out_re = M::is_inf(x) ? x : M::quiet_nan();
        out_im = M::quiet_nan();
        return;
    }
    if (M::is_inf(x) || M::is_inf(y)) {
        if (M::is_inf(x) && M::is_inf(y)) {
            out_re = x;
            out_im = M::copysign(M::quarter_pi(), y);
        } else if (M::is_inf(x)) {
            out_re = x;
            out_im = M::copysign(C(0), y);
        } else {
            out_re = M::copysign(M::infinity(), x);
            out_im = M::copysign(M::half_pi(), y);
        }
        return;
    }
    C r_asin{}, r_acos{}, r_im{};
    hull_asin_kernel(M::fabs(y), M::fabs(x), r_asin, r_acos, r_im);
    out_re = M::copysign(r_im, x);
    out_im = M::copysign(r_asin, y);
}

template <typename C>
CPLX_HD inline void acosh_compute(C x, C y, C& out_re, C& out_im) noexcept {
    using M = math<C>;
    if (M::is_nan(x)) {
        if (M::is_inf(y)) {
            out_re = M::infinity();
            out_im = M::quiet_nan();
        } else {
            out_re = M::quiet_nan();
            out_im = M::quiet_nan();
        }
        return;
    }
    if (M::is_nan(y)) {
        out_re = M::is_inf(x) ? M::infinity() : M::quiet_nan();
        out_im = M::quiet_nan();
        return;
    }
    if (M::is_inf(x) || M::is_inf(y)) {
        out_re = M::infinity();
        if (M::is_inf(x) && M::is_inf(y)) {
            const C ang = (x < C(0)) ? (C(3) * M::quarter_pi()) : M::quarter_pi();
            out_im = M::copysign(ang, y);
        } else if (M::is_inf(x)) {
            const C ang = (x < C(0)) ? M::pi() : C(0);
            out_im = M::copysign(ang, y);
        } else {
            out_im = M::copysign(M::half_pi(), y);
        }
        return;
    }
    C r_asin{}, r_acos{}, r_im{};
    hull_asin_kernel(M::fabs(x), M::fabs(y), r_asin, r_acos, r_im);
    out_re = r_im;
    const C ang = (x < C(0)) ? (M::pi() - r_acos) : r_acos;
    out_im = M::copysign(ang, y);
}

template <typename C>
CPLX_HD inline void atanh_compute(C x, C y, C& out_re, C& out_im) noexcept {
    using M = math<C>;
    if (M::is_nan(x)) {
        if (M::is_inf(y)) {
            out_re = C(0);
            out_im = M::copysign(M::half_pi(), y);
        } else {
            out_re = M::quiet_nan();
            out_im = M::quiet_nan();
        }
        return;
    }
    if (M::is_nan(y)) {
        if (M::is_inf(x)) {
            out_re = M::copysign(C(0), x);
            out_im = M::quiet_nan();
        } else if (x == C(0)) {
            out_re = x;
            out_im = M::quiet_nan();
        } else {
            out_re = M::quiet_nan();
            out_im = M::quiet_nan();
        }
        return;
    }
    if (M::is_inf(x) || M::is_inf(y)) {
        out_re = M::copysign(C(0), x);
        out_im = M::copysign(M::half_pi(), y);
        return;
    }
    const C rx = M::fabs(x);
    const C ry = M::fabs(y);
    const C quad_hi = trig_quad_bound<C>::hi();
    if (ry == C(0)) {
        if (rx == C(0)) {
            out_re = x;
            out_im = y;
        } else if (rx < C(1)) {
            out_re = M::copysign(M::atanh(rx), x);
            out_im = y;
        } else if (rx == C(1)) {
            out_re = M::copysign(M::infinity(), x);
            out_im = y;
        } else {
            const C a = (rx > quad_hi) ? (C(1) / rx) : C(0.5) * M::log1p(C(2) / (rx - C(1)));
            out_re = M::copysign(a, x);
            out_im = M::copysign(M::half_pi(), y);
        }
        return;
    }
    if (rx > quad_hi || ry > quad_hi) {
        const C hi = M::fmax(rx, ry);
        const C lo = M::fmin(rx, ry);
        const C t = lo / hi;
        const C re_abs = ((rx / hi) / hi) / (C(1) + t * t);
        out_re = M::copysign(re_abs, x);
        out_im = M::copysign(M::half_pi(), y);
        return;
    }

    const C d = C(1) - rx;
    const C ad = M::fabs(d);
    C re_abs{};
    if (rx == C(0)) {
        re_abs = C(0);
    } else if (ry < M::norm_lo()) {
        if (ad < M::norm_lo()) {
            const C hi = M::fmax(ad, ry);
            const C lo = M::fmin(ad, ry);
            const C t = lo / hi;
            re_abs = C(0.25) * M::log(C(4) * rx) - C(0.5) * (M::log(hi) + C(0.5) * M::log1p(t * t));
        } else if (rx < C(1)) {
            re_abs = M::atanh(rx);
        } else {
            re_abs = C(0.5) * M::log1p(C(2) / (rx - C(1)));
        }
    } else {
        const C s = d * d + ry * ry;
        const C q = (C(4) * rx) / s;
        re_abs = (q <= C(1e4)) ? C(0.25) * M::log1p(q) : C(0.25) * M::log(C(1) + q);
    }

    const C im_abs = C(0.5) * (M::atan2(ry, C(1) + rx) + M::atan2(ry, d));
    out_re = M::copysign(re_abs, x);
    out_im = M::copysign(im_abs, y);
}

}  // namespace detail

template <typename T>
CPLX_HD inline complex<T> sinh(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C re{}, im{};
    detail::sinh_compute(F::to_compute(z.real()), F::to_compute(z.imag()), re, im);
    return complex<T>(F::from_compute(re), F::from_compute(im));
}

template <typename T>
CPLX_HD inline complex<T> cosh(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C re{}, im{};
    detail::cosh_compute(F::to_compute(z.real()), F::to_compute(z.imag()), re, im);
    return complex<T>(F::from_compute(re), F::from_compute(im));
}

template <typename T>
CPLX_HD inline complex<T> tanh(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C re{}, im{};
    detail::tanh_compute(F::to_compute(z.real()), F::to_compute(z.imag()), re, im);
    return complex<T>(F::from_compute(re), F::from_compute(im));
}

template <typename T>
CPLX_HD inline complex<T> sin(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C u{}, v{};
    detail::sinh_compute(F::to_compute(z.imag()), F::to_compute(z.real()), u, v);
    return complex<T>(F::from_compute(v), F::from_compute(u));
}

template <typename T>
CPLX_HD inline complex<T> cos(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C re{}, im{};
    detail::cosh_compute(F::to_compute(z.imag()), F::to_compute(z.real()), re, im);
    return complex<T>(F::from_compute(re), F::from_compute(detail::negate_scalar_exact(im)));
}

template <typename T>
CPLX_HD inline complex<T> tan(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C u{}, v{};
    detail::tanh_compute(F::to_compute(z.imag()), F::to_compute(z.real()), u, v);
    return complex<T>(F::from_compute(v), F::from_compute(u));
}

template <typename T>
CPLX_HD inline complex<T> asin(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C re{}, im{};
    detail::asin_compute(F::to_compute(z.real()), F::to_compute(z.imag()), re, im);
    return complex<T>(F::from_compute(re), F::from_compute(im));
}

template <typename T>
CPLX_HD inline complex<T> acos(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C re{}, im{};
    detail::acos_compute(F::to_compute(z.real()), F::to_compute(z.imag()), re, im);
    return complex<T>(F::from_compute(re), F::from_compute(im));
}

template <typename T>
CPLX_HD inline complex<T> asinh(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C re{}, im{};
    detail::asinh_compute(F::to_compute(z.real()), F::to_compute(z.imag()), re, im);
    return complex<T>(F::from_compute(re), F::from_compute(im));
}

template <typename T>
CPLX_HD inline complex<T> acosh(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C re{}, im{};
    detail::acosh_compute(F::to_compute(z.real()), F::to_compute(z.imag()), re, im);
    return complex<T>(F::from_compute(re), F::from_compute(im));
}

template <typename T>
CPLX_HD inline complex<T> atanh(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C re{}, im{};
    detail::atanh_compute(F::to_compute(z.real()), F::to_compute(z.imag()), re, im);
    return complex<T>(F::from_compute(re), F::from_compute(im));
}

template <typename T>
CPLX_HD inline complex<T> atan(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C u{}, v{};
    detail::atanh_compute(F::to_compute(z.imag()), F::to_compute(z.real()), u, v);
    return complex<T>(F::from_compute(v), F::from_compute(u));
}

}  // namespace cplx
