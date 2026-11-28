#pragma once

#include <cplx/detail/backend.hpp>
#include <cplx/detail/config.hpp>
#include <cplx/detail/fp_traits.hpp>
#include <cplx/type.hpp>

namespace cplx {
namespace fast {
namespace detail {

template <typename C>
struct fast_math {
    using M = ::cplx::detail::math<C>;

    CPLX_FI static C fdiv(C a, C b) noexcept {
        if constexpr (sizeof(C) == 4) {
#if defined(__CUDA_ARCH__)
            return __fdividef(a, b);
#else
            return a / b;
#endif
        } else {
            return a / b;
        }
    }

    CPLX_FI static C fexp(C x) noexcept {
        if constexpr (sizeof(C) == 4) {
#if defined(__CUDA_ARCH__)
            return __expf(x);
#else
            return M::exp(x);
#endif
        } else {
            return M::exp(x);
        }
    }

    CPLX_FI static C flog(C x) noexcept {
        if constexpr (sizeof(C) == 4) {
#if defined(__CUDA_ARCH__)
            return __logf(x);
#else
            return M::log(x);
#endif
        } else {
            return M::log(x);
        }
    }

    CPLX_FI static void fsincos(C x, C& s, C& c) noexcept {
        if constexpr (sizeof(C) == 4) {
#if defined(__CUDA_ARCH__)
            __sincosf(x, &s, &c);
#else
            M::sincos(x, s, c);
#endif
        } else {
            M::sincos(x, s, c);
        }
    }

    CPLX_FI static C fsqrt(C x) noexcept {
        return M::sqrt(x);
    }

    CPLX_FI static void hull_fast(C ax, C ay, C& r_asin, C& r_acos, C& r_im) noexcept {
        const C xp1 = ax + C(1);
        const C xm1 = ax - C(1);
        const C r = fsqrt(xp1 * xp1 + ay * ay);
        const C s = fsqrt(xm1 * xm1 + ay * ay);
        const C a = C(0.5) * (r + s);
        const C safe_a = M::fmax(a, M::min_normal());
        const C b = M::fmin(C(1), fdiv(ax, safe_a));
        r_asin = M::asin(b);
        r_acos = M::acos(b);
        r_im = flog(a + fsqrt(M::fmax(a * a - C(1), C(0))));
    }
};

}  // namespace detail

// Arithmetic / basic ops (>= 1.3x measured f32 speedup over default cplx::)

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> div(const complex<T>& a, const complex<T>& b) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    const C ar = F::to_compute(a.real());
    const C ai = F::to_compute(a.imag());
    const C br = F::to_compute(b.real());
    const C bi = F::to_compute(b.imag());
    const C inv = detail::fast_math<C>::fdiv(C(1), br * br + bi * bi);
    return complex<T>(
        F::from_compute((ar * br + ai * bi) * inv),
        F::from_compute((ai * br - ar * bi) * inv)
    );
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> rcp(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    const C x = F::to_compute(z.real());
    const C y = F::to_compute(z.imag());
    const C inv = detail::fast_math<C>::fdiv(C(1), x * x + y * y);
    return complex<T>(F::from_compute(x * inv), F::from_compute(-y * inv));
}

template <real_scalar T>
[[nodiscard]] CPLX_FI T abs(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    const C x = F::to_compute(z.real());
    const C y = F::to_compute(z.imag());
    return F::from_compute(detail::fast_math<C>::fsqrt(x * x + y * y));
}

// Exponential, logarithmic & power ops (>= 1.3x measured f32 speedup)

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> exp(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using FM = detail::fast_math<C>;
    const C e = FM::fexp(F::to_compute(z.real()));
    C s{}, c{};
    FM::fsincos(F::to_compute(z.imag()), s, c);
    return complex<T>(F::from_compute(e * c), F::from_compute(e * s));
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> log(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = ::cplx::detail::math<C>;
    const C x = F::to_compute(z.real());
    const C y = F::to_compute(z.imag());
    return complex<T>(
        F::from_compute(C(0.5) * detail::fast_math<C>::flog(x * x + y * y)),
        F::from_compute(M::atan2(y, x))
    );
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> log10(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = ::cplx::detail::math<C>;
    const C x = F::to_compute(z.real());
    const C y = F::to_compute(z.imag());
    const C inv_ln10 = M::inv_ln10();
    return complex<T>(
        F::from_compute(C(0.5) * inv_ln10 * detail::fast_math<C>::flog(x * x + y * y)),
        F::from_compute(inv_ln10 * M::atan2(y, x))
    );
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> log1p(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = ::cplx::detail::math<C>;
    const C x = F::to_compute(z.real()) + C(1);
    const C y = F::to_compute(z.imag());
    return complex<T>(
        F::from_compute(C(0.5) * detail::fast_math<C>::flog(x * x + y * y)),
        F::from_compute(M::atan2(y, x))
    );
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> pow(const complex<T>& z, const complex<T>& w) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = ::cplx::detail::math<C>;
    using FM = detail::fast_math<C>;
    const C zr = F::to_compute(z.real());
    const C zi = F::to_compute(z.imag());
    const C wr = F::to_compute(w.real());
    const C wi = F::to_compute(w.imag());
    const C r2 = zr * zr + zi * zi;
    if (r2 == C(0)) {
        const C re0 = (wr == C(0) && wi == C(0)) ? C(1) : C(0);
        return complex<T>(F::from_compute(re0), F::from_compute(C(0)));
    }
    const C lr = C(0.5) * FM::flog(r2);
    const C th = M::atan2(zi, zr);
    const C mag = FM::fexp(wr * lr - wi * th);
    const C ang = wr * th + wi * lr;
    C s{}, c{};
    FM::fsincos(ang, s, c);
    return complex<T>(F::from_compute(mag * c), F::from_compute(mag * s));
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> pow(const complex<T>& z, const T& p) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = ::cplx::detail::math<C>;
    using FM = detail::fast_math<C>;
    const C zr = F::to_compute(z.real());
    const C zi = F::to_compute(z.imag());
    const C pv = F::to_compute(p);
    const C r2 = zr * zr + zi * zi;
    if (r2 == C(0)) {
        const C re0 = (pv == C(0)) ? C(1) : C(0);
        return complex<T>(F::from_compute(re0), F::from_compute(C(0)));
    }
    const C mag = FM::fexp(C(0.5) * pv * FM::flog(r2));
    const C ang = pv * M::atan2(zi, zr);
    C s{}, c{};
    FM::fsincos(ang, s, c);
    return complex<T>(F::from_compute(mag * c), F::from_compute(mag * s));
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> pow(const T& x, const complex<T>& w) noexcept {
    return ::cplx::fast::pow(complex<T>(x, ::cplx::detail::fp_traits<T>::zero()), w);
}

// Trigonometric & hyperbolic ops (>= 1.3x measured f32 speedup)

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> sinh(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using FM = detail::fast_math<C>;
    C s{}, c{};
    FM::fsincos(F::to_compute(z.imag()), s, c);
    const C ep = FM::fexp(F::to_compute(z.real()));
    const C em = FM::fdiv(C(1), ep);
    return complex<T>(
        F::from_compute(C(0.5) * (ep - em) * c),
        F::from_compute(C(0.5) * (ep + em) * s)
    );
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> cosh(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using FM = detail::fast_math<C>;
    C s{}, c{};
    FM::fsincos(F::to_compute(z.imag()), s, c);
    const C ep = FM::fexp(F::to_compute(z.real()));
    const C em = FM::fdiv(C(1), ep);
    return complex<T>(
        F::from_compute(C(0.5) * (ep + em) * c),
        F::from_compute(C(0.5) * (ep - em) * s)
    );
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> tanh(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using FM = detail::fast_math<C>;
    C s2{}, c2{};
    FM::fsincos(C(2) * F::to_compute(z.imag()), s2, c2);
    const C ep = FM::fexp(C(2) * F::to_compute(z.real()));
    const C em = FM::fdiv(C(1), ep);
    const C ch2 = C(0.5) * (ep + em);
    const C sh2 = C(0.5) * (ep - em);
    const C inv_d = FM::fdiv(C(1), ch2 + c2);
    return complex<T>(F::from_compute(sh2 * inv_d), F::from_compute(s2 * inv_d));
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> sin(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using FM = detail::fast_math<C>;
    C s{}, c{};
    FM::fsincos(F::to_compute(z.real()), s, c);
    const C ep = FM::fexp(F::to_compute(z.imag()));
    const C em = FM::fdiv(C(1), ep);
    return complex<T>(
        F::from_compute(s * C(0.5) * (ep + em)),
        F::from_compute(c * C(0.5) * (ep - em))
    );
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> cos(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using FM = detail::fast_math<C>;
    C s{}, c{};
    FM::fsincos(F::to_compute(z.real()), s, c);
    const C ep = FM::fexp(F::to_compute(z.imag()));
    const C em = FM::fdiv(C(1), ep);
    return complex<T>(
        F::from_compute(c * C(0.5) * (ep + em)),
        F::from_compute(-s * C(0.5) * (ep - em))
    );
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> tan(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using FM = detail::fast_math<C>;
    C s2{}, c2{};
    FM::fsincos(C(2) * F::to_compute(z.real()), s2, c2);
    const C ep = FM::fexp(C(2) * F::to_compute(z.imag()));
    const C em = FM::fdiv(C(1), ep);
    const C ch2 = C(0.5) * (ep + em);
    const C sh2 = C(0.5) * (ep - em);
    const C inv_d = FM::fdiv(C(1), c2 + ch2);
    return complex<T>(F::from_compute(s2 * inv_d), F::from_compute(sh2 * inv_d));
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> asin(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = ::cplx::detail::math<C>;
    const C x = F::to_compute(z.real());
    const C y = F::to_compute(z.imag());
    C ra{}, rc{}, ri{};
    detail::fast_math<C>::hull_fast(M::fabs(x), M::fabs(y), ra, rc, ri);
    return complex<T>(F::from_compute(M::copysign(ra, x)), F::from_compute(M::copysign(ri, y)));
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> acos(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = ::cplx::detail::math<C>;
    const C x = F::to_compute(z.real());
    const C y = F::to_compute(z.imag());
    C ra{}, rc{}, ri{};
    detail::fast_math<C>::hull_fast(M::fabs(x), M::fabs(y), ra, rc, ri);
    const C re = (x < C(0)) ? (M::pi() - rc) : rc;
    return complex<T>(F::from_compute(re), F::from_compute(-M::copysign(ri, y)));
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> asinh(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = ::cplx::detail::math<C>;
    const C x = F::to_compute(z.real());
    const C y = F::to_compute(z.imag());
    C ra{}, rc{}, ri{};
    detail::fast_math<C>::hull_fast(M::fabs(y), M::fabs(x), ra, rc, ri);
    return complex<T>(F::from_compute(M::copysign(ri, x)), F::from_compute(M::copysign(ra, y)));
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> acosh(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = ::cplx::detail::math<C>;
    const C x = F::to_compute(z.real());
    const C y = F::to_compute(z.imag());
    C ra{}, rc{}, ri{};
    detail::fast_math<C>::hull_fast(M::fabs(x), M::fabs(y), ra, rc, ri);
    const C ang = (x < C(0)) ? (M::pi() - rc) : rc;
    return complex<T>(F::from_compute(ri), F::from_compute(M::copysign(ang, y)));
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> atan(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = ::cplx::detail::math<C>;
    using FM = detail::fast_math<C>;
    const C x = F::to_compute(z.real());
    const C y = F::to_compute(z.imag());
    const C x2 = x * x;
    const C n = (C(1) + y) * (C(1) + y) + x2;
    const C d = (C(1) - y) * (C(1) - y) + x2;
    return complex<T>(
        F::from_compute(C(0.5) * M::atan2(C(2) * x, C(1) - x2 - y * y)),
        F::from_compute(C(0.25) * FM::flog(FM::fdiv(n, d)))
    );
}

template <real_scalar T>
[[nodiscard]] CPLX_FI complex<T> atanh(const complex<T>& z) noexcept {
    using F = ::cplx::detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = ::cplx::detail::math<C>;
    using FM = detail::fast_math<C>;
    const C x = F::to_compute(z.real());
    const C y = F::to_compute(z.imag());
    const C y2 = y * y;
    const C n = (C(1) + x) * (C(1) + x) + y2;
    const C d = (C(1) - x) * (C(1) - x) + y2;
    return complex<T>(
        F::from_compute(C(0.25) * FM::flog(FM::fdiv(n, d))),
        F::from_compute(C(0.5) * M::atan2(C(2) * y, C(1) - x * x - y2))
    );
}

}  // namespace fast
}  // namespace cplx
