#pragma once

#include <cplx/detail/backend.hpp>
#include <cplx/detail/config.hpp>
#include <cplx/detail/fp_traits.hpp>
#include <cplx/type.hpp>

namespace cplx {

template <real_scalar T>
[[nodiscard]] CPLX_HD inline T norm(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = detail::math<C>;

    const C x = F::to_compute(z.real());
    const C y = F::to_compute(z.imag());
    if (M::is_inf(x) || M::is_inf(y)) {
        return F::from_compute(M::infinity());
    }
    if (M::is_nan(x) || M::is_nan(y)) {
        return F::from_compute(M::quiet_nan());
    }

    const C ax = M::fabs(x);
    const C ay = M::fabs(y);
    const C m = M::fmax(ax, ay);
    if (m > C(0) && m < M::norm_lo()) {
        const int k = M::ilogb(m);
        const C sx = M::scalbn(ax, -k);
        const C sy = M::scalbn(ay, -k);
        return F::from_compute(M::scalbn(M::fma(sx, sx, M::mul_rn(sy, sy)), 2 * k));
    }
    return F::from_compute(M::fma(ax, ax, M::mul_rn(ay, ay)));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline T abs(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = detail::math<C>;

    const C x = F::to_compute(z.real());
    const C y = F::to_compute(z.imag());
    if (M::is_inf(x) || M::is_inf(y)) {
        return F::from_compute(M::infinity());
    }
    if (M::is_nan(x) || M::is_nan(y)) {
        return F::from_compute(M::quiet_nan());
    }
    const C ax = M::fabs(x);
    const C ay = M::fabs(y);
    const C hi = M::fmax(ax, ay);
    const C lo = M::fmin(ax, ay);
    if (hi > M::safe_hi() && lo > C(0)) {
        const C q = lo / hi;
        const C d = lo * (q / (C(1) + M::sqrt(M::fma(q, q, C(1)))));
        return F::from_compute(hi + d);
    }
    return F::from_compute(M::hypot(x, y));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline T arg(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = detail::math<C>;
    return F::from_compute(M::atan2(F::to_compute(z.imag()), F::to_compute(z.real())));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline complex<T> polar(
    const T& rho, const T& theta = detail::fp_traits<T>::zero()) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = detail::math<C>;

    const C r = F::to_compute(rho);
    const C th = F::to_compute(theta);
    C s{}, c{};
    M::sincos(th, s, c);
    return complex<T>(F::from_compute(r * c), F::from_compute(r * s));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline complex<T> cis(const T& theta) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = detail::math<C>;

    C s{}, c{};
    M::sincos(F::to_compute(theta), s, c);
    return complex<T>(F::from_compute(c), F::from_compute(s));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline complex<T> proj(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = detail::math<C>;

    const C x = F::to_compute(z.real());
    const C y = F::to_compute(z.imag());
    if (M::is_inf(x) || M::is_inf(y)) {
        return complex<T>(F::from_compute(M::infinity()), F::from_compute(M::copysign(C(0), y)));
    }
    return z;
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline complex<T> sgn(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = detail::math<C>;

    const C x = F::to_compute(z.real());
    const C y = F::to_compute(z.imag());
    if (M::is_nan(x) || M::is_nan(y)) {
        return complex<T>(F::from_compute(M::quiet_nan()), F::from_compute(M::quiet_nan()));
    }
    if (x == C(0) && y == C(0)) {
        return z;
    }
    const bool x_inf = M::is_inf(x);
    const bool y_inf = M::is_inf(y);
    if (x_inf && y_inf) {
        return complex<T>(F::from_compute(M::quiet_nan()), F::from_compute(M::quiet_nan()));
    }
    if (x_inf) {
        return complex<T>(F::from_compute(x > C(0) ? C(1) : C(-1)), F::from_compute(M::copysign(C(0), y)));
    }
    if (y_inf) {
        return complex<T>(F::from_compute(M::copysign(C(0), x)), F::from_compute(y > C(0) ? C(1) : C(-1)));
    }

    const C m = M::fmax(M::fabs(x), M::fabs(y));
    const int k = M::ilogb(m);
    const C sx = M::scalbn(x, -k);
    const C sy = M::scalbn(y, -k);
    const C r = M::hypot(sx, sy);
    return complex<T>(F::from_compute(sx / r), F::from_compute(sy / r));
}

}  // namespace cplx
