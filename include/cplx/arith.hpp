#pragma once

#include <cplx/detail/backend.hpp>
#include <cplx/detail/config.hpp>
#include <cplx/detail/fp_traits.hpp>
#include <cplx/type.hpp>

namespace cplx {
namespace detail {

template <typename C>
CPLX_HD inline void mul_compute(C a, C b, C c, C d, C& out_re, C& out_im) noexcept {
    using M = math<C>;
    C w1 = M::mul_rn(b, d);
    C u1 = M::fma(a, c, -w1);
    C e1 = M::is_finite(w1) ? M::fma(-b, d, w1) : C(0);
    C x = u1 + e1;

    C w2 = M::mul_rn(b, c);
    C u2 = M::fma(a, d, w2);
    C e2 = M::is_finite(w2) ? M::fma(b, c, -w2) : C(0);
    C y = u2 + e2;

    if (M::is_finite(a) && M::is_finite(b) && M::is_finite(c) && M::is_finite(d)) {
        if (!M::is_finite(w1) || !M::is_finite(w2) || !M::is_finite(x) || !M::is_finite(y)) {
            // Finite overflow/cancellation in FMA products: rescale operands into [1, 2).
            C ab = M::fmax(M::fabs(a), M::fabs(b));
            C cd = M::fmax(M::fabs(c), M::fabs(d));
            int ka = (ab > C(0)) ? M::ilogb(ab) : 0;
            int kc = (cd > C(0)) ? M::ilogb(cd) : 0;
            C sa = M::scalbn(a, -ka);
            C sb = M::scalbn(b, -ka);
            C sc = M::scalbn(c, -kc);
            C sd = M::scalbn(d, -kc);

            C sw1 = M::mul_rn(sb, sd);
            C sx = M::fma(sa, sc, -sw1) + M::fma(-sb, sd, sw1);
            C sw2 = M::mul_rn(sb, sc);
            C sy = M::fma(sa, sd, sw2) + M::fma(sb, sc, -sw2);

            x = M::scalbn(sx, ka + kc);
            y = M::scalbn(sy, ka + kc);
        }
    } else if (M::is_nan(x) || M::is_nan(y)) {
        bool recalc = false;
        if (M::is_inf(a) || M::is_inf(b)) {
            a = M::copysign(M::is_inf(a) ? C(1) : C(0), a);
            b = M::copysign(M::is_inf(b) ? C(1) : C(0), b);
            if (M::is_nan(c)) c = M::copysign(C(0), c);
            if (M::is_nan(d)) d = M::copysign(C(0), d);
            recalc = true;
        }
        if (M::is_inf(c) || M::is_inf(d)) {
            c = M::copysign(M::is_inf(c) ? C(1) : C(0), c);
            d = M::copysign(M::is_inf(d) ? C(1) : C(0), d);
            if (M::is_nan(a)) a = M::copysign(C(0), a);
            if (M::is_nan(b)) b = M::copysign(C(0), b);
            recalc = true;
        }
        if (recalc) {
            x = M::infinity() * (a * c - b * d);
            y = M::infinity() * (a * d + b * c);
        }
    }

    out_re = x;
    out_im = y;
}

template <typename C>
CPLX_HD inline void div_compute(C a, C b, C c, C d, C& out_re, C& out_im) noexcept {
    using M = math<C>;

    if (!M::is_finite(a) || !M::is_finite(b) || !M::is_finite(c) || !M::is_finite(d) || (c == C(0) && d == C(0))) {
        const bool z_nan = M::is_nan(a) || M::is_nan(b);
        const bool z_inf = M::is_inf(a) || M::is_inf(b);
        const bool w_inf = M::is_inf(c) || M::is_inf(d);
        const bool w_zero = (c == C(0) && d == C(0));

        if (w_zero) {
            if ((a == C(0) && b == C(0)) || (!z_inf && z_nan)) {
                out_re = M::quiet_nan();
                out_im = M::quiet_nan();
                return;
            }
            const C s_inf = M::copysign(M::infinity(), c);
            out_re = s_inf * a;
            out_im = s_inf * b;
            return;
        }
        if (z_inf && M::is_finite(c) && M::is_finite(d)) {
            a = M::copysign(M::is_inf(a) ? C(1) : C(0), a);
            b = M::copysign(M::is_inf(b) ? C(1) : C(0), b);
            if (b == C(0) && d == C(0)) {
                out_re = (a * c > C(0)) ? M::infinity() : -M::infinity();
                out_im = M::copysign(C(0), b * c - a * d);
                return;
            }
            out_re = M::infinity() * (a * c + b * d);
            out_im = M::infinity() * (b * c - a * d);
            return;
        }
        if (w_inf && M::is_finite(a) && M::is_finite(b)) {
            c = M::copysign(M::is_inf(c) ? C(1) : C(0), c);
            d = M::copysign(M::is_inf(d) ? C(1) : C(0), d);
            out_re = M::copysign(C(0), a * c + b * d);
            out_im = M::copysign(C(0), b * c - a * d);
            return;
        }
        out_re = M::quiet_nan();
        out_im = M::quiet_nan();
        return;
    }

    const C ab = M::fmax(M::fabs(a), M::fabs(b));
    const C cd = M::fmax(M::fabs(c), M::fabs(d));
    int shift = 0;
    if (cd > M::safe_hi() || cd < M::safe_lo() || (ab > C(0) && (ab > M::safe_hi() || ab < M::safe_lo()))) {
        const int ka = (ab > C(0)) ? M::ilogb(ab) : 0;
        const int kc = M::ilogb(cd);
        if (ab > C(0)) {
            a = M::scalbn(a, -ka);
            b = M::scalbn(b, -ka);
        }
        c = M::scalbn(c, -kc);
        d = M::scalbn(d, -kc);
        shift = ka - kc;
    }

    if (M::fabs(d) > M::fabs(c)) {
        const C tmp_a = a;
        a = b;
        b = negate_scalar_exact(tmp_a);
        const C tmp_c = c;
        c = d;
        d = negate_scalar_exact(tmp_c);
    }

    const C r = d / c;
    C x, y;
    if (r != C(0)) {
        const C s = M::fma(d, r, c);
        x = M::fma(b, r, a) / s;
        y = M::fma(-a, r, b) / s;
    } else {
        x = a / c;
        y = b / c;
    }

    if (shift != 0) {
        x = M::scalbn(x, shift);
        y = M::scalbn(y, shift);
        // Guard against r = d/c 1-ULP rounding noise magnifying to Inf when exact a*c + b*d == 0.
        if (shift > 0 && (!M::is_finite(x) || !M::is_finite(y)) && ab > C(0)) {
            if (!M::is_finite(x)) {
                const C w1 = M::mul_rn(b, d);
                const C nr = M::fma(a, c, w1) + M::fma(b, d, -w1);
                if (nr == C(0)) x = M::copysign(C(0), x);
            }
            if (!M::is_finite(y)) {
                const C w2 = M::mul_rn(a, d);
                const C ni = M::fma(b, c, -w2) + M::fma(-a, d, w2);
                if (ni == C(0)) y = M::copysign(C(0), y);
            }
        }
    }
    out_re = x;
    out_im = y;
}

template <typename C>
CPLX_HD CPLX_FI void two_sum(C a, C b, C& s, C& e) noexcept {
    s = a + b;
    C v = s - a;
    e = (a - (s - v)) + (b - v);
}

// Convert exact compensated sum (hi + lo, |lo| <= 0.5*ulp(hi)) to round-to-odd binary32
// so subsequent narrowing to binary16/bfloat16 is exact without double-rounding.
CPLX_HD CPLX_FI float round_to_odd_sum_f32(float hi, float lo) noexcept {
    using M = math<float>;
    if (lo == 0.0f || !M::is_finite(hi)) {
        return hi;
    }
    std_compat::uint32_t bits = std_compat::bit_cast<std_compat::uint32_t>(hi);
    if ((bits & 0x7fffffffu) == 0u) {
        return lo;
    }
    if ((bits & 1u) == 0u) {
        const bool same_sign = (hi > 0.0f) == (lo > 0.0f);
        bits = same_sign ? (bits + 1u) : (bits - 1u);
        hi = std_compat::bit_cast<float>(bits);
    }
    return hi;
}

template <typename C>
CPLX_HD inline void mul_compute_rto_f32(C a, C b, C c, C d, C& out_re, C& out_im) noexcept {
    using M = math<C>;
    if (!M::is_finite(a) || !M::is_finite(b) || !M::is_finite(c) || !M::is_finite(d)) {
        mul_compute<C>(a, b, c, d, out_re, out_im);
        return;
    }
    const C p1 = M::mul_rn(a, c), e1 = M::fma(a, c, -p1);
    const C p2 = M::mul_rn(b, d), e2 = M::fma(b, d, -p2);
    const C p3 = M::mul_rn(a, d), e3 = M::fma(a, d, -p3);
    const C p4 = M::mul_rn(b, c), e4 = M::fma(b, c, -p4);

    C s1{}, c1{}, u1{}, d1{};
    two_sum(p1, -p2, s1, c1);
    two_sum(p3, p4, u1, d1);

    if (!M::is_finite(p1) || !M::is_finite(p2) || !M::is_finite(s1) ||
        !M::is_finite(p3) || !M::is_finite(p4) || !M::is_finite(u1)) {
        const C ab = M::fmax(M::fabs(a), M::fabs(b));
        const C cd = M::fmax(M::fabs(c), M::fabs(d));
        const int ka = (ab > C(0)) ? M::ilogb(ab) : 0;
        const int kc = (cd > C(0)) ? M::ilogb(cd) : 0;
        const C sa = M::scalbn(a, -ka), sb = M::scalbn(b, -ka);
        const C sc = M::scalbn(c, -kc), sd = M::scalbn(d, -kc);

        const C sp1 = M::mul_rn(sa, sc), se1 = M::fma(sa, sc, -sp1);
        const C sp2 = M::mul_rn(sb, sd), se2 = M::fma(sb, sd, -sp2);
        const C sp3 = M::mul_rn(sa, sd), se3 = M::fma(sa, sd, -sp3);
        const C sp4 = M::mul_rn(sb, sc), se4 = M::fma(sb, sc, -sp4);

        C ss1{}, sc1{}, su1{}, sd1{}, r_hi{}, r_lo{}, i_hi{}, i_lo{};
        two_sum(sp1, -sp2, ss1, sc1);
        two_sum(ss1, sc1 + (se1 - se2), r_hi, r_lo);
        two_sum(sp3, sp4, su1, sd1);
        two_sum(su1, sd1 + (se3 + se4), i_hi, i_lo);
        out_re = static_cast<C>(round_to_odd_sum_f32(
            static_cast<float>(M::scalbn(r_hi, ka + kc)),
            static_cast<float>(M::scalbn(r_lo, ka + kc))));
        out_im = static_cast<C>(round_to_odd_sum_f32(
            static_cast<float>(M::scalbn(i_hi, ka + kc)),
            static_cast<float>(M::scalbn(i_lo, ka + kc))));
        return;
    }

    C r_hi{}, r_lo{}, i_hi{}, i_lo{};
    two_sum(s1, c1 + (e1 - e2), r_hi, r_lo);
    two_sum(u1, d1 + (e3 + e4), i_hi, i_lo);
    out_re = static_cast<C>(round_to_odd_sum_f32(static_cast<float>(r_hi), static_cast<float>(r_lo)));
    out_im = static_cast<C>(round_to_odd_sum_f32(static_cast<float>(i_hi), static_cast<float>(i_lo)));
}

}  // namespace detail

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI complex<T> operator+(const complex<T>& z) noexcept {
    return z;
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI complex<T> neg(const complex<T>& z) noexcept {
    return complex<T>(detail::negate_scalar_exact(z.real()), detail::negate_scalar_exact(z.imag()));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI complex<T> operator-(const complex<T>& z) noexcept {
    return neg(z);
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI complex<T> operator+(const complex<T>& a, const complex<T>& b) noexcept {
    using F = detail::fp_traits<T>;
    return complex<T>(
        F::from_compute(F::to_compute(a.real()) + F::to_compute(b.real())),
        F::from_compute(F::to_compute(a.imag()) + F::to_compute(b.imag())));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI complex<T> operator+(const complex<T>& a, const T& s) noexcept {
    using F = detail::fp_traits<T>;
    return complex<T>(F::from_compute(F::to_compute(a.real()) + F::to_compute(s)), a.imag());
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI complex<T> operator+(const T& s, const complex<T>& a) noexcept {
    using F = detail::fp_traits<T>;
    return complex<T>(F::from_compute(F::to_compute(s) + F::to_compute(a.real())), a.imag());
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI complex<T> operator-(const complex<T>& a, const complex<T>& b) noexcept {
    using F = detail::fp_traits<T>;
    return complex<T>(
        F::from_compute(F::to_compute(a.real()) - F::to_compute(b.real())),
        F::from_compute(F::to_compute(a.imag()) - F::to_compute(b.imag())));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI complex<T> operator-(const complex<T>& a, const T& s) noexcept {
    using F = detail::fp_traits<T>;
    return complex<T>(F::from_compute(F::to_compute(a.real()) - F::to_compute(s)), a.imag());
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI complex<T> operator-(const T& s, const complex<T>& a) noexcept {
    using F = detail::fp_traits<T>;
    return complex<T>(F::from_compute(F::to_compute(s) - F::to_compute(a.real())),
                      detail::negate_scalar_exact(a.imag()));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI complex<T> operator*(const complex<T>& a, const complex<T>& b) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C x{}, y{};
    if constexpr (sizeof(T) == 2 && sizeof(C) == 4) {
        detail::mul_compute_rto_f32<C>(F::to_compute(a.real()), F::to_compute(a.imag()),
                                       F::to_compute(b.real()), F::to_compute(b.imag()), x, y);
    } else {
        detail::mul_compute<C>(F::to_compute(a.real()), F::to_compute(a.imag()),
                               F::to_compute(b.real()), F::to_compute(b.imag()), x, y);
    }
    return complex<T>(F::from_compute(x), F::from_compute(y));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI complex<T> operator*(const complex<T>& a, const T& s) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C sc = F::to_compute(s);
    return complex<T>(F::from_compute(F::to_compute(a.real()) * sc),
                      F::from_compute(F::to_compute(a.imag()) * sc));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI complex<T> operator*(const T& s, const complex<T>& a) noexcept {
    return a * s;
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI complex<T> operator/(const complex<T>& a, const complex<T>& b) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C x{}, y{};
    detail::div_compute<C>(F::to_compute(a.real()), F::to_compute(a.imag()),
                           F::to_compute(b.real()), F::to_compute(b.imag()), x, y);
    return complex<T>(F::from_compute(x), F::from_compute(y));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI complex<T> operator/(const complex<T>& a, const T& s) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C sc = F::to_compute(s);
    return complex<T>(F::from_compute(F::to_compute(a.real()) / sc),
                      F::from_compute(F::to_compute(a.imag()) / sc));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI complex<T> operator/(const T& s, const complex<T>& b) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C x{}, y{};
    detail::div_compute<C>(F::to_compute(s), C(0),
                           F::to_compute(b.real()), F::to_compute(b.imag()), x, y);
    return complex<T>(F::from_compute(x), F::from_compute(y));
}

template <real_scalar T>
CPLX_HD CPLX_FI complex<T>& operator+=(complex<T>& lhs, const complex<T>& rhs) noexcept {
    lhs = lhs + rhs;
    return lhs;
}

template <real_scalar T>
CPLX_HD CPLX_FI complex<T>& operator+=(complex<T>& lhs, const T& rhs) noexcept {
    lhs = lhs + rhs;
    return lhs;
}

template <real_scalar T>
CPLX_HD CPLX_FI complex<T>& operator-=(complex<T>& lhs, const complex<T>& rhs) noexcept {
    lhs = lhs - rhs;
    return lhs;
}

template <real_scalar T>
CPLX_HD CPLX_FI complex<T>& operator-=(complex<T>& lhs, const T& rhs) noexcept {
    lhs = lhs - rhs;
    return lhs;
}

template <real_scalar T>
CPLX_HD CPLX_FI complex<T>& operator*=(complex<T>& lhs, const complex<T>& rhs) noexcept {
    lhs = lhs * rhs;
    return lhs;
}

template <real_scalar T>
CPLX_HD CPLX_FI complex<T>& operator*=(complex<T>& lhs, const T& rhs) noexcept {
    lhs = lhs * rhs;
    return lhs;
}

template <real_scalar T>
CPLX_HD CPLX_FI complex<T>& operator/=(complex<T>& lhs, const complex<T>& rhs) noexcept {
    lhs = lhs / rhs;
    return lhs;
}

template <real_scalar T>
CPLX_HD CPLX_FI complex<T>& operator/=(complex<T>& lhs, const T& rhs) noexcept {
    lhs = lhs / rhs;
    return lhs;
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline complex<T> fma(const complex<T>& a, const complex<T>& b, const complex<T>& c) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = detail::math<C>;

    const C ar = F::to_compute(a.real()), ai = F::to_compute(a.imag());
    const C br = F::to_compute(b.real()), bi = F::to_compute(b.imag());
    const C cr = F::to_compute(c.real()), ci = F::to_compute(c.imag());

    if (M::is_finite(ar) && M::is_finite(ai) && M::is_finite(br) && M::is_finite(bi)) {
        const C p1 = M::mul_rn(ar, br), e1 = M::fma(ar, br, -p1);
        const C p2 = M::mul_rn(ai, bi), e2 = M::fma(ai, bi, -p2);
        const C p3 = M::mul_rn(ar, bi), e3 = M::fma(ar, bi, -p3);
        const C p4 = M::mul_rn(ai, br), e4 = M::fma(ai, br, -p4);

        const bool prod_re_fin = M::is_finite(p1) && M::is_finite(e1) && M::is_finite(p2) && M::is_finite(e2);
        const bool prod_im_fin = M::is_finite(p3) && M::is_finite(e3) && M::is_finite(p4) && M::is_finite(e4);

        C re{}, im{};
        bool have_re = false, have_im = false;
        if (!M::is_finite(cr)) {
            re = cr;
            have_re = true;
        } else if (prod_re_fin) {
            C s1{}, c1{}, s2{}, c2{}, r_hi{}, r_lo{};
            detail::two_sum(p1, -p2, s1, c1);
            detail::two_sum(s1, cr, r_hi, c2);
            detail::two_sum(c1, c2, r_lo, s2);
            const C tail = r_lo + (s2 + (e1 - e2));
            if constexpr (sizeof(T) == 2 && sizeof(C) == 4) {
                C out_hi{}, out_lo{};
                detail::two_sum(r_hi, tail, out_hi, out_lo);
                re = static_cast<C>(detail::round_to_odd_sum_f32(
                    static_cast<float>(out_hi), static_cast<float>(out_lo)));
            } else {
                re = r_hi + tail;
            }
            have_re = M::is_finite(re);
        }

        if (!M::is_finite(ci)) {
            im = ci;
            have_im = true;
        } else if (prod_im_fin) {
            C u1{}, d1{}, u2{}, d2{}, i_hi{}, i_lo{};
            detail::two_sum(p3, p4, u1, d1);
            detail::two_sum(u1, ci, i_hi, d2);
            detail::two_sum(d1, d2, i_lo, u2);
            const C tail = i_lo + (u2 + (e3 + e4));
            if constexpr (sizeof(T) == 2 && sizeof(C) == 4) {
                C out_hi{}, out_lo{};
                detail::two_sum(i_hi, tail, out_hi, out_lo);
                im = static_cast<C>(detail::round_to_odd_sum_f32(
                    static_cast<float>(out_hi), static_cast<float>(out_lo)));
            } else {
                im = i_hi + tail;
            }
            have_im = M::is_finite(im);
        }

        if (!have_re || !have_im) {
            const C ab = M::fmax(M::fabs(ar), M::fabs(ai));
            const C cd = M::fmax(M::fabs(br), M::fabs(bi));
            if (ab > C(0) && cd > C(0)) {
                const int ka = M::ilogb(ab);
                const int kb = M::ilogb(cd);
                const int kc = ka + kb;
                if (kc > 0) {
                    const C sa = M::scalbn(ar, -ka), sb = M::scalbn(ai, -ka);
                    const C sc = M::scalbn(br, -kb), sd = M::scalbn(bi, -kb);
                    if (!have_re) {
                        if constexpr (sizeof(T) == 2 && sizeof(C) == 4) {
                            const C sp1 = M::mul_rn(sa, sc), se1 = M::fma(sa, sc, -sp1);
                            const C sw1 = M::mul_rn(sb, sd), se2 = M::fma(sb, sd, -sw1);
                            C ss{}, sc1{}, s2{}, sd2{}, r_hi{}, r_lo{};
                            detail::two_sum(sp1, -sw1, ss, sc1);
                            detail::two_sum(ss, M::scalbn(cr, -kc), s2, sd2);
                            detail::two_sum(s2, sc1 + sd2 + (se1 - se2), r_hi, r_lo);
                            if (r_hi == C(0) && r_lo == C(0)) {
                                re = cr;
                            } else {
                                const C out_hi = M::scalbn(r_hi, kc);
                                C out_lo = M::scalbn(r_lo, kc);
                                if (out_lo == C(0) && cr != C(0)) {
                                    out_lo = cr;
                                }
                                re = static_cast<C>(detail::round_to_odd_sum_f32(
                                    static_cast<float>(out_hi), static_cast<float>(out_lo)));
                            }
                        } else {
                            const C sw1 = M::mul_rn(sb, sd);
                            const C sx = M::fma(sa, sc, -sw1) + M::fma(-sb, sd, sw1);
                            re = (sx == C(0)) ? cr : M::scalbn(sx + M::scalbn(cr, -kc), kc);
                        }
                        have_re = true;
                    }
                    if (!have_im) {
                        if constexpr (sizeof(T) == 2 && sizeof(C) == 4) {
                            const C sp3 = M::mul_rn(sa, sd), se3 = M::fma(sa, sd, -sp3);
                            const C sw2 = M::mul_rn(sb, sc), se4 = M::fma(sb, sc, -sw2);
                            C su{}, sd1{}, u2{}, sd2{}, i_hi{}, i_lo{};
                            detail::two_sum(sp3, sw2, su, sd1);
                            detail::two_sum(su, M::scalbn(ci, -kc), u2, sd2);
                            detail::two_sum(u2, sd1 + sd2 + (se3 + se4), i_hi, i_lo);
                            if (i_hi == C(0) && i_lo == C(0)) {
                                im = ci;
                            } else {
                                const C out_hi = M::scalbn(i_hi, kc);
                                C out_lo = M::scalbn(i_lo, kc);
                                if (out_lo == C(0) && ci != C(0)) {
                                    out_lo = ci;
                                }
                                im = static_cast<C>(detail::round_to_odd_sum_f32(
                                    static_cast<float>(out_hi), static_cast<float>(out_lo)));
                            }
                        } else {
                            const C sw2 = M::mul_rn(sb, sc);
                            const C sy = M::fma(sa, sd, sw2) + M::fma(sb, sc, -sw2);
                            im = (sy == C(0)) ? ci : M::scalbn(sy + M::scalbn(ci, -kc), kc);
                        }
                        have_im = true;
                    }
                }
            }
            if (!have_re || !have_im) {
                C pr{}, pi{};
                if constexpr (sizeof(T) == 2 && sizeof(C) == 4) {
                    detail::mul_compute_rto_f32<C>(ar, ai, br, bi, pr, pi);
                } else {
                    detail::mul_compute<C>(ar, ai, br, bi, pr, pi);
                }
                if (!have_re) re = pr + cr;
                if (!have_im) im = pi + ci;
            }
        }
        return complex<T>(F::from_compute(re), F::from_compute(im));
    }

    C pr{}, pi{};
    detail::mul_compute<C>(ar, ai, br, bi, pr, pi);
    return complex<T>(F::from_compute(pr + cr), F::from_compute(pi + ci));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline complex<T> rcp(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C x{}, y{};
    detail::div_compute<C>(C(1), C(0), F::to_compute(z.real()), F::to_compute(z.imag()), x, y);
    return complex<T>(F::from_compute(x), F::from_compute(y));
}

}  // namespace cplx
