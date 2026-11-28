#pragma once

#include <cplx/arith.hpp>
#include <cplx/detail/backend.hpp>
#include <cplx/detail/config.hpp>
#include <cplx/detail/fp_traits.hpp>
#include <cplx/parts.hpp>
#include <cplx/type.hpp>

namespace cplx {
namespace detail {

template <typename C>
struct exp_params;

template <>
struct exp_params<float> {
    CPLX_HD CPLX_FI static float overflow_thresh() noexcept { return 88.0f; }
    CPLX_HD CPLX_FI static float overflow_cap() noexcept { return 200.0f; }
    CPLX_HD CPLX_FI static float safe_mid() noexcept { return 40.0f; }
    CPLX_HD CPLX_FI static float inv_ln2() noexcept { return 1.4426950408889634f; }
    // Exact binary32 nearest value to ln(2) and binary32 residual ln(2) - ln2_hi
    CPLX_HD CPLX_FI static float ln2_hi() noexcept { return 0.6931471824645996f; }
    CPLX_HD CPLX_FI static float ln2_lo() noexcept { return -1.9046542120829734e-9f; }
};

template <>
struct exp_params<double> {
    CPLX_HD CPLX_FI static double overflow_thresh() noexcept { return 709.0; }
    CPLX_HD CPLX_FI static double overflow_cap() noexcept { return 1465.0; }
    CPLX_HD CPLX_FI static double safe_mid() noexcept { return 350.0; }
    CPLX_HD CPLX_FI static double inv_ln2() noexcept { return 1.4426950408889634074; }
    // Exact binary64 nearest value to ln(2) and binary64 residual ln(2) - ln2_hi
    CPLX_HD CPLX_FI static double ln2_hi() noexcept { return 0.6931471805599453; }
    CPLX_HD CPLX_FI static double ln2_lo() noexcept { return 2.3190468138462996e-17; }
};

template <typename C>
CPLX_FI C exp_extended_split(C ax, int& k_out) noexcept {
    using M = math<C>;
    k_out = static_cast<int>((ax - exp_params<C>::safe_mid()) * exp_params<C>::inv_ln2()) + 1;
    const C fk = static_cast<C>(k_out);
    // Double-word argument reduction so residual uncertainty stays << 1 ULP even when ax ~ 200 (f32) or 1465 (f64).
    const C phi = M::mul_rn(-fk, exp_params<C>::ln2_hi());
    const C plo = M::fma(-fk, exp_params<C>::ln2_hi(), -phi);
    C s_hi{}, t1{};
    two_sum(ax, phi, s_hi, t1);
    const C rem = M::fma(-fk, exp_params<C>::ln2_lo(), plo) + t1;
    C w_hi{}, w_lo{};
    two_sum(s_hi, rem, w_hi, w_lo);
    const C e = M::exp(w_hi);
    return M::fma(e, w_lo, e);
}

template <typename C>
CPLX_HD inline void exp_compute(C x, C y, C& out_re, C& out_im) noexcept {
    using M = math<C>;
    if (M::is_nan(x)) {
        out_re = M::quiet_nan();
        out_im = (y == C(0) && !M::is_nan(y)) ? y : M::quiet_nan();
        return;
    }
    if (!M::is_finite(y)) {
        if (x == -M::infinity()) {
            out_re = C(0);
            out_im = C(0);
        } else if (x == M::infinity()) {
            out_re = M::infinity();
            out_im = M::quiet_nan();
        } else {
            out_re = M::quiet_nan();
            out_im = M::quiet_nan();
        }
        return;
    }
    if (x == -M::infinity()) {
        C s{}, c{};
        M::sincos(y, s, c);
        out_re = M::copysign(C(0), c);
        out_im = M::copysign(C(0), s);
        return;
    }
    if (x == M::infinity()) {
        if (y == C(0)) {
            out_re = M::infinity();
            out_im = y;
            return;
        }
        C s{}, c{};
        M::sincos(y, s, c);
        out_re = M::copysign(M::infinity(), c);
        out_im = M::copysign(M::infinity(), s);
        return;
    }
    if (y == C(0)) {
        out_re = M::exp(x);
        out_im = y;
        return;
    }

    C s{}, c{};
    M::sincos(y, s, c);
    if (x <= exp_params<C>::overflow_thresh()) {
        const C e = M::exp(x);
        out_re = e * c;
        out_im = e * s;
        return;
    }
    if (x > exp_params<C>::overflow_cap()) {
        out_re = M::copysign(M::infinity(), c);
        out_im = M::copysign(M::infinity(), s);
        return;
    }

    // Extended-range exp(x) * (cos y, sin y) for x > overflow_thresh and <= overflow_cap
    int k = 0;
    const C e = exp_extended_split(x, k);
    out_re = M::scalbn(e * c, k);
    out_im = M::scalbn(e * s, k);
}

template <typename C>
CPLX_HD inline void expm1_compute(C x, C y, C& out_re, C& out_im) noexcept {
    using M = math<C>;
    if (x == -M::infinity() && M::is_finite(y)) {
        out_re = C(-1);
        out_im = C(0);
        return;
    }
    if (x == C(0) && y == C(0)) {
        out_re = x;
        out_im = y;
        return;
    }
    if (!M::is_finite(x) || !M::is_finite(y) || M::fabs(x) > C(1)) {
        exp_compute(x, y, out_re, out_im);
        out_re = out_re - C(1);
        return;
    }
    if (y == C(0)) {
        out_re = M::expm1(x);
        out_im = y;
        return;
    }
    const C sh = M::sin(C(0.5) * y);
    const C exm1 = M::expm1(x);
    C s{}, c{};
    M::sincos(y, s, c);
    out_re = M::fma(exm1, c, C(-2) * sh * sh);
    out_im = M::exp(x) * s;
}

template <typename C>
CPLX_HD inline void log_compute(C x, C y, C& out_re, C& out_im) noexcept {
    using M = math<C>;
    if (M::is_inf(x) || M::is_inf(y)) {
        out_re = M::infinity();
        out_im = M::atan2(y, x);
        return;
    }
    if (M::is_nan(x) || M::is_nan(y)) {
        out_re = M::quiet_nan();
        out_im = M::quiet_nan();
        return;
    }
    if (x == C(0) && y == C(0)) {
        out_re = -M::infinity();
        out_im = M::atan2(y, x);
        return;
    }

    out_im = M::atan2(y, x);
    const C ax = M::fabs(x);
    const C ay = M::fabs(y);
    const C mx = M::fmax(ax, ay);
    const C mn = M::fmin(ax, ay);

    if (mn == C(0)) {
        out_re = M::log(mx);
        return;
    }

    // Near unit circle |z| ~= 1: exact 2x-precision FMA for (mx^2 + mn^2 - 1) before log1p.
    if (mx >= C(0.5) && mx <= C(1.5)) {
        const C aa = M::mul_rn(mx, mx), ea = M::fma(mx, mx, -aa);
        const C bb = M::mul_rn(mn, mn), eb = M::fma(mn, mn, -bb);
        C s1{}, c1{}, s2{}, c2{}, s3{}, c3{};
        two_sum(aa, C(-1), s1, c1);
        two_sum(s1, bb, s2, c2);
        two_sum(c1, c2, s3, c3);
        const C d = s2 + (s3 + (c3 + ea + eb));
        if (M::fabs(d) < C(0.5)) {
            out_re = C(0.5) * M::log1p(d);
            return;
        }
    }

    if (mx > M::safe_hi() || mx < M::safe_lo()) {
        const int k = M::ilogb(mx);
        const C sx = M::scalbn(ax, -k);
        const C sy = M::scalbn(ay, -k);
        out_re = M::log(M::hypot(sx, sy)) + static_cast<C>(k) * M::ln2();
        return;
    }
    out_re = M::log(M::hypot(ax, ay));
}

template <typename C>
CPLX_HD inline void log1p_compute(C x, C y, C& out_re, C& out_im) noexcept {
    using M = math<C>;
    if (x == C(-1) && y == C(0)) {
        out_re = -M::infinity();
        out_im = y;
        return;
    }
    if (x == C(0) && y == C(0)) {
        out_re = x;
        out_im = y;
        return;
    }
    if (M::is_inf(x) || M::is_inf(y)) {
        out_re = M::infinity();
        out_im = M::atan2(y, x);
        return;
    }
    if (M::is_nan(x) || M::is_nan(y)) {
        out_re = M::quiet_nan();
        out_im = M::quiet_nan();
        return;
    }

    const C mx = M::fmax(M::fabs(x), M::fabs(y));
    if (mx < C(0.25)) {
        // Re = 0.5 * log1p(2*x + x^2 + y^2) computed via FMA two_prod + two_sum.
        const C xx = M::mul_rn(x, x), ex = M::fma(x, x, -xx);
        const C yy = M::mul_rn(y, y), ey = M::fma(y, y, -yy);
        const C x2 = C(2) * x;
        C s1{}, c1{}, s2{}, c2{};
        two_sum(x2, xx, s1, c1);
        two_sum(s1, yy, s2, c2);
        const C d = s2 + (c1 + c2 + ex + ey);
        out_re = C(0.5) * M::log1p(d);
        out_im = M::atan2(y, C(1) + x);
        return;
    }
    if (mx > M::safe_hi()) {
        log_compute(x, y, out_re, out_im);
        return;
    }
    log_compute(C(1) + x, y, out_re, out_im);
}

template <typename C>
CPLX_HD inline void sqrt_compute(C x, C y, C& out_re, C& out_im) noexcept {
    using M = math<C>;
    const bool neg_im = !M::is_nan(y) && M::signbit(y);
    const C ay = neg_im ? -y : y;

    C u{}, v{};
    if (M::is_inf(ay)) {
        u = M::infinity();
        v = M::infinity();
    } else if (M::is_inf(x)) {
        if (M::is_nan(ay)) {
            u = (x < C(0)) ? M::quiet_nan() : M::infinity();
            v = (x < C(0)) ? M::infinity() : M::quiet_nan();
        } else if (x < C(0)) {
            u = C(0);
            v = M::infinity();
        } else {
            u = M::infinity();
            v = C(0);
        }
    } else if (M::is_nan(x) || M::is_nan(ay)) {
        out_re = M::quiet_nan();
        out_im = M::quiet_nan();
        return;
    } else if (ay == C(0)) {
        if (x == C(0)) {
            u = C(0);
            v = C(0);
        } else if (x > C(0)) {
            u = M::sqrt(x);
            v = C(0);
        } else {
            u = C(0);
            v = M::sqrt(-x);
        }
    } else {
        // Hull-Fairgrieve-Tang scaled sqrt with even exponent scale k.
        const C ax = M::fabs(x);
        const C m = M::fmax(ax, ay);
        int k = 0;
        C sx = ax, sy = ay;
        if (m > M::safe_hi() || m < M::safe_lo()) {
            k = M::ilogb(m) & ~1;
            sx = M::scalbn(ax, -k);
            sy = M::scalbn(ay, -k);
        }
        const C r = M::hypot(sx, sy);
        const C t = M::sqrt(C(0.5) * (r + sx));
        if (x >= C(0)) {
            u = t;
            v = sy / (C(2) * t);
        } else {
            u = sy / (C(2) * t);
            v = t;
        }
        if (k != 0) {
            const int half_k = k / 2;
            u = M::scalbn(u, half_k);
            v = M::scalbn(v, half_k);
        }
    }

    out_re = u;
    out_im = neg_im ? detail::negate_scalar_exact(v) : v;
}

struct df32 {
    float hi;
    float lo;
};

CPLX_HD CPLX_FI df32 df_quick_two_sum(float a, float b) noexcept {
    using M = math<float>;
    const float s = a + b;
    if (!M::is_finite(s)) return {s, 0.0f};
    const float e = b - (s - a);
    return {s, e};
}

CPLX_HD CPLX_FI df32 df_two_sum(float a, float b) noexcept {
    using M = math<float>;
    float s{}, e{};
    two_sum<float>(a, b, s, e);
    if (!M::is_finite(s)) return {s, 0.0f};
    return {s, e};
}

CPLX_HD CPLX_FI df32 df_two_prod(float a, float b) noexcept {
    using M = math<float>;
    const float p = M::mul_rn(a, b);
    if (!M::is_finite(p)) return {p, 0.0f};
    const float e = M::fma(a, b, -p);
    return {p, e};
}

CPLX_HD CPLX_FI df32 df_add(df32 a, df32 b) noexcept {
    const df32 s = df_two_sum(a.hi, b.hi);
    const df32 t = df_two_sum(a.lo, b.lo);
    const df32 v = df_quick_two_sum(s.hi, s.lo + t.hi);
    return df_quick_two_sum(v.hi, v.lo + t.lo);
}

CPLX_HD CPLX_FI df32 df_sub(df32 a, df32 b) noexcept {
    return df_add(a, {-b.hi, -b.lo});
}

CPLX_HD CPLX_FI df32 df_mul(df32 a, df32 b) noexcept {
    using M = math<float>;
    df32 p = df_two_prod(a.hi, b.hi);
    p.lo = M::fma(a.hi, b.lo, M::fma(a.lo, b.hi, p.lo));
    return df_quick_two_sum(p.hi, p.lo);
}

CPLX_HD CPLX_FI df32 df_mul_f(df32 a, float b) noexcept {
    using M = math<float>;
    df32 p = df_two_prod(a.hi, b);
    p.lo = M::fma(a.lo, b, p.lo);
    return df_quick_two_sum(p.hi, p.lo);
}

CPLX_HD CPLX_FI df32 df_div(df32 a, df32 b) noexcept {
    const float q1 = a.hi / b.hi;
    const df32 r = df_sub(a, df_mul_f(b, q1));
    const float q2 = r.hi / b.hi;
    return df_quick_two_sum(q1, q2);
}

CPLX_HD CPLX_FI df32 df_sqrt(df32 a) noexcept {
    using M = math<float>;
    const float y = M::sqrt(a.hi);
    const df32 r = df_sub(a, df_two_prod(y, y));
    return df_quick_two_sum(y, r.hi / (2.0f * y));
}

CPLX_HD inline void pow_df32_compute(float a, float b, float c, float d, float& out_re, float& out_im) noexcept {
    using M = math<float>;
    if (c == 0.0f && d == 0.0f && !M::is_nan(a) && !M::is_nan(b)) {
        out_re = 1.0f;
        out_im = 0.0f;
        return;
    }
    if (a == 0.0f && b == 0.0f && d == 0.0f && c > 0.0f) {
        out_re = 0.0f;
        out_im = 0.0f;
        return;
    }
    if (!M::is_finite(a) || !M::is_finite(b) || !M::is_finite(c) || !M::is_finite(d) || (a == 0.0f && b == 0.0f)) {
        float lr{}, li{}, pr{}, pi{};
        log_compute<float>(a, b, lr, li);
        mul_compute<float>(c, d, lr, li, pr, pi);
        exp_compute<float>(pr, pi, out_re, out_im);
        return;
    }

    constexpr df32 kPi{3.1415927410125732f, -8.7422783678903216e-08f};
    constexpr df32 kHalfPi{1.5707963705062866f, -4.3711391839451608e-08f};
    constexpr df32 kQuarterPi{0.78539818525314331f, -2.1855695919725804e-08f};
    constexpr df32 kLn2{0.69314718246459961f, -1.9046542121259336e-09f};
    constexpr df32 kC1_3{0.3333333432674408f, -9.9341077586245774e-09f};
    constexpr df32 kC1_5{0.20000000298023224f, -2.9802322831784522e-09f};
    constexpr df32 kC1_7{0.1428571492433548f, -6.3862120036617398e-09f};

    // Scale (a, b) by 2^-k so max(|sa|, |sb|) in [1, 2) without overflow/underflow.
    const float ax = M::fabs(a);
    const float ay = M::fabs(b);
    const int k = M::ilogb(M::fmax(ax, ay));
    const float sa = M::scalbn(ax, -k);
    const float sb = M::scalbn(ay, -k);

    // log_r = 0.5 * ln(a^2 + b^2) in ~47-bit double-float precision.
    df32 r2 = df_add(df_two_prod(sa, sa), df_two_prod(sb, sb));
    int e2 = 0;
    if (r2.hi >= 5.65685425f) {
        r2 = {r2.hi * 0.125f, r2.lo * 0.125f};
        e2 = 3;
    } else if (r2.hi >= 2.82842712f) {
        r2 = {r2.hi * 0.25f, r2.lo * 0.25f};
        e2 = 2;
    } else if (r2.hi >= 1.41421356f) {
        r2 = {r2.hi * 0.5f, r2.lo * 0.5f};
        e2 = 1;
    }
    const df32 t = df_div(df_sub(r2, {1.0f, 0.0f}), df_add(r2, {1.0f, 0.0f}));
    const df32 t2 = df_mul(t, t);
    const float s2 = t2.hi;
    float ltail = 1.0f / 17.0f;
    ltail = M::fma(ltail, s2, 1.0f / 15.0f);
    ltail = M::fma(ltail, s2, 1.0f / 13.0f);
    ltail = M::fma(ltail, s2, 1.0f / 11.0f);
    ltail = M::fma(ltail, s2, 1.0f / 9.0f);
    df32 lp = df_add(kC1_7, df_mul_f(t2, ltail));
    lp = df_add(kC1_5, df_mul(t2, lp));
    lp = df_add(kC1_3, df_mul(t2, lp));
    lp = df_add({1.0f, 0.0f}, df_mul(t2, lp));
    const df32 ln_m = df_mul_f(df_mul(t, lp), 2.0f);
    const df32 log_r = df_mul_f(df_add(ln_m, df_mul_f(kLn2, static_cast<float>(2 * k + e2))), 0.5f);

    // theta = atan2(b, a) in ~47-bit double-float precision.
    df32 theta{0.0f, 0.0f};
    bool tiny_pos_theta = false;
    int tiny_theta_exp = 0;
    df32 tiny_theta_mant{0.0f, 0.0f};
    if (ay == 0.0f) {
        theta = (a < 0.0f) ? kPi : df32{0.0f, 0.0f};
    } else if (ax == 0.0f) {
        theta = kHalfPi;
    } else if (sb < 1.0e-35f) {
        // |b| / |a| is subnormal or underflowed float (|b| << |a|): track scaled df32 mantissa + exponent for a > 0.
        if (a < 0.0f) {
            theta = kPi;
        } else {
            const int kb = M::ilogb(ay);
            const float sb_norm = M::scalbn(ay, -kb);
            tiny_pos_theta = true;
            tiny_theta_exp = kb - k;
            tiny_theta_mant = df_div({sb_norm, 0.0f}, {sa, 0.0f});
        }
    } else if (sa == 0.0f) {
        theta = kHalfPi;
    } else {
        const bool swap = (sb > sa);
        const float mx = swap ? sb : sa;
        const float mn = swap ? sa : sb;
        const df32 u = df_div({mn, 0.0f}, {mx, 0.0f});
        const bool shifted = (u.hi > 0.41421356237309505f);
        const df32 w = shifted ? df_div(df_sub(u, {1.0f, 0.0f}), df_add(u, {1.0f, 0.0f})) : u;
        const df32 rad = df_sqrt(df_add({1.0f, 0.0f}, df_mul(w, w)));
        const df32 v = df_div(w, df_add({1.0f, 0.0f}, rad));
        const df32 v2 = df_mul(v, v);
        const float q = v2.hi;
        float at_tail = 1.0f / 17.0f;
        at_tail = M::fma(-q, at_tail, 1.0f / 15.0f);
        at_tail = M::fma(-q, at_tail, 1.0f / 13.0f);
        at_tail = M::fma(-q, at_tail, 1.0f / 11.0f);
        at_tail = M::fma(-q, at_tail, 1.0f / 9.0f);
        df32 ap = df_sub(kC1_7, df_mul_f(v2, at_tail));
        ap = df_sub(kC1_5, df_mul(v2, ap));
        ap = df_sub(kC1_3, df_mul(v2, ap));
        ap = df_sub({1.0f, 0.0f}, df_mul(v2, ap));
        df32 ang = df_mul_f(df_mul(v, ap), 2.0f);
        if (shifted) ang = df_add(kQuarterPi, ang);
        if (swap) ang = df_sub(kHalfPi, ang);
        if (a < 0.0f) ang = df_sub(kPi, ang);
        theta = ang;
    }
    if (M::signbit(b)) {
        theta = {-theta.hi, -theta.lo};
        tiny_theta_mant = {-tiny_theta_mant.hi, -tiny_theta_mant.lo};
    }

    // (c + i*d) * (log_r + i*theta) in double-float with overflow-safe exponent prescaling
    constexpr df32 kC1_6{0.1666666716337204f, -4.9670538793122887e-09f};
    constexpr df32 kC1_24{0.041666667908430099f, -1.2417634698280722e-09f};
    constexpr df32 kC1_120{0.0083333337679505348f, -4.3461720333759502e-10f};
    constexpr float kHp0 = 1.5707963705062866f;
    constexpr float kHp1 = -4.3711388286737929e-08f;
    constexpr float kHp2 = -1.7151245100058819e-15f;

    const bool huge_w = (M::fmax(M::fabs(c), M::fabs(d)) > 1.0e32f);
    const float cw = huge_w ? M::scalbn(c, -10) : c;
    const float dw = huge_w ? M::scalbn(d, -10) : d;

    df32 pr = df_sub(df_mul_f(log_r, cw), df_mul_f(theta, dw));
    df32 pi = df_add(df_mul_f(theta, cw), df_mul_f(log_r, dw));
    bool tiny_pi_active = false;
    int tiny_pi_exp = 0;
    df32 tiny_pi_mant{0.0f, 0.0f};
    if (tiny_pos_theta) {
        if (cw != 0.0f) {
            const int kc = M::ilogb(M::fabs(cw));
            const float cw_m = M::scalbn(cw, -kc);
            const int tot_e = kc + tiny_theta_exp;
            const df32 term_m = df_mul_f(tiny_theta_mant, cw_m);
            if (tot_e > -110) {
                pi = df_add(pi, {M::scalbn(term_m.hi, tot_e), M::scalbn(term_m.lo, tot_e)});
            } else {
                tiny_pi_active = true;
                tiny_pi_exp = tot_e + (huge_w ? 10 : 0);
                tiny_pi_mant = term_m;
            }
        }
        if (dw != 0.0f) {
            const int kd = M::ilogb(M::fabs(dw));
            const float dw_m = M::scalbn(dw, -kd);
            const int tot_e = kd + tiny_theta_exp;
            if (tot_e > -150) {
                const df32 term_m = df_mul_f(tiny_theta_mant, dw_m);
                pr = df_sub(pr, {M::scalbn(term_m.hi, tot_e), M::scalbn(term_m.lo, tot_e)});
            }
        }
    }
    const bool pi_zero = (pi.hi == 0.0f && pi.lo == 0.0f && !tiny_pi_active);

    if (huge_w) {
        if (pr.hi > 0.45f) {
            pr = {512.0f, 0.0f};
        } else if (pr.hi < -0.25f) {
            pr = {-256.0f, 0.0f};
        } else {
            pr = {M::scalbn(pr.hi, 10), M::scalbn(pr.lo, 10)};
        }
        if (!pi_zero && !(pi.hi == 0.0f && pi.lo == 0.0f)) {
            const float pi_hi_s = M::scalbn(pi.hi, 10);
            if (!M::is_finite(pi_hi_s)) {
                if (pr.hi < -105.0f) {
                    out_re = 0.0f;
                    out_im = 0.0f;
                    return;
                }
                if (pr.hi > 200.0f) {
                    float s_p{}, c_p{};
                    M::sincos(pi.hi, s_p, c_p);
                    out_re = M::copysign(M::infinity(), c_p);
                    out_im = M::copysign(M::infinity(), s_p);
                    return;
                }
                // |z| == 1 on axes with huge exact-integer c: phase is 0 mod 2*pi
                out_re = 1.0f;
                out_im = 0.0f;
                return;
            } else {
                pi = {pi_hi_s, M::scalbn(pi.lo, 10)};
            }
        }
    }

    if (!M::is_finite(pr.hi) || !M::is_finite(pi.hi)) {
        exp_compute<float>(pr.hi, pi.hi, out_re, out_im);
        return;
    }

    // Special exact path when pi is ultra-tiny (|pi| <= 2^-109, e.g. pow_real with |b| << |a|):
    // cos(pi) == 1, sin(pi) == tiny_pi_mant * 2^tiny_pi_exp, so exp(pr)*sin(pi) may stay finite even if exp(pr) overflows!
    if (tiny_pi_active && pi.hi == 0.0f && pi.lo == 0.0f) {
        if (pr.hi > 420.0f) {
            out_re = M::infinity();
            out_im = M::copysign(M::infinity(), tiny_pi_mant.hi);
            return;
        }
        if (pr.hi < -105.0f) {
            out_re = 0.0f;
            out_im = M::copysign(0.0f, tiny_pi_mant.hi);
            return;
        }
        const int ke = static_cast<int>(M::fma(pr.hi, exp_params<float>::inv_ln2(), pr.hi >= 0.0f ? 0.5f : -0.5f));
        const df32 ew = df_sub(pr, df_mul_f(kLn2, static_cast<float>(ke)));
        const float wf = ew.hi;
        float etail = 1.0f / 362880.0f;
        etail = M::fma(etail, wf, 1.0f / 40320.0f);
        etail = M::fma(etail, wf, 1.0f / 5040.0f);
        etail = M::fma(etail, wf, 1.0f / 720.0f);
        df32 ep = df_add(kC1_120, df_mul_f(ew, etail));
        ep = df_add(kC1_24, df_mul(ew, ep));
        ep = df_add(kC1_6, df_mul(ew, ep));
        ep = df_add({0.5f, 0.0f}, df_mul(ew, ep));
        ep = df_add({1.0f, 0.0f}, df_mul(ew, ep));
        const df32 e_df = df_add({1.0f, 0.0f}, df_mul(ew, ep));

        if (ke > 130) {
            out_re = M::infinity();
        } else {
            const int ke1 = ke >> 1;
            out_re = M::scalbn(M::scalbn(e_df.hi, ke1), ke - ke1);
        }
        const int im_exp = ke + tiny_pi_exp;
        if (im_exp > 130) {
            out_im = M::copysign(M::infinity(), tiny_pi_mant.hi);
        } else if (im_exp < -155) {
            out_im = M::copysign(0.0f, tiny_pi_mant.hi);
        } else {
            const df32 im_m = df_mul(e_df, tiny_pi_mant);
            const int ie1 = im_exp >> 1;
            out_im = M::scalbn(M::scalbn(im_m.hi, ie1), im_exp - ie1);
        }
        return;
    }

    // High-accuracy df32-reduced sincos(pi): 3-word Cody-Waite + compensated df32 head / FP32 tail (~31-bit accuracy).
    df32 cs_df{1.0f, 0.0f};
    df32 sn_df{0.0f, 0.0f};
    if (!pi_zero) {
        if (M::fabs(pi.hi) <= 1.0e5f) {
            const int qk = static_cast<int>(M::fma(pi.hi, 0.636619772367581343f, pi.hi >= 0.0f ? 0.5f : -0.5f));
            const float fqk = static_cast<float>(qk);
            df32 r = df_sub(pi, df_two_prod(fqk, kHp0));
            r = df_sub(r, df_two_prod(fqk, kHp1));
            r = df_sub(r, df_two_prod(fqk, kHp2));
            const df32 rr2 = df_mul(r, r);
            const float rr2f = rr2.hi;
            const float rr4f = rr2f * rr2f;

            // sin(r) = r - r^3/6 + r^5*(1/120 - r^2/5040 + r^4/362880 - r^6/39916800)
            float stail = 1.0f / 39916800.0f;
            stail = M::fma(-rr2f, stail, 1.0f / 362880.0f);
            stail = M::fma(-rr2f, stail, 1.0f / 5040.0f);
            stail = M::fma(-rr2f, stail, 1.0f / 120.0f);
            const df32 rr3 = df_mul(r, rr2);
            df32 s_loc = df_sub(r, df_mul(rr3, kC1_6));
            s_loc = df_add(s_loc, {r.hi * rr4f * stail, 0.0f});

            // cos(r) = 1 - r^2/2 + r^4/24 - r^6*(1/720 - r^2/40320 + r^4/3628800)
            float ctail = 1.0f / 3628800.0f;
            ctail = M::fma(-rr2f, ctail, 1.0f / 40320.0f);
            ctail = M::fma(-rr2f, ctail, 1.0f / 720.0f);
            const df32 rr4 = df_mul(rr2, rr2);
            df32 c_loc = df_sub({1.0f, 0.0f}, df_mul_f(rr2, 0.5f));
            c_loc = df_add(c_loc, df_mul(rr4, kC1_24));
            c_loc = df_sub(c_loc, {rr4f * rr2f * ctail, 0.0f});

            switch (qk & 3) {
                case 0: sn_df = s_loc; cs_df = c_loc; break;
                case 1: sn_df = c_loc; cs_df = {-s_loc.hi, -s_loc.lo}; break;
                case 2: sn_df = {-s_loc.hi, -s_loc.lo}; cs_df = {-c_loc.hi, -c_loc.lo}; break;
                default: sn_df = {-c_loc.hi, -c_loc.lo}; cs_df = s_loc; break;
            }
        } else {
            float s_hi{}, c_hi{}, s_lo{}, c_lo{};
            M::sincos(pi.hi, s_hi, c_hi);
            M::sincos(pi.lo, s_lo, c_lo);
            sn_df = df_add(df_two_prod(s_hi, c_lo), df_two_prod(c_hi, s_lo));
            cs_df = df_sub(df_two_prod(c_hi, c_lo), df_two_prod(s_hi, s_lo));
        }
    }

    if (pr.hi > 200.0f) {
        out_re = M::copysign(M::infinity(), cs_df.hi);
        out_im = pi_zero ? 0.0f : M::copysign(M::infinity(), sn_df.hi);
        return;
    }
    if (pr.hi < -105.0f) {
        out_re = M::copysign(0.0f, cs_df.hi);
        out_im = pi_zero ? 0.0f : M::copysign(0.0f, sn_df.hi);
        return;
    }

    // exp(ew) = 1 + ew + ew^2/2 + ew^3*(1/6 + ew/24 + ew^2/120 + ew^3/720 + ew^4/5040 + ew^5/40320 + ew^6/362880)
    const int ke = static_cast<int>(M::fma(pr.hi, exp_params<float>::inv_ln2(), pr.hi >= 0.0f ? 0.5f : -0.5f));
    const df32 ew = df_sub(pr, df_mul_f(kLn2, static_cast<float>(ke)));
    const float wf = ew.hi;
    float etail = 1.0f / 362880.0f;
    etail = M::fma(etail, wf, 1.0f / 40320.0f);
    etail = M::fma(etail, wf, 1.0f / 5040.0f);
    etail = M::fma(etail, wf, 1.0f / 720.0f);
    etail = M::fma(etail, wf, 1.0f / 120.0f);
    etail = M::fma(etail, wf, 1.0f / 24.0f);
    etail = M::fma(etail, wf, 1.0f / 6.0f);
    const df32 ew2 = df_mul(ew, ew);
    df32 e_df = df_add({1.0f, 0.0f}, ew);
    e_df = df_add(e_df, df_mul_f(ew2, 0.5f));
    e_df = df_add(e_df, {ew2.hi * wf * etail, 0.0f});

    const int ke1 = ke >> 1;
    const int ke2 = ke - ke1;
    const float prod_re = M::fma(e_df.hi, cs_df.hi, M::fma(e_df.hi, cs_df.lo, e_df.lo * cs_df.hi));
    const float prod_im = M::fma(e_df.hi, sn_df.hi, M::fma(e_df.hi, sn_df.lo, e_df.lo * sn_df.hi));
    out_re = (cs_df.hi == 0.0f && cs_df.lo == 0.0f)
        ? M::copysign(0.0f, cs_df.hi)
        : M::scalbn(M::scalbn(prod_re, ke1), ke2);
    out_im = pi_zero ? 0.0f
        : ((sn_df.hi == 0.0f && sn_df.lo == 0.0f)
            ? M::copysign(0.0f, sn_df.hi)
            : M::scalbn(M::scalbn(prod_im, ke1), ke2));
}

CPLX_HD inline void pow_double_compute(double a, double b, double c, double d, double& out_re, double& out_im) noexcept {
    using MD = math<double>;
    if (c == 0.0 && d == 0.0 && !MD::is_nan(a) && !MD::is_nan(b)) {
        out_re = 1.0;
        out_im = 0.0;
        return;
    }
    if (a == 0.0 && b == 0.0) {
        if (d == 0.0 && c > 0.0) {
            out_re = 0.0;
            out_im = 0.0;
            return;
        }
    }
    double lr{}, li{};
    log_compute<double>(a, b, lr, li);
    double pr{}, pi{};
    mul_compute<double>(c, d, lr, li, pr, pi);
    exp_compute<double>(pr, pi, out_re, out_im);
}

}  // namespace detail

template <real_scalar T>
[[nodiscard]] CPLX_HD inline complex<T> exp(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C x{}, y{};
    detail::exp_compute<C>(F::to_compute(z.real()), F::to_compute(z.imag()), x, y);
    return complex<T>(F::from_compute(x), F::from_compute(y));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline complex<T> expm1(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C x{}, y{};
    detail::expm1_compute<C>(F::to_compute(z.real()), F::to_compute(z.imag()), x, y);
    return complex<T>(F::from_compute(x), F::from_compute(y));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline complex<T> log(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C x{}, y{};
    detail::log_compute<C>(F::to_compute(z.real()), F::to_compute(z.imag()), x, y);
    return complex<T>(F::from_compute(x), F::from_compute(y));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline complex<T> log10(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    using M = detail::math<C>;
    const C ax = F::to_compute(z.real());
    const C ay = F::to_compute(z.imag());
    if (ay == C(0) && ax > C(0) && M::is_finite(ax)) {
        return complex<T>(F::from_compute(M::log10(ax)), z.imag());
    }
    C x{}, y{};
    detail::log_compute<C>(ax, ay, x, y);
    return complex<T>(F::from_compute(x * M::inv_ln10()),
                      F::from_compute((y == C(0)) ? y : (y * M::inv_ln10())));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline complex<T> log1p(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C x{}, y{};
    detail::log1p_compute<C>(F::to_compute(z.real()), F::to_compute(z.imag()), x, y);
    return complex<T>(F::from_compute(x), F::from_compute(y));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline complex<T> sqrt(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    C x{}, y{};
    detail::sqrt_compute<C>(F::to_compute(z.real()), F::to_compute(z.imag()), x, y);
    return complex<T>(F::from_compute(x), F::from_compute(y));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline complex<T> pow(const complex<T>& z, const complex<T>& w) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    if constexpr (sizeof(C) == sizeof(float)) {
        float re{}, im{};
        detail::pow_df32_compute(
            F::to_compute(z.real()), F::to_compute(z.imag()),
            F::to_compute(w.real()), F::to_compute(w.imag()),
            re, im);
        return complex<T>(F::from_compute(re), F::from_compute(im));
    } else {
        double re{}, im{};
        detail::pow_double_compute(
            F::to_compute(z.real()), F::to_compute(z.imag()),
            F::to_compute(w.real()), F::to_compute(w.imag()),
            re, im);
        return complex<T>(F::from_compute(re), F::from_compute(im));
    }
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline complex<T> pow(const complex<T>& z, const T& p) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    if constexpr (sizeof(C) == sizeof(float)) {
        float re{}, im{};
        detail::pow_df32_compute(
            F::to_compute(z.real()), F::to_compute(z.imag()),
            F::to_compute(p), 0.0f,
            re, im);
        return complex<T>(F::from_compute(re), F::from_compute(im));
    } else {
        double re{}, im{};
        detail::pow_double_compute(
            F::to_compute(z.real()), F::to_compute(z.imag()),
            F::to_compute(p), 0.0,
            re, im);
        return complex<T>(F::from_compute(re), F::from_compute(im));
    }
}

template <real_scalar T>
[[nodiscard]] CPLX_HD inline complex<T> pow(const T& x, const complex<T>& w) noexcept {
    using F = detail::fp_traits<T>;
    using C = typename F::compute_t;
    if constexpr (sizeof(C) == sizeof(float)) {
        float re{}, im{};
        detail::pow_df32_compute(
            F::to_compute(x), 0.0f,
            F::to_compute(w.real()), F::to_compute(w.imag()),
            re, im);
        return complex<T>(F::from_compute(re), F::from_compute(im));
    } else {
        double re{}, im{};
        detail::pow_double_compute(
            F::to_compute(x), 0.0,
            F::to_compute(w.real()), F::to_compute(w.imag()),
            re, im);
        return complex<T>(F::from_compute(re), F::from_compute(im));
    }
}

}  // namespace cplx
