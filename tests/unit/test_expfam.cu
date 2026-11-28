#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "cuda_check.hpp"

#include <cplx/complex.hpp>
#include <cmath>
#include <vector>

namespace {

template <typename T>
__global__ void k_expfam_suite(cplx::complex<T>* out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    using C = cplx::complex<T>;
    using F = cplx::detail::fp_traits<T>;
    using M = cplx::detail::math<typename F::compute_t>;

    const T zero_p = F::from_compute(0.0f);
    const T zero_n = F::from_compute(-0.0f);
    const T one = F::from_compute(1.0f);
    const T neg_one = F::from_compute(-1.0f);
    const T pinf = F::from_compute(M::infinity());
    const T ninf = F::from_compute(-M::infinity());
    const T qnan = F::from_compute(M::quiet_nan());

    // 0: exp(0 + pi*i) ~= -1 + 0i
    out[0] = cplx::exp(C(zero_p, F::from_compute(M::pi())));
    // 1: exp(-inf + nan*i) == +0 + 0i
    out[1] = cplx::exp(C(ninf, qnan));
    // 2: expm1(-0 - 0i) == -0 - 0i
    out[2] = cplx::expm1(C(zero_n, zero_n));
    // 3: sqrt(-1 - 0i) == +0 - 1i
    out[3] = cplx::sqrt(C(neg_one, zero_n));
    // 4: sqrt(inf + nan*i) == +inf + inf*i (Annex G: any_inf on Im or +inf)
    out[4] = cplx::sqrt(C(pinf, qnan));
    // 5: log(-1 - 0i) == 0 - pi*i
    out[5] = cplx::log(C(neg_one, zero_n));
    // 6: log(-inf + nan*i) == +inf + nan*i
    out[6] = cplx::log(C(ninf, qnan));
    // 7: log10(10 + 0i) == 1 + 0i
    out[7] = cplx::log10(C(F::from_compute(10.0f), zero_p));
    // 8: log1p(-1 - 0i) == -inf - 0i
    out[8] = cplx::log1p(C(neg_one, zero_n));
    // 9: pow(1 + 1i, 2) == 0 + 2i
    out[9] = cplx::pow(C(one, one), F::from_compute(2.0f));
    // 10: pow(2 + 0i, 3 + 0i) == 8 + 0i
    out[10] = cplx::pow(C(F::from_compute(2.0f), zero_p), C(F::from_compute(3.0f), zero_p));
}

__global__ void k_expfam_precision_edges(float* out_f, double* out_d) {
    // f32 extended-range exp: exp(89.5) overflows float, yet * cos(1.5697963) = 7.45e35 is finite!
    auto ez_f = cplx::exp(cplx::cfloat(89.5f, 1.5697963f));
    out_f[0] = ez_f.real();
    out_f[1] = ez_f.imag();

    // f32 pow double-precision internal log: (1 + 2^-20)^(2^20) ~= e = 2.7182818
    auto pz_f = cplx::pow(cplx::cfloat(1.0f + std::ldexp(1.0f, -20), 0.0f), std::ldexp(1.0f, 20));
    out_f[2] = pz_f.real();
    out_f[3] = pz_f.imag();

    // f32 log near unit circle (at 45 deg, 1 ULP off unit circle)
    const float inv_s2_f = 0.70710678f * (1.0f + 4.0f * 1.1920929e-7f);
    auto lz_f = cplx::log(cplx::cfloat(inv_s2_f, inv_s2_f));
    out_f[4] = lz_f.real();

    // f32 near-overflow extended exp/expm1 at 88.7f + 0.5fi (exp(88.7) > FLT_MAX/2)
    auto ez_f2 = cplx::exp(cplx::cfloat(88.7f, 0.5f));
    auto em_f2 = cplx::expm1(cplx::cfloat(88.7f, 0.5f));
    out_f[5] = ez_f2.real();
    out_f[6] = ez_f2.imag();
    out_f[7] = em_f2.real();
    out_f[8] = em_f2.imag();

    // f64 extended-range exp: exp(710) overflows double, yet * cos(1.5697963267948966) is finite (~2.23e305)
    auto ez_d = cplx::exp(cplx::cdouble(710.0, 1.5697963267948966));
    out_d[0] = ez_d.real();
    out_d[1] = ez_d.imag();

    // f64 sqrt near overflow & near subnormal
    auto sq_hi = cplx::sqrt(cplx::cdouble(1e308, 1e308));
    auto sq_lo = cplx::sqrt(cplx::cdouble(1e-310, -1e-310));
    out_d[2] = sq_hi.real();
    out_d[3] = sq_lo.real();
    out_d[4] = sq_lo.imag();

    // f64 log near unit circle (16 ULP off unit circle at 45 deg)
    const double s2_p = 0.7071067811865475 * (1.0 + 16.0 * 2.220446049250313e-16);
    auto lz_d = cplx::log(cplx::cdouble(s2_p, s2_p));
    out_d[5] = lz_d.real();

    // f64 log1p small cancellation check
    auto l1p = cplx::log1p(cplx::cdouble(1e-12, -2e-12));
    out_d[6] = l1p.real();
    out_d[7] = l1p.imag();
}

template <typename T>
typename cplx::detail::fp_traits<T>::compute_t to_c(T v) {
    return cplx::detail::fp_traits<T>::to_compute(v);
}

template <typename T>
void check_expfam_type() {
    using C = cplx::complex<T>;
    cplx_test::DeviceBuffer<C> d_out(11);
    k_expfam_suite<T><<<1, 1>>>(d_out.data());
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<C> h(11);
    d_out.download(h.data(), 11);

    // 0: exp(i*pi) ~= -1
    CHECK(to_c(h[0].real()) == doctest::Approx(-1.0).epsilon(0.01));
    CHECK(std::abs(to_c(h[0].imag())) < 0.01);
    // 1: exp(-inf + nan*i) == 0 + 0i
    CHECK(to_c(h[1].real()) == 0.0);
    CHECK(to_c(h[1].imag()) == 0.0);
    // 2: expm1(-0 - 0i) == -0 - 0i
    CHECK(to_c(h[2].real()) == 0.0);
    CHECK(std::signbit(to_c(h[2].real())));
    CHECK(to_c(h[2].imag()) == 0.0);
    CHECK(std::signbit(to_c(h[2].imag())));
    // 3: sqrt(-1 - 0i) == +0 - 1i
    CHECK(to_c(h[3].real()) == 0.0);
    CHECK(to_c(h[3].imag()) == doctest::Approx(-1.0));
    // 4: sqrt(inf + nan*i) == +inf + nan*i
    CHECK(std::isinf(to_c(h[4].real())));
    CHECK(to_c(h[4].real()) > 0);
    CHECK(std::isnan(to_c(h[4].imag())));
    // 5: log(-1 - 0i) == 0 - pi*i
    CHECK(to_c(h[5].real()) == doctest::Approx(0.0));
    CHECK(to_c(h[5].imag()) == doctest::Approx(-3.14159265).epsilon(0.01));
    // 6: log(-inf + nan*i) == +inf + nan*i
    CHECK(std::isinf(to_c(h[6].real())));
    CHECK(to_c(h[6].real()) > 0);
    CHECK(std::isnan(to_c(h[6].imag())));
    // 7: log10(10) == 1
    CHECK(to_c(h[7].real()) == doctest::Approx(1.0).epsilon(0.01));
    CHECK(to_c(h[7].imag()) == 0.0);
    // 8: log1p(-1 - 0i) == -inf - 0i
    CHECK(std::isinf(to_c(h[8].real())));
    CHECK(to_c(h[8].real()) < 0);
    CHECK(to_c(h[8].imag()) == 0.0);
    CHECK(std::signbit(to_c(h[8].imag())));
    // 9: (1+i)^2 == 0 + 2i
    CHECK(std::abs(to_c(h[9].real())) < 0.02);
    CHECK(to_c(h[9].imag()) == doctest::Approx(2.0).epsilon(0.02));
    // 10: 2^3 == 8
    CHECK(to_c(h[10].real()) == doctest::Approx(8.0).epsilon(0.02));
    CHECK(std::abs(to_c(h[10].imag())) < 0.02);
}

}  // namespace

TEST_CASE("expfam across all four dtypes") {
    check_expfam_type<__half>();
    check_expfam_type<__nv_bfloat16>();
    check_expfam_type<float>();
    check_expfam_type<double>();
}

TEST_CASE("expfam extended range, double log in f32 pow, unit circle log") {
    cplx_test::DeviceBuffer<float> df(9);
    cplx_test::DeviceBuffer<double> dd(8);
    k_expfam_precision_edges<<<1, 1>>>(df.data(), dd.data());
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hf(9);
    std::vector<double> hd(8);
    df.download(hf.data(), 9);
    dd.download(hd.data(), 8);

    CHECK(std::isfinite(hf[0]));
    CHECK(hf[0] == doctest::Approx(static_cast<float>(std::exp(static_cast<double>(89.5f)) * std::cos(static_cast<double>(1.5697963f)))).epsilon(2e-6));
    CHECK(hf[2] == doctest::Approx(2.7182818f).epsilon(1e-5));
    CHECK(hf[4] == doctest::Approx(4.0f * 1.1920929e-7f).epsilon(2e-4));

    const double exp887_re = std::exp(static_cast<double>(88.7f)) * std::cos(static_cast<double>(0.5f));
    const double exp887_im = std::exp(static_cast<double>(88.7f)) * std::sin(static_cast<double>(0.5f));
    CHECK(hf[5] == doctest::Approx(static_cast<float>(exp887_re)).epsilon(5e-7));
    CHECK(hf[6] == doctest::Approx(static_cast<float>(exp887_im)).epsilon(5e-7));
    CHECK(hf[7] == doctest::Approx(static_cast<float>(exp887_re)).epsilon(5e-7));
    CHECK(hf[8] == doctest::Approx(static_cast<float>(exp887_im)).epsilon(5e-7));

    CHECK(std::isfinite(hd[0]));
    CHECK(hd[0] == doctest::Approx((std::exp(709.0) * std::cos(1.5697963267948966)) * std::exp(1.0)).epsilon(2e-15));
    CHECK(std::isfinite(hd[2]));
    CHECK(std::isfinite(hd[3]));
    CHECK(hd[4] < 0.0);
    CHECK(hd[5] == doctest::Approx(16.0 * 2.220446049250313e-16).epsilon(1e-12));
    CHECK(hd[6] == doctest::Approx(1e-12).epsilon(1e-12));
    CHECK(hd[7] == doctest::Approx(-2e-12).epsilon(1e-12));
}

namespace {
__global__ void k_exp_overflow_band_f32(const cplx::cfloat* in,
                                        cplx::cfloat* out_exp,
                                        cplx::cfloat* out_sin,
                                        cplx::cfloat* out_cos,
                                        int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out_exp[i] = cplx::exp(in[i]);
        // sin(y + i*x) and cos(y + i*x) exercise exp_extended_split at |Im| = x in [88, 103]
        cplx::cfloat iz(in[i].imag(), in[i].real());
        out_sin[i] = cplx::sin(iz);
        out_cos[i] = cplx::cos(iz);
    }
}

__global__ void k_exp_overflow_band_f64(const cplx::cdouble* in, cplx::cdouble* out_exp, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out_exp[i] = cplx::exp(in[i]);
}
}  // namespace

TEST_CASE("exp/sin/cos critical near-overflow 88/709 band scan") {
    constexpr int kN = 1024;
    std::vector<cplx::cfloat> in_f(kN);
    for (int i = 0; i < kN; ++i) {
        // Sweep Re in [88.0, 96.0] with angles near pi/2 so cos(y) is small and exp(x)*cos(y) is finite,
        // plus Re in [88.0, 88.72] across arbitrary angles where exp(x) > FLT_MAX/2 yet finite.
        float x, y;
        if (i < kN / 2) {
            x = 88.0f + 0.71f * (static_cast<float>(i) / static_cast<float>(kN / 2));
            y = -3.0f + 6.0f * (static_cast<float>(i * 37 % (kN / 2)) / static_cast<float>(kN / 2));
        } else {
            int j = i - kN / 2;
            x = 88.73f + 7.0f * (static_cast<float>(j) / static_cast<float>(kN / 2));
            y = 1.57079632679f + 1e-4f * static_cast<float>((j % 17) - 8);
        }
        in_f[i] = cplx::cfloat(x, y);
    }

    cplx_test::DeviceBuffer<cplx::cfloat> d_in(kN), d_exp(kN), d_sin(kN), d_cos(kN);
    d_in.upload(in_f.data(), kN);
    k_exp_overflow_band_f32<<<(kN + 255) / 256, 256>>>(d_in.data(), d_exp.data(), d_sin.data(), d_cos.data(), kN);
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<cplx::cfloat> h_exp(kN), h_sin(kN), h_cos(kN);
    d_exp.download(h_exp.data(), kN);
    d_sin.download(h_sin.data(), kN);
    d_cos.download(h_cos.data(), kN);

    double max_err_u_exp = 0.0;
    double max_err_u_trig = 0.0;
    constexpr double kUf32 = 5.960464477539063e-8;  // 2^-24
    for (int i = 0; i < kN; ++i) {
        const double xd = static_cast<double>(in_f[i].real());
        const double yd = static_cast<double>(in_f[i].imag());
        const double ex = std::exp(xd);
        const double ref_re = ex * std::cos(yd);
        const double ref_im = ex * std::sin(yd);
        if (std::isfinite(static_cast<float>(ref_re)) && std::isfinite(static_cast<float>(ref_im))) {
            const double mag = std::hypot(ref_re, ref_im);
            const double err = std::hypot(static_cast<double>(h_exp[i].real()) - ref_re,
                                          static_cast<double>(h_exp[i].imag()) - ref_im);
            const double u = err / (mag * kUf32);
            if (u > max_err_u_exp) max_err_u_exp = u;
        }
        // sin(y + i*x) = sin(y)*cosh(x) + i*cos(y)*sinh(x) ~= 0.5*exp(x)*(sin(y) + i*cos(y))
        const double sr = 0.5 * ex * std::sin(yd);
        const double si = 0.5 * ex * std::cos(yd);
        if (std::isfinite(static_cast<float>(sr)) && std::isfinite(static_cast<float>(si))) {
            const double mag = std::hypot(sr, si);
            const double err = std::hypot(static_cast<double>(h_sin[i].real()) - sr,
                                          static_cast<double>(h_sin[i].imag()) - si);
            const double u = err / (mag * kUf32);
            if (u > max_err_u_trig) max_err_u_trig = u;
        }
    }
    CHECK(max_err_u_exp <= 4.0);
    CHECK(max_err_u_trig <= 4.0);

    // f64 band scan: x in [709.0, 718.0] with y near pi/2 so exp(x)*cos(y) stays finite
    constexpr int kNd = 256;
    std::vector<cplx::cdouble> in_d(kNd);
    for (int i = 0; i < kNd; ++i) {
        const double x = 709.1 + 8.0 * (static_cast<double>(i) / static_cast<double>(kNd));
        const double y = 1.5707963267948966 + 1e-6 * static_cast<double>((i % 13) - 6);
        in_d[i] = cplx::cdouble(x, y);
    }
    cplx_test::DeviceBuffer<cplx::cdouble> d_ind(kNd), d_expd(kNd);
    d_ind.upload(in_d.data(), kNd);
    k_exp_overflow_band_f64<<<1, kNd>>>(d_ind.data(), d_expd.data(), kNd);
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<cplx::cdouble> h_expd(kNd);
    d_expd.download(h_expd.data(), kNd);
    for (int i = 0; i < kNd; ++i) {
        const double x = in_d[i].real(), y = in_d[i].imag();
        // x in [709.1, 717.1] -> x - 10.0 in [699.1, 707.1] so exp(x - 10.0) is exact & finite,
        // and |cos(y)| <= 1e-5 so (exp(x - 10.0) * cos(y)) * exp(10.0) is exact to ~1.5 ULP with no ln2 error.
        const double ref_re = (std::exp(x - 10.0) * std::cos(y)) * std::exp(10.0);
        if (std::isfinite(ref_re) && std::abs(ref_re) > 1e-290) {
            CHECK(std::isfinite(h_expd[i].real()));
            CHECK(std::abs(h_expd[i].real() - ref_re) <= 6.0 * std::abs(ref_re) * 1.1102230246251565e-16);
        }
    }
}
