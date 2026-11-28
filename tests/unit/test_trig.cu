#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "cuda_check.hpp"

#include <cplx/complex.hpp>
#include <cmath>
#include <complex>
#include <vector>

namespace {

template <typename T>
__global__ void k_trig_suite(cplx::complex<T>* out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    using C = cplx::complex<T>;
    using F = cplx::detail::fp_traits<T>;
    using M = cplx::detail::math<typename F::compute_t>;

    const T zero_p = F::from_compute(0.0f);
    const T zero_n = F::from_compute(-0.0f);
    const T half = F::from_compute(0.5f);
    const T quart = F::from_compute(0.25f);
    const T one = F::from_compute(1.0f);
    const T two = F::from_compute(2.0f);
    const T neg_one = F::from_compute(-1.0f);
    const T pinf = F::from_compute(M::infinity());
    const T qnan = F::from_compute(M::quiet_nan());

    const C z(half, quart);
    // 0..11: all 12 trig/hyperbolic ops at z = 0.5 + 0.25i
    out[0] = cplx::sin(z);
    out[1] = cplx::cos(z);
    out[2] = cplx::tan(z);
    out[3] = cplx::sinh(z);
    out[4] = cplx::cosh(z);
    out[5] = cplx::tanh(z);
    out[6] = cplx::asin(z);
    out[7] = cplx::acos(z);
    out[8] = cplx::atan(z);
    out[9] = cplx::asinh(z);
    out[10] = cplx::acosh(z);
    out[11] = cplx::atanh(z);

    // 12..21: Annex G signed-zero, branch-cut & infinity cases
    // 12: sin(-0 + 0i) == -0 + 0i
    out[12] = cplx::sin(C(zero_n, zero_p));
    // 13: tan(+0 - 0i) == +0 - 0i
    out[13] = cplx::tan(C(zero_p, zero_n));
    // 14: tanh(-0 + 0i) == -0 + 0i
    out[14] = cplx::tanh(C(zero_n, zero_p));
    // 15: acosh(-1 + 0i) == +0 + pi*i
    out[15] = cplx::acosh(C(neg_one, zero_p));
    // 16: acosh(-1 - 0i) == +0 - pi*i
    out[16] = cplx::acosh(C(neg_one, zero_n));
    // 17: atanh(2 + 0i) == atanh(0.5) + pi/2*i
    out[17] = cplx::atanh(C(two, zero_p));
    // 18: atanh(2 - 0i) == atanh(0.5) - pi/2*i
    out[18] = cplx::atanh(C(two, zero_n));
    // 19: sinh(+0 + inf*i) == +-0 + nan*i
    out[19] = cplx::sinh(C(zero_p, pinf));
    // 20: cosh(+0 + inf*i) == nan +- 0i
    out[20] = cplx::cosh(C(zero_p, pinf));
    // 21: asin(nan + 0i) == nan + nan*i
    out[21] = cplx::asin(C(qnan, zero_p));
    // 22: acos(+0 + qnan*i) == pi/2 + nan*i
    out[22] = cplx::acos(C(zero_p, qnan));
    // 23: atan(0 + 1i) == +0 + inf*i
    out[23] = cplx::atan(C(zero_p, one));
    // 24: cos(+0 + inf*i) == +inf - 0i
    out[24] = cplx::cos(C(zero_p, pinf));
    // 25: cosh(-inf + 0i) == +inf - 0i
    out[25] = cplx::cosh(C(-pinf, zero_p));
    // 26: asin(inf + nan*i) == nan + +-inf*i
    out[26] = cplx::asin(C(pinf, qnan));
    // 27: acos(inf + nan*i) == nan + +-inf*i
    out[27] = cplx::acos(C(pinf, qnan));
}

__global__ void k_trig_precision_edges(float* out_f, double* out_d) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    // f32 tan/tanh large imaginary/real without intermediate overflow
    auto t_f = cplx::tan(cplx::cfloat(1.0f, 30.0f));
    auto th_f = cplx::tanh(cplx::cfloat(30.0f, 1.0f));
    out_f[0] = t_f.real();
    out_f[1] = t_f.imag();
    out_f[2] = th_f.real();
    out_f[3] = th_f.imag();

    // f32 small atanh without 1+x cancellation
    auto ath_f = cplx::atanh(cplx::cfloat(1e-5f, -2e-5f));
    out_f[4] = ath_f.real();
    out_f[5] = ath_f.imag();

    // f32 acosh huge argument (cudastd fails with NaN)
    auto ach_f = cplx::acosh(cplx::cfloat(1e8f, 1.0f));
    out_f[6] = ach_f.real();
    out_f[7] = ach_f.imag();

    // f32 extended-range near-overflow sin/cos/sinh/cosh at 88.7f + 0.5fi
    auto sin_f = cplx::sin(cplx::cfloat(0.5f, 88.7f));
    auto cos_f = cplx::cos(cplx::cfloat(0.5f, 88.7f));
    auto sinh_f = cplx::sinh(cplx::cfloat(88.7f, 0.5f));
    auto cosh_f = cplx::cosh(cplx::cfloat(88.7f, 0.5f));
    out_f[8] = sin_f.real();
    out_f[9] = sin_f.imag();
    out_f[10] = cos_f.real();
    out_f[11] = cos_f.imag();
    out_f[12] = sinh_f.real();
    out_f[13] = cosh_f.real();

    // f64 extended-range sinh/cosh/sin/cos at 710.0 (cosh(710) = 1.11699e308 < DBL_MAX!)
    auto sin_d = cplx::sin(cplx::cdouble(1.0, 710.0));
    auto cos_d = cplx::cos(cplx::cdouble(1.0, 710.0));
    auto sinh_d = cplx::sinh(cplx::cdouble(710.0, 1.0));
    auto cosh_d = cplx::cosh(cplx::cdouble(710.0, 1.0));
    out_d[0] = sin_d.real();
    out_d[1] = sin_d.imag();
    out_d[2] = cos_d.real();
    out_d[3] = cos_d.imag();
    out_d[4] = sinh_d.real();
    out_d[5] = sinh_d.imag();
    out_d[6] = cosh_d.real();
    out_d[7] = cosh_d.imag();

    // f64 tan/tanh large arg without NaN
    auto t_d = cplx::tan(cplx::cdouble(1.0, 400.0));
    auto th_d = cplx::tanh(cplx::cdouble(400.0, 1.0));
    out_d[8] = t_d.real();
    out_d[9] = t_d.imag();
    out_d[10] = th_d.real();
    out_d[11] = th_d.imag();

    // f64 acosh(1e8 + 1i) & huge asinh/asin/acos/atan
    auto ach_d = cplx::acosh(cplx::cdouble(1e8, 1.0));
    auto ash_d = cplx::asinh(cplx::cdouble(1e155, 1e155));
    auto asn_d = cplx::asin(cplx::cdouble(1e155, 1e155));
    auto acs_d = cplx::acos(cplx::cdouble(1e155, 1e155));
    auto atn_d = cplx::atan(cplx::cdouble(1e155, 1e155));
    out_d[12] = ach_d.real();
    out_d[13] = ach_d.imag();
    out_d[14] = ash_d.real();
    out_d[15] = ash_d.imag();
    out_d[16] = asn_d.real();
    out_d[17] = asn_d.imag();
    out_d[18] = acs_d.real();
    out_d[19] = acs_d.imag();
    out_d[20] = atn_d.real();
    out_d[21] = atn_d.imag();
    auto tan_huge_d = cplx::tan(cplx::cdouble(1.0, 1e308));
    auto tanh_huge_d = cplx::tanh(cplx::cdouble(1e308, 1e308));
    out_d[22] = tan_huge_d.real();
    out_d[23] = tan_huge_d.imag();
    out_d[24] = tanh_huge_d.real();
    out_d[25] = tanh_huge_d.imag();
}

// Review Focus 4: 1024-thread block calling asin, acos, pow on cdouble
__global__ __launch_bounds__(1024)
void k_trig_launch_bounds_1024(const cplx::cdouble* in, cplx::cdouble* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        cplx::cdouble z = in[idx];
        cplx::cdouble a = cplx::asin(z);
        cplx::cdouble b = cplx::acos(z);
        cplx::cdouble p = cplx::pow(a + cplx::cdouble(2.0, 0.5), b);
        out[idx] = p;
    }
}

template <typename T>
typename cplx::detail::fp_traits<T>::compute_t to_c(T v) {
    return cplx::detail::fp_traits<T>::to_compute(v);
}

void check_close(cplx::cdouble got, std::complex<double> ref, double tol) {
    CHECK(std::abs(got.real() - ref.real()) <= tol * (1.0 + std::abs(ref.real())));
    CHECK(std::abs(got.imag() - ref.imag()) <= tol * (1.0 + std::abs(ref.imag())));
}

template <typename T>
void check_trig_type() {
    using C = cplx::complex<T>;
    constexpr int N = 28;
    cplx_test::DeviceBuffer<C> d_out(N);
    k_trig_suite<T><<<1, 1>>>(d_out.data());
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<C> h(N);
    d_out.download(h.data(), N);

    const std::complex<double> z(0.5, 0.25);
    const std::complex<double> refs[12] = {
        std::sin(z),  std::cos(z),  std::tan(z),
        std::sinh(z), std::cosh(z), std::tanh(z),
        std::asin(z), std::acos(z), std::atan(z),
        std::asinh(z), std::acosh(z), std::atanh(z)
    };
    const double tol = sizeof(T) >= 4 ? 1e-5 : 2e-2;
    for (int i = 0; i < 12; ++i) {
        INFO("fn idx=", i);
        check_close(cplx::cdouble(to_c(h[i].real()), to_c(h[i].imag())), refs[i], tol);
    }

    // 12: sin(-0 + 0i) == -0 + 0i
    CHECK(to_c(h[12].real()) == 0.0);
    CHECK(std::signbit(to_c(h[12].real())));
    CHECK(to_c(h[12].imag()) == 0.0);
    CHECK(!std::signbit(to_c(h[12].imag())));
    // 13: tan(+0 - 0i) == +0 - 0i
    CHECK(to_c(h[13].real()) == 0.0);
    CHECK(!std::signbit(to_c(h[13].real())));
    CHECK(to_c(h[13].imag()) == 0.0);
    CHECK(std::signbit(to_c(h[13].imag())));
    // 14: tanh(-0 + 0i) == -0 + 0i
    CHECK(to_c(h[14].real()) == 0.0);
    CHECK(std::signbit(to_c(h[14].real())));
    CHECK(to_c(h[14].imag()) == 0.0);
    // 15..16: acosh(-1 +- 0i) == 0 +- pi*i
    const double pi = 3.14159265358979323846;
    CHECK(std::abs(to_c(h[15].real())) < tol);
    CHECK(to_c(h[15].imag()) == doctest::Approx(pi).epsilon(tol));
    CHECK(std::abs(to_c(h[16].real())) < tol);
    CHECK(to_c(h[16].imag()) == doctest::Approx(-pi).epsilon(tol));
    // 17..18: atanh(2 +- 0i) == atanh(0.5) +- pi/2*i
    CHECK(to_c(h[17].real()) == doctest::Approx(std::atanh(0.5)).epsilon(tol));
    CHECK(to_c(h[17].imag()) == doctest::Approx(pi * 0.5).epsilon(tol));
    CHECK(to_c(h[18].real()) == doctest::Approx(std::atanh(0.5)).epsilon(tol));
    CHECK(to_c(h[18].imag()) == doctest::Approx(-pi * 0.5).epsilon(tol));
    // 19..20: sinh/cosh(+0 + inf*i)
    CHECK(to_c(h[19].real()) == 0.0);
    CHECK(std::isnan(to_c(h[19].imag())));
    CHECK(std::isnan(to_c(h[20].real())));
    CHECK(to_c(h[20].imag()) == 0.0);
    // 21..22: asin(nan + 0i), acos(+0 + nan*i)
    CHECK(std::isnan(to_c(h[21].real())));
    CHECK(std::isnan(to_c(h[21].imag())));
    CHECK(to_c(h[22].real()) == doctest::Approx(pi * 0.5).epsilon(tol));
    CHECK(std::isnan(to_c(h[22].imag())));
    // 23: atan(0 + 1i) == 0 + inf*i
    CHECK(to_c(h[23].real()) == 0.0);
    CHECK(std::isinf(to_c(h[23].imag())));
    CHECK(to_c(h[23].imag()) > 0);
    // 24: cos(+0 + inf*i) == +inf - 0i
    CHECK(std::isinf(to_c(h[24].real())));
    CHECK(to_c(h[24].real()) > 0);
    CHECK(to_c(h[24].imag()) == 0.0);
    CHECK(std::signbit(to_c(h[24].imag())));
    // 25: cosh(-inf + 0i) == +inf - 0i
    CHECK(std::isinf(to_c(h[25].real())));
    CHECK(to_c(h[25].real()) > 0);
    CHECK(to_c(h[25].imag()) == 0.0);
    CHECK(std::signbit(to_c(h[25].imag())));
    // 26..27: asin/acos(inf + nan*i) == nan + +-inf*i
    CHECK(std::isnan(to_c(h[26].real())));
    CHECK(std::isinf(to_c(h[26].imag())));
    CHECK(std::isnan(to_c(h[27].real())));
    CHECK(std::isinf(to_c(h[27].imag())));
}

}  // namespace

TEST_CASE("trig/hyperbolic special cases and identities across all dtypes on device") {
    check_trig_type<__half>();
    check_trig_type<__nv_bfloat16>();
    check_trig_type<float>();
    check_trig_type<double>();
}

TEST_CASE("trig/hyperbolic precision edges and extended range") {
    cplx_test::DeviceBuffer<float> d_f(14);
    cplx_test::DeviceBuffer<double> d_d(26);
    k_trig_precision_edges<<<1, 1>>>(d_f.data(), d_d.data());
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> f(14);
    std::vector<double> d(26);
    d_f.download(f.data(), 14);
    d_d.download(d.data(), 26);

    // f32 tan(1 + 30i) -> 0 + 1i; tanh(30 + 1i) -> 1 + 0i
    CHECK(std::abs(f[0]) < 1e-6f);
    CHECK(f[1] == doctest::Approx(1.0f));
    CHECK(f[2] == doctest::Approx(1.0f));
    CHECK(std::abs(f[3]) < 1e-6f);
    CHECK(f[4] == doctest::Approx(1e-5f).epsilon(1e-6));
    CHECK(f[5] == doctest::Approx(-2e-5f).epsilon(1e-6));
    CHECK(std::isfinite(f[6]));
    CHECK(std::isfinite(f[7]));
    CHECK(f[6] == doctest::Approx(std::log(2e8f)).epsilon(1e-5));

    const double h887 = 0.5 * std::exp(static_cast<double>(88.7f));
    const double c05 = std::cos(static_cast<double>(0.5f));
    const double s05 = std::sin(static_cast<double>(0.5f));
    CHECK(f[8] == doctest::Approx(static_cast<float>(s05 * h887)).epsilon(5e-7));
    CHECK(f[9] == doctest::Approx(static_cast<float>(c05 * h887)).epsilon(5e-7));
    CHECK(f[10] == doctest::Approx(static_cast<float>(c05 * h887)).epsilon(5e-7));
    CHECK(f[11] == doctest::Approx(static_cast<float>(-s05 * h887)).epsilon(5e-7));
    CHECK(f[12] == doctest::Approx(static_cast<float>(h887 * c05)).epsilon(5e-7));
    CHECK(f[13] == doctest::Approx(static_cast<float>(h887 * c05)).epsilon(5e-7));

    // f64 extended range sinh/cosh at 710.0 (cosh(710) = 1.11699...e308 < DBL_MAX)
    for (int i = 0; i < 8; ++i) {
        INFO("extended trig idx=", i);
        CHECK(std::isfinite(d[i]));
    }
    const double ch710 = std::cosh(710.0);
    CHECK(d[0] == doctest::Approx(std::sin(1.0) * ch710).epsilon(2e-15));
    CHECK(d[2] == doctest::Approx(std::cos(1.0) * ch710).epsilon(2e-15));
    CHECK(d[4] == doctest::Approx(ch710 * std::cos(1.0)).epsilon(2e-15));
    CHECK(d[6] == doctest::Approx(ch710 * std::cos(1.0)).epsilon(2e-15));

    // tan(1 + 400i), tanh(400 + 1i)
    CHECK(d[8] == 0.0);
    CHECK(d[9] == doctest::Approx(1.0));
    CHECK(d[10] == doctest::Approx(1.0));
    CHECK(d[11] == 0.0);

    // acosh(1e8 + 1i)
    CHECK(std::isfinite(d[12]));
    CHECK(std::isfinite(d[13]));
    CHECK(d[12] == doctest::Approx(std::log(2e8)).epsilon(1e-12));
    CHECK(d[13] == doctest::Approx(1e-8).epsilon(1e-7));

    // huge asinh/asin/acos/atan at 1e155 + 1e155i
    const double pi = 3.14159265358979323846;
    CHECK(std::isfinite(d[14]));
    CHECK(d[14] == doctest::Approx(std::log(2.0 * std::sqrt(2.0)) + 155.0 * std::log(10.0)).epsilon(1e-12));
    CHECK(d[15] == doctest::Approx(pi * 0.25).epsilon(1e-12));
    CHECK(d[16] == doctest::Approx(pi * 0.25).epsilon(1e-12));
    CHECK(std::isfinite(d[17]));
    CHECK(d[18] == doctest::Approx(pi * 0.25).epsilon(1e-12));
    CHECK(std::isfinite(d[19]));
    CHECK(d[20] == doctest::Approx(pi * 0.5).epsilon(1e-12));
    CHECK(d[21] == doctest::Approx(0.5e-155).epsilon(1e-12));
    CHECK(d[22] == 0.0);
    CHECK(d[23] == doctest::Approx(1.0));
    CHECK(d[24] == doctest::Approx(1.0));
    CHECK(d[25] == 0.0);
}

TEST_CASE("launch bounds 1024 block compiles and launches for asin, acos, pow on cdouble") {
    constexpr int N = 1024;
    std::vector<cplx::cdouble> h_in(N);
    for (int i = 0; i < N; ++i) {
        double t = -0.9 + 1.8 * (static_cast<double>(i) / (N - 1));
        h_in[i] = cplx::cdouble(t, 0.1 * t - 0.05);
    }
    cplx_test::DeviceBuffer<cplx::cdouble> d_in(N);
    cplx_test::DeviceBuffer<cplx::cdouble> d_out(N);
    d_in.upload(h_in.data(), N);

    k_trig_launch_bounds_1024<<<1, 1024>>>(d_in.data(), d_out.data(), N);
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<cplx::cdouble> h_out(N);
    d_out.download(h_out.data(), N);
    for (int i = 0; i < N; ++i) {
        CHECK(std::isfinite(h_out[i].real()));
        CHECK(std::isfinite(h_out[i].imag()));
    }
}

TEST_CASE("host trig/hyperbolic agreement with std::complex") {
    const std::complex<double> z(0.7, -0.3);
    const cplx::cdouble cz(0.7, -0.3);
    check_close(cplx::sin(cz),   std::sin(z),   1e-14);
    check_close(cplx::cos(cz),   std::cos(z),   1e-14);
    check_close(cplx::tan(cz),   std::tan(z),   1e-14);
    check_close(cplx::sinh(cz),  std::sinh(z),  1e-14);
    check_close(cplx::cosh(cz),  std::cosh(z),  1e-14);
    check_close(cplx::tanh(cz),  std::tanh(z),  1e-14);
    check_close(cplx::asin(cz),  std::asin(z),  1e-14);
    check_close(cplx::acos(cz),  std::acos(z),  1e-14);
    check_close(cplx::atan(cz),  std::atan(z),  1e-14);
    check_close(cplx::asinh(cz), std::asinh(z), 1e-14);
    check_close(cplx::acosh(cz), std::acosh(z), 1e-14);
    check_close(cplx::atanh(cz), std::atanh(z), 1e-14);

    // Exhaustive-caught dynamic scaling case: subnormal Re * exp(172) remains finite in float/bf16
    const auto s_ext = cplx::sin(cplx::cfloat(4.5917748078995606e-40f, -172.0f));
    CHECK(std::isfinite(s_ext.real()));
    CHECK(s_ext.real() == doctest::Approx(1.1471005e35f).epsilon(1e-5));
    CHECK(std::isinf(s_ext.imag()));
    CHECK(s_ext.imag() < 0.0f);

    // Exhaustive-caught subnormal y^2 underflow at Re(z) == 1.0 in acos/acosh
    const auto ac_sub = cplx::acos(cplx::cfloat(1.0f, 9.822242716374903e-32f));
    CHECK(ac_sub.real() == doctest::Approx(3.1340457e-16f).epsilon(1e-4));
    CHECK(ac_sub.imag() == doctest::Approx(-3.1340457e-16f).epsilon(1e-4));
    const auto ach_sub = cplx::acosh(cplx::cfloat(1.0f, 1.4987552972984166e-36f));
    CHECK(ach_sub.real() == doctest::Approx(1.2242366e-18f).epsilon(1e-4));
    CHECK(ach_sub.imag() == doctest::Approx(1.2242366e-18f).epsilon(1e-4));
}
