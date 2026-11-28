#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "cuda_check.hpp"

#include <cplx/complex.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

template <typename T>
__global__ void k_arith_suite(const T* in_re,
                              const T* in_im,
                              T* out_re,
                              T* out_im,
                              unsigned long long* bit_checks) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    using C = cplx::complex<T>;
    using cplx::detail::fp_traits;

    // 0: (1 + 2i) * (3 + 4i) == (-5 + 10i)
    {
        C a(fp_traits<T>::from_compute(1.0f), fp_traits<T>::from_compute(2.0f));
        C b(fp_traits<T>::from_compute(3.0f), fp_traits<T>::from_compute(4.0f));
        C p = a * b;
        out_re[0] = p.real();
        out_im[0] = p.imag();
    }

    // 1: z *= z
    {
        C z(fp_traits<T>::from_compute(2.0f), fp_traits<T>::from_compute(-3.0f));
        z *= z;
        out_re[1] = z.real();
        out_im[1] = z.imag();
    }

    // 2: z /= z
    {
        C z(fp_traits<T>::from_compute(3.0f), fp_traits<T>::from_compute(4.0f));
        z /= z;
        out_re[2] = z.real();
        out_im[2] = z.imag();
    }

    // 3: input[0] / input[1] (tests extreme scaling 1e30 / 1e-30 on f32/f64, representable scaled ratio on f16/bf16)
    {
        C a(in_re[0], in_im[0]);
        C b(in_re[1], in_im[1]);
        C q = a / b;
        out_re[3] = q.real();
        out_im[3] = q.imag();
    }

    // 4: 1 / 0 -> inf (real), check zero/inf no trap
    {
        C one(fp_traits<T>::from_compute(1.0f), fp_traits<T>::from_compute(0.0f));
        C zero(fp_traits<T>::from_compute(0.0f), fp_traits<T>::from_compute(0.0f));
        C q = one / zero;
        out_re[4] = q.real();
        out_im[4] = q.imag();
    }

    // 5: 0 / 0 -> NaN + i*NaN
    {
        C zero(fp_traits<T>::from_compute(0.0f), fp_traits<T>::from_compute(0.0f));
        C q = zero / zero;
        out_re[5] = q.real();
        out_im[5] = q.imag();
    }

    // 6: fma(1+2i, 3+4i, 5-6i) == (0 + 4i)
    {
        C a(fp_traits<T>::from_compute(1.0f), fp_traits<T>::from_compute(2.0f));
        C b(fp_traits<T>::from_compute(3.0f), fp_traits<T>::from_compute(4.0f));
        C c(fp_traits<T>::from_compute(5.0f), fp_traits<T>::from_compute(-6.0f));
        C f = cplx::fma(a, b, c);
        out_re[6] = f.real();
        out_im[6] = f.imag();
    }

    // 7: rcp(2 + 0i) == 0.5 + 0i
    {
        C two(fp_traits<T>::from_compute(2.0f), fp_traits<T>::from_compute(0.0f));
        C r = cplx::rcp(two);
        out_re[7] = r.real();
        out_im[7] = r.imag();
    }

    // 8: add / sub / unary minus + mixed scalar ops
    {
        C a(fp_traits<T>::from_compute(1.5f), fp_traits<T>::from_compute(-2.5f));
        C s = (a + fp_traits<T>::from_compute(2.0f)) - (-a);
        // s = (3.5 - 2.5i) - (-1.5 + 2.5i) = (5.0 - 5.0i)
        out_re[8] = s.real();
        out_im[8] = s.imag();
    }

    *bit_checks = 0x1ULL;
}

template <typename T>
typename cplx::detail::fp_traits<T>::compute_t to_c(T v) {
    return cplx::detail::fp_traits<T>::to_compute(v);
}

template <typename T>
T from_f64(double v) {
    return cplx::detail::fp_traits<T>::from_compute(static_cast<typename cplx::detail::fp_traits<T>::compute_t>(v));
}

template <typename T>
void run_arith_for_type(double scale_num, double scale_den, double exp_ratio_re) {
    using C = typename cplx::detail::fp_traits<T>::compute_t;
    constexpr int N_IN = 2;
    constexpr int N_OUT = 9;
    std::vector<T> h_in_re(N_IN), h_in_im(N_IN);
    h_in_re[0] = from_f64<T>(scale_num);
    h_in_im[0] = from_f64<T>(0.0);
    h_in_re[1] = from_f64<T>(scale_den);
    h_in_im[1] = from_f64<T>(0.0);

    cplx_test::DeviceBuffer<T> d_in_re(N_IN), d_in_im(N_IN), d_out_re(N_OUT), d_out_im(N_OUT);
    cplx_test::DeviceBuffer<unsigned long long> d_chk(1);
    d_in_re.upload(h_in_re.data(), N_IN);
    d_in_im.upload(h_in_im.data(), N_IN);

    k_arith_suite<T><<<1, 1>>>(d_in_re.data(), d_in_im.data(), d_out_re.data(), d_out_im.data(), d_chk.data());
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<T> h_re(N_OUT), h_im(N_OUT);
    d_out_re.download(h_re.data(), N_OUT);
    d_out_im.download(h_im.data(), N_OUT);

    // 0: (1+2i)*(3+4i) = -5 + 10i
    CHECK(to_c(h_re[0]) == doctest::Approx(-5.0));
    CHECK(to_c(h_im[0]) == doctest::Approx(10.0));

    // 1: (2-3i)^2 = -5 - 12i
    CHECK(to_c(h_re[1]) == doctest::Approx(-5.0));
    CHECK(to_c(h_im[1]) == doctest::Approx(-12.0));

    // 2: (3+4i)/(3+4i) = 1 + 0i
    CHECK(to_c(h_re[2]) == doctest::Approx(1.0));
    CHECK(std::abs(to_c(h_im[2])) < C(1e-3));

    // 3: scaled division
    CHECK(std::isfinite(to_c(h_re[3])));
    CHECK(to_c(h_re[3]) == doctest::Approx(exp_ratio_re).epsilon(0.01));

    // 4: 1 / 0 -> +inf
    CHECK(std::isinf(to_c(h_re[4])));
    CHECK(to_c(h_re[4]) > C(0));

    // 5: 0 / 0 -> NaN + NaN i
    CHECK(std::isnan(to_c(h_re[5])));
    CHECK(std::isnan(to_c(h_im[5])));

    // 6: fma(1+2i, 3+4i, 5-6i) = 0 + 4i
    CHECK(std::abs(to_c(h_re[6])) < C(1e-4));
    CHECK(to_c(h_im[6]) == doctest::Approx(4.0));

    // 7: rcp(2) = 0.5
    CHECK(to_c(h_re[7]) == doctest::Approx(0.5));
    CHECK(to_c(h_im[7]) == doctest::Approx(0.0));

    // 8: mixed ops = 5 - 5i
    CHECK(to_c(h_re[8]) == doctest::Approx(5.0));
    CHECK(to_c(h_im[8]) == doctest::Approx(-5.0));
}

__global__ void k_kahan_f32_double_check(float* out) {
    // Near-cancellation product: (1 + 2^-12)*(1 - 2^-12) + ...; check exact Kahan term preserves orthogonality
    cplx::complex<float> a(10000.0f, 1.0f);
    cplx::complex<float> b(1.0f, 10000.0f);
    // a * b = (10000*1 - 1*10000) + i*(10000^2 + 1^2) = 0 + 100000001i
    auto p = a * b;
    out[0] = p.real();
    out[1] = p.imag();

    // Baudin-Smith overflow guard in f32: (6.33604e-15 - 3.10939e38i) / (-5.591038e30 - 3.605198e27i)
    cplx::complex<float> num(6.33604192e-15f, -3.10939176e38f);
    cplx::complex<float> den(-5.59103832e30f, -3.60519831e27f);
    auto q = num / den;
    out[2] = q.real();
    out[3] = q.imag();

    // Extreme f32 scaling: 1e30 / 1e-30 -> +inf (finite only if representable; e.g. 1e30 / 1e10 = 1e20)
    // Wait: also check (1e25 + 1e25i) / (1e-10 + 1e-10i) = 1e35 (finite!)
    cplx::complex<float> n2(1e25f, 1e25f);
    cplx::complex<float> d2(1e-10f, 1e-10f);
    auto q2 = n2 / d2;
    out[4] = q2.real();
    out[5] = q2.imag();

    // And 1e30 / 1e-30 -> +inf (overflows f32 cleanly without NaN)
    cplx::complex<float> n3(1e30f, 0.0f);
    cplx::complex<float> d3(1e-30f, 0.0f);
    auto q3 = n3 / d3;
    out[6] = q3.real();
    out[7] = q3.imag();
}

__global__ void k_f64_extreme_scale(double* out) {
    cplx::complex<double> n3(1e30, 0.0);
    cplx::complex<double> d3(1e-30, 0.0);
    auto q3 = n3 / d3;
    out[0] = q3.real();
    out[1] = q3.imag();

    cplx::complex<double> n4(1e250, 1e250);
    cplx::complex<double> d4(1e-100, 1e-100);
    auto q4 = n4 / d4;
    out[2] = q4.real();
    out[3] = q4.imag();
}

__global__ void k_f16_rto_boundary(float* out) {
    const cplx::chalf h_a(__float2half_rn(-0.006313323974609375f), __float2half_rn(1170.0f));
    const cplx::chalf h_b(__float2half_rn(-0.2646484375f), __float2half_rn(56.0f));
    const cplx::chalf h_c(__float2half_rn(-0.00020372867584228516f), __float2half_rn(-1898.0f));
    const auto h_mul = h_a * h_b;
    const auto h_fma = cplx::fma(h_a, h_b, h_c);
    out[0] = __half2float(h_mul.real());
    out[1] = __half2float(h_mul.imag());
    out[2] = __half2float(h_fma.real());
    out[3] = __half2float(h_fma.imag());

    const cplx::cbf16 b_a(__float2bfloat16_rn(1.468796935342332e+38f), __float2bfloat16_rn(2.432487232286396e+38f));
    const cplx::cbf16 b_b(__float2bfloat16_rn(1.0f), __float2bfloat16_rn(2.0f));
    const cplx::cbf16 b_c(__float2bfloat16_rn(3.397913357845675e-39f), __float2bfloat16_rn(9.183549615799121e-40f));
    const auto b_fma = cplx::fma(b_a, b_b, b_c);
    out[4] = __bfloat162float(b_fma.real());
    out[5] = __bfloat162float(b_fma.imag());
}

}  // namespace

TEST_CASE("device arithmetic across all four dtypes") {
    run_arith_for_type<__half>(16.0, 0.5, 32.0);
    run_arith_for_type<__nv_bfloat16>(16.0, 0.5, 32.0);
    run_arith_for_type<float>(1e25, 1e-10, 1e35);
    run_arith_for_type<double>(1e30, 1e-30, 1e60);
}

TEST_CASE("Kahan FMA cancellation and Baudin-Smith scaling") {
    cplx_test::DeviceBuffer<float> d_f(8);
    k_kahan_f32_double_check<<<1, 1>>>(d_f.data());
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_f(8);
    d_f.download(h_f.data(), 8);

    CHECK(h_f[0] == 0.0f);
    CHECK(h_f[1] == doctest::Approx(100000001.0f));
    CHECK(std::isfinite(h_f[2]));
    CHECK(std::isfinite(h_f[3]));
    CHECK(h_f[2] == doctest::Approx(35860.76f).epsilon(1e-5));
    CHECK(h_f[3] == doctest::Approx(55613828.64f).epsilon(1e-5));
    CHECK(std::isfinite(h_f[4]));
    CHECK(h_f[4] == doctest::Approx(1e35f).epsilon(1e-5));
    CHECK(std::abs(h_f[5]) < 1e29f);
    CHECK(std::isinf(h_f[6]));
    CHECK(h_f[6] > 0.0f);
    CHECK(!std::isnan(h_f[7]));

    cplx_test::DeviceBuffer<double> d_d(4);
    k_f64_extreme_scale<<<1, 1>>>(d_d.data());
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> h_d(4);
    d_d.download(h_d.data(), 4);
    CHECK(h_d[0] == doctest::Approx(1e60));
    CHECK(h_d[1] == 0.0);
    CHECK(std::isinf(h_d[2]));
    CHECK(!std::isnan(h_d[3]));

    // (-inf - 1i) * (-inf - 1i) == (+inf + +inf*i) without Kahan Inf-Inf NaN poisoning
    const cplx::cfloat neg_inf_m1(-std::numeric_limits<float>::infinity(), -1.0f);
    const auto mul_inf = neg_inf_m1 * neg_inf_m1;
    CHECK(std::isinf(mul_inf.real()));
    CHECK(mul_inf.real() > 0.0f);
    CHECK(std::isinf(mul_inf.imag()));
    CHECK(mul_inf.imag() > 0.0f);

    // Exhaustive-caught finite fma & mul rescale cases where intermediate w1 overflows +inf
    const cplx::cfloat ma(-1.3249826982976336e+27f, 3145728.0f);
    const cplx::cfloat mb(-2.9409169406741264e+37f, 2.2430722428870455e+36f);
    const auto m_res = ma * mb;
    CHECK(std::isinf(m_res.real()));
    CHECK(m_res.real() > 0.0f);
    CHECK(std::isinf(m_res.imag()));
    CHECK(m_res.imag() < 0.0f);

    const auto fma_res = cplx::fma(
        cplx::cfloat(-2.0f, 2.0f),
        cplx::cfloat(-1.595073594941899e+38f, 1.754580954436089e+38f),
        cplx::cfloat(-2.1608477915813955e-26f, 0.0f));
    CHECK(std::isfinite(fma_res.real()));
    CHECK(fma_res.real() == doctest::Approx(-3.19014718e+37f).epsilon(1e-5));
    CHECK(std::isinf(fma_res.imag()));
    CHECK(fma_res.imag() < 0.0f);

    // Exhaustive-caught finite (a*b) whose real part overflows -inf + (+inf c.re) -> +inf (not NaN)
    const auto fma_inf_c = cplx::fma(
        cplx::cfloat(1.0f, -0.5f),
        cplx::cfloat(3.3762391092936863e+38f, 1.8775345440461937e+37f),
        cplx::cfloat(-std::numeric_limits<float>::infinity(), 0.0f));
    CHECK(std::isinf(fma_inf_c.real()));
    CHECK(fma_inf_c.real() < 0.0f);
    CHECK(fma_inf_c.imag() == doctest::Approx(-1.5003661e+38f).epsilon(1e-5));

    // Exhaustive-caught orthogonal extreme division: real part cancels identically to 0.0 (not +inf!)
    const auto div_orth = cplx::cfloat(1.1032592365014802e+38f, -1.2295358961010472e+38f) /
                          cplx::cfloat(-1.6989566789228374e-38f, -1.524469236222654e-38f);
    CHECK(div_orth.real() == 0.0f);
    CHECK(std::isinf(div_orth.imag()));
    CHECK(div_orth.imag() > 0.0f);

    // C99 Annex G.5.1: (Inf + NaN*i) / (0 + 0i) -> (+Inf + NaN*i), not (NaN + NaN*i)
    const cplx::cfloat inf_nan(std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN());
    const auto div_inf_nan_zero = inf_nan / cplx::cfloat(0.0f, 0.0f);
    CHECK(std::isinf(div_inf_nan_zero.real()));
    CHECK(div_inf_nan_zero.real() > 0.0f);
    CHECK(std::isnan(div_inf_nan_zero.imag()));

    // f16 double-rounding boundary: (-0.006313324 + 1170i) * (-0.2646484 + 56i) has exact real
    // part -65519.998329 (below the 65520.0 overflow tie), so single-rounded fp16 must stay finite (-65504).
    const cplx::chalf h_a(from_f64<__half>(-0.006313323974609375), from_f64<__half>(1170.0));
    const cplx::chalf h_b(from_f64<__half>(-0.2646484375), from_f64<__half>(56.0));
    const cplx::chalf h_c(from_f64<__half>(-0.00020372867584228516), from_f64<__half>(-1898.0));
    const auto h_mul = h_a * h_b;
    const auto h_fma = cplx::fma(h_a, h_b, h_c);
    CHECK(to_c(h_mul.real()) == -65504.0f);
    CHECK(to_c(h_fma.real()) == -65504.0f);

    cplx_test::DeviceBuffer<float> d_h(6);
    k_f16_rto_boundary<<<1, 1>>>(d_h.data());
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_half_out(6);
    d_h.download(h_half_out.data(), 6);
    CHECK(h_half_out[0] == -65504.0f);
    CHECK(h_half_out[2] == -65504.0f);
    CHECK(std::isfinite(h_half_out[4]));
    CHECK(h_half_out[4] < -3.38e+38f);
    CHECK(std::isinf(h_half_out[5]));
    CHECK(h_half_out[5] > 0.0f);
}
