#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "cuda_check.hpp"

#include <cplx/complex.hpp>
#include <cmath>
#include <limits>
#include <vector>

namespace {

template <typename T>
__global__ void k_parts_suite(T* out_scalars, cplx::complex<T>* out_cplx, int* out_flags) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    using C = cplx::complex<T>;
    using F = cplx::detail::fp_traits<T>;
    using M = cplx::detail::math<typename F::compute_t>;

    // 0: abs(3 + 4i) == 5, norm == 25, arg(1 + 1i) == pi/4
    {
        C z(F::from_compute(3.0f), F::from_compute(4.0f));
        out_scalars[0] = cplx::abs(z);
        out_scalars[1] = cplx::norm(z);
        C u(F::from_compute(1.0f), F::from_compute(1.0f));
        out_scalars[2] = cplx::arg(u);
    }

    // 1: abs(+inf + nan*i) == +inf, norm(-inf + nan*i) == +inf
    {
        T inf = F::from_compute(M::infinity());
        T qnan = F::from_compute(M::quiet_nan());
        out_scalars[3] = cplx::abs(C(inf, qnan));
        out_scalars[4] = cplx::norm(C(F::from_compute(-M::infinity()), qnan));
    }

    // 2: proj(3 + inf*i) == (+inf + 0i), proj(3 - inf*i) == (+inf - 0i)
    {
        T three = F::from_compute(3.0f);
        T pinf = F::from_compute(M::infinity());
        T ninf = F::from_compute(-M::infinity());
        out_cplx[0] = cplx::proj(C(three, pinf));
        out_cplx[1] = cplx::proj(C(three, ninf));
    }

    // 3: polar(-2.0, 0.0) == -2 + 0i (negative rho supported cleanly), cis(0) == 1 + 0i
    {
        out_cplx[2] = cplx::polar(F::from_compute(-2.0f), F::from_compute(0.0f));
        out_cplx[3] = cplx::cis(F::from_compute(0.0f));
    }

    // 4: sgn(3 + 4i) == (0.6 + 0.8i), sgn(-0 - 0i) preserves signbits
    {
        out_cplx[4] = cplx::sgn(C(F::from_compute(3.0f), F::from_compute(4.0f)));
        out_cplx[5] = cplx::sgn(C(F::from_compute(-0.0f), F::from_compute(-0.0f)));
    }

    // 5: classification + comparisons
    {
        C fin(F::from_compute(1.0f), F::from_compute(-2.0f));
        C sub_like(F::from_compute(1e-40f), F::from_compute(0.0f));
        C inf_nan(F::from_compute(M::infinity()), F::from_compute(M::quiet_nan()));
        C pure_nan(F::from_compute(M::quiet_nan()), F::from_compute(1.0f));
        C zero_pos(F::from_compute(0.0f), F::from_compute(0.0f));
        C zero_neg(F::from_compute(-0.0f), F::from_compute(-0.0f));

        out_flags[0] = cplx::isfinite(fin) ? 1 : 0;
        out_flags[1] = cplx::isinf(inf_nan) ? 1 : 0;
        out_flags[2] = cplx::isnan(inf_nan) ? 1 : 0;  // Annex G inf takes precedence over NaN
        out_flags[3] = cplx::isnan(pure_nan) ? 1 : 0;
        out_flags[4] = (zero_pos == zero_neg) ? 1 : 0;
        out_flags[5] = (fin != sub_like) ? 1 : 0;
        out_flags[6] = cplx::isnormal(fin) ? 1 : 0;
        out_flags[7] = cplx::isnormal(zero_pos) ? 1 : 0;
        out_flags[8] = (C(F::from_compute(2.0f), F::from_compute(0.0f)) == F::from_compute(2.0f)) ? 1 : 0;
    }
}

__global__ void k_parts_extreme(float* out_f, double* out_d) {
    // abs(3e38 + 4e38i) should overflow -> +inf, while abs(1.5e38 + 2e38i) = 2.5e38 (NO intermediate overflow!)
    out_f[0] = cplx::abs(cplx::cfloat(1.5e38f, 2.0e38f));
    out_f[1] = cplx::abs(cplx::cfloat(1.5e-42f, 2.0e-42f));
    // sgn near overflow: sgn(1e38 + 1e38i) == (1/sqrt(2), 1/sqrt(2)) without NaN/0
    auto sf = cplx::sgn(cplx::cfloat(1e38f, 1e38f));
    out_f[2] = sf.real();
    out_f[3] = sf.imag();
    // f16/f32/f64 norm subnormal tiny guard: (2^-75 + 2^-75i) -> norm = 2^-149 = FLT_TRUE_MIN
    out_f[4] = cplx::norm(cplx::cfloat(std::ldexp(1.0f, -75), std::ldexp(1.0f, -75)));

    out_d[0] = cplx::abs(cplx::cdouble(1.5e307, 2.0e307));
    auto sd = cplx::sgn(cplx::cdouble(1e308, 1e308));
    out_d[1] = sd.real();
    out_d[2] = sd.imag();
    out_d[3] = cplx::norm(cplx::cdouble(std::ldexp(1.0, -537), 0.0));
}

template <typename T>
typename cplx::detail::fp_traits<T>::compute_t to_c(T v) {
    return cplx::detail::fp_traits<T>::to_compute(v);
}

template <typename T>
void check_parts_type() {
    using C = cplx::complex<T>;
    cplx_test::DeviceBuffer<T> d_sc(5);
    cplx_test::DeviceBuffer<C> d_cp(6);
    cplx_test::DeviceBuffer<int> d_fl(9);

    k_parts_suite<T><<<1, 1>>>(d_sc.data(), d_cp.data(), d_fl.data());
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<T> sc(5);
    std::vector<C> cp(6);
    std::vector<int> fl(9);
    d_sc.download(sc.data(), 5);
    d_cp.download(cp.data(), 6);
    d_fl.download(fl.data(), 9);

    CHECK(to_c(sc[0]) == doctest::Approx(5.0));
    CHECK(to_c(sc[1]) == doctest::Approx(25.0));
    CHECK(to_c(sc[2]) == doctest::Approx(0.78539816).epsilon(0.01));
    CHECK(std::isinf(to_c(sc[3])));
    CHECK(to_c(sc[3]) > 0);
    CHECK(std::isinf(to_c(sc[4])));
    CHECK(to_c(sc[4]) > 0);

    CHECK(std::isinf(to_c(cp[0].real())));
    CHECK(to_c(cp[0].imag()) == 0.0);
    CHECK(!std::signbit(to_c(cp[0].imag())));
    CHECK(std::isinf(to_c(cp[1].real())));
    CHECK(to_c(cp[1].imag()) == 0.0);
    CHECK(std::signbit(to_c(cp[1].imag())));

    CHECK(to_c(cp[2].real()) == doctest::Approx(-2.0));
    CHECK(to_c(cp[2].imag()) == doctest::Approx(0.0));
    CHECK(to_c(cp[3].real()) == doctest::Approx(1.0));
    CHECK(to_c(cp[3].imag()) == doctest::Approx(0.0));

    CHECK(to_c(cp[4].real()) == doctest::Approx(0.6).epsilon(0.01));
    CHECK(to_c(cp[4].imag()) == doctest::Approx(0.8).epsilon(0.01));
    CHECK(to_c(cp[5].real()) == 0.0);
    CHECK(std::signbit(to_c(cp[5].real())));
    CHECK(to_c(cp[5].imag()) == 0.0);
    CHECK(std::signbit(to_c(cp[5].imag())));

    CHECK(fl[0] == 1);
    CHECK(fl[1] == 1);
    CHECK(fl[2] == 0);
    CHECK(fl[3] == 1);
    CHECK(fl[4] == 1);
    CHECK(fl[5] == 1);
    CHECK(fl[6] == 1);
    CHECK(fl[7] == 0);
    CHECK(fl[8] == 1);
}

}  // namespace

TEST_CASE("parts, norms, and classification across all four dtypes") {
    check_parts_type<__half>();
    check_parts_type<__nv_bfloat16>();
    check_parts_type<float>();
    check_parts_type<double>();
}

TEST_CASE("extreme scaling for abs, sgn, norm") {
    cplx_test::DeviceBuffer<float> df(5);
    cplx_test::DeviceBuffer<double> dd(4);
    k_parts_extreme<<<1, 1>>>(df.data(), dd.data());
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hf(5);
    std::vector<double> hd(4);
    df.download(hf.data(), 5);
    dd.download(hd.data(), 4);

    CHECK(hf[0] == doctest::Approx(2.5e38f));
    CHECK(hf[1] == doctest::Approx(2.5e-42f));
    CHECK(hf[2] == doctest::Approx(0.70710678f));
    CHECK(hf[3] == doctest::Approx(0.70710678f));
    CHECK(hf[4] == std::numeric_limits<float>::denorm_min());

    CHECK(hd[0] == doctest::Approx(2.5e307));
    CHECK(hd[1] == doctest::Approx(0.7071067811865476));
    CHECK(hd[2] == doctest::Approx(0.7071067811865476));
    CHECK(hd[3] == std::numeric_limits<double>::denorm_min());
}
