#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "cuda_check.hpp"

#include <cplx/complex.hpp>
#include <cplx/fast.hpp>
#include <cmath>
#include <complex>
#include <vector>

namespace {

__global__ void k_fast_ops(cplx::cfloat* out, float* out_abs) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    cplx::cfloat a(1.5f, -0.75f);
    cplx::cfloat b(2.0f, 0.5f);
    cplx::cfloat z(0.4f, -0.3f);
    out[0] = cplx::fast::div(a, b);
    out[1] = cplx::fast::rcp(a);
    *out_abs = cplx::fast::abs(a);
    out[2] = cplx::fast::exp(z);
    out[3] = cplx::fast::log(a);
    out[4] = cplx::fast::log10(a);
    out[5] = cplx::fast::log1p(z);
    out[6] = cplx::fast::pow(a, b);
    out[7] = cplx::fast::pow(a, 2.5f);
    out[8] = cplx::fast::pow(2.0f, b);
    out[9] = cplx::fast::sin(z);
    out[10] = cplx::fast::cos(z);
    out[11] = cplx::fast::tan(z);
    out[12] = cplx::fast::sinh(z);
    out[13] = cplx::fast::cosh(z);
    out[14] = cplx::fast::tanh(z);
    out[15] = cplx::fast::asin(z);
    out[16] = cplx::fast::acos(z);
    out[17] = cplx::fast::atan(z);
    out[18] = cplx::fast::asinh(z);
    out[19] = cplx::fast::acosh(a);
    out[20] = cplx::fast::atanh(z);
}

}  // namespace

TEST_CASE("cplx::fast functions match standard values on well-conditioned inputs") {
    constexpr size_t N = 21;
    cplx_test::DeviceBuffer<cplx::cfloat> d_out(N);
    cplx_test::DeviceBuffer<float> d_abs(1);
    k_fast_ops<<<1, 1>>>(d_out.data(), d_abs.data());
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<cplx::cfloat> h(N);
    d_out.download(h.data(), N);
    float h_abs = 0.0f;
    d_abs.download(&h_abs, 1);

    std::complex<double> a(1.5, -0.75), b(2.0, 0.5), z(0.4, -0.3);
    std::complex<double> refs[N] = {
        a / b,
        1.0 / a,
        std::exp(z),
        std::log(a),
        std::log10(a),
        std::log(1.0 + z),
        std::pow(a, b),
        std::pow(a, 2.5),
        std::pow(2.0, b),
        std::sin(z),
        std::cos(z),
        std::tan(z),
        std::sinh(z),
        std::cosh(z),
        std::tanh(z),
        std::asin(z),
        std::acos(z),
        std::atan(z),
        std::asinh(z),
        std::acosh(a),
        std::atanh(z),
    };

    CHECK(h_abs == doctest::Approx(std::abs(a)).epsilon(1e-5));
    for (size_t i = 0; i < N; ++i) {
        CHECK(h[i].real() == doctest::Approx(refs[i].real()).epsilon(1e-5));
        CHECK(h[i].imag() == doctest::Approx(refs[i].imag()).epsilon(1e-5));
    }
}
