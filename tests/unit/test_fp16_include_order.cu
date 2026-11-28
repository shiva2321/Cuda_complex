#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

// Include cuda_fp16.h BEFORE cplx/complex.hpp in one helper namespace test,
// and verify conversions work identically.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cplx/complex.hpp>

#include "cuda_check.hpp"

__global__ void fp16_order_kernel(float* out) {
    cplx::cfloat z{1.5f, -2.25f};
    cplx::chalf h = cplx::complex_cast<__half>(z);
    cplx::cfloat back = h;
    out[0] = back.re;
    out[1] = back.im;
}

TEST_CASE("cuda_fp16.h included before cplx/complex.hpp") {
    cplx_test::DeviceBuffer<float> buf(2);
    fp16_order_kernel<<<1, 1>>>(buf.data());
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    float host[2]{};
    buf.download(host, 2);
    CHECK(host[0] == 1.5f);
    CHECK(host[1] == -2.25f);
}
