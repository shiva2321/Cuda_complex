#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include <cplx/complex.hpp>
#include <cplx/linalg.hpp>
#include <cplx/runtime.hpp>
#include <cmath>
#include <cstdlib>
#include <vector>

TEST_CASE("cufft_api aliasing guards reject overlapping buffers even without loaded DLL") {
    cplx::linalg::cufft_api dummy{};
    int a[8]{}, b[8]{};
    CHECK_THROWS_AS(
        dummy.exec_checked(0, a, b, a, cplx::linalg::cufft_api::CUFFT_FORWARD),
        std::invalid_argument);
    CHECK_THROWS_AS(
        dummy.exec_checked(0, a, b, b, cplx::linalg::cufft_api::CUFFT_FORWARD),
        std::invalid_argument);
    CHECK_THROWS_AS(
        dummy.exec_checked_bytes(0, a, sizeof(a), b, sizeof(b), a + 2, 16, cplx::linalg::cufft_api::CUFFT_FORWARD),
        std::invalid_argument);
}

TEST_CASE("cublas_api dynamic loader executes real complex GEMM") {
    auto cublas = cplx::linalg::cublas_api::try_load();
    if (!cublas.available()) {
        if (std::getenv("CPLX_REQUIRE_LINALG") != nullptr) {
            FAIL("CPLX_REQUIRE_LINALG is set but cublas shared library was not found");
        }
        MESSAGE("cublas shared library not found on PATH/CUDA_PATH; skipping runtime GEMM check");
        return;
    }

    cplx::cuda_stream stream(cudaStreamNonBlocking);
    cplx::linalg::cublas_api::handle_t handle = nullptr;
    REQUIRE(cublas.create(&handle) == 0);
    REQUIRE(cublas.set_stream(handle, stream.get()) == 0);

    // Column-major 2x2 complex GEMM: C = A * B
    const int M = 2, N = 2, K = 2;
    std::vector<cplx::cfloat> hA = {
        {1.0f, 2.0f}, {3.0f, -1.0f},   // col 0
        {-2.0f, 0.5f}, {0.5f, 1.5f}    // col 1
    };
    std::vector<cplx::cfloat> hB = {
        {0.5f, -0.5f}, {2.0f, 1.0f},   // col 0
        {-1.0f, 3.0f}, {1.5f, -2.0f}   // col 1
    };
    std::vector<cplx::cfloat> hC(M * N, {0.0f, 0.0f});

    cplx::device_buffer<cplx::cfloat> dA(M * K), dB(K * N), dC(M * N);
    dA.copy_from_host(hA.data(), hA.size(), stream.get());
    dB.copy_from_host(hB.data(), hB.size(), stream.get());
    dC.copy_from_host(hC.data(), hC.size(), stream.get());

    const cplx::cfloat alpha(1.0f, 0.0f);
    const cplx::cfloat beta(0.0f, 0.0f);
    const auto st = cublas.gemm_ex(
        handle,
        cplx::linalg::cublas_api::CUBLAS_OP_N,
        cplx::linalg::cublas_api::CUBLAS_OP_N,
        M, N, K,
        &alpha,
        dA.data(), cplx::linalg::cublas_api::CUDA_C_32F, M,
        dB.data(), cplx::linalg::cublas_api::CUDA_C_32F, K,
        &beta,
        dC.data(), cplx::linalg::cublas_api::CUDA_C_32F, M,
        cplx::linalg::cublas_api::CUBLAS_COMPUTE_32F,
        cplx::linalg::cublas_api::CUBLAS_GEMM_DEFAULT);
    CHECK(st == 0);
    dC.copy_to_host(hC.data(), hC.size(), stream.get());
    stream.synchronize();
    CHECK(cublas.destroy(handle) == 0);

    for (int col = 0; col < N; ++col) {
        for (int row = 0; row < M; ++row) {
            cplx::cfloat acc(0.0f, 0.0f);
            for (int k = 0; k < K; ++k) {
                const auto a = hA[k * M + row];
                const auto b = hB[col * K + k];
                acc.re += a.re * b.re - a.im * b.im;
                acc.im += a.re * b.im + a.im * b.re;
            }
            const auto got = hC[col * M + row];
            CHECK(got.re == doctest::Approx(acc.re).epsilon(1e-5f));
            CHECK(got.im == doctest::Approx(acc.im).epsilon(1e-5f));
        }
    }
}

TEST_CASE("cufft_api dynamic loader executes 1D C2C roundtrip and rejects aliasing work_area") {
    auto cufft = cplx::linalg::cufft_api::try_load();
    if (!cufft.available()) {
        if (std::getenv("CPLX_REQUIRE_LINALG") != nullptr) {
            FAIL("CPLX_REQUIRE_LINALG is set but cufft shared library was not found");
        }
        MESSAGE("cufft shared library not found on PATH/CUDA_PATH; skipping runtime FFT check");
        return;
    }

    const int N = 64;
    cplx::cuda_stream stream(cudaStreamNonBlocking);
    cplx::linalg::cufft_api::handle_t plan = 0;
    REQUIRE(cufft.plan1d(&plan, N, cplx::linalg::cufft_api::CUFFT_C2C, 1) == 0);
    REQUIRE(cufft.set_stream(plan, stream.get()) == 0);

    std::vector<cplx::cfloat> h_in(N), h_freq(N), h_back(N);
    for (int i = 0; i < N; ++i) {
        h_in[i] = cplx::cfloat(std::cos(0.25f * i), std::sin(0.37f * i));
    }

    cplx::device_buffer<cplx::cfloat> d_in(N), d_freq(N), d_back(N);
    d_in.copy_from_host(h_in.data(), N, stream.get());

    CHECK_THROWS_AS(
        cufft.exec_checked(plan, d_in.data(), d_freq.data(), d_in.data(), cplx::linalg::cufft_api::CUFFT_FORWARD),
        std::invalid_argument);
    CHECK_THROWS_AS(
        cufft.exec_checked(plan, d_in.data(), d_freq.data(), d_freq.data(), cplx::linalg::cufft_api::CUFFT_FORWARD),
        std::invalid_argument);
    CHECK_THROWS_AS(
        cufft.exec_checked_bytes(
            plan,
            d_in.data(), N * sizeof(cplx::cfloat),
            d_freq.data(), N * sizeof(cplx::cfloat),
            d_in.data() + 4, 8 * sizeof(cplx::cfloat),
            cplx::linalg::cufft_api::CUFFT_FORWARD),
        std::invalid_argument);

    REQUIRE(cufft.exec_checked(plan, d_in.data(), d_freq.data(), nullptr, cplx::linalg::cufft_api::CUFFT_FORWARD) == 0);
    REQUIRE(cufft.exec_checked(plan, d_freq.data(), d_back.data(), nullptr, cplx::linalg::cufft_api::CUFFT_INVERSE) == 0);

    d_freq.copy_to_host(h_freq.data(), N, stream.get());
    d_back.copy_to_host(h_back.data(), N, stream.get());
    stream.synchronize();
    CHECK(cufft.destroy(plan) == 0);

    double sum_re = 0.0, sum_im = 0.0;
    for (int i = 0; i < N; ++i) {
        sum_re += h_in[i].re;
        sum_im += h_in[i].im;
    }
    CHECK(h_freq[0].re == doctest::Approx(static_cast<float>(sum_re)).epsilon(1e-3f));
    CHECK(h_freq[0].im == doctest::Approx(static_cast<float>(sum_im)).epsilon(1e-3f));

    for (int i = 0; i < N; ++i) {
        CHECK(h_back[i].re / static_cast<float>(N) == doctest::Approx(h_in[i].re).epsilon(1e-4f));
        CHECK(h_back[i].im / static_cast<float>(N) == doctest::Approx(h_in[i].im).epsilon(1e-4f));
    }
}
