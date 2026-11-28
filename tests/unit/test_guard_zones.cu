#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include <cplx/complex.hpp>
#include <cplx/ops.hpp>
#include <cplx/runtime.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr uint32_t kCanaryBits = 0xDEADBEEFu;
constexpr std::size_t kGuardElems = 64;

template <typename T>
struct guarded_buffer {
    std::size_t logical_n = 0;
    cplx::device_buffer<uint32_t> raw;

    explicit guarded_buffer(std::size_t n) : logical_n(n) {
        const std::size_t payload_words = (n * sizeof(T) + sizeof(uint32_t) - 1) / sizeof(uint32_t);
        const std::size_t total_words = kGuardElems + payload_words + kGuardElems;
        raw = cplx::device_buffer<uint32_t>(total_words);
        std::vector<uint32_t> init(total_words, kCanaryBits);
        raw.copy_from_host(init.data(), total_words);
    }

    T* data() noexcept {
        return reinterpret_cast<T*>(raw.data() + kGuardElems);
    }

    void verify_guards() const {
        const std::size_t payload_words = (logical_n * sizeof(T) + sizeof(uint32_t) - 1) / sizeof(uint32_t);
        const std::size_t total_words = kGuardElems + payload_words + kGuardElems;
        std::vector<uint32_t> host(total_words);
        raw.copy_to_host(host.data(), total_words);
        for (std::size_t i = 0; i < kGuardElems; ++i) {
            CHECK(host[i] == kCanaryBits);
        }
        for (std::size_t i = kGuardElems + payload_words; i < total_words; ++i) {
            CHECK(host[i] == kCanaryBits);
        }
    }

    std::vector<T> read_payload() const {
        std::vector<T> out(logical_n);
        if (logical_n > 0) {
            CPLX_CUDA_CHECK(cudaMemcpy(out.data(), raw.data() + kGuardElems, logical_n * sizeof(T), cudaMemcpyDeviceToHost));
        }
        return out;
    }
};

}  // namespace

TEST_CASE("guard-zone canary bounds checks on elementwise, norm, VSA, wave, and geometry kernels") {
    const std::vector<int64_t> sizes = {0, 1, 7, 17, 63, 257, 1021};
    const cplx::cfloat ma(1.0f, 0.2f), mb(0.1f, -0.1f), mc(0.05f, 0.05f), md(1.0f, 0.0f);
    cplx::device_buffer<cplx::cfloat> dma(1), dmb(1), dmc(1), dmd(1);
    dma.copy_from_host(&ma, 1);
    dmb.copy_from_host(&mb, 1);
    dmc.copy_from_host(&mc, 1);
    dmd.copy_from_host(&md, 1);

    for (int64_t n : sizes) {
        std::vector<cplx::cfloat> hx(n), hy(n);
        std::vector<float> hcos(n), hsin(n), hbias = {-0.2f}, halpha = {0.5f};
        for (int64_t i = 0; i < n; ++i) {
            hx[i] = cplx::cfloat(0.1f * static_cast<float>((i % 13) - 6), -0.15f * static_cast<float>((i % 11) - 5));
            hy[i] = cplx::cfloat(std::cos(0.17f * i), std::sin(0.17f * i));
            hcos[i] = std::cos(0.11f * i);
            hsin[i] = std::sin(0.11f * i);
        }

        cplx::device_buffer<cplx::cfloat> dx(std::max<int64_t>(n, 1)), dy(std::max<int64_t>(n, 1));
        cplx::device_buffer<float> dcos(std::max<int64_t>(n, 1)), dsin(std::max<int64_t>(n, 1)), dbias(1), dalpha(1);
        if (n > 0) {
            dx.copy_from_host(hx.data(), n);
            dy.copy_from_host(hy.data(), n);
            dcos.copy_from_host(hcos.data(), n);
            dsin.copy_from_host(hsin.data(), n);
        }
        dbias.copy_from_host(hbias.data(), 1);
        dalpha.copy_from_host(halpha.data(), 1);

        guarded_buffer<cplx::cfloat> gout(n);
        auto x_v = cplx::tensor_view<const cplx::cfloat>::contiguous_1d(dx.data(), n);
        auto y_v = cplx::tensor_view<const cplx::cfloat>::contiguous_1d(dy.data(), n);
        auto o_v = cplx::tensor_view<cplx::cfloat>::contiguous_1d(gout.data(), n);
        auto b_v = cplx::tensor_view<const float>::contiguous_1d(dbias.data(), 1);
        auto a_v = cplx::tensor_view<const float>::contiguous_1d(dalpha.data(), 1);
        auto c_v = cplx::tensor_view<const float>::contiguous_1d(dcos.data(), n);
        auto s_v = cplx::tensor_view<const float>::contiguous_1d(dsin.data(), n);

        cplx::ops::modrelu_fwd(x_v, b_v, o_v, 1e-6f);
        cplx::ops::cardioid_fwd(x_v, o_v, 1e-12f);
        cplx::ops::zrelu_fwd(x_v, o_v);
        cplx::ops::crelu_fwd(x_v, o_v);
        cplx::ops::rotary_fwd(x_v, c_v, s_v, o_v);
        cplx::ops::split_gelu_fwd(x_v, o_v);
        cplx::ops::mod_silu_fwd(x_v, o_v, 1e-12f);
        cplx::ops::mod_tanh_fwd(x_v, o_v);
        cplx::ops::mod_swiglu_fwd(x_v, y_v, o_v, 1e-12f);
        cplx::ops::cis(c_v, o_v, false, false);
        cplx::ops::fhrr_power(y_v, a_v, o_v);
        cplx::ops::mobius_eval(
            cplx::tensor_view<const cplx::cfloat>::contiguous_1d(dma.data(), 1),
            cplx::tensor_view<const cplx::cfloat>::contiguous_1d(dmb.data(), 1),
            cplx::tensor_view<const cplx::cfloat>::contiguous_1d(dmc.data(), 1),
            cplx::tensor_view<const cplx::cfloat>::contiguous_1d(dmd.data(), 1),
            x_v, o_v);
        CPLX_CUDA_CHECK(cudaDeviceSynchronize());
        gout.verify_guards();

        if (n > 0) {
            guarded_buffer<cplx::cfloat> gnorm(n);
            auto x2d = cplx::tensor_view<const cplx::cfloat>::contiguous_2d(dx.data(), 1, n);
            auto o2d = cplx::tensor_view<cplx::cfloat>::contiguous_2d(gnorm.data(), 1, n);
            cplx::ops::layernorm_fwd<cplx::cfloat>(x2d, nullptr, nullptr, o2d, nullptr, nullptr, 1e-5f);
            cplx::ops::rmsnorm_fwd<cplx::cfloat>(x2d, nullptr, o2d, nullptr, 1e-5f);
            CPLX_CUDA_CHECK(cudaDeviceSynchronize());
            gnorm.verify_guards();

            const int64_t B = 2, K = 5;
            cplx::device_buffer<cplx::cfloat> dstack(B * K * n);
            std::vector<cplx::cfloat> hstack(B * K * n, cplx::cfloat(0.8f, 0.6f));
            dstack.copy_from_host(hstack.data(), hstack.size());
            guarded_buffer<cplx::cfloat> gmb(B * n);
            cplx::ops::fhrr_multibind(
                cplx::tensor_view<const cplx::cfloat>::contiguous_3d(dstack.data(), B, K, n),
                cplx::tensor_view<cplx::cfloat>::contiguous_2d(gmb.data(), B, n));
            cplx::ops::fhrr_bundle_norm(
                cplx::tensor_view<const cplx::cfloat>::contiguous_3d(dstack.data(), B, K, n),
                cplx::tensor_view<cplx::cfloat>::contiguous_2d(gmb.data(), B, n));
            CPLX_CUDA_CHECK(cudaDeviceSynchronize());
            gmb.verify_guards();
        }
    }
}

TEST_CASE("multi-stream concurrent execution produces deterministic, isolated results") {
    constexpr int kStreams = 4;
    constexpr int64_t N = 4099;  // prime length
    std::vector<cplx::cuda_stream> streams;
    streams.reserve(kStreams);
    for (int s = 0; s < kStreams; ++s) {
        streams.emplace_back(cudaStreamNonBlocking);
    }

    std::vector<cplx::device_buffer<cplx::cfloat>> dx(kStreams);
    std::vector<cplx::device_buffer<float>> dcos(kStreams), dsin(kStreams);
    std::vector<guarded_buffer<cplx::cfloat>> gout;
    gout.reserve(kStreams);
    std::vector<std::vector<cplx::cfloat>> hx(kStreams);
    std::vector<std::vector<float>> hc(kStreams), hs(kStreams);

    for (int s = 0; s < kStreams; ++s) {
        hx[s].resize(N);
        hc[s].resize(N);
        hs[s].resize(N);
        for (int64_t i = 0; i < N; ++i) {
            const float phase = 0.013f * static_cast<float>(i + s * 101);
            hx[s][i] = cplx::cfloat(std::cos(phase), std::sin(phase));
            hc[s][i] = std::cos(2.0f * phase);
            hs[s][i] = std::sin(2.0f * phase);
        }
        dx[s] = cplx::device_buffer<cplx::cfloat>(N);
        dcos[s] = cplx::device_buffer<float>(N);
        dsin[s] = cplx::device_buffer<float>(N);
        gout.emplace_back(N);
        dx[s].copy_from_host(hx[s].data(), N, streams[s].get());
        dcos[s].copy_from_host(hc[s].data(), N, streams[s].get());
        dsin[s].copy_from_host(hs[s].data(), N, streams[s].get());
    }

    for (int s = 0; s < kStreams; ++s) {
        auto xv = cplx::tensor_view<const cplx::cfloat>::contiguous_1d(dx[s].data(), N);
        auto cv = cplx::tensor_view<const float>::contiguous_1d(dcos[s].data(), N);
        auto sv = cplx::tensor_view<const float>::contiguous_1d(dsin[s].data(), N);
        auto ov = cplx::tensor_view<cplx::cfloat>::contiguous_1d(gout[s].data(), N);
        cplx::ops::rotary_fwd(xv, cv, sv, ov, streams[s].get());
    }

    for (int s = 0; s < kStreams; ++s) {
        streams[s].synchronize();
        gout[s].verify_guards();
        auto got = gout[s].read_payload();
        for (int64_t i = 0; i < N; ++i) {
            const float ref_re = hx[s][i].re * hc[s][i] - hx[s][i].im * hs[s][i];
            const float ref_im = hx[s][i].re * hs[s][i] + hx[s][i].im * hc[s][i];
            CHECK(got[i].re == doctest::Approx(ref_re).epsilon(1e-5f));
            CHECK(got[i].im == doctest::Approx(ref_im).epsilon(1e-5f));
        }
    }
}
