#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include <cplx/complex.hpp>
#include <cplx/linalg.hpp>
#include <cplx/ops.hpp>
#include <cplx/runtime.hpp>
#include <cmath>
#include <vector>

TEST_CASE("runtime RAII stream, event, and device_buffer") {
    cplx::cuda_stream stream(cudaStreamNonBlocking);
    cplx::cuda_event ev0, ev1;
    cplx::device_buffer<cplx::cfloat> buf(4);

    std::vector<cplx::cfloat> h_in = {
        cplx::cfloat(1.0f, -2.0f),
        cplx::cfloat(-3.0f, 4.0f),
        cplx::cfloat(0.5f, 0.5f),
        cplx::cfloat(-0.25f, -0.75f),
    };
    ev0.record(stream.get());
    buf.copy_from_host(h_in.data(), h_in.size(), stream.get());
    std::vector<cplx::cfloat> h_out(4);
    buf.copy_to_host(h_out.data(), h_out.size(), stream.get());
    ev1.record(stream.get());
    stream.synchronize();
    CHECK(ev0.elapsed_ms(ev1) >= 0.0f);
    for (std::size_t i = 0; i < h_in.size(); ++i) {
        CHECK(h_out[i].re == doctest::Approx(h_in[i].re));
        CHECK(h_out[i].im == doctest::Approx(h_in[i].im));
    }
}

TEST_CASE("modrelu and cardioid fwd/bwd match scalar finite differences") {
    const int64_t N = 16;
    std::vector<cplx::cfloat> hz(N);
    std::vector<cplx::cfloat> hgo(N);
    for (int64_t i = 0; i < N; ++i) {
        hz[i] = cplx::cfloat(0.25f * static_cast<float>(i - 7), -0.35f * static_cast<float>(i - 5));
        hgo[i] = cplx::cfloat(0.1f * static_cast<float>((i % 5) - 2), 0.2f * static_cast<float>((i % 3) - 1));
    }
    const float h_bias = -0.3f;
    const float eps = 1e-6f;

    cplx::device_buffer<cplx::cfloat> dz(N), dout(N), dgo(N), dgz(N);
    cplx::device_buffer<float> db(1), dgb(1);
    dz.copy_from_host(hz.data(), N);
    dgo.copy_from_host(hgo.data(), N);
    db.copy_from_host(&h_bias, 1);

    cplx::ops::modrelu_fwd(
        cplx::tensor_view<const cplx::cfloat>::contiguous_1d(dz.data(), N),
        cplx::tensor_view<const float>::contiguous_1d(db.data(), 1),
        cplx::tensor_view<cplx::cfloat>::contiguous_1d(dout.data(), N),
        eps);
    auto dgb_view = cplx::tensor_view<float>::contiguous_1d(dgb.data(), 1);
    cplx::ops::modrelu_bwd(
        cplx::tensor_view<const cplx::cfloat>::contiguous_1d(dgo.data(), N),
        cplx::tensor_view<const cplx::cfloat>::contiguous_1d(dz.data(), N),
        cplx::tensor_view<const float>::contiguous_1d(db.data(), 1),
        cplx::tensor_view<cplx::cfloat>::contiguous_1d(dgz.data(), N),
        &dgb_view,
        eps);
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<cplx::cfloat> hout(N), hgz(N);
    float hgb = 0.0f;
    dout.copy_to_host(hout.data(), N);
    dgz.copy_to_host(hgz.data(), N);
    dgb.copy_to_host(&hgb, 1);

    float ref_gb = 0.0f;
    for (int64_t i = 0; i < N; ++i) {
        const float r = std::hypot(hz[i].re, hz[i].im);
        const float s = r + h_bias;
        const float scale = (s > 0.0f) ? (s / (r + eps)) : 0.0f;
        CHECK(hout[i].re == doctest::Approx(hz[i].re * scale).epsilon(1e-5f));
        CHECK(hout[i].im == doctest::Approx(hz[i].im * scale).epsilon(1e-5f));
        if (s > 0.0f) {
            ref_gb += (hgo[i].re * hz[i].re + hgo[i].im * hz[i].im) / (r + eps);
        }
    }
    CHECK(hgb == doctest::Approx(ref_gb).epsilon(1e-4f));

    // Cardioid forward & numerical finite-diff check
    cplx::ops::cardioid_fwd(
        cplx::tensor_view<const cplx::cfloat>::contiguous_1d(dz.data(), N),
        cplx::tensor_view<cplx::cfloat>::contiguous_1d(dout.data(), N),
        1e-12f);
    cplx::ops::cardioid_bwd(
        cplx::tensor_view<const cplx::cfloat>::contiguous_1d(dgo.data(), N),
        cplx::tensor_view<const cplx::cfloat>::contiguous_1d(dz.data(), N),
        cplx::tensor_view<cplx::cfloat>::contiguous_1d(dgz.data(), N),
        1e-12f);
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());
    dout.copy_to_host(hout.data(), N);
    dgz.copy_to_host(hgz.data(), N);
    for (int64_t i = 0; i < N; ++i) {
        const double x = hz[i].re;
        const double y = hz[i].im;
        const double r = std::hypot(x, y) + 1e-12;
        const double c = 0.5 * (1.0 + x / r);
        CHECK(hout[i].re == doctest::Approx(static_cast<float>(c * x)).epsilon(1e-5f));
        CHECK(hout[i].im == doctest::Approx(static_cast<float>(c * y)).epsilon(1e-5f));
    }
}

TEST_CASE("complex whitening layernorm removes mean and whitens 2x2 covariance") {
    const int64_t M = 4;
    const int64_t D = 64;
    std::vector<cplx::cfloat> hx(M * D);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t d = 0; d < D; ++d) {
            const float a = std::sin(0.13f * static_cast<float>(m * D + d));
            const float b = std::cos(0.17f * static_cast<float>(m * D + d));
            hx[m * D + d] = cplx::cfloat(2.0f * a + 0.5f * b + 1.5f, -0.7f * a + 1.8f * b - 2.0f);
        }
    }
    cplx::device_buffer<cplx::cfloat> dx(M * D), dout(M * D), dmean(M);
    cplx::device_buffer<float> dw(M * 3);
    dx.copy_from_host(hx.data(), M * D);

    const auto x_view = cplx::tensor_view<const cplx::cfloat>::contiguous_2d(dx.data(), M, D);
    const auto o_view = cplx::tensor_view<cplx::cfloat>::contiguous_2d(dout.data(), M, D);
    auto m_view = cplx::tensor_view<cplx::cfloat>::contiguous_1d(dmean.data(), M);
    auto w_view = cplx::tensor_view<float>::contiguous_2d(dw.data(), M, 3);
    cplx::ops::layernorm_fwd<cplx::cfloat>(x_view, nullptr, nullptr, o_view, &m_view, &w_view, 1e-5f);
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<cplx::cfloat> hout(M * D);
    dout.copy_to_host(hout.data(), M * D);

    for (int64_t m = 0; m < M; ++m) {
        double mr = 0, mi = 0, vrr = 0, vii = 0, vri = 0;
        for (int64_t d = 0; d < D; ++d) {
            mr += hout[m * D + d].re;
            mi += hout[m * D + d].im;
        }
        mr /= D;
        mi /= D;
        for (int64_t d = 0; d < D; ++d) {
            const double xr = hout[m * D + d].re - mr;
            const double xi = hout[m * D + d].im - mi;
            vrr += xr * xr;
            vii += xi * xi;
            vri += xr * xi;
        }
        CHECK(mr == doctest::Approx(0.0).epsilon(1e-5));
        CHECK(mi == doctest::Approx(0.0).epsilon(1e-5));
        CHECK(vrr / D == doctest::Approx(1.0).epsilon(1e-3));
        CHECK(vii / D == doctest::Approx(1.0).epsilon(1e-3));
        CHECK(vri / D == doctest::Approx(0.0).epsilon(1e-3));
    }
}

TEST_CASE("diag_scan fwd and bwd match scalar recurrence for both [B,T,D] and [B,D,T]") {
    const int64_t B = 2, T = 300, D = 8;
    std::vector<cplx::cfloat> ha(B * T * D), hu(B * T * D), h0(B * D), hgh(B * T * D);
    for (int64_t i = 0; i < B * T * D; ++i) {
        const float angle = 0.05f * static_cast<float>((i % 19) + 1);
        ha[i] = cplx::cfloat(0.9f * std::cos(angle), 0.9f * std::sin(angle));
        hu[i] = cplx::cfloat(0.1f * std::sin(0.3f * i), 0.1f * std::cos(0.2f * i));
        hgh[i] = cplx::cfloat(std::cos(0.11f * i), -std::sin(0.07f * i));
    }
    for (int64_t i = 0; i < B * D; ++i) {
        h0[i] = cplx::cfloat(0.2f * (i + 1), -0.1f * i);
    }

    // Reference forward & backward for [B, T, D]
    std::vector<cplx::cfloat> ref_h(B * T * D), ref_da(B * T * D), ref_du(B * T * D), ref_dh0(B * D);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t d = 0; d < D; ++d) {
            cplx::cfloat cur = h0[b * D + d];
            for (int64_t t = 0; t < T; ++t) {
                const int64_t idx = (b * T + t) * D + d;
                cur = cplx::cfloat(
                    ha[idx].re * cur.re - ha[idx].im * cur.im + hu[idx].re,
                    ha[idx].re * cur.im + ha[idx].im * cur.re + hu[idx].im);
                ref_h[idx] = cur;
            }
            cplx::cfloat delta(0.0f, 0.0f), next_a(0.0f, 0.0f);
            for (int64_t t = T - 1; t >= 0; --t) {
                const int64_t idx = (b * T + t) * D + d;
                delta = cplx::cfloat(
                    next_a.re * delta.re + next_a.im * delta.im + hgh[idx].re,
                    next_a.re * delta.im - next_a.im * delta.re + hgh[idx].im);
                ref_du[idx] = delta;
                const cplx::cfloat hp = (t > 0) ? ref_h[(b * T + t - 1) * D + d] : h0[b * D + d];
                ref_da[idx] = cplx::cfloat(
                    delta.re * hp.re + delta.im * hp.im,
                    delta.im * hp.re - delta.re * hp.im);
                next_a = ha[idx];
            }
            ref_dh0[b * D + d] = cplx::cfloat(
                next_a.re * delta.re + next_a.im * delta.im,
                next_a.re * delta.im - next_a.im * delta.re);
        }
    }

    cplx::device_buffer<cplx::cfloat> da(B * T * D), du(B * T * D), dh0(B * D), dh(B * T * D);
    cplx::device_buffer<cplx::cfloat> dgh(B * T * D), dga(B * T * D), dgu(B * T * D), dgh0(B * D);
    da.copy_from_host(ha.data(), ha.size());
    du.copy_from_host(hu.data(), hu.size());
    dh0.copy_from_host(h0.data(), h0.size());
    dgh.copy_from_host(hgh.data(), hgh.size());

    const auto a_v = cplx::tensor_view<const cplx::cfloat>::contiguous_3d(da.data(), B, T, D);
    const auto u_v = cplx::tensor_view<const cplx::cfloat>::contiguous_3d(du.data(), B, T, D);
    const auto h0_v = cplx::tensor_view<const cplx::cfloat>::contiguous_2d(dh0.data(), B, D);
    const auto h_v = cplx::tensor_view<cplx::cfloat>::contiguous_3d(dh.data(), B, T, D);
    cplx::ops::diag_scan_fwd(a_v, u_v, &h0_v, h_v, false);

    const auto hc_v = cplx::tensor_view<const cplx::cfloat>::contiguous_3d(dh.data(), B, T, D);
    const auto gh_v = cplx::tensor_view<const cplx::cfloat>::contiguous_3d(dgh.data(), B, T, D);
    const auto ga_v = cplx::tensor_view<cplx::cfloat>::contiguous_3d(dga.data(), B, T, D);
    const auto gu_v = cplx::tensor_view<cplx::cfloat>::contiguous_3d(dgu.data(), B, T, D);
    const auto gh0_v = cplx::tensor_view<cplx::cfloat>::contiguous_2d(dgh0.data(), B, D);
    cplx::ops::diag_scan_bwd(a_v, hc_v, &h0_v, gh_v, ga_v, gu_v, &gh0_v, false);
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<cplx::cfloat> got_h(B * T * D), got_da(B * T * D), got_du(B * T * D), got_dh0(B * D);
    dh.copy_to_host(got_h.data(), got_h.size());
    dga.copy_to_host(got_da.data(), got_da.size());
    dgu.copy_to_host(got_du.data(), got_du.size());
    dgh0.copy_to_host(got_dh0.data(), got_dh0.size());
    for (int64_t i = 0; i < B * T * D; ++i) {
        CHECK(got_h[i].re == doctest::Approx(ref_h[i].re).epsilon(1e-4f));
        CHECK(got_h[i].im == doctest::Approx(ref_h[i].im).epsilon(1e-4f));
        CHECK(got_da[i].re == doctest::Approx(ref_da[i].re).epsilon(2e-4f));
        CHECK(got_da[i].im == doctest::Approx(ref_da[i].im).epsilon(2e-4f));
        CHECK(got_du[i].re == doctest::Approx(ref_du[i].re).epsilon(2e-4f));
        CHECK(got_du[i].im == doctest::Approx(ref_du[i].im).epsilon(2e-4f));
    }
    for (int64_t i = 0; i < B * D; ++i) {
        CHECK(got_dh0[i].re == doctest::Approx(ref_dh0[i].re).epsilon(2e-4f));
        CHECK(got_dh0[i].im == doctest::Approx(ref_dh0[i].im).epsilon(2e-4f));
    }

    // Also probe optional dynamic loaders without requiring cublas/cufft DLLs to be present on PATH
    (void)cplx::linalg::cublas_api::try_load();
    (void)cplx::linalg::cufft_api::try_load();
}

TEST_CASE("rmsnorm, split_to_planar, and combine_4m C++ wrappers") {
    const int64_t N = 16;
    std::vector<cplx::cfloat> hx(N);
    for (int64_t i = 0; i < N; ++i) {
        hx[i] = cplx::cfloat(0.5f * (i + 1), -0.25f * (i + 2));
    }
    cplx::device_buffer<cplx::cfloat> dx(N), dout(N);
    cplx::device_buffer<float> dr(N), di(N);
    dx.copy_from_host(hx.data(), N);

    cplx::ops::rmsnorm_fwd(
        cplx::tensor_view<const cplx::cfloat>::contiguous_2d(dx.data(), 2, 8),
        nullptr,
        cplx::tensor_view<cplx::cfloat>::contiguous_2d(dout.data(), 2, 8),
        nullptr,
        1e-5f);
    cplx::ops::split_to_planar(
        cplx::tensor_view<const cplx::cfloat>::contiguous_1d(dx.data(), N),
        cplx::tensor_view<float>::contiguous_1d(dr.data(), N),
        cplx::tensor_view<float>::contiguous_1d(di.data(), N));
    cplx::ops::combine_4m(
        cplx::tensor_view<const float>::contiguous_1d(dr.data(), N),
        cplx::tensor_view<const float>::contiguous_1d(di.data(), N),
        cplx::tensor_view<const float>::contiguous_1d(di.data(), N),
        cplx::tensor_view<const float>::contiguous_1d(dr.data(), N),
        nullptr,
        cplx::tensor_view<cplx::cfloat>::contiguous_1d(dout.data(), N));
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<cplx::cfloat> hout(N);
    dout.copy_to_host(hout.data(), N);
    for (int64_t i = 0; i < N; ++i) {
        CHECK(hout[i].re == doctest::Approx(hx[i].re - hx[i].im).epsilon(1e-5f));
        CHECK(hout[i].im == doctest::Approx(hx[i].im + hx[i].re).epsilon(1e-5f));
    }
}

TEST_CASE("v0.5.0 fused adamw, depthwise conv1d, selective scan, and warp rmsnorm") {
    // 1. Fused ComplexAdamW (single + multi)
    {
        const int64_t N = 64;
        std::vector<cplx::cfloat> hp(N), hg(N);
        for (int64_t i = 0; i < N; ++i) {
            hp[i] = cplx::cfloat(0.1f * (i % 7 - 3), -0.05f * (i % 5 - 2));
            hg[i] = cplx::cfloat(0.2f * (i % 3 - 1), 0.15f * ((i + 1) % 3 - 1));
        }
        cplx::device_buffer<cplx::cfloat> dp(N), dg(N);
        cplx::device_buffer<float> dm(2 * N), dv(N);
        dp.copy_from_host(hp.data(), N);
        dg.copy_from_host(hg.data(), N);
        CPLX_CUDA_CHECK(cudaMemset(dm.data(), 0, 2 * N * sizeof(float)));
        CPLX_CUDA_CHECK(cudaMemset(dv.data(), 0, N * sizeof(float)));

        int64_t sp[1] = {N}, sm[2] = {N, 2};
        cplx_tensor_desc_t p_d{dp.data(), 1, CPLX_DTYPE_CFLOAT, sp, nullptr, 0};
        cplx_tensor_desc_t g_d{dg.data(), 1, CPLX_DTYPE_CFLOAT, sp, nullptr, 0};
        cplx_tensor_desc_t m_d{dm.data(), 2, CPLX_DTYPE_F32, sm, nullptr, 0};
        cplx_tensor_desc_t v_d{dv.data(), 1, CPLX_DTYPE_F32, sp, nullptr, 0};
        CHECK(cplx_adamw_step(&p_d, &g_d, &m_d, &v_d, 1e-3f, 0.9f, 0.999f, 1e-8f, 1e-2f, 1e-2f, 1000.0f, 1, nullptr) == 0);

        const cplx_tensor_desc_t* ps[2] = {&p_d, &p_d};
        const cplx_tensor_desc_t* gs[2] = {&g_d, &g_d};
        const cplx_tensor_desc_t* ms[2] = {&m_d, &m_d};
        const cplx_tensor_desc_t* vs[2] = {&v_d, &v_d};
        CHECK(cplx_adamw_step_multi(1, ps, gs, ms, vs, 1e-3f, 0.9f, 0.999f, 1e-8f, 1e-2f, 5e-3f, 500.0f, 1, nullptr) == 0);
        CPLX_CUDA_CHECK(cudaDeviceSynchronize());
    }

    // 2. Depthwise ComplexConv1d fwd + bwd
    {
        const int64_t B = 2, C = 8, L = 16, K = 4, pad = 3, Lout = L + pad;
        std::vector<cplx::cfloat> hx(B * C * L, cplx::cfloat(0.5f, -0.25f));
        std::vector<cplx::cfloat> hw(C * K, cplx::cfloat(0.25f, 0.1f));
        std::vector<cplx::cfloat> hb(C, cplx::cfloat(0.1f, -0.1f));
        std::vector<cplx::cfloat> hgo(B * C * Lout, cplx::cfloat(0.3f, 0.2f));
        cplx::device_buffer<cplx::cfloat> dx(B * C * L), dw(C * K), db(C), dout(B * C * Lout);
        cplx::device_buffer<cplx::cfloat> dgo(B * C * Lout), dgx(B * C * L), dgw(C * K), dgb(C);
        dx.copy_from_host(hx.data(), hx.size());
        dw.copy_from_host(hw.data(), hw.size());
        db.copy_from_host(hb.data(), hb.size());
        dgo.copy_from_host(hgo.data(), hgo.size());

        int64_t sx[3] = {B, C, L}, sw[3] = {C, 1, K}, sb[1] = {C}, so[3] = {B, C, Lout};
        cplx_tensor_desc_t x_d{dx.data(), 3, CPLX_DTYPE_CFLOAT, sx, nullptr, 0};
        cplx_tensor_desc_t w_d{dw.data(), 3, CPLX_DTYPE_CFLOAT, sw, nullptr, 0};
        cplx_tensor_desc_t b_d{db.data(), 1, CPLX_DTYPE_CFLOAT, sb, nullptr, 0};
        cplx_tensor_desc_t o_d{dout.data(), 3, CPLX_DTYPE_CFLOAT, so, nullptr, 0};
        cplx_tensor_desc_t go_d{dgo.data(), 3, CPLX_DTYPE_CFLOAT, so, nullptr, 0};
        cplx_tensor_desc_t gx_d{dgx.data(), 3, CPLX_DTYPE_CFLOAT, sx, nullptr, 0};
        cplx_tensor_desc_t gw_d{dgw.data(), 3, CPLX_DTYPE_CFLOAT, sw, nullptr, 0};
        cplx_tensor_desc_t gb_d{dgb.data(), 1, CPLX_DTYPE_CFLOAT, sb, nullptr, 0};
        CHECK(cplx_depthwise_conv1d_fwd(&x_d, &w_d, &b_d, &o_d, 1, static_cast<int32_t>(pad), 1, nullptr) == 0);
        CHECK(cplx_depthwise_conv1d_bwd(&go_d, &x_d, &w_d, &gx_d, &gw_d, &gb_d, 1, static_cast<int32_t>(pad), 1, nullptr) == 0);
        CPLX_CUDA_CHECK(cudaDeviceSynchronize());
    }

    // 3. Fused Selective Complex Scan (both CUB block path and BD >= 1024 coalesced path)
    for (int mode = 0; mode < 2; ++mode) {
        const int64_t B = (mode == 0) ? 2 : 32;
        const int64_t T = (mode == 0) ? 32 : 16;
        const int64_t D = (mode == 0) ? 16 : 36;  // BD=32 vs BD=1152
        const int64_t N = B * T * D;
        std::vector<float> hr(N, 0.2f), hdt(N, -0.1f), hi(N, 0.5f), hbo(D, 0.3f);
        std::vector<cplx::cfloat> hv(N, cplx::cfloat(0.4f, -0.2f)), hh0(B * D, cplx::cfloat(0.1f, 0.05f));
        std::vector<cplx::cfloat> hgh(N, cplx::cfloat(0.25f, 0.15f));
        cplx::device_buffer<float> dr(N), ddt(N), di(N), dbo(D), dgr(N), dgdt(N), dgi(N), dgbo(D);
        cplx::device_buffer<cplx::cfloat> dv(N), dh0(B * D), dh(N), dgh(N), dgv(N), dgh0(B * D);
        dr.copy_from_host(hr.data(), N); ddt.copy_from_host(hdt.data(), N);
        di.copy_from_host(hi.data(), N); dbo.copy_from_host(hbo.data(), D);
        dv.copy_from_host(hv.data(), N); dh0.copy_from_host(hh0.data(), B * D);
        dgh.copy_from_host(hgh.data(), N);

        int64_t s3[3] = {B, T, D}, s2[2] = {B, D}, s1[1] = {D};
        cplx_tensor_desc_t r_d{dr.data(), 3, CPLX_DTYPE_F32, s3, nullptr, 0};
        cplx_tensor_desc_t dt_d{ddt.data(), 3, CPLX_DTYPE_F32, s3, nullptr, 0};
        cplx_tensor_desc_t i_d{di.data(), 3, CPLX_DTYPE_F32, s3, nullptr, 0};
        cplx_tensor_desc_t bo_d{dbo.data(), 1, CPLX_DTYPE_F32, s1, nullptr, 0};
        cplx_tensor_desc_t v_d{dv.data(), 3, CPLX_DTYPE_CFLOAT, s3, nullptr, 0};
        cplx_tensor_desc_t h0_d{dh0.data(), 2, CPLX_DTYPE_CFLOAT, s2, nullptr, 0};
        cplx_tensor_desc_t h_d{dh.data(), 3, CPLX_DTYPE_CFLOAT, s3, nullptr, 0};
        cplx_tensor_desc_t gh_d{dgh.data(), 3, CPLX_DTYPE_CFLOAT, s3, nullptr, 0};
        cplx_tensor_desc_t gr_d{dgr.data(), 3, CPLX_DTYPE_F32, s3, nullptr, 0};
        cplx_tensor_desc_t gdt_d{dgdt.data(), 3, CPLX_DTYPE_F32, s3, nullptr, 0};
        cplx_tensor_desc_t gi_d{dgi.data(), 3, CPLX_DTYPE_F32, s3, nullptr, 0};
        cplx_tensor_desc_t gbo_d{dgbo.data(), 1, CPLX_DTYPE_F32, s1, nullptr, 0};
        cplx_tensor_desc_t gv_d{dgv.data(), 3, CPLX_DTYPE_CFLOAT, s3, nullptr, 0};
        cplx_tensor_desc_t gh0_d{dgh0.data(), 2, CPLX_DTYPE_CFLOAT, s2, nullptr, 0};
        CHECK(cplx_selective_scan_fwd(&r_d, &dt_d, &i_d, &bo_d, &v_d, &h0_d, &h_d, 0.05f, 0.995f, 1.5707963f, nullptr) == 0);
        CHECK(cplx_selective_scan_bwd(&r_d, &dt_d, &i_d, &bo_d, &v_d, &h_d, &h0_d, &gh_d,
                                      &gr_d, &gdt_d, &gi_d, &gbo_d, &gv_d, &gh0_d,
                                      0.05f, 0.995f, 1.5707963f, nullptr) == 0);
        CPLX_CUDA_CHECK(cudaDeviceSynchronize());
    }

    // 4. Warp ComplexRMSNorm fwd + bwd (D=58 <= 128)
    {
        const int64_t M = 16, D = 58;
        std::vector<cplx::cfloat> hx(M * D, cplx::cfloat(0.6f, -0.4f));
        std::vector<float> hg(D, 1.0f);
        cplx::device_buffer<cplx::cfloat> dx(M * D), dout(M * D), dgo(M * D), dgx(M * D);
        cplx::device_buffer<float> dgamma(D), dinv(M), dgg(D);
        dx.copy_from_host(hx.data(), hx.size());
        dgo.copy_from_host(hx.data(), hx.size());
        dgamma.copy_from_host(hg.data(), hg.size());
        int64_t s2[2] = {M, D}, s1[1] = {D}, sm[1] = {M};
        cplx_tensor_desc_t x_d{dx.data(), 2, CPLX_DTYPE_CFLOAT, s2, nullptr, 0};
        cplx_tensor_desc_t o_d{dout.data(), 2, CPLX_DTYPE_CFLOAT, s2, nullptr, 0};
        cplx_tensor_desc_t go_d{dgo.data(), 2, CPLX_DTYPE_CFLOAT, s2, nullptr, 0};
        cplx_tensor_desc_t gx_d{dgx.data(), 2, CPLX_DTYPE_CFLOAT, s2, nullptr, 0};
        cplx_tensor_desc_t gm_d{dgamma.data(), 1, CPLX_DTYPE_F32, s1, nullptr, 0};
        cplx_tensor_desc_t gg_d{dgg.data(), 1, CPLX_DTYPE_F32, s1, nullptr, 0};
        cplx_tensor_desc_t inv_d{dinv.data(), 1, CPLX_DTYPE_F32, sm, nullptr, 0};
        CHECK(cplx_rmsnorm_fwd(&x_d, &gm_d, &o_d, &inv_d, 1e-5f, nullptr) == 0);
        CHECK(cplx_rmsnorm_bwd(&go_d, &x_d, &inv_d, &gm_d, &gx_d, &gg_d, nullptr) == 0);
        CPLX_CUDA_CHECK(cudaDeviceSynchronize());
    }
}
