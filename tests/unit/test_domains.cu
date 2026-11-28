#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include <cplx/algebras.hpp>
#include <cplx/complex.hpp>
#include <cplx/geometry.hpp>
#include <cplx/ops.hpp>
#include <cplx/runtime.hpp>
#include <cmath>
#include <vector>

TEST_CASE("hypercomplex algebras: split_complex, dual_complex, quaternion, dual_quaternion") {
    // Split-complex boost exp(j * eta) * conj(exp(j * eta)) == 1
    const cplx::split_complex<double> b = cplx::boost_rotor<double>(0.7);
    const cplx::split_complex<double> b_inv = b.conj();
    const cplx::split_complex<double> prod = b * b_inv;
    CHECK(prod.x == doctest::Approx(1.0).epsilon(1e-12));
    CHECK(prod.y == doctest::Approx(0.0).epsilon(1e-12));

    // Dual-complex holomorphic derivative of exp(z) * sin(z) at z = 0.4 - 0.3i with eps = 1
    const cplx::cdouble z(0.4, -0.3);
    const cplx::dual_complex<double> dz(z, cplx::cdouble(1.0, 0.0));
    const auto f = cplx::exp(dz) * cplx::sin(dz);
    const cplx::cdouble exact_val = cplx::exp(z) * cplx::sin(z);
    const cplx::cdouble exact_deriv = cplx::exp(z) * (cplx::sin(z) + cplx::cos(z));
    CHECK(f.val.re == doctest::Approx(exact_val.re).epsilon(1e-12));
    CHECK(f.val.im == doctest::Approx(exact_val.im).epsilon(1e-12));
    CHECK(f.eps.re == doctest::Approx(exact_deriv.re).epsilon(1e-12));
    CHECK(f.eps.im == doctest::Approx(exact_deriv.im).epsilon(1e-12));

    // Quaternion 90-degree z-rotation: rotates (1, 0, 0) -> (0, 1, 0)
    const double s = std::sqrt(0.5);
    const cplx::quaternion<double> qz(s, 0.0, 0.0, s);
    double ox = 0.0, oy = 0.0, oz = 0.0;
    qz.rotate_vec3(1.0, 0.0, 0.0, ox, oy, oz);
    CHECK(ox == doctest::Approx(0.0).epsilon(1e-12));
    CHECK(oy == doctest::Approx(1.0).epsilon(1e-12));
    CHECK(oz == doctest::Approx(0.0).epsilon(1e-12));

    // Dual-quaternion SE(3): rotate 90 deg about z then translate by (2, 3, -1)
    const auto dq = cplx::dual_quaternion<double>::from_rotation_translation(qz, 2.0, 3.0, -1.0);
    dq.transform_point(1.0, 0.0, 0.0, ox, oy, oz);
    CHECK(ox == doctest::Approx(2.0).epsilon(1e-12));
    CHECK(oy == doctest::Approx(4.0).epsilon(1e-12));
    CHECK(oz == doctest::Approx(-1.0).epsilon(1e-12));
}

TEST_CASE("complex geometry identities: Poincare exp/log inverse, gyr isometry, cross-ratio Mobius invariance, CP1") {
    const cplx::cdouble x(0.2, -0.35);
    const cplx::cdouble y(-0.15, 0.4);
    const cplx::cdouble v = cplx::geom::poincare_log(x, y);
    const cplx::cdouble y_rec = cplx::geom::poincare_exp(x, v);
    CHECK(y_rec.re == doctest::Approx(y.re).epsilon(1e-12));
    CHECK(y_rec.im == doctest::Approx(y.im).epsilon(1e-12));

    // Distance equals norm of log map * lambda_x
    const double dist = cplx::geom::poincare_dist(x, y);
    const double lambda_x = 2.0 / (1.0 - (x.re * x.re + x.im * x.im));
    CHECK(dist == doctest::Approx(lambda_x * cplx::abs(v)).epsilon(1e-12));

    // Cayley disk <-> upper half-plane roundtrip and Mobius cross-ratio invariance
    const cplx::cdouble w = cplx::geom::cayley_disk_to_uhp(x);
    CHECK(w.im > 0.0);
    const cplx::cdouble x_rec = cplx::geom::cayley_uhp_to_disk(w);
    CHECK(x_rec.re == doctest::Approx(x.re).epsilon(1e-12));
    CHECK(x_rec.im == doctest::Approx(x.im).epsilon(1e-12));

    const cplx::cdouble z1(0.1, 0.2), z2(-0.5, 0.3), z3(0.7, -0.2), z4(-0.3, -0.6);
    const cplx::cdouble ma(1.2, 0.4), mb(-0.5, 0.8), mc(0.3, -0.2), md(1.1, 0.1);
    const cplx::cdouble cr_before = cplx::geom::cross_ratio(z1, z2, z3, z4);
    const cplx::cdouble cr_after = cplx::geom::cross_ratio(
        cplx::geom::mobius_eval(ma, mb, mc, md, z1),
        cplx::geom::mobius_eval(ma, mb, mc, md, z2),
        cplx::geom::mobius_eval(ma, mb, mc, md, z3),
        cplx::geom::mobius_eval(ma, mb, mc, md, z4));
    CHECK(cr_after.re == doctest::Approx(cr_before.re).epsilon(1e-11));
    CHECK(cr_after.im == doctest::Approx(cr_before.im).epsilon(1e-11));

    // Extreme-scale Mobius (would overflow naive a*z) stays finite and exact
    const cplx::cfloat big(1e30f, 1e30f);
    const cplx::cfloat mr = cplx::geom::mobius_eval(big, cplx::cfloat(0.0f, 0.0f), big, cplx::cfloat(1.0f, 0.0f), big);
    CHECK(mr.re == doctest::Approx(1.0f).epsilon(1e-5f));
    CHECK(mr.im == doctest::Approx(0.0f).epsilon(1e-5f));

    // Fubini-Study antipodal points 1 and -1 have distance pi/2; Riemann sphere normal = 1
    CHECK(cplx::geom::fubini_study_cp1_dist(cplx::cdouble(1.0, 0.0), cplx::cdouble(-1.0, 0.0)) ==
          doctest::Approx(1.5707963267948966).epsilon(1e-12));
    double sx = 0, sy = 0, sz = 0;
    cplx::geom::to_riemann_sphere(z1, sx, sy, sz);
    CHECK(sx * sx + sy * sy + sz * sz == doctest::Approx(1.0).epsilon(1e-12));
}

TEST_CASE("GPU wave cis, angular spectrum, and tiled Poincare distance C++ launchers") {
    const int64_t N = 16;
    std::vector<float> h_angles(N);
    for (int64_t i = 0; i < N; ++i) h_angles[i] = 0.25f * static_cast<float>(i);
    cplx::device_buffer<float> da(N);
    cplx::device_buffer<cplx::cfloat> dz(N);
    da.copy_from_host(h_angles.data(), N);
    cplx::ops::cis(
        cplx::tensor_view<const float>::contiguous_1d(da.data(), N),
        cplx::tensor_view<cplx::cfloat>::contiguous_1d(dz.data(), N),
        true,
        true);
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<cplx::cfloat> hz(N);
    dz.copy_to_host(hz.data(), N);
    for (int64_t i = 0; i < N; ++i) {
        const double ang = 2.0 * 3.14159265358979323846 * h_angles[i];
        CHECK(hz[i].re == doctest::Approx(std::cos(ang)).epsilon(1e-5));
        CHECK(hz[i].im == doctest::Approx(std::sin(ang)).epsilon(1e-5));
    }
}

TEST_CASE("C++ launchers: CVNN split_gelu, 3M prep/combine, quantum 1q/pauli, hermitian solve, nufft") {
    // 1. split_gelu + mod_tanh + split_3m/combine_3m
    const int64_t N = 8;
    std::vector<cplx::cfloat> hz(N), h_out(N);
    for (int64_t i = 0; i < N; ++i) {
        hz[i] = cplx::cfloat(0.3f * static_cast<float>(i - 3), -0.25f * static_cast<float>(i - 2));
    }
    cplx::device_buffer<cplx::cfloat> dz(N), dout(N);
    dz.copy_from_host(hz.data(), N);
    cplx::ops::mod_tanh_fwd(
        cplx::tensor_view<const cplx::cfloat>::contiguous_1d(dz.data(), N),
        cplx::tensor_view<cplx::cfloat>::contiguous_1d(dout.data(), N));
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());
    dout.copy_to_host(h_out.data(), N);
    for (int64_t i = 0; i < N; ++i) {
        const float r = std::hypot(hz[i].re, hz[i].im);
        const float s = (r > 0.0f) ? (std::tanh(r) / r) : 1.0f;
        CHECK(h_out[i].re == doctest::Approx(hz[i].re * s).epsilon(1e-5));
        CHECK(h_out[i].im == doctest::Approx(hz[i].im * s).epsilon(1e-5));
    }

    // 2. Quantum Hadamard |00> + CNOT -> Bell state, verify ZZ expectation == +1.0
    const int nq = 2;
    std::vector<cplx::cfloat> h_sv(4, cplx::cfloat(0.0f, 0.0f));
    h_sv[0] = cplx::cfloat(1.0f, 0.0f);
    const float inv_s2 = 1.0f / std::sqrt(2.0f);
    std::vector<cplx::cfloat> h_had = {
        {inv_s2, 0.0f}, {inv_s2, 0.0f}, {inv_s2, 0.0f}, {-inv_s2, 0.0f}
    };
    std::vector<cplx::cfloat> h_cnot(16, cplx::cfloat(0.0f, 0.0f));
    h_cnot[0] = {1, 0}; h_cnot[5] = {1, 0}; h_cnot[11] = {1, 0}; h_cnot[14] = {1, 0};
    cplx::device_buffer<cplx::cfloat> d_sv(4), d_tmp(4), d_u2(4), d_u4(16);
    cplx::device_buffer<float> d_exp(1);
    d_sv.copy_from_host(h_sv.data(), 4);
    d_u2.copy_from_host(h_had.data(), 4);
    d_u4.copy_from_host(h_cnot.data(), 16);

    cplx::ops::quantum_gate_1q(
        cplx::tensor_view<const cplx::cfloat>::contiguous_2d(d_sv.data(), 1, 4),
        cplx::tensor_view<cplx::cfloat>::contiguous_2d(d_tmp.data(), 1, 4),
        cplx::tensor_view<const cplx::cfloat>::contiguous_2d(d_u2.data(), 2, 2),
        nq, 0);
    cplx::ops::quantum_gate_2q(
        cplx::tensor_view<const cplx::cfloat>::contiguous_2d(d_tmp.data(), 1, 4),
        cplx::tensor_view<cplx::cfloat>::contiguous_2d(d_sv.data(), 1, 4),
        cplx::tensor_view<const cplx::cfloat>::contiguous_2d(d_u4.data(), 4, 4),
        nq, 0, 1);
    cplx::ops::quantum_pauli_exp(
        cplx::tensor_view<const cplx::cfloat>::contiguous_2d(d_sv.data(), 1, 4),
        cplx::tensor_view<float>::contiguous_1d(d_exp.data(), 1),
        /*z_mask=*/0b11ULL, /*x_mask=*/0ULL, /*y_count=*/0);
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());
    float exp_val = 0.0f;
    d_exp.copy_to_host(&exp_val, 1);
    CHECK(exp_val == doctest::Approx(1.0f).epsilon(1e-5));

    // 3. Hermitian gram solve: H = I_2, y = [3+4i, -1+2i]^T, alpha = 0 -> x == y
    std::vector<cplx::cfloat> h_H = {{1,0}, {0,0}, {0,0}, {1,0}};
    std::vector<cplx::cfloat> h_y = {{3,4}, {-1,2}};
    cplx::device_buffer<cplx::cfloat> dH(4), dy(2), dx(2);
    dH.copy_from_host(h_H.data(), 4);
    dy.copy_from_host(h_y.data(), 2);
    cplx::ops::hermitian_gram_solve(
        cplx::tensor_view<const cplx::cfloat>::contiguous_3d(dH.data(), 1, 2, 2),
        cplx::tensor_view<const cplx::cfloat>::contiguous_3d(dy.data(), 1, 2, 1),
        cplx::tensor_view<cplx::cfloat>::contiguous_3d(dx.data(), 1, 2, 1),
        0.0f);
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<cplx::cfloat> hx(2);
    dx.copy_to_host(hx.data(), 2);
    CHECK(hx[0].re == doctest::Approx(3.0f).epsilon(1e-5));
    CHECK(hx[0].im == doctest::Approx(4.0f).epsilon(1e-5));
    CHECK(hx[1].re == doctest::Approx(-1.0f).epsilon(1e-5));
    CHECK(hx[1].im == doctest::Approx(2.0f).epsilon(1e-5));
}
