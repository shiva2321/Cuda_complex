#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include <cplx/complex.hpp>
#include <cplx/interop.hpp>

#include "cuda_check.hpp"

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace {

static_assert(sizeof(cplx::chalf) == 4 && alignof(cplx::chalf) == 4);
static_assert(sizeof(cplx::cbf16) == 4 && alignof(cplx::cbf16) == 4);
static_assert(sizeof(cplx::cfloat) == 8 && alignof(cplx::cfloat) == 8);
static_assert(sizeof(cplx::cdouble) == 16 && alignof(cplx::cdouble) == 16);

static_assert(offsetof(cplx::cfloat, re) == 0);
static_assert(offsetof(cplx::cfloat, im) == 4);
static_assert(offsetof(cplx::cdouble, re) == 0);
static_assert(offsetof(cplx::cdouble, im) == 8);

static_assert(std::is_standard_layout_v<cplx::chalf>);
static_assert(std::is_standard_layout_v<cplx::cbf16>);
static_assert(std::is_standard_layout_v<cplx::cfloat>);
static_assert(std::is_standard_layout_v<cplx::cdouble>);

static_assert(std::is_trivially_copyable_v<cplx::chalf>);
static_assert(std::is_trivially_copyable_v<cplx::cbf16>);
static_assert(std::is_trivially_copyable_v<cplx::cfloat>);
static_assert(std::is_trivially_copyable_v<cplx::cdouble>);

// Concept constraints
static_assert(cplx::real_scalar<__half>);
static_assert(cplx::real_scalar<__nv_bfloat16>);
static_assert(cplx::real_scalar<float>);
static_assert(cplx::real_scalar<double>);
static_assert(!cplx::real_scalar<int>);
static_assert(!cplx::real_scalar<bool>);

template <typename U>
concept can_instantiate_complex = requires { typename cplx::complex<U>; };

static_assert(can_instantiate_complex<float>);
static_assert(!can_instantiate_complex<int>);
static_assert(!can_instantiate_complex<long double>);

// Widening is implicit; narrowing and f16<->bf16 are explicit only
static_assert(std::is_convertible_v<cplx::chalf, cplx::cfloat>);
static_assert(std::is_convertible_v<cplx::chalf, cplx::cdouble>);
static_assert(std::is_convertible_v<cplx::cbf16, cplx::cfloat>);
static_assert(std::is_convertible_v<cplx::cbf16, cplx::cdouble>);
static_assert(std::is_convertible_v<cplx::cfloat, cplx::cdouble>);

static_assert(!std::is_convertible_v<cplx::cdouble, cplx::cfloat>);
static_assert(!std::is_convertible_v<cplx::cdouble, cplx::chalf>);
static_assert(!std::is_convertible_v<cplx::cdouble, cplx::cbf16>);
static_assert(!std::is_convertible_v<cplx::cfloat, cplx::chalf>);
static_assert(!std::is_convertible_v<cplx::cfloat, cplx::cbf16>);
static_assert(!std::is_convertible_v<cplx::chalf, cplx::cbf16>);
static_assert(!std::is_convertible_v<cplx::cbf16, cplx::chalf>);

static_assert(std::is_constructible_v<cplx::cfloat, cplx::cdouble>);
static_assert(std::is_constructible_v<cplx::chalf, cplx::cdouble>);
static_assert(std::is_constructible_v<cplx::cbf16, cplx::cdouble>);
static_assert(std::is_constructible_v<cplx::chalf, cplx::cfloat>);
static_assert(std::is_constructible_v<cplx::cbf16, cplx::cfloat>);
static_assert(std::is_constructible_v<cplx::chalf, cplx::cbf16>);
static_assert(std::is_constructible_v<cplx::cbf16, cplx::chalf>);

// Constexpr construction check
constexpr cplx::cfloat kConstF{1.5f, -2.25f};
static_assert(cplx::real(kConstF) == 1.5f);
static_assert(cplx::imag(kConstF) == -2.25f);
static_assert(cplx::imag(cplx::conj(kConstF)) == 2.25f);
constexpr cplx::cdouble kConstD = kConstF;
static_assert(kConstD.re == 1.5 && kConstD.im == -2.25);

struct DeviceTypeResults {
    int ok;
    float cast_f32_re;
    float half_rt_re;
    float half_rt_im;
    float bf16_rt_re;
    float bf16_rt_im;
    std::uint32_t conj_pos0_im_bits;
    std::uint32_t conj_neg0_im_bits;
    std::uint16_t half_rz_bits;
    std::uint16_t half_ru_bits;
    std::uint16_t half_rd_bits;
    std::uint16_t half_rn_bits;
};

__device__ std::uint32_t f32_bits(float x) {
    return cuda::std::bit_cast<std::uint32_t>(x);
}

__device__ std::uint16_t f16_bits(__half x) {
    __half_raw r = x;
    return r.x;
}

__global__ void type_device_kernel(DeviceTypeResults* out) {
    int ok = 1;

    // Implicit widening on device
    cplx::cfloat zf{1.5f, -2.25f};
    cplx::cdouble zd = zf;
    if (zd.re != 1.5 || zd.im != -2.25) ok = 0;

    // Interop round-trips on device
    cuFloatComplex cuf = cplx::to_cu(zf);
    cplx::cfloat zf_cu = cplx::from_cu(cuf);
    if (zf_cu.re != 1.5f || zf_cu.im != -2.25f) ok = 0;

    cuDoubleComplex cud = cplx::to_cu(zd);
    cplx::cdouble zd_cu = cplx::from_cu(cud);
    if (zd_cu.re != 1.5 || zd_cu.im != -2.25) ok = 0;

    auto csf = cplx::to_cuda_std(zf);
    auto zf_cs = cplx::from_cuda_std(csf);
    if (zf_cs.re != 1.5f || zf_cs.im != -2.25f) ok = 0;

    auto csd = cplx::to_cuda_std(zd);
    auto zd_cs = cplx::from_cuda_std(csd);
    if (zd_cs.re != 1.5 || zd_cs.im != -2.25) ok = 0;

    auto tf = cplx::to_thrust(zf);
    auto zf_th = cplx::from_thrust(tf);
    if (zf_th.re != 1.5f || zf_th.im != -2.25f) ok = 0;

    auto td = cplx::to_thrust(zd);
    auto zd_th = cplx::from_thrust(td);
    if (zd_th.re != 1.5 || zd_th.im != -2.25) ok = 0;

    // f16 / bf16 round-trips through cfloat and cuda::std
    cplx::chalf zh = cplx::complex_cast<__half>(zf);
    cplx::cfloat zh_f = zh;
    out->half_rt_re = zh_f.re;
    out->half_rt_im = zh_f.im;

    auto csh = cplx::to_cuda_std(zh);
    auto zh_cs = cplx::from_cuda_std(csh);
    if (__half2float(zh_cs.re) != 1.5f || __half2float(zh_cs.im) != -2.25f) ok = 0;

    cplx::cbf16 zb = cplx::complex_cast<__nv_bfloat16>(zf);
    cplx::cfloat zb_f = zb;
    out->bf16_rt_re = zb_f.re;
    out->bf16_rt_im = zb_f.im;

    auto csb = cplx::to_cuda_std(zb);
    auto zb_cs = cplx::from_cuda_std(csb);
    if (__bfloat162float(zb_cs.re) != 1.5f || __bfloat162float(zb_cs.im) != -2.25f) ok = 0;

    // Narrowing cast
    out->cast_f32_re = cplx::complex_cast<float>(cplx::cdouble{1.0000001, 0.0}).re;

    // Conjugation bit-exact signed zero
    cplx::cfloat zp{1.0f, +0.0f};
    cplx::cfloat zn{1.0f, -0.0f};
    out->conj_pos0_im_bits = f32_bits(cplx::conj(zp).im);
    out->conj_neg0_im_bits = f32_bits(cplx::conj(zn).im);

    // Rounding modes for 1/3 in fp16 (exact 1/3 > 0.333251953125 = 0x3555, next up = 0x3556)
    cplx::cdouble third{1.0 / 3.0, 0.0};
    out->half_rn_bits = f16_bits(cplx::complex_cast<__half>(third, cplx::round_mode::nearest_even).re);
    out->half_rz_bits = f16_bits(cplx::complex_cast<__half>(third, cplx::round_mode::toward_zero).re);
    out->half_rd_bits = f16_bits(cplx::complex_cast<__half>(third, cplx::round_mode::downward).re);
    out->half_ru_bits = f16_bits(cplx::complex_cast<__half>(third, cplx::round_mode::upward).re);

    out->ok = ok;
}

}  // namespace

TEST_CASE("Host layout, memcpy, interop, widening, and complex_cast") {
    cplx::cfloat f{1.5f, -2.25f};
    cplx::cdouble d = f;
    CHECK(d.re == 1.5);
    CHECK(d.im == -2.25);

    // memcpy compatibility with std::complex<float> and std::complex<double>
    std::complex<float> sf{1.5f, -2.25f};
    cplx::cfloat f_mem{};
    std::memcpy(&f_mem, &sf, sizeof(f_mem));
    CHECK(f_mem.re == 1.5f);
    CHECK(f_mem.im == -2.25f);

    std::complex<double> sd{1.5, -2.25};
    cplx::cdouble d_mem{};
    std::memcpy(&d_mem, &sd, sizeof(d_mem));
    CHECK(d_mem.re == 1.5);
    CHECK(d_mem.im == -2.25);

    // Host interop round-trips
    CHECK(cplx::from_std(cplx::to_std(f)).re == 1.5f);
    CHECK(cplx::from_std(cplx::to_std(f)).im == -2.25f);
    CHECK(cplx::from_std(cplx::to_std(d)).re == 1.5);
    CHECK(cplx::from_std(cplx::to_std(d)).im == -2.25);

    CHECK(cplx::from_cu(cplx::to_cu(f)).re == 1.5f);
    CHECK(cplx::from_cu(cplx::to_cu(f)).im == -2.25f);
    CHECK(cplx::from_cu(cplx::to_cu(d)).re == 1.5);
    CHECK(cplx::from_cu(cplx::to_cu(d)).im == -2.25);

    CHECK(cplx::from_cuda_std(cplx::to_cuda_std(f)).re == 1.5f);
    CHECK(cplx::from_cuda_std(cplx::to_cuda_std(f)).im == -2.25f);
    CHECK(cplx::from_cuda_std(cplx::to_cuda_std(d)).re == 1.5);
    CHECK(cplx::from_cuda_std(cplx::to_cuda_std(d)).im == -2.25);

    CHECK(cplx::from_thrust(cplx::to_thrust(f)).re == 1.5f);
    CHECK(cplx::from_thrust(cplx::to_thrust(f)).im == -2.25f);
    CHECK(cplx::from_thrust(cplx::to_thrust(d)).re == 1.5);
    CHECK(cplx::from_thrust(cplx::to_thrust(d)).im == -2.25);

    // chalf / cbf16 round-trips on host
    cplx::chalf h = cplx::complex_cast<__half>(f);
    cplx::cfloat h_back = h;
    CHECK(h_back.re == 1.5f);
    CHECK(h_back.im == -2.25f);

    cplx::cbf16 b = cplx::complex_cast<__nv_bfloat16>(f);
    cplx::cfloat b_back = b;
    CHECK(b_back.re == 1.5f);
    CHECK(b_back.im == -2.25f);

    CHECK(cplx::complex_cast<float>(cplx::cdouble{1.0000001, 0.0}).re == 1.0000001f);

    // Double-rounding avoidance test:
    // Exact midpoint in fp16 is 1.0 + 2^-11 = 1.00048828125; nudge by 2^-52 so true value > midpoint,
    // which rounds to 0x3c00 in f32 if rounded twice instead of 0x3c01!
    // Wait: 0x3c00 is even (LSB=0), 0x3c01 is odd.
    // Value = 1.0 + 2^-11 + 2^-52 (> exact tie between 0x3c00 and 0x3c01).
    // If double-rounded via f32 round-to-nearest-even, 1.0 + 2^-11 + 2^-52 rounds to 1.0 + 2^-11 (tie), then to 0x3c00 (even)!
    // With single rounding from double, it MUST round UP to 0x3c01!
    double above_tie = 1.0 + std::ldexp(1.0, -11) + std::ldexp(1.0, -52);
    __half h_no_double_round = cplx::complex_cast<__half>(cplx::cdouble{above_tie, 0.0}).re;
    __half_raw hr = h_no_double_round;
    CHECK(hr.x == 0x3c01);

    // Check rounding modes on host
    cplx::cdouble third{1.0 / 3.0, 0.0};
    CHECK(__half_raw(cplx::complex_cast<__half>(third, cplx::round_mode::nearest_even).re).x == 0x3555);
    CHECK(__half_raw(cplx::complex_cast<__half>(third, cplx::round_mode::toward_zero).re).x == 0x3555);
    CHECK(__half_raw(cplx::complex_cast<__half>(third, cplx::round_mode::downward).re).x == 0x3555);
    CHECK(__half_raw(cplx::complex_cast<__half>(third, cplx::round_mode::upward).re).x == 0x3556);
}

TEST_CASE("Device type, interop, conj, and complex_cast") {
    cplx_test::DeviceBuffer<DeviceTypeResults> buf(1);
    type_device_kernel<<<1, 1>>>(buf.data());
    CPLX_CUDA_CHECK(cudaGetLastError());
    CPLX_CUDA_CHECK(cudaDeviceSynchronize());

    DeviceTypeResults res{};
    buf.download(&res, 1);
    CHECK(res.ok == 1);
    CHECK(res.cast_f32_re == 1.0000001f);
    CHECK(res.half_rt_re == 1.5f);
    CHECK(res.half_rt_im == -2.25f);
    CHECK(res.bf16_rt_re == 1.5f);
    CHECK(res.bf16_rt_im == -2.25f);
    CHECK(res.conj_pos0_im_bits == 0x80000000u);
    CHECK(res.conj_neg0_im_bits == 0x00000000u);
    CHECK(res.half_rn_bits == 0x3555);
    CHECK(res.half_rz_bits == 0x3555);
    CHECK(res.half_rd_bits == 0x3555);
    CHECK(res.half_ru_bits == 0x3556);
}
