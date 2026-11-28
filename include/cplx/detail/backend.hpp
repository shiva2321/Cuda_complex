#pragma once

#include <cplx/detail/config.hpp>

#if !CPLX_NVRTC
#  include <cmath>
#  include <cstdint>
#  include <limits>
#  if __has_include(<bit>)
#    include <bit>
#  endif
#endif

namespace cplx {
namespace detail {

template <typename C>
struct math;

template <>
struct math<float> {
    using value_type = float;

    CPLX_HD CPLX_FI static float zero() noexcept { return 0.0f; }
    CPLX_HD CPLX_FI static float one() noexcept { return 1.0f; }
    CPLX_HD CPLX_FI static float max_val() noexcept { return 3.40282346638528859812e+38f; }
    CPLX_HD CPLX_FI static float min_normal() noexcept { return 1.17549435082228750797e-38f; }
    CPLX_HD CPLX_FI static float epsilon() noexcept { return 1.1920928955078125e-07f; }
    CPLX_HD CPLX_FI static float safe_hi() noexcept { return max_val() * 0.0625f; }
    CPLX_HD CPLX_FI static float safe_lo() noexcept { return min_normal() / epsilon() * 16.0f; }
    CPLX_HD CPLX_FI static float norm_lo() noexcept { return 0x1.0p-50f; }

    CPLX_HD CPLX_FI static float pi() noexcept { return 3.14159274101257324219f; }
    CPLX_HD CPLX_FI static float half_pi() noexcept { return 1.57079637050628662109f; }
    CPLX_HD CPLX_FI static float quarter_pi() noexcept { return 0.78539818525314331055f; }
    CPLX_HD CPLX_FI static float ln2() noexcept { return 0.69314718246459960938f; }
    CPLX_HD CPLX_FI static float inv_ln10() noexcept { return 0.43429449200630187988f; }

    CPLX_HD CPLX_FI static float infinity() noexcept {
#if defined(__CUDA_ARCH__)
        return __uint_as_float(0x7f800000u);
#else
        return std::numeric_limits<float>::infinity();
#endif
    }

    CPLX_HD CPLX_FI static float quiet_nan() noexcept {
#if defined(__CUDA_ARCH__)
        return __uint_as_float(0x7fc00000u);
#else
        return std::numeric_limits<float>::quiet_NaN();
#endif
    }

    CPLX_HD CPLX_FI static bool is_nan(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::isnan(x) != 0;
#else
        return std::isnan(x);
#endif
    }

    CPLX_HD CPLX_FI static bool is_inf(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::isinf(x) != 0;
#else
        return std::isinf(x);
#endif
    }

    CPLX_HD CPLX_FI static bool is_finite(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::isfinite(x) != 0;
#else
        return std::isfinite(x);
#endif
    }

    CPLX_HD CPLX_FI static bool signbit(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::signbit(x) != 0;
#else
        return std::signbit(x);
#endif
    }

    CPLX_HD CPLX_FI static float fabs(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::fabsf(x);
#else
        return std::fabs(x);
#endif
    }

    CPLX_HD CPLX_FI static float copysign(float x, float y) noexcept {
#if defined(__CUDA_ARCH__)
        return ::copysignf(x, y);
#else
        return std::copysign(x, y);
#endif
    }

    CPLX_HD CPLX_FI static float fmax(float x, float y) noexcept {
#if defined(__CUDA_ARCH__)
        return ::fmaxf(x, y);
#else
        return std::fmax(x, y);
#endif
    }

    CPLX_HD CPLX_FI static float fmin(float x, float y) noexcept {
#if defined(__CUDA_ARCH__)
        return ::fminf(x, y);
#else
        return std::fmin(x, y);
#endif
    }

    CPLX_HD CPLX_FI static float fma(float a, float b, float c) noexcept {
#if defined(__CUDA_ARCH__)
        return ::fmaf(a, b, c);
#else
        return std::fma(a, b, c);
#endif
    }

    CPLX_HD CPLX_FI static float mul_rn(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
        return ::__fmul_rn(a, b);
#else
        return a * b;
#endif
    }

    CPLX_HD CPLX_FI static int ilogb(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::ilogbf(x);
#else
        return std::ilogb(x);
#endif
    }

    CPLX_HD CPLX_FI static float scalbn(float x, int n) noexcept {
#if defined(__CUDA_ARCH__)
        return ::scalbnf(x, n);
#else
        return std::scalbn(x, n);
#endif
    }

    CPLX_HD CPLX_FI static float sqrt(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::sqrtf(x);
#else
        return std::sqrt(x);
#endif
    }

    CPLX_HD CPLX_FI static float hypot(float x, float y) noexcept {
#if defined(__CUDA_ARCH__)
        return ::hypotf(x, y);
#else
        return std::hypot(x, y);
#endif
    }

    CPLX_HD CPLX_FI static float atan2(float y, float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::atan2f(y, x);
#else
        return std::atan2(y, x);
#endif
    }

    CPLX_HD CPLX_FI static float exp(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::expf(x);
#else
        return std::exp(x);
#endif
    }

    CPLX_HD CPLX_FI static float expm1(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::expm1f(x);
#else
        return std::expm1(x);
#endif
    }

    CPLX_HD CPLX_FI static float log(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::logf(x);
#else
        return std::log(x);
#endif
    }

    CPLX_HD CPLX_FI static float log10(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::log10f(x);
#else
        return std::log10(x);
#endif
    }

    CPLX_HD CPLX_FI static float log1p(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::log1pf(x);
#else
        return std::log1p(x);
#endif
    }

    CPLX_HD CPLX_FI static float sin(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::sinf(x);
#else
        return std::sin(x);
#endif
    }

    CPLX_HD CPLX_FI static float cos(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::cosf(x);
#else
        return std::cos(x);
#endif
    }

    CPLX_HD CPLX_FI static void sincos(float x, float& s, float& c) noexcept {
#if defined(__CUDA_ARCH__)
        ::sincosf(x, &s, &c);
#else
        s = std::sin(x);
        c = std::cos(x);
#endif
    }

    CPLX_HD CPLX_FI static float tan(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::tanf(x);
#else
        return std::tan(x);
#endif
    }

    CPLX_HD CPLX_FI static float sinh(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::sinhf(x);
#else
        return std::sinh(x);
#endif
    }

    CPLX_HD CPLX_FI static float cosh(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::coshf(x);
#else
        return std::cosh(x);
#endif
    }

    CPLX_HD CPLX_FI static float tanh(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::tanhf(x);
#else
        return std::tanh(x);
#endif
    }

    CPLX_HD CPLX_FI static float asin(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::asinf(x);
#else
        return std::asin(x);
#endif
    }

    CPLX_HD CPLX_FI static float acos(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::acosf(x);
#else
        return std::acos(x);
#endif
    }

    CPLX_HD CPLX_FI static float atan(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::atanf(x);
#else
        return std::atan(x);
#endif
    }

    CPLX_HD CPLX_FI static float asinh(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::asinhf(x);
#else
        return std::asinh(x);
#endif
    }

    CPLX_HD CPLX_FI static float acosh(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::acoshf(x);
#else
        return std::acosh(x);
#endif
    }

    CPLX_HD CPLX_FI static float atanh(float x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::atanhf(x);
#else
        return std::atanh(x);
#endif
    }
};

template <>
struct math<double> {
    using value_type = double;

    CPLX_HD CPLX_FI static double zero() noexcept { return 0.0; }
    CPLX_HD CPLX_FI static double one() noexcept { return 1.0; }
    CPLX_HD CPLX_FI static double max_val() noexcept { return 1.79769313486231570815e+308; }
    CPLX_HD CPLX_FI static double min_normal() noexcept { return 2.22507385850720138309e-308; }
    CPLX_HD CPLX_FI static double epsilon() noexcept { return 2.22044604925031308085e-16; }
    CPLX_HD CPLX_FI static double safe_hi() noexcept { return max_val() * 0.0625; }
    CPLX_HD CPLX_FI static double safe_lo() noexcept { return min_normal() / epsilon() * 16.0; }
    CPLX_HD CPLX_FI static double norm_lo() noexcept { return 0x1.0p-480; }

    CPLX_HD CPLX_FI static double pi() noexcept { return 3.14159265358979323846; }
    CPLX_HD CPLX_FI static double half_pi() noexcept { return 1.57079632679489661923; }
    CPLX_HD CPLX_FI static double quarter_pi() noexcept { return 0.78539816339744830962; }
    CPLX_HD CPLX_FI static double ln2() noexcept { return 0.69314718055994530942; }
    CPLX_HD CPLX_FI static double inv_ln10() noexcept { return 0.43429448190325182765; }

    CPLX_HD CPLX_FI static double infinity() noexcept {
#if defined(__CUDA_ARCH__)
        return __longlong_as_double(0x7ff0000000000000LL);
#else
        return std::numeric_limits<double>::infinity();
#endif
    }

    CPLX_HD CPLX_FI static double quiet_nan() noexcept {
#if defined(__CUDA_ARCH__)
        return __longlong_as_double(0x7ff8000000000000LL);
#else
        return std::numeric_limits<double>::quiet_NaN();
#endif
    }

    CPLX_HD CPLX_FI static bool is_nan(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::isnan(x) != 0;
#else
        return std::isnan(x);
#endif
    }

    CPLX_HD CPLX_FI static bool is_inf(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::isinf(x) != 0;
#else
        return std::isinf(x);
#endif
    }

    CPLX_HD CPLX_FI static bool is_finite(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::isfinite(x) != 0;
#else
        return std::isfinite(x);
#endif
    }

    CPLX_HD CPLX_FI static bool signbit(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::signbit(x) != 0;
#else
        return std::signbit(x);
#endif
    }

    CPLX_HD CPLX_FI static double fabs(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::fabs(x);
#else
        return std::fabs(x);
#endif
    }

    CPLX_HD CPLX_FI static double copysign(double x, double y) noexcept {
#if defined(__CUDA_ARCH__)
        return ::copysign(x, y);
#else
        return std::copysign(x, y);
#endif
    }

    CPLX_HD CPLX_FI static double fmax(double x, double y) noexcept {
#if defined(__CUDA_ARCH__)
        return ::fmax(x, y);
#else
        return std::fmax(x, y);
#endif
    }

    CPLX_HD CPLX_FI static double fmin(double x, double y) noexcept {
#if defined(__CUDA_ARCH__)
        return ::fmin(x, y);
#else
        return std::fmin(x, y);
#endif
    }

    CPLX_HD CPLX_FI static double fma(double a, double b, double c) noexcept {
#if defined(__CUDA_ARCH__)
        return ::fma(a, b, c);
#else
        return std::fma(a, b, c);
#endif
    }

    CPLX_HD CPLX_FI static double mul_rn(double a, double b) noexcept {
#if defined(__CUDA_ARCH__)
        return ::__dmul_rn(a, b);
#else
        return a * b;
#endif
    }

    CPLX_HD CPLX_FI static int ilogb(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::ilogb(x);
#else
        return std::ilogb(x);
#endif
    }

    CPLX_HD CPLX_FI static double scalbn(double x, int n) noexcept {
#if defined(__CUDA_ARCH__)
        return ::scalbn(x, n);
#else
        return std::scalbn(x, n);
#endif
    }

    CPLX_HD CPLX_FI static double sqrt(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::sqrt(x);
#else
        return std::sqrt(x);
#endif
    }

    CPLX_HD CPLX_FI static double hypot(double x, double y) noexcept {
#if defined(__CUDA_ARCH__)
        return ::hypot(x, y);
#else
        return std::hypot(x, y);
#endif
    }

    CPLX_HD CPLX_FI static double atan2(double y, double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::atan2(y, x);
#else
        return std::atan2(y, x);
#endif
    }

    CPLX_HD CPLX_FI static double exp(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::exp(x);
#else
        return std::exp(x);
#endif
    }

    CPLX_HD CPLX_FI static double expm1(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::expm1(x);
#else
        return std::expm1(x);
#endif
    }

    CPLX_HD CPLX_FI static double log(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::log(x);
#else
        return std::log(x);
#endif
    }

    CPLX_HD CPLX_FI static double log10(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::log10(x);
#else
        return std::log10(x);
#endif
    }

    CPLX_HD CPLX_FI static double log1p(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::log1p(x);
#else
        return std::log1p(x);
#endif
    }

    CPLX_HD CPLX_FI static double sin(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::sin(x);
#else
        return std::sin(x);
#endif
    }

    CPLX_HD CPLX_FI static double cos(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::cos(x);
#else
        return std::cos(x);
#endif
    }

    CPLX_HD CPLX_FI static void sincos(double x, double& s, double& c) noexcept {
#if defined(__CUDA_ARCH__)
        ::sincos(x, &s, &c);
#else
        s = std::sin(x);
        c = std::cos(x);
#endif
    }

    CPLX_HD CPLX_FI static double tan(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::tan(x);
#else
        return std::tan(x);
#endif
    }

    CPLX_HD CPLX_FI static double sinh(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::sinh(x);
#else
        return std::sinh(x);
#endif
    }

    CPLX_HD CPLX_FI static double cosh(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::cosh(x);
#else
        return std::cosh(x);
#endif
    }

    CPLX_HD CPLX_FI static double tanh(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::tanh(x);
#else
        return std::tanh(x);
#endif
    }

    CPLX_HD CPLX_FI static double asin(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::asin(x);
#else
        return std::asin(x);
#endif
    }

    CPLX_HD CPLX_FI static double acos(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::acos(x);
#else
        return std::acos(x);
#endif
    }

    CPLX_HD CPLX_FI static double atan(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::atan(x);
#else
        return std::atan(x);
#endif
    }

    CPLX_HD CPLX_FI static double asinh(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::asinh(x);
#else
        return std::asinh(x);
#endif
    }

    CPLX_HD CPLX_FI static double acosh(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::acosh(x);
#else
        return std::acosh(x);
#endif
    }

    CPLX_HD CPLX_FI static double atanh(double x) noexcept {
#if defined(__CUDA_ARCH__)
        return ::atanh(x);
#else
        return std::atanh(x);
#endif
    }
};

}  // namespace detail
}  // namespace cplx
