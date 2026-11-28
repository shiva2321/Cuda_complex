#pragma once

#include <cplx/detail/config.hpp>

#if CPLX_HAS_CUDA_BF16
#  include <cuda_bf16.h>
#endif
#if CPLX_HAS_CUDA_FP16
#  include <cuda_fp16.h>
#endif
#if CPLX_HAS_LIBCUDACXX
#  include <cuda/std/bit>
#  include <cuda/std/concepts>
#  include <cuda/std/cstdint>
#  include <cuda/std/type_traits>
#else
#  include <bit>
#  include <concepts>
#  include <cstdint>
#  include <type_traits>
#endif

namespace cplx {

namespace detail {
#if CPLX_HAS_LIBCUDACXX
namespace std_compat = ::cuda::std;
#else
namespace std_compat = ::std;
#endif
}  // namespace detail

enum class round_mode : detail::std_compat::uint8_t {
    nearest_even = 0,
    toward_zero = 1,
    upward = 2,
    downward = 3,
};

template <typename T>
concept real_scalar =
#if CPLX_HAS_CUDA_FP16
    detail::std_compat::same_as<T, __half> ||
#endif
#if CPLX_HAS_CUDA_BF16
    detail::std_compat::same_as<T, __nv_bfloat16> ||
#endif
    detail::std_compat::same_as<T, float> ||
    detail::std_compat::same_as<T, double>;

namespace detail {

template <real_scalar T>
struct fp_traits;

#if CPLX_HAS_CUDA_FP16
template <>
struct fp_traits<__half> {
    using compute_t = float;
    static constexpr int precision_bits = 11;
    static constexpr int storage_bits = 16;

    static constexpr CPLX_FI __half zero() noexcept {
        return __half(__half_raw{0});
    }

    static CPLX_FI compute_t to_compute(__half x) noexcept {
        return __half2float(x);
    }

    static CPLX_FI __half from_compute(compute_t x) noexcept {
        return __float2half_rn(x);
    }
};
#endif

#if CPLX_HAS_CUDA_BF16
template <>
struct fp_traits<__nv_bfloat16> {
    using compute_t = float;
    static constexpr int precision_bits = 8;
    static constexpr int storage_bits = 16;

    static constexpr CPLX_FI __nv_bfloat16 zero() noexcept {
        return __nv_bfloat16(__nv_bfloat16_raw{0});
    }

    static CPLX_FI compute_t to_compute(__nv_bfloat16 x) noexcept {
        return __bfloat162float(x);
    }

    static CPLX_FI __nv_bfloat16 from_compute(compute_t x) noexcept {
        return __float2bfloat16_rn(x);
    }
};
#endif

template <>
struct fp_traits<float> {
    using compute_t = float;
    static constexpr int precision_bits = 24;
    static constexpr int storage_bits = 32;

    static constexpr CPLX_FI float zero() noexcept {
        return 0.0f;
    }

    static constexpr CPLX_FI compute_t to_compute(float x) noexcept {
        return x;
    }

    static constexpr CPLX_FI float from_compute(compute_t x) noexcept {
        return x;
    }
};

template <>
struct fp_traits<double> {
    using compute_t = double;
    static constexpr int precision_bits = 53;
    static constexpr int storage_bits = 64;

    static constexpr CPLX_FI double zero() noexcept {
        return 0.0;
    }

    static constexpr CPLX_FI compute_t to_compute(double x) noexcept {
        return x;
    }

    static constexpr CPLX_FI double from_compute(compute_t x) noexcept {
        return x;
    }
};

template <real_scalar From, real_scalar To>
struct is_widening : std_compat::false_type {};

#if CPLX_HAS_CUDA_FP16
template <> struct is_widening<__half, float> : std_compat::true_type {};
template <> struct is_widening<__half, double> : std_compat::true_type {};
#endif
#if CPLX_HAS_CUDA_BF16
template <> struct is_widening<__nv_bfloat16, float> : std_compat::true_type {};
template <> struct is_widening<__nv_bfloat16, double> : std_compat::true_type {};
#endif
template <> struct is_widening<float, double> : std_compat::true_type {};

template <real_scalar From, real_scalar To>
inline constexpr bool is_widening_v = is_widening<From, To>::value;

// Round double -> float using IEEE-754 round-to-odd (no double rounding when
// subsequently narrowed to fp16 or bf16).
constexpr CPLX_FI float double_to_float_rto(double x) noexcept {
    const std_compat::uint64_t u = std_compat::bit_cast<std_compat::uint64_t>(x);
    const std_compat::uint32_t sign = static_cast<std_compat::uint32_t>(u >> 63) << 31;
    const std_compat::uint64_t abs_u = u & 0x7fffffffffffffffULL;
    const int exp64 = static_cast<int>(abs_u >> 52);
    const std_compat::uint64_t mant64 = abs_u & 0x000fffffffffffffULL;

    if (exp64 == 0x7ff) {
        if (mant64 == 0) {
            return std_compat::bit_cast<float>(sign | 0x7f800000u);
        }
        std_compat::uint32_t nan_payload = static_cast<std_compat::uint32_t>(mant64 >> 29);
        if (nan_payload == 0) {
            nan_payload = 1u;
        }
        return std_compat::bit_cast<float>(sign | 0x7fc00000u | nan_payload);
    }
    if (abs_u == 0) {
        return std_compat::bit_cast<float>(sign);
    }

    const int unbiased = (exp64 == 0) ? -1022 : (exp64 - 1023);
    std_compat::uint64_t sig = (exp64 == 0) ? mant64 : (mant64 | 0x0010000000000000ULL);
    int shift_norm = 0;
    if (exp64 == 0) {
        while ((sig & 0x0010000000000000ULL) == 0) {
            sig <<= 1;
            --shift_norm;
        }
    }
    const int true_exp = unbiased + shift_norm;

    if (true_exp >= 128) {
        // Larger than FLT_MAX; FLT_MAX already exceeds BF16_MAX and FP16_MAX
        // (including their overflow midpoints), so FLT_MAX preserves exact
        // overflow vs finite-clamp behavior under all 4 rounding modes.
        return std_compat::bit_cast<float>(sign | 0x7f7fffffu);
    }
    if (true_exp < -149) {
        // Strictly positive tiny value below FLT_TRUE_MIN: sticky into bit 0.
        return std_compat::bit_cast<float>(sign | 0x00000001u);
    }
    if (true_exp < -126) {
        // Subnormal in binary32: align to 2^-149
        const int rshift = -126 - true_exp + 29;
        const std_compat::uint64_t mant32 = (rshift >= 64) ? 0ULL : (sig >> rshift);
        const std_compat::uint64_t rem_mask = (rshift >= 64) ? ~0ULL : ((1ULL << rshift) - 1ULL);
        const std_compat::uint32_t sticky = ((sig & rem_mask) != 0ULL) ? 1u : 0u;
        return std_compat::bit_cast<float>(sign | static_cast<std_compat::uint32_t>(mant32) | sticky);
    }

    const std_compat::uint32_t exp32 = static_cast<std_compat::uint32_t>(true_exp + 127) << 23;
    const std_compat::uint32_t mant32 = static_cast<std_compat::uint32_t>((sig >> 29) & 0x007fffffULL);
    const std_compat::uint32_t sticky = ((sig & ((1ULL << 29) - 1ULL)) != 0ULL) ? 1u : 0u;
    return std_compat::bit_cast<float>(sign | exp32 | mant32 | sticky);
}

// Exact software IEEE-754 double -> float rounding for all 4 rounding modes.
constexpr CPLX_FI float double_to_float_host_round(double x, round_mode mode) noexcept {
    if (mode == round_mode::nearest_even) {
        return static_cast<float>(x);
    }
    const std_compat::uint64_t u = std_compat::bit_cast<std_compat::uint64_t>(x);
    const std_compat::uint32_t sign = static_cast<std_compat::uint32_t>(u >> 63) << 31;
    const bool is_neg = (sign != 0u);
    const std_compat::uint64_t abs_u = u & 0x7fffffffffffffffULL;
    const int exp64 = static_cast<int>(abs_u >> 52);
    const std_compat::uint64_t mant64 = abs_u & 0x000fffffffffffffULL;

    if (exp64 == 0x7ff) {
        if (mant64 == 0) {
            return std_compat::bit_cast<float>(sign | 0x7f800000u);
        }
        std_compat::uint32_t nan_payload = static_cast<std_compat::uint32_t>(mant64 >> 29);
        if (nan_payload == 0) {
            nan_payload = 1u;
        }
        return std_compat::bit_cast<float>(sign | 0x7fc00000u | nan_payload);
    }
    if (abs_u == 0) {
        return std_compat::bit_cast<float>(sign);
    }

    const int unbiased = (exp64 == 0) ? -1022 : (exp64 - 1023);
    std_compat::uint64_t sig = (exp64 == 0) ? mant64 : (mant64 | 0x0010000000000000ULL);
    int shift_norm = 0;
    if (exp64 == 0) {
        while ((sig & 0x0010000000000000ULL) == 0) {
            sig <<= 1;
            --shift_norm;
        }
    }
    const int true_exp = unbiased + shift_norm;

    const bool round_away =
        (mode == round_mode::upward && !is_neg) ||
        (mode == round_mode::downward && is_neg);

    if (true_exp >= 128) {
        return std_compat::bit_cast<float>(sign | (round_away ? 0x7f800000u : 0x7f7fffffu));
    }

    std_compat::uint32_t base_bits = 0;
    bool inexact = false;
    if (true_exp < -149) {
        base_bits = sign;
        inexact = true;
    } else if (true_exp < -126) {
        const int rshift = -126 - true_exp + 29;
        const std_compat::uint64_t mant32 = (rshift >= 64) ? 0ULL : (sig >> rshift);
        const std_compat::uint64_t rem_mask = (rshift >= 64) ? ~0ULL : ((1ULL << rshift) - 1ULL);
        inexact = ((sig & rem_mask) != 0ULL);
        base_bits = sign | static_cast<std_compat::uint32_t>(mant32);
    } else {
        const std_compat::uint32_t exp32 = static_cast<std_compat::uint32_t>(true_exp + 127) << 23;
        const std_compat::uint32_t mant32 = static_cast<std_compat::uint32_t>((sig >> 29) & 0x007fffffULL);
        inexact = ((sig & ((1ULL << 29) - 1ULL)) != 0ULL);
        base_bits = sign | exp32 | mant32;
    }

    if (inexact && round_away) {
        ++base_bits;
    }
    return std_compat::bit_cast<float>(base_bits);
}

CPLX_FI float round_double_to_float(double x, round_mode mode) noexcept {
#if CPLX_DEVICE_CODE
    switch (mode) {
        case round_mode::nearest_even: return __double2float_rn(x);
        case round_mode::toward_zero:  return __double2float_rz(x);
        case round_mode::upward:       return __double2float_ru(x);
        case round_mode::downward:     return __double2float_rd(x);
    }
    return __double2float_rn(x);
#else
    return double_to_float_host_round(x, mode);
#endif
}

#if CPLX_HAS_CUDA_FP16
CPLX_FI __half round_float_to_half(float x, round_mode mode) noexcept {
    switch (mode) {
        case round_mode::nearest_even: return __float2half_rn(x);
        case round_mode::toward_zero:  return __float2half_rz(x);
        case round_mode::upward:       return __float2half_ru(x);
        case round_mode::downward:     return __float2half_rd(x);
    }
    return __float2half_rn(x);
}
#endif

#if CPLX_HAS_CUDA_BF16
CPLX_FI __nv_bfloat16 round_float_to_bf16(float x, round_mode mode) noexcept {
    switch (mode) {
        case round_mode::nearest_even: return __float2bfloat16_rn(x);
        case round_mode::toward_zero:  return __float2bfloat16_rz(x);
        case round_mode::upward:       return __float2bfloat16_ru(x);
        case round_mode::downward:     return __float2bfloat16_rd(x);
    }
    return __float2bfloat16_rn(x);
}
#endif

template <real_scalar To, real_scalar From>
constexpr CPLX_FI To convert_scalar(From x, round_mode mode = round_mode::nearest_even) noexcept {
    if constexpr (std_compat::same_as<To, From>) {
        return x;
    } else if constexpr (std_compat::same_as<To, double>) {
        if constexpr (std_compat::same_as<From, float>) {
            return static_cast<double>(x);
        } else {
            return static_cast<double>(fp_traits<From>::to_compute(x));
        }
#if CPLX_HAS_CUDA_FP16
    } else if constexpr (std_compat::same_as<To, __half>) {
        if constexpr (std_compat::same_as<From, double>) {
            return round_float_to_half(double_to_float_rto(x), mode);
        } else {
            return round_float_to_half(fp_traits<From>::to_compute(x), mode);
        }
#endif
#if CPLX_HAS_CUDA_BF16
    } else if constexpr (std_compat::same_as<To, __nv_bfloat16>) {
        if constexpr (std_compat::same_as<From, double>) {
            return round_float_to_bf16(double_to_float_rto(x), mode);
        } else {
            return round_float_to_bf16(fp_traits<From>::to_compute(x), mode);
        }
#endif
    } else {
        // To == float
        if constexpr (std_compat::same_as<From, double>) {
            return round_double_to_float(x, mode);
        } else {
            return fp_traits<From>::to_compute(x);
        }
    }
}

template <real_scalar T>
constexpr CPLX_FI T negate_scalar_exact(T x) noexcept {
#if CPLX_HAS_CUDA_FP16
    if constexpr (std_compat::same_as<T, __half>) {
        __half_raw r = x;
        r.x ^= static_cast<unsigned short>(0x8000u);
        return __half(r);
    } else
#endif
#if CPLX_HAS_CUDA_BF16
    if constexpr (std_compat::same_as<T, __nv_bfloat16>) {
        __nv_bfloat16_raw r = x;
        r.x ^= static_cast<unsigned short>(0x8000u);
        return __nv_bfloat16(r);
    } else
#endif
    if constexpr (std_compat::same_as<T, float>) {
        const std_compat::uint32_t u = std_compat::bit_cast<std_compat::uint32_t>(x) ^ 0x80000000u;
        return std_compat::bit_cast<float>(u);
    } else {
        const std_compat::uint64_t u = std_compat::bit_cast<std_compat::uint64_t>(x) ^ 0x8000000000000000ULL;
        return std_compat::bit_cast<double>(u);
    }
}

}  // namespace detail
}  // namespace cplx
