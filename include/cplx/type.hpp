#pragma once

#include <cplx/detail/config.hpp>
#include <cplx/detail/fp_traits.hpp>

// type_traits provided via <cplx/detail/fp_traits.hpp> (detail::std_compat)

namespace cplx {

template <real_scalar T>
struct alignas(2 * sizeof(T)) complex {
    using value_type = T;

    T re;
    T im;

    complex() = default;

    constexpr CPLX_HD complex(T r, T i = detail::fp_traits<T>::zero()) noexcept
        : re(r), im(i) {}

    template <real_scalar U>
        requires detail::is_widening_v<U, T>
    constexpr CPLX_HD complex(complex<U> other) noexcept
        : re(detail::convert_scalar<T>(other.re))
        , im(detail::convert_scalar<T>(other.im)) {}

    template <real_scalar U>
        requires (!detail::std_compat::same_as<U, T> && !detail::is_widening_v<U, T>)
    explicit constexpr CPLX_HD complex(complex<U> other) noexcept
        : re(detail::convert_scalar<T>(other.re, round_mode::nearest_even))
        , im(detail::convert_scalar<T>(other.im, round_mode::nearest_even)) {}

    [[nodiscard]] constexpr CPLX_HD T real() const noexcept { return re; }
    [[nodiscard]] constexpr CPLX_HD T imag() const noexcept { return im; }
    constexpr CPLX_HD void real(T r) noexcept { re = r; }
    constexpr CPLX_HD void imag(T i) noexcept { im = i; }
};

#if CPLX_HAS_CUDA_FP16
using chalf = complex<__half>;
#endif
#if CPLX_HAS_CUDA_BF16
using cbf16 = complex<__nv_bfloat16>;
#endif
using cfloat = complex<float>;
using cdouble = complex<double>;

template <real_scalar To, real_scalar From>
constexpr CPLX_FI complex<To> complex_cast(
    complex<From> z, round_mode mode = round_mode::nearest_even) noexcept {
    return complex<To>(
        detail::convert_scalar<To>(z.re, mode),
        detail::convert_scalar<To>(z.im, mode));
}

template <real_scalar T>
constexpr CPLX_FI T real(complex<T> z) noexcept {
    return z.re;
}

template <real_scalar T>
constexpr CPLX_FI T imag(complex<T> z) noexcept {
    return z.im;
}

template <real_scalar T>
constexpr CPLX_FI complex<T> conj(complex<T> z) noexcept {
    return complex<T>(z.re, detail::negate_scalar_exact(z.im));
}

}  // namespace cplx
