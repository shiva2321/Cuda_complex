#pragma once

#include <cplx/detail/backend.hpp>
#include <cplx/detail/config.hpp>
#include <cplx/detail/fp_traits.hpp>
#include <cplx/type.hpp>

namespace cplx {
namespace detail {

template <typename T>
struct normal_floor;

#if CPLX_HAS_CUDA_FP16
template <>
struct normal_floor<__half> {
    CPLX_HD CPLX_FI static float value() noexcept { return 6.103515625e-5f; }
};
#endif

#if CPLX_HAS_CUDA_BF16
template <>
struct normal_floor<__nv_bfloat16> {
    CPLX_HD CPLX_FI static float value() noexcept { return math<float>::min_normal(); }
};
#endif

template <>
struct normal_floor<float> {
    CPLX_HD CPLX_FI static float value() noexcept { return math<float>::min_normal(); }
};

template <>
struct normal_floor<double> {
    CPLX_HD CPLX_FI static double value() noexcept { return math<double>::min_normal(); }
};

}  // namespace detail

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI bool isfinite(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using M = detail::math<typename F::compute_t>;
    return M::is_finite(F::to_compute(z.real())) && M::is_finite(F::to_compute(z.imag()));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI bool isinf(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using M = detail::math<typename F::compute_t>;
    return M::is_inf(F::to_compute(z.real())) || M::is_inf(F::to_compute(z.imag()));
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI bool isnan(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using M = detail::math<typename F::compute_t>;
    const auto x = F::to_compute(z.real());
    const auto y = F::to_compute(z.imag());
    if (M::is_inf(x) || M::is_inf(y)) {
        return false;
    }
    return M::is_nan(x) || M::is_nan(y);
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI bool isnormal(const complex<T>& z) noexcept {
    using F = detail::fp_traits<T>;
    using M = detail::math<typename F::compute_t>;
    const auto x = F::to_compute(z.real());
    const auto y = F::to_compute(z.imag());
    if (!M::is_finite(x) || !M::is_finite(y)) {
        return false;
    }
    const auto nf = detail::normal_floor<T>::value();
    return M::fabs(x) >= nf || M::fabs(y) >= nf;
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI bool operator==(const complex<T>& a, const complex<T>& b) noexcept {
    using F = detail::fp_traits<T>;
    return F::to_compute(a.real()) == F::to_compute(b.real()) &&
           F::to_compute(a.imag()) == F::to_compute(b.imag());
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI bool operator==(const complex<T>& a, const T& b) noexcept {
    using F = detail::fp_traits<T>;
    return F::to_compute(a.real()) == F::to_compute(b) &&
           F::to_compute(a.imag()) == F::compute_t(0);
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI bool operator==(const T& a, const complex<T>& b) noexcept {
    return b == a;
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI bool operator!=(const complex<T>& a, const complex<T>& b) noexcept {
    return !(a == b);
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI bool operator!=(const complex<T>& a, const T& b) noexcept {
    return !(a == b);
}

template <real_scalar T>
[[nodiscard]] CPLX_HD CPLX_FI bool operator!=(const T& a, const complex<T>& b) noexcept {
    return !(a == b);
}

}  // namespace cplx
