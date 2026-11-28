#pragma once

#include <cplx/detail/config.hpp>
#include <cplx/type.hpp>

#if !defined(CPLX_DISABLE_CUDA_TYPES) && (CPLX_NVRTC || defined(__CUDACC__) || (defined(__has_include) && __has_include(<cuComplex.h>)))
#  define CPLX_HAS_CUCOMPLEX 1
#  include <cuComplex.h>
#else
#  define CPLX_HAS_CUCOMPLEX 0
#endif

#if CPLX_HAS_LIBCUDACXX
#  include <cuda/std/complex>
#endif

#if !defined(CPLX_DISABLE_CUDA_TYPES) && (!CPLX_NVRTC || defined(CPLX_NVRTC_THRUST)) && (defined(__CUDACC__) || (defined(__has_include) && __has_include(<thrust/complex.h>)))
#  define CPLX_HAS_THRUST 1
#  if defined(min) || defined(max)
#    define CPLX_POP_MINMAX_MACROS 1
#    pragma push_macro("min")
#    pragma push_macro("max")
#    undef min
#    undef max
#  endif
#  include <thrust/complex.h>
#  if defined(CPLX_POP_MINMAX_MACROS)
#    pragma pop_macro("max")
#    pragma pop_macro("min")
#    undef CPLX_POP_MINMAX_MACROS
#  endif
#else
#  define CPLX_HAS_THRUST 0
#endif

#if !CPLX_NVRTC
#  include <complex>
#endif

namespace cplx {

#if CPLX_HAS_CUCOMPLEX
constexpr CPLX_FI cfloat from_cu(cuFloatComplex z) noexcept {
    return cfloat(z.x, z.y);
}

constexpr CPLX_FI cuFloatComplex to_cu(cfloat z) noexcept {
    return cuFloatComplex{z.re, z.im};
}

constexpr CPLX_FI cdouble from_cu(cuDoubleComplex z) noexcept {
    return cdouble(z.x, z.y);
}

constexpr CPLX_FI cuDoubleComplex to_cu(cdouble z) noexcept {
    return cuDoubleComplex{z.re, z.im};
}
#endif

#if CPLX_HAS_LIBCUDACXX
template <real_scalar T>
constexpr CPLX_FI complex<T> from_cuda_std(const cuda::std::complex<T>& z) noexcept {
    return complex<T>(z.real(), z.imag());
}

template <real_scalar T>
constexpr CPLX_FI cuda::std::complex<T> to_cuda_std(complex<T> z) noexcept {
    return cuda::std::complex<T>(z.re, z.im);
}
#endif

#if CPLX_HAS_THRUST
template <real_scalar T>
    requires (detail::std_compat::same_as<T, float> || detail::std_compat::same_as<T, double>)
constexpr CPLX_FI complex<T> from_thrust(const thrust::complex<T>& z) noexcept {
    return complex<T>(z.real(), z.imag());
}

template <real_scalar T>
    requires (detail::std_compat::same_as<T, float> || detail::std_compat::same_as<T, double>)
constexpr CPLX_FI thrust::complex<T> to_thrust(complex<T> z) noexcept {
    return thrust::complex<T>(z.re, z.im);
}
#endif

#if !CPLX_NVRTC
template <real_scalar T>
    requires (detail::std_compat::same_as<T, float> || detail::std_compat::same_as<T, double>)
constexpr CPLX_H complex<T> from_std(const std::complex<T>& z) noexcept {
    return complex<T>(z.real(), z.imag());
}

template <real_scalar T>
    requires (detail::std_compat::same_as<T, float> || detail::std_compat::same_as<T, double>)
constexpr CPLX_H std::complex<T> to_std(complex<T> z) noexcept {
    return std::complex<T>(z.re, z.im);
}
#endif

}  // namespace cplx
