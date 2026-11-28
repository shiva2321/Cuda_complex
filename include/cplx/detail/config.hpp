#pragma once

#if !defined(__CUDACC__) && !defined(__CUDACC_RTC__) && (defined(__FAST_MATH__) || defined(_M_FP_FAST))
#  error "cplx requires IEEE-754 floating-point semantics; -ffast-math / /fp:fast is not supported"
#endif

#if defined(CPLX_DISABLE_CUDA_TYPES)
#  define CPLX_HAS_CUDA_FP16 0
#  define CPLX_HAS_CUDA_BF16 0
#  define CPLX_HAS_LIBCUDACXX 0
#elif defined(__CUDACC__) || defined(__CUDACC_RTC__)
#  define CPLX_HAS_CUDA_FP16 1
#  define CPLX_HAS_CUDA_BF16 1
#  define CPLX_HAS_LIBCUDACXX 1
#else
#  if defined(__has_include)
#    if __has_include(<cuda_fp16.h>)
#      define CPLX_HAS_CUDA_FP16 1
#    else
#      define CPLX_HAS_CUDA_FP16 0
#    endif
#    if __has_include(<cuda_bf16.h>)
#      define CPLX_HAS_CUDA_BF16 1
#    else
#      define CPLX_HAS_CUDA_BF16 0
#    endif
#    if __has_include(<cuda/std/bit>) && __has_include(<cuda/std/type_traits>)
#      define CPLX_HAS_LIBCUDACXX 1
#    else
#      define CPLX_HAS_LIBCUDACXX 0
#    endif
#  else
#    define CPLX_HAS_CUDA_FP16 0
#    define CPLX_HAS_CUDA_BF16 0
#    define CPLX_HAS_LIBCUDACXX 0
#  endif
#endif

#if defined(_MSVC_LANG)
#  define CPLX_DETAIL_CPP_STD _MSVC_LANG
#else
#  define CPLX_DETAIL_CPP_STD __cplusplus
#endif

#if CPLX_DETAIL_CPP_STD < 202002L
#  error "CudaComplex requires C++20 (compile with -std=c++20)"
#endif

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#  define CPLX_HD __host__ __device__
#  define CPLX_D __device__
#  define CPLX_H __host__
#  define CPLX_FI __host__ __device__ __forceinline__
#else
#  define CPLX_HD
#  define CPLX_D
#  define CPLX_H
#  if defined(_MSC_VER)
#    define CPLX_FI __forceinline
#  elif defined(__GNUC__) || defined(__clang__)
#    define CPLX_FI __attribute__((always_inline)) inline
#  else
#    define CPLX_FI inline
#  endif
#endif

#if defined(__CUDA_ARCH__)
#  define CPLX_DEVICE_CODE 1
#else
#  define CPLX_DEVICE_CODE 0
#endif

#if defined(__CUDACC_RTC__)
#  define CPLX_NVRTC 1
#else
#  define CPLX_NVRTC 0
#endif
