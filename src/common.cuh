#pragma once

#include <cplx/c_api.h>
#include <cplx/complex.hpp>
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>
#include <cstring>
#include <string>

namespace cplx::internal {

inline thread_local char g_last_error[512] = "";

inline void set_error(const char* msg) noexcept {
    if (!msg) {
        g_last_error[0] = '\0';
        return;
    }
    std::size_t i = 0;
    for (; i + 1 < sizeof(g_last_error) && msg[i] != '\0'; ++i) {
        g_last_error[i] = msg[i];
    }
    g_last_error[i] = '\0';
}

inline int32_t fail(const char* msg, int32_t code = -1) noexcept {
    set_error(msg);
    return code;
}

inline int32_t fail_cuda(cudaError_t err, const char* what) noexcept {
    std::string s = std::string(what) + ": " + cudaGetErrorString(err);
    set_error(s.c_str());
    return static_cast<int32_t>(err);
}

inline bool is_complex_dtype(int32_t dtype) noexcept {
    return dtype == CPLX_DTYPE_CHALF || dtype == CPLX_DTYPE_CBF16 ||
           dtype == CPLX_DTYPE_CFLOAT || dtype == CPLX_DTYPE_CDOUBLE;
}

inline bool is_real_dtype(int32_t dtype) noexcept {
    return dtype == CPLX_DTYPE_F16 || dtype == CPLX_DTYPE_BF16 ||
           dtype == CPLX_DTYPE_F32 || dtype == CPLX_DTYPE_F64;
}

inline bool desc_numel(const cplx_tensor_desc_t* d, int64_t& out_numel) noexcept {
    if (!d || d->ndim < 0 || d->ndim > 8) {
        return false;
    }
    if (d->ndim == 0) {
        out_numel = 1;
        return true;
    }
    if (!d->shape) {
        return false;
    }
    int64_t n = 1;
    for (int32_t i = 0; i < d->ndim; ++i) {
        if (d->shape[i] < 0) {
            return false;
        }
        if (d->shape[i] == 0) {
            out_numel = 0;
            return true;
        }
        if (d->shape[i] > INT64_MAX / n) {
            return false;
        }
        n *= d->shape[i];
    }
    out_numel = n;
    return true;
}

struct ScopedCudaDevice {
    int prev_device = -1;
    bool switched = false;

    explicit ScopedCudaDevice(int32_t target_device) noexcept {
        if (target_device < 0) return;
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess && cur != target_device) {
            if (cudaSetDevice(target_device) == cudaSuccess) {
                prev_device = cur;
                switched = true;
            }
        }
    }

    ~ScopedCudaDevice() noexcept {
        if (switched && prev_device >= 0) {
            cudaSetDevice(prev_device);
        }
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

inline bool same_device(const cplx_tensor_desc_t* a, const cplx_tensor_desc_t* b) noexcept {
    if (!a || !b) return true;
    return a->device_id == b->device_id;
}

inline bool desc_is_contiguous(const cplx_tensor_desc_t* d) noexcept {
    if (!d) {
        return false;
    }
    int64_t n = 0;
    if (!desc_numel(d, n)) {
        return false;
    }
    if (n == 0 || !d->strides || d->ndim <= 0) {
        return true;
    }
    int64_t expected = 1;
    for (int32_t i = d->ndim - 1; i >= 0; --i) {
        if (d->shape[i] != 1 && d->strides[i] != expected) {
            return false;
        }
        expected *= d->shape[i];
    }
    return true;
}

inline bool same_shape(const cplx_tensor_desc_t* a, const cplx_tensor_desc_t* b) noexcept {
    if (!a || !b || a->ndim != b->ndim) {
        return false;
    }
    for (int32_t i = 0; i < a->ndim; ++i) {
        if (a->shape[i] != b->shape[i]) {
            return false;
        }
    }
    return true;
}

inline bool validate_contiguous_tensor(
    const cplx_tensor_desc_t* d, const char* name, int64_t& out_numel) noexcept {
    if (!d) {
        set_error((std::string(name) + " descriptor is null").c_str());
        return false;
    }
    if (!desc_numel(d, out_numel)) {
        set_error((std::string(name) + " has invalid ndim or shape").c_str());
        return false;
    }
    if (out_numel > 0 && !d->data) {
        set_error((std::string(name) + " data pointer is null").c_str());
        return false;
    }
    if (!desc_is_contiguous(d)) {
        set_error((std::string(name) + " must be row-major contiguous").c_str());
        return false;
    }
    return true;
}

// Unified device load/store in float2 or cfloat / cdouble
template <typename StorageT>
struct storage_io;

template <>
struct storage_io<float> {
    static __device__ __forceinline__ float load(const float* p) { return *p; }
    static __device__ __forceinline__ void store(float* p, float v) { *p = v; }
};

template <>
struct storage_io<__half> {
    static __device__ __forceinline__ float load(const __half* p) { return __half2float(*p); }
    static __device__ __forceinline__ void store(__half* p, float v) { *p = __float2half_rn(v); }
};

template <>
struct storage_io<__nv_bfloat16> {
    static __device__ __forceinline__ float load(const __nv_bfloat16* p) { return __bfloat162float(*p); }
    static __device__ __forceinline__ void store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
};

template <>
struct storage_io<double> {
    static __device__ __forceinline__ float load(const double* p) { return static_cast<float>(*p); }
    static __device__ __forceinline__ void store(double* p, float v) { *p = static_cast<double>(v); }
};

template <typename StorageZ>
struct cplx_io;

template <>
struct cplx_io<cplx::cfloat> {
    using compute_t = cplx::cfloat;
    static __device__ __forceinline__ compute_t load(const cplx::cfloat* p) { return *p; }
    static __device__ __forceinline__ void store(cplx::cfloat* p, compute_t v) { *p = v; }
};

template <>
struct cplx_io<cplx::chalf> {
    using compute_t = cplx::cfloat;
    static __device__ __forceinline__ compute_t load(const cplx::chalf* p) {
        const __half2 h2 = *reinterpret_cast<const __half2*>(p);
        const float2 f2 = __half22float2(h2);
        return cplx::cfloat(f2.x, f2.y);
    }
    static __device__ __forceinline__ void store(cplx::chalf* p, compute_t v) {
        *reinterpret_cast<__half2*>(p) = __float22half2_rn(make_float2(v.re, v.im));
    }
};

template <>
struct cplx_io<cplx::cbf16> {
    using compute_t = cplx::cfloat;
    static __device__ __forceinline__ compute_t load(const cplx::cbf16* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        return cplx::cfloat(__bfloat162float(p->re), __bfloat162float(p->im));
#else
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(p);
        const float2 f2 = __bfloat1622float2(b2);
        return cplx::cfloat(f2.x, f2.y);
#endif
    }
    static __device__ __forceinline__ void store(cplx::cbf16* p, compute_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        *p = cplx::cbf16(__float2bfloat16_rn(v.re), __float2bfloat16_rn(v.im));
#else
        *reinterpret_cast<__nv_bfloat162*>(p) = __float22bfloat162_rn(make_float2(v.re, v.im));
#endif
    }
};

template <>
struct cplx_io<cplx::cdouble> {
    using compute_t = cplx::cdouble;
    static __device__ __forceinline__ compute_t load(const cplx::cdouble* p) { return *p; }
    static __device__ __forceinline__ void store(cplx::cdouble* p, compute_t v) { *p = v; }
};

inline bool parse_axis_broadcast(const cplx_tensor_desc_t* big,
                                 const cplx_tensor_desc_t* small,
                                 int64_t& len_out,
                                 int64_t& inner_out) noexcept {
    int64_t sn = 0;
    if (!validate_contiguous_tensor(small, "bias", sn) || sn <= 0) return false;
    if (sn == 1) {
        len_out = 1;
        inner_out = 1;
        return true;
    }
    if (small->ndim == 1) {
        if (big->ndim < 1 || big->shape[big->ndim - 1] != sn) {
            set_error("1D bias tensor must be [1] or match last dimension");
            return false;
        }
        len_out = sn;
        inner_out = 1;
        return true;
    }
    if (small->ndim != big->ndim) {
        set_error("broadcast tensor ndim must be 1 or match output ndim");
        return false;
    }
    int32_t match_dim = -1;
    for (int32_t d = 0; d < big->ndim; ++d) {
        if (small->shape[d] > 1) {
            if (match_dim != -1 || small->shape[d] != big->shape[d]) {
                set_error("broadcast tensor must have a single non-unit axis matching output dim");
                return false;
            }
            match_dim = d;
        }
    }
    if (match_dim == -1) {
        len_out = 1;
        inner_out = 1;
        return true;
    }
    len_out = big->shape[match_dim];
    int64_t inner = 1;
    for (int32_t j = match_dim + 1; j < big->ndim; ++j) {
        inner *= big->shape[j];
    }
    inner_out = inner;
    return true;
}

}  // namespace cplx::internal
