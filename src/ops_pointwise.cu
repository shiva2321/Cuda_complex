#include "common.cuh"
#include <cplx/c_api.h>
#include <cplx/complex.hpp>
#include <cmath>

namespace {

template <typename C>
struct real_of;
template <>
struct real_of<cplx::cfloat> { using type = float; };
template <>
struct real_of<cplx::cdouble> { using type = double; };

template <typename R>
__device__ __forceinline__ R safe_hypot(R x, R y) {
    if constexpr (sizeof(R) == 8) {
        return hypot(x, y);
    } else {
        return hypotf(x, y);
    }
}

// --- modReLU forward & backward ---

template <typename Z, typename BiasR>
__global__ void modrelu_fwd_kernel(const Z* __restrict__ z,
                                   const BiasR* __restrict__ bias,
                                   int64_t bias_stride_d,
                                   Z* __restrict__ out,
                                   int64_t n,
                                   float eps) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const C zi = cplx::internal::cplx_io<Z>::load(z + i);
    const R b = static_cast<R>(cplx::internal::storage_io<BiasR>::load(
        bias + (bias_stride_d == 1 ? 0 : (i % bias_stride_d))));
    const R r = safe_hypot(zi.re, zi.im);
    const R s = r + b;
    const R q = r + static_cast<R>(eps);
    const R scale = (s > R(0) && q > R(0)) ? (s / q) : R(0);
    cplx::internal::cplx_io<Z>::store(out + i, C(zi.re * scale, zi.im * scale));
}

template <typename Z, typename BiasR>
__global__ void modrelu_bwd_kernel(const Z* __restrict__ grad_out,
                                   const Z* __restrict__ z,
                                   const BiasR* __restrict__ bias,
                                   int64_t bias_stride_d,
                                   Z* __restrict__ grad_z,
                                   float* __restrict__ grad_bias_f32, /* nullable; size bias_stride_d */
                                   int64_t n,
                                   float eps) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;

    __shared__ float smem_bias[256];
    float local_db = 0.0f;

    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool scalar_bias = (bias_stride_d == 1);

    if (i < n) {
        const C zi = cplx::internal::cplx_io<Z>::load(z + i);
        const C g = cplx::internal::cplx_io<Z>::load(grad_out + i);
        const int64_t b_idx = scalar_bias ? 0 : (i % bias_stride_d);
        const R b = static_cast<R>(cplx::internal::storage_io<BiasR>::load(bias + b_idx));
        const R r = safe_hypot(zi.re, zi.im);
        const R s = r + b;
        const R q = r + static_cast<R>(eps);

        if (s > R(0) && q > R(0)) {
            const R alpha = s / q;
            const R g_dot_z = g.re * zi.re + g.im * zi.im;
            const R rad_coeff = (r > R(0)) ? ((g_dot_z * (static_cast<R>(eps) - b)) / (q * q * r)) : R(0);
            cplx::internal::cplx_io<Z>::store(
                grad_z + i,
                C(alpha * g.re + rad_coeff * zi.re, alpha * g.im + rad_coeff * zi.im));
            const float db = static_cast<float>(g_dot_z / q);
            if (grad_bias_f32 != nullptr) {
                if (scalar_bias) {
                    local_db = db;
                } else {
                    atomicAdd(grad_bias_f32 + b_idx, db);
                }
            }
        } else {
            cplx::internal::cplx_io<Z>::store(grad_z + i, C(R(0), R(0)));
        }
    }

    if (grad_bias_f32 != nullptr && scalar_bias) {
        smem_bias[threadIdx.x] = local_db;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                smem_bias[threadIdx.x] += smem_bias[threadIdx.x + stride];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0 && smem_bias[0] != 0.0f) {
            atomicAdd(grad_bias_f32, smem_bias[0]);
        }
    }
}

template <typename BiasR>
__global__ void copy_f32_to_storage_kernel(const float* __restrict__ src,
                                           BiasR* __restrict__ dst,
                                           int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        cplx::internal::storage_io<BiasR>::store(dst + i, src[i]);
    }
}

// --- cardioid forward & backward ---

template <typename Z>
__global__ void cardioid_fwd_kernel(const Z* __restrict__ z,
                                    Z* __restrict__ out,
                                    int64_t n,
                                    float eps) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const C zi = cplx::internal::cplx_io<Z>::load(z + i);
    const R r = safe_hypot(zi.re, zi.im);
    const R q = r + static_cast<R>(eps);
    const R c = (q > R(0)) ? (R(0.5) * (R(1) + zi.re / q)) : R(0.5);
    cplx::internal::cplx_io<Z>::store(out + i, C(c * zi.re, c * zi.im));
}

template <typename Z>
__global__ void cardioid_bwd_kernel(const Z* __restrict__ grad_out,
                                    const Z* __restrict__ z,
                                    Z* __restrict__ grad_z,
                                    int64_t n,
                                    float eps) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const C zi = cplx::internal::cplx_io<Z>::load(z + i);
    const C g = cplx::internal::cplx_io<Z>::load(grad_out + i);
    const R r = safe_hypot(zi.re, zi.im);
    const R q = r + static_cast<R>(eps);
    if (r == R(0) || q == R(0)) {
        cplx::internal::cplx_io<Z>::store(grad_z + i, C(R(0.5) * g.re, R(0.5) * g.im));
        return;
    }
    const R c = R(0.5) * (R(1) + zi.re / q);
    const R g_dot_z_half = R(0.5) * (g.re * zi.re + g.im * zi.im) / q;
    const R inv_qr = R(1) / (q * r);
    const R gx = c * g.re + g_dot_z_half * (R(1) - (zi.re * zi.re) * inv_qr);
    const R gy = c * g.im - g_dot_z_half * ((zi.re * zi.im) * inv_qr);
    cplx::internal::cplx_io<Z>::store(grad_z + i, C(gx, gy));
}

// --- zReLU & CReLU ---

template <typename Z>
__global__ void zrelu_fwd_kernel(const Z* __restrict__ z, Z* __restrict__ out, int64_t n) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const C zi = cplx::internal::cplx_io<Z>::load(z + i);
    const bool keep = (zi.re > R(0)) && (zi.im > R(0));
    cplx::internal::cplx_io<Z>::store(out + i, keep ? zi : C(R(0), R(0)));
}

template <typename Z>
__global__ void zrelu_bwd_kernel(const Z* __restrict__ grad_out,
                                 const Z* __restrict__ z,
                                 Z* __restrict__ grad_z,
                                 int64_t n) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const C zi = cplx::internal::cplx_io<Z>::load(z + i);
    const bool keep = (zi.re > R(0)) && (zi.im > R(0));
    const C g = keep ? cplx::internal::cplx_io<Z>::load(grad_out + i) : C(R(0), R(0));
    cplx::internal::cplx_io<Z>::store(grad_z + i, g);
}

template <typename Z>
__global__ void crelu_fwd_kernel(const Z* __restrict__ z, Z* __restrict__ out, int64_t n) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const C zi = cplx::internal::cplx_io<Z>::load(z + i);
    cplx::internal::cplx_io<Z>::store(out + i, C(zi.re > R(0) ? zi.re : R(0), zi.im > R(0) ? zi.im : R(0)));
}

template <typename Z>
__global__ void crelu_bwd_kernel(const Z* __restrict__ grad_out,
                                 const Z* __restrict__ z,
                                 Z* __restrict__ grad_z,
                                 int64_t n) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const C zi = cplx::internal::cplx_io<Z>::load(z + i);
    const C g = cplx::internal::cplx_io<Z>::load(grad_out + i);
    cplx::internal::cplx_io<Z>::store(grad_z + i, C(zi.re > R(0) ? g.re : R(0), zi.im > R(0) ? g.im : R(0)));
}

// --- Complex Rotary (z * (cos + i*sin)), supporting exact match or inner-dim broadcast ---

template <typename Z, typename CS, bool Backward>
__global__ void rotary_kernel(const Z* __restrict__ z_or_g,
                              const CS* __restrict__ cos_t,
                              const CS* __restrict__ sin_t,
                              Z* __restrict__ out,
                              int64_t n,
                              int64_t cs_len) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const int64_t cs_idx = (cs_len == n) ? i : (i % cs_len);
    const C a = cplx::internal::cplx_io<Z>::load(z_or_g + i);
    const R c = static_cast<R>(cplx::internal::storage_io<CS>::load(cos_t + cs_idx));
    const R s = static_cast<R>(cplx::internal::storage_io<CS>::load(sin_t + cs_idx));

    if constexpr (!Backward) {
        cplx::internal::cplx_io<Z>::store(out + i, C(a.re * c - a.im * s, a.re * s + a.im * c));
    } else {
        cplx::internal::cplx_io<Z>::store(out + i, C(a.re * c + a.im * s, -a.re * s + a.im * c));
    }
}

// --- Planar split & 4M Tensor-Core combine ---

template <typename Z, typename OutR>
__global__ void split_to_planar_kernel(const Z* __restrict__ z,
                                       OutR* __restrict__ out_re,
                                       OutR* __restrict__ out_im,
                                       int64_t n) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const C zi = cplx::internal::cplx_io<Z>::load(z + i);
    cplx::internal::storage_io<OutR>::store(out_re + i, static_cast<float>(zi.re));
    cplx::internal::storage_io<OutR>::store(out_im + i, static_cast<float>(zi.im));
}

template <typename InR, typename OutZ>
__global__ void combine_4m_kernel(const InR* __restrict__ p_rr,
                                  const InR* __restrict__ p_ii,
                                  const InR* __restrict__ p_ri,
                                  const InR* __restrict__ p_ir,
                                  const OutZ* __restrict__ bias_opt,
                                  int64_t bias_len,
                                  int64_t bias_inner,
                                  OutZ* __restrict__ out_z,
                                  int64_t n) {
    using C = typename cplx::internal::cplx_io<OutZ>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const float rr = cplx::internal::storage_io<InR>::load(p_rr + i);
    const float ii = cplx::internal::storage_io<InR>::load(p_ii + i);
    const float ri = cplx::internal::storage_io<InR>::load(p_ri + i);
    const float ir = cplx::internal::storage_io<InR>::load(p_ir + i);

    R re = static_cast<R>(rr - ii);
    R im = static_cast<R>(ri + ir);
    if (bias_opt != nullptr && bias_len > 0) {
        const int64_t b_idx = (bias_inner == 1) ? (i % bias_len) : ((i / bias_inner) % bias_len);
        const C b = cplx::internal::cplx_io<OutZ>::load(bias_opt + b_idx);
        re += b.re;
        im += b.im;
    }
    cplx::internal::cplx_io<OutZ>::store(out_z + i, C(re, im));
}

inline int grid_for(int64_t n, int threads = 256) noexcept {
    return static_cast<int>((n + threads - 1) / threads);
}

template <typename Fn>
int32_t dispatch_complex_only(int32_t dtype, Fn&& fn) noexcept {
    switch (dtype) {
        case CPLX_DTYPE_CHALF:   return fn(cplx::chalf{});
        case CPLX_DTYPE_CBF16:   return fn(cplx::cbf16{});
        case CPLX_DTYPE_CFLOAT:  return fn(cplx::cfloat{});
        case CPLX_DTYPE_CDOUBLE: return fn(cplx::cdouble{});
        default: return cplx::internal::fail("expected complex dtype (chalf/cbf16/cfloat/cdouble)");
    }
}

template <typename Z, typename Fn>
int32_t dispatch_real_dtype(int32_t rdtype, Fn&& fn) noexcept {
    switch (rdtype) {
        case CPLX_DTYPE_F16:  return fn(Z{}, __half{});
        case CPLX_DTYPE_BF16: return fn(Z{}, __nv_bfloat16{});
        case CPLX_DTYPE_F32:  return fn(Z{}, float{});
        case CPLX_DTYPE_F64:  return fn(Z{}, double{});
        default: return cplx::internal::fail("expected real dtype (f16/bf16/f32/f64)");
    }
}

bool check_last_dim_broadcast(const cplx_tensor_desc_t* big,
                              const cplx_tensor_desc_t* small,
                              int64_t& small_len) noexcept {
    if (!cplx::internal::validate_contiguous_tensor(small, "aux", small_len)) {
        return false;
    }
    if (small_len == 1) {
        return true;
    }
    if (small->ndim != 1 || big->ndim < 1 || big->shape[big->ndim - 1] != small_len) {
        cplx::internal::set_error("broadcast tensor must be [1] or match last dimension");
        return false;
    }
    return true;
}

}  // namespace

extern "C" {

CPLX_API const char* cplx_last_error(void) {
    return cplx::internal::g_last_error;
}

CPLX_API void cplx_clear_error(void) {
    cplx::internal::g_last_error[0] = '\0';
}

CPLX_API int32_t cplx_modrelu_fwd(const cplx_tensor_desc_t* z,
                                  const cplx_tensor_desc_t* bias,
                                  const cplx_tensor_desc_t* out,
                                  float eps,
                                  void* stream_ptr) {
    int64_t n = 0, n_out = 0, bias_len = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", n_out) ||
        !check_last_dim_broadcast(z, bias, bias_len)) {
        return -1;
    }
    if (!cplx::internal::same_shape(z, out) || z->dtype != out->dtype) {
        return cplx::internal::fail("z and out must match shape and dtype");
    }
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex_only(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        return dispatch_real_dtype<Z>(bias->dtype, [&](auto, auto btag) {
            using B = decltype(btag);
            modrelu_fwd_kernel<Z, B><<<grid_for(n), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(z->data),
                reinterpret_cast<const B*>(bias->data),
                bias_len,
                reinterpret_cast<Z*>(out->data),
                n,
                eps);
            const cudaError_t err = cudaGetLastError();
            return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "modrelu_fwd_kernel");
        });
    });
}

CPLX_API int32_t cplx_modrelu_bwd(const cplx_tensor_desc_t* grad_out,
                                  const cplx_tensor_desc_t* z,
                                  const cplx_tensor_desc_t* bias,
                                  const cplx_tensor_desc_t* grad_z,
                                  const cplx_tensor_desc_t* grad_bias,
                                  float eps,
                                  void* stream_ptr) {
    int64_t n = 0, n_g = 0, n_gz = 0, bias_len = 0, gb_len = 0;
    if (!cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", n_g) ||
        !cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(grad_z, "grad_z", n_gz) ||
        !check_last_dim_broadcast(z, bias, bias_len)) {
        return -1;
    }
    if (!cplx::internal::same_shape(z, grad_out) || !cplx::internal::same_shape(z, grad_z) ||
        z->dtype != grad_out->dtype || z->dtype != grad_z->dtype) {
        return cplx::internal::fail("grad_out, z, and grad_z must match shape and dtype");
    }
    if (grad_bias != nullptr) {
        if (!cplx::internal::validate_contiguous_tensor(grad_bias, "grad_bias", gb_len) ||
            gb_len != bias_len || grad_bias->dtype != bias->dtype) {
            return cplx::internal::fail("grad_bias must match bias shape and dtype");
        }
    }
    if (n == 0) {
        if (grad_bias != nullptr && gb_len > 0) {
            cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
            cudaMemsetAsync(grad_bias->data, 0, static_cast<size_t>(gb_len) * 4, stream);
        }
        return 0;
    }

    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    float* tmp_gb = nullptr;
    if (grad_bias != nullptr) {
        if (bias->dtype == CPLX_DTYPE_F32) {
            tmp_gb = reinterpret_cast<float*>(grad_bias->data);
            cudaMemsetAsync(tmp_gb, 0, static_cast<size_t>(bias_len) * sizeof(float), stream);
        } else {
            cudaError_t alloc_err = cudaMallocAsync(&tmp_gb, static_cast<size_t>(bias_len) * sizeof(float), stream);
            if (alloc_err != cudaSuccess) {
                return cplx::internal::fail_cuda(alloc_err, "cudaMallocAsync grad_bias");
            }
            cudaMemsetAsync(tmp_gb, 0, static_cast<size_t>(bias_len) * sizeof(float), stream);
        }
    }

    const int32_t rc = dispatch_complex_only(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        return dispatch_real_dtype<Z>(bias->dtype, [&](auto, auto btag) {
            using B = decltype(btag);
            modrelu_bwd_kernel<Z, B><<<grid_for(n), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(grad_out->data),
                reinterpret_cast<const Z*>(z->data),
                reinterpret_cast<const B*>(bias->data),
                bias_len,
                reinterpret_cast<Z*>(grad_z->data),
                tmp_gb,
                n,
                eps);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) {
                return cplx::internal::fail_cuda(err, "modrelu_bwd_kernel");
            }
            if (grad_bias != nullptr && bias->dtype != CPLX_DTYPE_F32) {
                copy_f32_to_storage_kernel<B><<<grid_for(bias_len), 256, 0, stream>>>(
                    tmp_gb, reinterpret_cast<B*>(grad_bias->data), bias_len);
                const cudaError_t c_err = cudaGetLastError();
                if (c_err != cudaSuccess) {
                    return cplx::internal::fail_cuda(c_err, "copy_f32_to_storage_kernel");
                }
            }
            return 0;
        });
    });

    if (tmp_gb != nullptr && bias->dtype != CPLX_DTYPE_F32) {
        cudaFreeAsync(tmp_gb, stream);
    }
    return rc;
}

CPLX_API int32_t cplx_cardioid_fwd(const cplx_tensor_desc_t* z,
                                   const cplx_tensor_desc_t* out,
                                   float eps,
                                   void* stream_ptr) {
    int64_t n = 0, n_out = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", n_out)) {
        return -1;
    }
    if (!cplx::internal::same_shape(z, out) || z->dtype != out->dtype) {
        return cplx::internal::fail("z and out must match shape and dtype");
    }
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex_only(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        cardioid_fwd_kernel<Z><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(z->data), reinterpret_cast<Z*>(out->data), n, eps);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "cardioid_fwd_kernel");
    });
}

CPLX_API int32_t cplx_cardioid_bwd(const cplx_tensor_desc_t* grad_out,
                                   const cplx_tensor_desc_t* z,
                                   const cplx_tensor_desc_t* grad_z,
                                   float eps,
                                   void* stream_ptr) {
    int64_t n = 0, n_g = 0, n_gz = 0;
    if (!cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", n_g) ||
        !cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(grad_z, "grad_z", n_gz)) {
        return -1;
    }
    if (!cplx::internal::same_shape(z, grad_out) || !cplx::internal::same_shape(z, grad_z) ||
        z->dtype != grad_out->dtype || z->dtype != grad_z->dtype) {
        return cplx::internal::fail("grad_out, z, and grad_z must match shape and dtype");
    }
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex_only(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        cardioid_bwd_kernel<Z><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grad_out->data),
            reinterpret_cast<const Z*>(z->data),
            reinterpret_cast<Z*>(grad_z->data),
            n,
            eps);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "cardioid_bwd_kernel");
    });
}

CPLX_API int32_t cplx_zrelu_fwd(const cplx_tensor_desc_t* z,
                                const cplx_tensor_desc_t* out,
                                void* stream_ptr) {
    int64_t n = 0, n_out = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", n_out)) {
        return -1;
    }
    if (!cplx::internal::same_shape(z, out) || z->dtype != out->dtype) {
        return cplx::internal::fail("z and out must match shape and dtype");
    }
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex_only(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        zrelu_fwd_kernel<Z><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(z->data), reinterpret_cast<Z*>(out->data), n);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "zrelu_fwd_kernel");
    });
}

CPLX_API int32_t cplx_zrelu_bwd(const cplx_tensor_desc_t* grad_out,
                                const cplx_tensor_desc_t* z,
                                const cplx_tensor_desc_t* grad_z,
                                void* stream_ptr) {
    int64_t n = 0, n_g = 0, n_gz = 0;
    if (!cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", n_g) ||
        !cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(grad_z, "grad_z", n_gz)) {
        return -1;
    }
    if (!cplx::internal::same_shape(z, grad_out) || !cplx::internal::same_shape(z, grad_z) ||
        z->dtype != grad_out->dtype || z->dtype != grad_z->dtype) {
        return cplx::internal::fail("grad_out, z, and grad_z must match shape and dtype");
    }
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex_only(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        zrelu_bwd_kernel<Z><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grad_out->data),
            reinterpret_cast<const Z*>(z->data),
            reinterpret_cast<Z*>(grad_z->data),
            n);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "zrelu_bwd_kernel");
    });
}

CPLX_API int32_t cplx_crelu_fwd(const cplx_tensor_desc_t* z,
                                const cplx_tensor_desc_t* out,
                                void* stream_ptr) {
    int64_t n = 0, n_out = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", n_out)) {
        return -1;
    }
    if (!cplx::internal::same_shape(z, out) || z->dtype != out->dtype) {
        return cplx::internal::fail("z and out must match shape and dtype");
    }
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex_only(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        crelu_fwd_kernel<Z><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(z->data), reinterpret_cast<Z*>(out->data), n);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "crelu_fwd_kernel");
    });
}

CPLX_API int32_t cplx_crelu_bwd(const cplx_tensor_desc_t* grad_out,
                                const cplx_tensor_desc_t* z,
                                const cplx_tensor_desc_t* grad_z,
                                void* stream_ptr) {
    int64_t n = 0, n_g = 0, n_gz = 0;
    if (!cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", n_g) ||
        !cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(grad_z, "grad_z", n_gz)) {
        return -1;
    }
    if (!cplx::internal::same_shape(z, grad_out) || !cplx::internal::same_shape(z, grad_z) ||
        z->dtype != grad_out->dtype || z->dtype != grad_z->dtype) {
        return cplx::internal::fail("grad_out, z, and grad_z must match shape and dtype");
    }
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex_only(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        crelu_bwd_kernel<Z><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grad_out->data),
            reinterpret_cast<const Z*>(z->data),
            reinterpret_cast<Z*>(grad_z->data),
            n);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "crelu_bwd_kernel");
    });
}

CPLX_API int32_t cplx_rotary_fwd(const cplx_tensor_desc_t* z,
                                 const cplx_tensor_desc_t* cos_t,
                                 const cplx_tensor_desc_t* sin_t,
                                 const cplx_tensor_desc_t* out,
                                 void* stream_ptr) {
    int64_t n = 0, n_out = 0, cs_len = 0, s_len = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", n_out) ||
        !cplx::internal::validate_contiguous_tensor(cos_t, "cos_t", cs_len) ||
        !cplx::internal::validate_contiguous_tensor(sin_t, "sin_t", s_len)) {
        return -1;
    }
    if (!cplx::internal::same_shape(z, out) || z->dtype != out->dtype) {
        return cplx::internal::fail("z and out must match shape and dtype");
    }
    if (cs_len != s_len || cos_t->dtype != sin_t->dtype) {
        return cplx::internal::fail("cos_t and sin_t must match shape and dtype");
    }
    if (n == 0) return 0;
    if (cs_len <= 0 || (n % cs_len) != 0) {
        return cplx::internal::fail("cos_t and sin_t must evenly tile inner dims of z");
    }
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex_only(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        return dispatch_real_dtype<Z>(cos_t->dtype, [&](auto, auto rtag) {
            using R = decltype(rtag);
            rotary_kernel<Z, R, false><<<grid_for(n), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(z->data),
                reinterpret_cast<const R*>(cos_t->data),
                reinterpret_cast<const R*>(sin_t->data),
                reinterpret_cast<Z*>(out->data),
                n,
                cs_len);
            const cudaError_t err = cudaGetLastError();
            return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "rotary_fwd_kernel");
        });
    });
}

CPLX_API int32_t cplx_rotary_bwd(const cplx_tensor_desc_t* grad_out,
                                 const cplx_tensor_desc_t* z,
                                 const cplx_tensor_desc_t* cos_t,
                                 const cplx_tensor_desc_t* sin_t,
                                 const cplx_tensor_desc_t* grad_z,
                                 void* stream_ptr) {
    (void)z;
    int64_t n = 0, n_gz = 0, cs_len = 0, s_len = 0;
    if (!cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", n) ||
        !cplx::internal::validate_contiguous_tensor(grad_z, "grad_z", n_gz) ||
        !cplx::internal::validate_contiguous_tensor(cos_t, "cos_t", cs_len) ||
        !cplx::internal::validate_contiguous_tensor(sin_t, "sin_t", s_len)) {
        return -1;
    }
    if (!cplx::internal::same_shape(grad_out, grad_z) || grad_out->dtype != grad_z->dtype) {
        return cplx::internal::fail("grad_out and grad_z must match shape and dtype");
    }
    if (cs_len != s_len || cos_t->dtype != sin_t->dtype) {
        return cplx::internal::fail("cos_t and sin_t must match shape and dtype");
    }
    if (n == 0) return 0;
    if (cs_len <= 0 || (n % cs_len) != 0) {
        return cplx::internal::fail("cos_t and sin_t must evenly tile inner dims");
    }
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex_only(grad_out->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        return dispatch_real_dtype<Z>(cos_t->dtype, [&](auto, auto rtag) {
            using R = decltype(rtag);
            rotary_kernel<Z, R, true><<<grid_for(n), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(grad_out->data),
                reinterpret_cast<const R*>(cos_t->data),
                reinterpret_cast<const R*>(sin_t->data),
                reinterpret_cast<Z*>(grad_z->data),
                n,
                cs_len);
            const cudaError_t err = cudaGetLastError();
            return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "rotary_bwd_kernel");
        });
    });
}

CPLX_API int32_t cplx_split_to_planar(const cplx_tensor_desc_t* z,
                                      const cplx_tensor_desc_t* out_re,
                                      const cplx_tensor_desc_t* out_im,
                                      void* stream_ptr) {
    int64_t n = 0, n_re = 0, n_im = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(out_re, "out_re", n_re) ||
        !cplx::internal::validate_contiguous_tensor(out_im, "out_im", n_im)) {
        return -1;
    }
    if (!cplx::internal::same_shape(z, out_re) || !cplx::internal::same_shape(z, out_im) ||
        out_re->dtype != out_im->dtype) {
        return cplx::internal::fail("out_re and out_im must match z shape and share real dtype");
    }
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex_only(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        return dispatch_real_dtype<Z>(out_re->dtype, [&](auto, auto rtag) {
            using OutR = decltype(rtag);
            split_to_planar_kernel<Z, OutR><<<grid_for(n), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(z->data),
                reinterpret_cast<OutR*>(out_re->data),
                reinterpret_cast<OutR*>(out_im->data),
                n);
            const cudaError_t err = cudaGetLastError();
            return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "split_to_planar_kernel");
        });
    });
}

CPLX_API int32_t cplx_combine_4m(const cplx_tensor_desc_t* p_rr,
                                 const cplx_tensor_desc_t* p_ii,
                                 const cplx_tensor_desc_t* p_ri,
                                 const cplx_tensor_desc_t* p_ir,
                                 const cplx_tensor_desc_t* bias,
                                 const cplx_tensor_desc_t* out_z,
                                 void* stream_ptr) {
    int64_t n = 0, n2 = 0, n3 = 0, n4 = 0, n_out = 0, bias_len = 0, bias_inner = 1;
    if (!cplx::internal::validate_contiguous_tensor(p_rr, "p_rr", n) ||
        !cplx::internal::validate_contiguous_tensor(p_ii, "p_ii", n2) ||
        !cplx::internal::validate_contiguous_tensor(p_ri, "p_ri", n3) ||
        !cplx::internal::validate_contiguous_tensor(p_ir, "p_ir", n4) ||
        !cplx::internal::validate_contiguous_tensor(out_z, "out_z", n_out)) {
        return -1;
    }
    if (!cplx::internal::same_shape(p_rr, out_z) || !cplx::internal::same_shape(p_rr, p_ii) ||
        !cplx::internal::same_shape(p_rr, p_ri) || !cplx::internal::same_shape(p_rr, p_ir) ||
        p_rr->dtype != p_ii->dtype || p_rr->dtype != p_ri->dtype || p_rr->dtype != p_ir->dtype) {
        return cplx::internal::fail("all 4 real product tensors must share shape and dtype with out_z");
    }
    if (bias != nullptr) {
        if (!cplx::internal::parse_axis_broadcast(out_z, bias, bias_len, bias_inner) || bias->dtype != out_z->dtype) {
            return cplx::internal::fail("bias must match out_z dtype and broadcast along a single axis");
        }
    }
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex_only(out_z->dtype, [&](auto ztag) {
        using OutZ = decltype(ztag);
        return dispatch_real_dtype<OutZ>(p_rr->dtype, [&](auto, auto rtag) {
            using InR = decltype(rtag);
            combine_4m_kernel<InR, OutZ><<<grid_for(n), 256, 0, stream>>>(
                reinterpret_cast<const InR*>(p_rr->data),
                reinterpret_cast<const InR*>(p_ii->data),
                reinterpret_cast<const InR*>(p_ri->data),
                reinterpret_cast<const InR*>(p_ir->data),
                bias ? reinterpret_cast<const OutZ*>(bias->data) : nullptr,
                bias_len,
                bias_inner,
                reinterpret_cast<OutZ*>(out_z->data),
                n);
            const cudaError_t err = cudaGetLastError();
            return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "combine_4m_kernel");
        });
    });
}

}  // extern "C"
