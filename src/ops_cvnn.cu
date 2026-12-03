#include "common.cuh"
#include <cplx/c_api.h>
#include <cplx/complex.hpp>
#include <cmath>
#include <algorithm>

namespace {

template <typename C>
struct real_of;
template <>
struct real_of<cplx::cfloat> { using type = float; };
template <>
struct real_of<cplx::cdouble> { using type = double; };

inline int grid_for(int64_t n, int threads = 256) noexcept {
    return static_cast<int>((n + threads - 1) / threads);
}

template <typename Fn>
int32_t dispatch_cplx(int32_t dtype, Fn&& fn) noexcept {
    switch (dtype) {
        case CPLX_DTYPE_CHALF:   return fn(cplx::chalf{});
        case CPLX_DTYPE_CBF16:   return fn(cplx::cbf16{});
        case CPLX_DTYPE_CFLOAT:  return fn(cplx::cfloat{});
        case CPLX_DTYPE_CDOUBLE: return fn(cplx::cdouble{});
        default: return cplx::internal::fail("expected complex dtype (chalf/cbf16/cfloat/cdouble)");
    }
}

template <typename Fn>
int32_t dispatch_real_lowp(int32_t dtype, Fn&& fn) noexcept {
    switch (dtype) {
        case CPLX_DTYPE_F16:  return fn(__half{});
        case CPLX_DTYPE_BF16: return fn(__nv_bfloat16{});
        case CPLX_DTYPE_F32:  return fn(float{});
        default: return cplx::internal::fail("expected real dtype f16/bf16/f32");
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

template <int kNumWarps = 8>
__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0) {
        tot = (lane < kNumWarps) ? smem[lane] : 0.0f;
        for (int offset = kNumWarps >> 1; offset > 0; offset >>= 1) {
            tot += __shfl_down_sync(0xffffffffu, tot, offset);
        }
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

template <int kNumWarps = 8>
__device__ __forceinline__ float block_max(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float mx = -1e38f;
    if (warp == 0) {
        mx = (lane < kNumWarps) ? smem[lane] : -1e38f;
        for (int offset = kNumWarps >> 1; offset > 0; offset >>= 1) {
            mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, offset));
        }
        if (lane == 0) smem[0] = mx;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

// =========================================================================
// 1. Additional CVNN Activations (split_gelu, mod_silu, mod_tanh, mod_swiglu)
// =========================================================================

template <typename R>
__device__ __forceinline__ R gelu_real(R x) {
    constexpr R kInvSqrt2 = static_cast<R>(0.7071067811865475244);
    if constexpr (sizeof(R) == 8) {
        return static_cast<R>(0.5) * x * (static_cast<R>(1.0) + erf(x * kInvSqrt2));
    } else {
        return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
    }
}

template <typename R>
__device__ __forceinline__ R gelu_grad_real(R x) {
    constexpr R kInvSqrt2 = static_cast<R>(0.7071067811865475244);
    constexpr R kInvSqrt2Pi = static_cast<R>(0.39894228040143267794);
    if constexpr (sizeof(R) == 8) {
        const R cdf = static_cast<R>(0.5) * (static_cast<R>(1.0) + erf(x * kInvSqrt2));
        const R pdf = kInvSqrt2Pi * exp(static_cast<R>(-0.5) * x * x);
        return cdf + x * pdf;
    } else {
        const float cdf = 0.5f * (1.0f + erff(x * kInvSqrt2));
        const float pdf = kInvSqrt2Pi * expf(-0.5f * x * x);
        return cdf + x * pdf;
    }
}

template <typename Z>
__global__ void split_gelu_fwd_kernel(const Z* __restrict__ z, Z* __restrict__ out, int64_t n) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const C v = cplx::internal::cplx_io<Z>::load(z + i);
    cplx::internal::cplx_io<Z>::store(out + i, C(gelu_real<R>(v.re), gelu_real<R>(v.im)));
}

template <typename Z>
__global__ void split_gelu_bwd_kernel(const Z* __restrict__ grad_out,
                                      const Z* __restrict__ z,
                                      Z* __restrict__ grad_z,
                                      int64_t n) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const C v = cplx::internal::cplx_io<Z>::load(z + i);
    const C g = cplx::internal::cplx_io<Z>::load(grad_out + i);
    cplx::internal::cplx_io<Z>::store(
        grad_z + i, C(g.re * gelu_grad_real<R>(v.re), g.im * gelu_grad_real<R>(v.im)));
}

template <typename Z>
__global__ void mod_silu_fwd_kernel(const Z* __restrict__ z, Z* __restrict__ out, int64_t n, float eps) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const C v = cplx::internal::cplx_io<Z>::load(z + i);
    const R r = (sizeof(R) == 8) ? hypot(v.re, v.im) : hypotf(v.re, v.im);
    const R sig = R(1) / (R(1) + ((sizeof(R) == 8) ? exp(-r) : expf(-r)));
    (void)eps;
    cplx::internal::cplx_io<Z>::store(out + i, C(v.re * sig, v.im * sig));
}

template <typename Z>
__global__ void mod_silu_bwd_kernel(const Z* __restrict__ grad_out,
                                    const Z* __restrict__ z,
                                    Z* __restrict__ grad_z,
                                    int64_t n,
                                    float eps) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const C v = cplx::internal::cplx_io<Z>::load(z + i);
    const C g = cplx::internal::cplx_io<Z>::load(grad_out + i);
    const R r = (sizeof(R) == 8) ? hypot(v.re, v.im) : hypotf(v.re, v.im);
    const R sig = R(1) / (R(1) + ((sizeof(R) == 8) ? exp(-r) : expf(-r)));
    const R dsig = sig * (R(1) - sig);
    const R q = r + static_cast<R>(eps);
    const R coeff = (r > R(0)) ? ((dsig * (g.re * v.re + g.im * v.im)) / q) : R(0);
    cplx::internal::cplx_io<Z>::store(grad_z + i, C(sig * g.re + coeff * v.re, sig * g.im + coeff * v.im));
}

template <typename Z>
__global__ void mod_tanh_fwd_kernel(const Z* __restrict__ z, Z* __restrict__ out, int64_t n) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const C v = cplx::internal::cplx_io<Z>::load(z + i);
    const R r = (sizeof(R) == 8) ? hypot(v.re, v.im) : hypotf(v.re, v.im);
    const R r2 = r * r;
    const R scale = (r > R(1e-3))
        ? (((sizeof(R) == 8) ? tanh(r) : tanhf(r)) / r)
        : (R(1) - r2 * (R(1) / R(3)) + (r2 * r2) * (R(2) / R(15)));
    cplx::internal::cplx_io<Z>::store(out + i, C(v.re * scale, v.im * scale));
}

template <typename Z>
__global__ void mod_tanh_bwd_kernel(const Z* __restrict__ grad_out,
                                    const Z* __restrict__ z,
                                    Z* __restrict__ grad_z,
                                    int64_t n) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const C v = cplx::internal::cplx_io<Z>::load(z + i);
    const C g = cplx::internal::cplx_io<Z>::load(grad_out + i);
    const R r = (sizeof(R) == 8) ? hypot(v.re, v.im) : hypotf(v.re, v.im);
    const R r2 = r * r;
    R scale, rad_term;
    if (r > R(1e-3)) {
        const R th = (sizeof(R) == 8) ? tanh(r) : tanhf(r);
        const R sech2 = R(1) - th * th;
        scale = th / r;
        rad_term = (sech2 - scale) / r2;
    } else {
        scale = R(1) - r2 * (R(1) / R(3)) + (r2 * r2) * (R(2) / R(15));
        rad_term = -(R(2) / R(3)) + r2 * (R(8) / R(15));
    }
    const R g_dot_z = g.re * v.re + g.im * v.im;
    const R coeff = rad_term * g_dot_z;
    cplx::internal::cplx_io<Z>::store(grad_z + i, C(scale * g.re + coeff * v.re, scale * g.im + coeff * v.im));
}

template <typename Z>
__global__ void mod_swiglu_fwd_kernel(const Z* __restrict__ gate,
                                      const Z* __restrict__ val,
                                      Z* __restrict__ out,
                                      int64_t n) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const C a = cplx::internal::cplx_io<Z>::load(gate + i);
    const C b = cplx::internal::cplx_io<Z>::load(val + i);
    const R r = (sizeof(R) == 8) ? hypot(a.re, a.im) : hypotf(a.re, a.im);
    const R sig = R(1) / (R(1) + ((sizeof(R) == 8) ? exp(-r) : expf(-r)));
    const C sa(a.re * sig, a.im * sig);
    cplx::internal::cplx_io<Z>::store(
        out + i, C(sa.re * b.re - sa.im * b.im, sa.re * b.im + sa.im * b.re));
}

template <typename Z>
__global__ void mod_swiglu_bwd_kernel(const Z* __restrict__ grad_out,
                                      const Z* __restrict__ gate,
                                      const Z* __restrict__ val,
                                      Z* __restrict__ grad_gate,
                                      Z* __restrict__ grad_val,
                                      int64_t n,
                                      float eps) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const C a = cplx::internal::cplx_io<Z>::load(gate + i);
    const C b = cplx::internal::cplx_io<Z>::load(val + i);
    const C g = cplx::internal::cplx_io<Z>::load(grad_out + i);
    const R r = (sizeof(R) == 8) ? hypot(a.re, a.im) : hypotf(a.re, a.im);
    const R sig = R(1) / (R(1) + ((sizeof(R) == 8) ? exp(-r) : expf(-r)));
    const C sa(a.re * sig, a.im * sig);

    if (grad_val != nullptr) {
        // g * conj(sa)
        cplx::internal::cplx_io<Z>::store(
            grad_val + i, C(g.re * sa.re + g.im * sa.im, g.im * sa.re - g.re * sa.im));
    }
    if (grad_gate != nullptr) {
        // g_sa = g * conj(b)
        const C g_sa(g.re * b.re + g.im * b.im, g.im * b.re - g.re * b.im);
        const R dsig = sig * (R(1) - sig);
        const R q = r + static_cast<R>(eps);
        const R coeff = (r > R(0)) ? ((dsig * (g_sa.re * a.re + g_sa.im * a.im)) / q) : R(0);
        cplx::internal::cplx_io<Z>::store(
            grad_gate + i, C(sig * g_sa.re + coeff * a.re, sig * g_sa.im + coeff * a.im));
    }
}

// =========================================================================
// 2. Phase-preserving Stateless Complex Dropout (1D & 2D spatial)
// =========================================================================

__device__ __forceinline__ float splitmix_uniform(uint64_t key) {
    key += 0x9e3779b97f4a7c15ULL;
    key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
    key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
    key = key ^ (key >> 31);
    return static_cast<float>(key >> 40) * (1.0f / 16777216.0f);
}

template <typename Z>
__global__ void dropout_kernel(const Z* __restrict__ in,
                               Z* __restrict__ out,
                               int64_t n,
                               float p,
                               float inv_keep,
                               uint64_t seed,
                               int64_t chan_stride) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t rng_idx = (chan_stride > 1) ? (i / chan_stride) : i;
    const float u = splitmix_uniform(seed ^ static_cast<uint64_t>(rng_idx) * 0x9e3779b97f4a7c15ULL);
    if (u >= p) {
        const C v = cplx::internal::cplx_io<Z>::load(in + i);
        cplx::internal::cplx_io<Z>::store(out + i, C(v.re * static_cast<R>(inv_keep), v.im * static_cast<R>(inv_keep)));
    } else {
        cplx::internal::cplx_io<Z>::store(out + i, C(R(0), R(0)));
    }
}

// =========================================================================
// 3. Complex Modulus Softmax (phase-preserving or real prob output)
// =========================================================================

template <typename Z, int kThreads = 256>
__global__ void complex_softmax_fwd_kernel(const Z* __restrict__ z,
                                           void* __restrict__ out_raw,
                                           int64_t M,
                                           int64_t D,
                                           float inv_tau,
                                           int phase_preserve,
                                           float eps) {
    constexpr int kWarps = kThreads / 32;
    const int64_t row = blockIdx.x;
    if (row >= M) return;

    __shared__ float smem[kWarps];
    const Z* z_row = z + row * D;

    float reg_r[4], reg_i[4], reg_mag[4];
    const bool cached = (D <= 4 * kThreads);

    float lmax = -1e38f;
    if (cached) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t d = threadIdx.x + static_cast<int64_t>(k) * kThreads;
            if (d < D) {
                const auto v = cplx::internal::cplx_io<Z>::load(z_row + d);
                const float vr = static_cast<float>(v.re);
                const float vi = static_cast<float>(v.im);
                const float r = hypotf(vr, vi);
                reg_r[k] = vr; reg_i[k] = vi; reg_mag[k] = r;
                lmax = fmaxf(lmax, r * inv_tau);
            }
        }
    } else {
        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            const auto v = cplx::internal::cplx_io<Z>::load(z_row + d);
            lmax = fmaxf(lmax, hypotf(static_cast<float>(v.re), static_cast<float>(v.im)) * inv_tau);
        }
    }
    const float rmax = block_max<kWarps>(lmax, smem);

    float lsum = 0.0f;
    if (cached) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t d = threadIdx.x + static_cast<int64_t>(k) * kThreads;
            if (d < D) {
                const float e = expf(reg_mag[k] * inv_tau - rmax);
                lsum += e;
            }
        }
    } else {
        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            const auto v = cplx::internal::cplx_io<Z>::load(z_row + d);
            lsum += expf(hypotf(static_cast<float>(v.re), static_cast<float>(v.im)) * inv_tau - rmax);
        }
    }
    const float inv_sum = 1.0f / fmaxf(block_sum<kWarps>(lsum, smem), 1e-30f);

    if (phase_preserve) {
        Z* out_z = reinterpret_cast<Z*>(out_raw) + row * D;
        if (cached) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int64_t d = threadIdx.x + static_cast<int64_t>(k) * kThreads;
                if (d < D) {
                    const float p = expf(reg_mag[k] * inv_tau - rmax) * inv_sum;
                    const float scale = p / (reg_mag[k] + eps);
                    cplx::internal::cplx_io<Z>::store(out_z + d, cplx::cfloat(reg_r[k] * scale, reg_i[k] * scale));
                }
            }
        } else {
            for (int64_t d = threadIdx.x; d < D; d += kThreads) {
                const auto v = cplx::internal::cplx_io<Z>::load(z_row + d);
                const float vr = static_cast<float>(v.re), vi = static_cast<float>(v.im);
                const float r = hypotf(vr, vi);
                const float scale = expf(r * inv_tau - rmax) * inv_sum / (r + eps);
                cplx::internal::cplx_io<Z>::store(out_z + d, cplx::cfloat(vr * scale, vi * scale));
            }
        }
    } else {
        float* out_f = reinterpret_cast<float*>(out_raw) + row * D;
        if (cached) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int64_t d = threadIdx.x + static_cast<int64_t>(k) * kThreads;
                if (d < D) {
                    out_f[d] = expf(reg_mag[k] * inv_tau - rmax) * inv_sum;
                }
            }
        } else {
            for (int64_t d = threadIdx.x; d < D; d += kThreads) {
                const auto v = cplx::internal::cplx_io<Z>::load(z_row + d);
                const float r = hypotf(static_cast<float>(v.re), static_cast<float>(v.im));
                out_f[d] = expf(r * inv_tau - rmax) * inv_sum;
            }
        }
    }
}

template <typename Z, int kThreads = 256>
__global__ void complex_softmax_bwd_kernel(const void* __restrict__ go_raw,
                                           const Z* __restrict__ z,
                                           const void* __restrict__ fwd_raw,
                                           Z* __restrict__ grad_z,
                                           int64_t M,
                                           int64_t D,
                                           float inv_tau,
                                           int phase_preserve,
                                           float eps) {
    constexpr int kWarps = kThreads / 32;
    const int64_t row = blockIdx.x;
    if (row >= M) return;

    __shared__ float smem[kWarps];
    const Z* z_row = z + row * D;
    Z* gz_row = grad_z + row * D;

    if (phase_preserve) {
        const Z* go_z = reinterpret_cast<const Z*>(go_raw) + row * D;
        const Z* fw_z = reinterpret_cast<const Z*>(fwd_raw) + row * D;

        // Compute dot_all = sum_k p_k * a_k = sum_k Re(g_k * conj(y_k)), and rmax/inv_sum if any z == 0
        float sum_gy = 0.0f;
        float lmax = -1e38f;
        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            const auto zv = cplx::internal::cplx_io<Z>::load(z_row + d);
            const auto g = cplx::internal::cplx_io<Z>::load(go_z + d);
            const auto y = cplx::internal::cplx_io<Z>::load(fw_z + d);
            sum_gy += static_cast<float>(g.re) * static_cast<float>(y.re) +
                      static_cast<float>(g.im) * static_cast<float>(y.im);
            lmax = fmaxf(lmax, hypotf(static_cast<float>(zv.re), static_cast<float>(zv.im)) * inv_tau);
        }
        const float dot_all = block_sum<kWarps>(sum_gy, smem);
        const float rmax = block_max<kWarps>(lmax, smem);
        float lsum = 0.0f;
        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            const auto zv = cplx::internal::cplx_io<Z>::load(z_row + d);
            lsum += expf(hypotf(static_cast<float>(zv.re), static_cast<float>(zv.im)) * inv_tau - rmax);
        }
        const float inv_sum = 1.0f / fmaxf(block_sum<kWarps>(lsum, smem), 1e-30f);

        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            const auto zv = cplx::internal::cplx_io<Z>::load(z_row + d);
            const auto gv = cplx::internal::cplx_io<Z>::load(go_z + d);
            const float zr = static_cast<float>(zv.re), zi = static_cast<float>(zv.im);
            const float gr = static_cast<float>(gv.re), gi = static_cast<float>(gv.im);
            const float r = hypotf(zr, zi);
            const float q = r + eps;
            const float p = expf(r * inv_tau - rmax) * inv_sum;
            const float pq = p / q;
            if (r > 1e-20f) {
                const float a = (gr * zr + gi * zi) / q;
                const float dl_dr_sm = p * inv_tau * (a - dot_all);
                const float rad_u = -(p * a) / (q * r);
                const float tot_rad = rad_u + dl_dr_sm / r;
                cplx::internal::cplx_io<Z>::store(
                    gz_row + d, cplx::cfloat(pq * gr + tot_rad * zr, pq * gi + tot_rad * zi));
            } else {
                cplx::internal::cplx_io<Z>::store(gz_row + d, cplx::cfloat(pq * gr, pq * gi));
            }
        }
    } else {
        const float* go_f = reinterpret_cast<const float*>(go_raw) + row * D;
        const float* fw_f = reinterpret_cast<const float*>(fwd_raw) + row * D;
        float sum_pg = 0.0f;
        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            sum_pg += fw_f[d] * go_f[d];
        }
        const float dot_all = block_sum<kWarps>(sum_pg, smem);
        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            const auto zv = cplx::internal::cplx_io<Z>::load(z_row + d);
            const float zr = static_cast<float>(zv.re), zi = static_cast<float>(zv.im);
            const float r = hypotf(zr, zi);
            const float dl_dr = fw_f[d] * inv_tau * (go_f[d] - dot_all);
            const float coeff = (r > 0.0f) ? (dl_dr / r) : 0.0f;
            cplx::internal::cplx_io<Z>::store(gz_row + d, cplx::cfloat(coeff * zr, coeff * zi));
        }
    }
}

// =========================================================================
// 4. Complex 2D Pooling (ModMaxPool2d + AvgPool2d)
// =========================================================================

template <typename Z>
__global__ void mod_maxpool2d_fwd_kernel(const Z* __restrict__ in,
                                         Z* __restrict__ out,
                                         int32_t* __restrict__ indices,
                                         int64_t NC,
                                         int H, int W,
                                         int Ho, int Wo,
                                         int kH, int kW,
                                         int sH, int sW,
                                         int pH, int pW) {
    const int64_t total = NC * Ho * Wo;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int ow = static_cast<int>(idx % Wo);
    const int64_t tmp = idx / Wo;
    const int oh = static_cast<int>(tmp % Ho);
    const int64_t nc = tmp / Ho;

    const int hstart = oh * sH - pH;
    const int wstart = ow * sW - pW;
    const int hend = min(hstart + kH, H);
    const int wend = min(wstart + kW, W);
    const int hs = max(hstart, 0);
    const int ws = max(wstart, 0);

    const Z* in_nc = in + nc * (static_cast<int64_t>(H) * W);
    float best_r2 = -1.0f;
    int32_t best_pos = hs * W + ws;
    typename cplx::internal::cplx_io<Z>::compute_t best_val{};

    for (int ih = hs; ih < hend; ++ih) {
        for (int iw = ws; iw < wend; ++iw) {
            const int32_t pos = ih * W + iw;
            const auto v = cplx::internal::cplx_io<Z>::load(in_nc + pos);
            const float vr = static_cast<float>(v.re);
            const float vi = static_cast<float>(v.im);
            const float r2 = vr * vr + vi * vi;
            if (r2 > best_r2) {
                best_r2 = r2;
                best_pos = pos;
                best_val = v;
            }
        }
    }
    cplx::internal::cplx_io<Z>::store(out + idx, best_val);
    indices[idx] = best_pos;
}

template <typename Z>
__global__ void mod_maxpool2d_bwd_scatter_kernel(const Z* __restrict__ grad_out,
                                                 const int32_t* __restrict__ indices,
                                                 float* __restrict__ grad_in_f32,
                                                 int64_t NC,
                                                 int64_t HoWo,
                                                 int64_t HW) {
    const int64_t total_out = NC * HoWo;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_out) return;
    const int64_t nc = idx / HoWo;
    const int32_t pos = indices[idx];
    if (pos < 0 || static_cast<int64_t>(pos) >= HW) return;
    const auto g = cplx::internal::cplx_io<Z>::load(grad_out + idx);
    const int64_t dst = nc * HW + pos;
    atomicAdd(grad_in_f32 + dst * 2 + 0, static_cast<float>(g.re));
    atomicAdd(grad_in_f32 + dst * 2 + 1, static_cast<float>(g.im));
}

template <typename Z>
__global__ void copy_f32_pairs_to_cplx_kernel(const float* __restrict__ src_f32,
                                              Z* __restrict__ dst,
                                              int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        cplx::internal::cplx_io<Z>::store(dst + i, cplx::cfloat(src_f32[i * 2], src_f32[i * 2 + 1]));
    }
}

template <typename Z>
__global__ void avgpool2d_fwd_kernel(const Z* __restrict__ in,
                                     Z* __restrict__ out,
                                     int64_t NC,
                                     int H, int W,
                                     int Ho, int Wo,
                                     int kH, int kW,
                                     int sH, int sW,
                                     int pH, int pW,
                                     int count_include_pad) {
    const int64_t total = NC * Ho * Wo;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int ow = static_cast<int>(idx % Wo);
    const int64_t tmp = idx / Wo;
    const int oh = static_cast<int>(tmp % Ho);
    const int64_t nc = tmp / Ho;

    const int hstart = oh * sH - pH;
    const int wstart = ow * sW - pW;
    const int hend = min(hstart + kH, H);
    const int wend = min(wstart + kW, W);
    const int hs = max(hstart, 0);
    const int ws = max(wstart, 0);

    const Z* in_nc = in + nc * (static_cast<int64_t>(H) * W);
    float sr = 0.0f, si = 0.0f;
    for (int ih = hs; ih < hend; ++ih) {
        for (int iw = ws; iw < wend; ++iw) {
            const auto v = cplx::internal::cplx_io<Z>::load(in_nc + ih * W + iw);
            sr += static_cast<float>(v.re);
            si += static_cast<float>(v.im);
        }
    }
    const int cnt = count_include_pad ? (kH * kW) : max((hend - hs) * (wend - ws), 1);
    const float inv_cnt = 1.0f / static_cast<float>(cnt);
    cplx::internal::cplx_io<Z>::store(out + idx, cplx::cfloat(sr * inv_cnt, si * inv_cnt));
}

template <typename Z>
__global__ void avgpool2d_bwd_kernel(const Z* __restrict__ grad_out,
                                     Z* __restrict__ grad_in,
                                     int64_t NC,
                                     int H, int W,
                                     int Ho, int Wo,
                                     int kH, int kW,
                                     int sH, int sW,
                                     int pH, int pW,
                                     int count_include_pad) {
    const int64_t total = NC * H * W;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int iw = static_cast<int>(idx % W);
    const int64_t tmp = idx / W;
    const int ih = static_cast<int>(tmp % H);
    const int64_t nc = tmp / H;

    const int ph_min = max(0, (ih + pH - kH + sH) / sH);
    const int ph_max = min(Ho - 1, (ih + pH) / sH);
    const int pw_min = max(0, (iw + pW - kW + sW) / sW);
    const int pw_max = min(Wo - 1, (iw + pW) / sW);

    const Z* go_nc = grad_out + nc * (static_cast<int64_t>(Ho) * Wo);
    float sr = 0.0f, si = 0.0f;
    for (int oh = ph_min; oh <= ph_max; ++oh) {
        const int hs = max(oh * sH - pH, 0);
        const int hend = min(oh * sH - pH + kH, H);
        if (ih < hs || ih >= hend) continue;
        for (int ow = pw_min; ow <= pw_max; ++ow) {
            const int ws = max(ow * sW - pW, 0);
            const int wend = min(ow * sW - pW + kW, W);
            if (iw < ws || iw >= wend) continue;
            const int cnt = count_include_pad ? (kH * kW) : max((hend - hs) * (wend - ws), 1);
            const auto g = cplx::internal::cplx_io<Z>::load(go_nc + oh * Wo + ow);
            const float inv = 1.0f / static_cast<float>(cnt);
            sr += static_cast<float>(g.re) * inv;
            si += static_cast<float>(g.im) * inv;
        }
    }
    cplx::internal::cplx_io<Z>::store(grad_in + idx, cplx::cfloat(sr, si));
}

// =========================================================================
// 5. Complex 2x2 Whitening BatchNorm & GroupNorm (Chan's single-pass stats)
// =========================================================================

struct ChanCov2 {
    float n;
    float mr;
    float mi;
    float crr;
    float cii;
    float cri;
};

__device__ __forceinline__ ChanCov2 chan_merge(const ChanCov2& a, const ChanCov2& b) {
    if (a.n == 0.0f) return b;
    if (b.n == 0.0f) return a;
    const float n_tot = a.n + b.n;
    const float dr = b.mr - a.mr;
    const float di = b.mi - a.mi;
    const float w = (a.n * b.n) / n_tot;
    ChanCov2 out;
    out.n = n_tot;
    out.mr = a.mr + dr * (b.n / n_tot);
    out.mi = a.mi + di * (b.n / n_tot);
    out.crr = a.crr + b.crr + w * dr * dr;
    out.cii = a.cii + b.cii + w * di * di;
    out.cri = a.cri + b.cri + w * dr * di;
    return out;
}

__device__ __forceinline__ void compute_2x2_inv_sqrt(float vrr, float vii, float vri, float eps,
                                                     float& wrr, float& wii, float& wri) {
    const float vr = vrr + eps;
    const float vi = vii + eps;
    const float tr = vr + vi;
    const float det = fmaxf(vr * vi - vri * vri, 1e-30f);
    const float s = sqrtf(det);
    const float t = sqrtf(fmaxf(tr + 2.0f * s, 1e-30f));
    const float inv_st = 1.0f / (s * t);
    wrr = (vi + s) * inv_st;
    wii = (vr + s) * inv_st;
    wri = -vri * inv_st;
}

template <typename Z, int kThreads = 256>
__global__ void bn_stats_partial_kernel(const Z* __restrict__ x,
                                        ChanCov2* __restrict__ partial_out,
                                        int64_t N,
                                        int64_t C,
                                        int64_t S,
                                        int blocks_per_c) {
    const int c = blockIdx.y;
    const int bx = blockIdx.x;
    const int64_t NS = N * S;
    const int64_t stride = static_cast<int64_t>(blocks_per_c) * kThreads;
    const int64_t start = static_cast<int64_t>(bx) * kThreads + threadIdx.x;

    ChanCov2 th{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int64_t ns = start; ns < NS; ns += stride) {
        const int64_t n_idx = ns / S;
        const int64_t s_idx = ns - n_idx * S;
        const auto v = cplx::internal::cplx_io<Z>::load(x + (n_idx * C + c) * S + s_idx);
        const float xr = static_cast<float>(v.re);
        const float xi = static_cast<float>(v.im);
        th.n += 1.0f;
        const float dr = xr - th.mr;
        const float di = xi - th.mi;
        th.mr += dr / th.n;
        th.mi += di / th.n;
        const float dr2 = xr - th.mr;
        const float di2 = xi - th.mi;
        th.crr += dr * dr2;
        th.cii += di * di2;
        th.cri += 0.5f * (dr * di2 + dr2 * di);
    }

    // Warp merge
    for (int off = 16; off > 0; off >>= 1) {
        ChanCov2 o;
        o.n   = __shfl_down_sync(0xffffffffu, th.n, off);
        o.mr  = __shfl_down_sync(0xffffffffu, th.mr, off);
        o.mi  = __shfl_down_sync(0xffffffffu, th.mi, off);
        o.crr = __shfl_down_sync(0xffffffffu, th.crr, off);
        o.cii = __shfl_down_sync(0xffffffffu, th.cii, off);
        o.cri = __shfl_down_sync(0xffffffffu, th.cri, off);
        th = chan_merge(th, o);
    }

    constexpr int kWarps = kThreads / 32;
    __shared__ ChanCov2 s_w[kWarps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_w[warp] = th;
    __syncthreads();

    if (warp == 0) {
        ChanCov2 acc = (lane < kWarps) ? s_w[lane] : ChanCov2{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int off = kWarps >> 1; off > 0; off >>= 1) {
            ChanCov2 o;
            o.n   = __shfl_down_sync(0xffffffffu, acc.n, off);
            o.mr  = __shfl_down_sync(0xffffffffu, acc.mr, off);
            o.mi  = __shfl_down_sync(0xffffffffu, acc.mi, off);
            o.crr = __shfl_down_sync(0xffffffffu, acc.crr, off);
            o.cii = __shfl_down_sync(0xffffffffu, acc.cii, off);
            o.cri = __shfl_down_sync(0xffffffffu, acc.cri, off);
            acc = chan_merge(acc, o);
        }
        if (lane == 0) {
            partial_out[c * blocks_per_c + bx] = acc;
        }
    }
}

__global__ void bn_finalize_stats_kernel(const ChanCov2* __restrict__ partial,
                                         cplx::cfloat* __restrict__ running_mean,
                                         float* __restrict__ running_cov,
                                         cplx::cfloat* __restrict__ use_mean,
                                         float* __restrict__ use_w,
                                         cplx::cfloat* __restrict__ save_mean,
                                         float* __restrict__ save_w,
                                         int64_t C,
                                         int blocks_per_c,
                                         int training,
                                         float momentum,
                                         float eps) {
    const int c = blockIdx.x;
    if (c >= C) return;

    if (training) {
        const int lane = threadIdx.x & 31;
        ChanCov2 acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int idx = lane; idx < blocks_per_c; idx += 32) {
            acc = chan_merge(acc, partial[c * blocks_per_c + idx]);
        }
        for (int off = 16; off > 0; off >>= 1) {
            ChanCov2 o;
            o.n   = __shfl_down_sync(0xffffffffu, acc.n, off);
            o.mr  = __shfl_down_sync(0xffffffffu, acc.mr, off);
            o.mi  = __shfl_down_sync(0xffffffffu, acc.mi, off);
            o.crr = __shfl_down_sync(0xffffffffu, acc.crr, off);
            o.cii = __shfl_down_sync(0xffffffffu, acc.cii, off);
            o.cri = __shfl_down_sync(0xffffffffu, acc.cri, off);
            acc = chan_merge(acc, o);
        }
        if (lane == 0) {
            const float inv_n = (acc.n > 0.0f) ? (1.0f / acc.n) : 1.0f;
            const float vrr = acc.crr * inv_n;
            const float vii = acc.cii * inv_n;
            const float vri = acc.cri * inv_n;
            float wrr, wii, wri;
            compute_2x2_inv_sqrt(vrr, vii, vri, eps, wrr, wii, wri);
            use_mean[c] = cplx::cfloat(acc.mr, acc.mi);
            use_w[c * 3 + 0] = wrr;
            use_w[c * 3 + 1] = wii;
            use_w[c * 3 + 2] = wri;
            if (save_mean != nullptr) save_mean[c] = use_mean[c];
            if (save_w != nullptr) {
                save_w[c * 3 + 0] = wrr;
                save_w[c * 3 + 1] = wii;
                save_w[c * 3 + 2] = wri;
            }
            if (running_mean != nullptr) {
                const auto rm = running_mean[c];
                running_mean[c] = cplx::cfloat(
                    (1.0f - momentum) * rm.re + momentum * acc.mr,
                    (1.0f - momentum) * rm.im + momentum * acc.mi);
            }
            if (running_cov != nullptr) {
                const float Bessel = (acc.n > 1.0f) ? (acc.n / (acc.n - 1.0f)) : 1.0f;
                running_cov[c * 3 + 0] = (1.0f - momentum) * running_cov[c * 3 + 0] + momentum * vrr * Bessel;
                running_cov[c * 3 + 1] = (1.0f - momentum) * running_cov[c * 3 + 1] + momentum * vii * Bessel;
                running_cov[c * 3 + 2] = (1.0f - momentum) * running_cov[c * 3 + 2] + momentum * vri * Bessel;
            }
        }
    } else {
        if (threadIdx.x == 0) {
            const cplx::cfloat rm = running_mean ? running_mean[c] : cplx::cfloat(0.0f, 0.0f);
            const float vrr = running_cov ? running_cov[c * 3 + 0] : 1.0f;
            const float vii = running_cov ? running_cov[c * 3 + 1] : 1.0f;
            const float vri = running_cov ? running_cov[c * 3 + 2] : 0.0f;
            float wrr, wii, wri;
            compute_2x2_inv_sqrt(vrr, vii, vri, eps, wrr, wii, wri);
            use_mean[c] = rm;
            use_w[c * 3 + 0] = wrr;
            use_w[c * 3 + 1] = wii;
            use_w[c * 3 + 2] = wri;
            if (save_mean != nullptr) save_mean[c] = rm;
            if (save_w != nullptr) {
                save_w[c * 3 + 0] = wrr;
                save_w[c * 3 + 1] = wii;
                save_w[c * 3 + 2] = wri;
            }
        }
    }
}

template <typename Z, typename BetaZ>
__global__ void bn_apply_kernel(const Z* __restrict__ x,
                                const cplx::cfloat* __restrict__ mean,
                                const float* __restrict__ w,
                                const float* __restrict__ gamma,
                                const BetaZ* __restrict__ beta,
                                Z* __restrict__ out,
                                int64_t N,
                                int64_t C,
                                int64_t S) {
    const int64_t total = N * C * S;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t c = (idx / S) % C;
    const auto xv = cplx::internal::cplx_io<Z>::load(x + idx);
    const cplx::cfloat mu = mean[c];
    const float wrr = w[c * 3 + 0], wii = w[c * 3 + 1], wri = w[c * 3 + 2];
    const float cr = static_cast<float>(xv.re) - mu.re;
    const float ci = static_cast<float>(xv.im) - mu.im;
    const float nr = wrr * cr + wri * ci;
    const float ni = wri * cr + wii * ci;
    float yr = nr, yi = ni;
    if (gamma != nullptr) {
        const float grr = gamma[c * 3 + 0], gii = gamma[c * 3 + 1], gri = gamma[c * 3 + 2];
        yr = grr * nr + gri * ni;
        yi = gri * nr + gii * ni;
    }
    if (beta != nullptr) {
        const auto bv = cplx::internal::cplx_io<BetaZ>::load(beta + c);
        yr += static_cast<float>(bv.re);
        yi += static_cast<float>(bv.im);
    }
    cplx::internal::cplx_io<Z>::store(out + idx, cplx::cfloat(yr, yi));
}

// BatchNorm backward reduction (1 block per channel or multi-block? Multi-block atomicAdd into per-channel [C] accumulators!)
struct BnBwdAcc {
    float ur, ui, sw11, sw22, sw12;
};

template <typename Z, int kThreads = 256>
__global__ void bn_bwd_reduce_kernel(const Z* __restrict__ grad_out,
                                     const Z* __restrict__ x,
                                     const cplx::cfloat* __restrict__ mean,
                                     const float* __restrict__ w,
                                     const float* __restrict__ gamma,
                                     float* __restrict__ accum,        /* [C, 5]: ur, ui, sw11, sw22, sw12 */
                                     float* __restrict__ grad_gamma,   /* nullable [C, 3] */
                                     float* __restrict__ grad_beta_f,  /* nullable [C, 2] */
                                     int64_t N,
                                     int64_t C,
                                     int64_t S,
                                     int blocks_per_c) {
    const int c = blockIdx.y;
    const int bx = blockIdx.x;
    const int64_t NS = N * S;
    const int64_t stride = static_cast<int64_t>(blocks_per_c) * kThreads;
    const int64_t start = static_cast<int64_t>(bx) * kThreads + threadIdx.x;

    const cplx::cfloat mu = mean[c];
    const float wrr = w[c * 3 + 0], wii = w[c * 3 + 1], wri = w[c * 3 + 2];
    const float grr = gamma ? gamma[c * 3 + 0] : 1.0f;
    const float gii = gamma ? gamma[c * 3 + 1] : 1.0f;
    const float gri = gamma ? gamma[c * 3 + 2] : 0.0f;

    float s_ur = 0.0f, s_ui = 0.0f, s_sw11 = 0.0f, s_sw22 = 0.0f, s_sw12 = 0.0f;
    float s_ggrr = 0.0f, s_ggii = 0.0f, s_ggri = 0.0f, s_br = 0.0f, s_bi = 0.0f;

    for (int64_t ns = start; ns < NS; ns += stride) {
        const int64_t n_idx = ns / S;
        const int64_t s_idx = ns - n_idx * S;
        const int64_t off = (n_idx * C + c) * S + s_idx;
        const auto xv = cplx::internal::cplx_io<Z>::load(x + off);
        const auto gv = cplx::internal::cplx_io<Z>::load(grad_out + off);
        const float cr = static_cast<float>(xv.re) - mu.re;
        const float ci = static_cast<float>(xv.im) - mu.im;
        const float gr = static_cast<float>(gv.re);
        const float gi = static_cast<float>(gv.im);

        if (grad_beta_f != nullptr) { s_br += gr; s_bi += gi; }
        if (grad_gamma != nullptr) {
            const float nr = wrr * cr + wri * ci;
            const float ni = wri * cr + wii * ci;
            s_ggrr += gr * nr;
            s_ggii += gi * ni;
            s_ggri += gr * ni + gi * nr;
        }
        const float ur = gamma ? (grr * gr + gri * gi) : gr;
        const float ui = gamma ? (gri * gr + gii * gi) : gi;
        s_ur += ur;
        s_ui += ui;
        s_sw11 += ur * cr;
        s_sw22 += ui * ci;
        s_sw12 += 0.5f * (ur * ci + ui * cr);
    }

    constexpr int kWarps = kThreads / 32;
    __shared__ float smem[kWarps];
    const float tot_ur = block_sum<kWarps>(s_ur, smem);
    const float tot_ui = block_sum<kWarps>(s_ui, smem);
    const float tot_sw11 = block_sum<kWarps>(s_sw11, smem);
    const float tot_sw22 = block_sum<kWarps>(s_sw22, smem);
    const float tot_sw12 = block_sum<kWarps>(s_sw12, smem);
    const float tot_ggrr = grad_gamma ? block_sum<kWarps>(s_ggrr, smem) : 0.0f;
    const float tot_ggii = grad_gamma ? block_sum<kWarps>(s_ggii, smem) : 0.0f;
    const float tot_ggri = grad_gamma ? block_sum<kWarps>(s_ggri, smem) : 0.0f;
    const float tot_br   = grad_beta_f ? block_sum<kWarps>(s_br, smem) : 0.0f;
    const float tot_bi   = grad_beta_f ? block_sum<kWarps>(s_bi, smem) : 0.0f;

    if (threadIdx.x == 0) {
        atomicAdd(accum + c * 5 + 0, tot_ur);
        atomicAdd(accum + c * 5 + 1, tot_ui);
        atomicAdd(accum + c * 5 + 2, tot_sw11);
        atomicAdd(accum + c * 5 + 3, tot_sw22);
        atomicAdd(accum + c * 5 + 4, tot_sw12);
        if (grad_gamma != nullptr) {
            atomicAdd(grad_gamma + c * 3 + 0, tot_ggrr);
            atomicAdd(grad_gamma + c * 3 + 1, tot_ggii);
            atomicAdd(grad_gamma + c * 3 + 2, tot_ggri);
        }
        if (grad_beta_f != nullptr) {
            atomicAdd(grad_beta_f + c * 2 + 0, tot_br);
            atomicAdd(grad_beta_f + c * 2 + 1, tot_bi);
        }
    }
}

__global__ void bn_bwd_solve_lyap_kernel(const float* __restrict__ w,
                                         const float* __restrict__ accum,
                                         float* __restrict__ bwd_coeffs, /* [C, 5]: ubar_r, ubar_i, gv11, gv22, gv12 */
                                         int64_t C,
                                         float inv_NS) {
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float wrr = w[c * 3 + 0], wii = w[c * 3 + 1], wri = w[c * 3 + 2];
    const float ubar_r = accum[c * 5 + 0] * inv_NS;
    const float ubar_i = accum[c * 5 + 1] * inv_NS;
    const float sw11 = accum[c * 5 + 2];
    const float sw22 = accum[c * 5 + 3];
    const float sw12 = accum[c * 5 + 4];

    const float t11 = wrr * sw11 + wri * sw12;
    const float t12 = wrr * sw12 + wri * sw22;
    const float t21 = wri * sw11 + wii * sw12;
    const float t22 = wri * sw12 + wii * sw22;
    const float m11 = -(t11 * wrr + t12 * wri);
    const float m22 = -(t21 * wri + t22 * wii);
    const float m12 = -0.5f * ((t11 * wri + t12 * wii) + (t21 * wrr + t22 * wri));

    const float inv_detW = 1.0f / fmaxf(wrr * wii - wri * wri, 1e-30f);
    const float a11 = wii * inv_detW;
    const float a22 = wrr * inv_detW;
    const float a12 = -wri * inv_detW;
    const float sigma = a11 + a22;
    const float delta = fmaxf(a11 * a22 - a12 * a12, 1e-30f);
    const float gv12 = (2.0f * a11 * a22 * m12 - a12 * (a22 * m11 + a11 * m22)) / (2.0f * sigma * delta);
    const float gv11 = (m11 - 2.0f * a12 * gv12) / (2.0f * a11);
    const float gv22 = (m22 - 2.0f * a12 * gv12) / (2.0f * a22);

    bwd_coeffs[c * 5 + 0] = ubar_r;
    bwd_coeffs[c * 5 + 1] = ubar_i;
    bwd_coeffs[c * 5 + 2] = gv11;
    bwd_coeffs[c * 5 + 3] = gv22;
    bwd_coeffs[c * 5 + 4] = gv12;
}

template <typename Z>
__global__ void bn_bwd_dx_kernel(const Z* __restrict__ grad_out,
                                 const Z* __restrict__ x,
                                 const cplx::cfloat* __restrict__ mean,
                                 const float* __restrict__ w,
                                 const float* __restrict__ gamma,
                                 const float* __restrict__ bwd_coeffs,
                                 Z* __restrict__ grad_x,
                                 int64_t N,
                                 int64_t C,
                                 int64_t S,
                                 float two_inv_NS) {
    const int64_t total = N * C * S;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t c = (idx / S) % C;
    const auto xv = cplx::internal::cplx_io<Z>::load(x + idx);
    const auto gv = cplx::internal::cplx_io<Z>::load(grad_out + idx);
    const cplx::cfloat mu = mean[c];
    const float wrr = w[c * 3 + 0], wii = w[c * 3 + 1], wri = w[c * 3 + 2];
    const float ubar_r = bwd_coeffs[c * 5 + 0], ubar_i = bwd_coeffs[c * 5 + 1];
    const float gv11 = bwd_coeffs[c * 5 + 2], gv22 = bwd_coeffs[c * 5 + 3], gv12 = bwd_coeffs[c * 5 + 4];

    const float cr = static_cast<float>(xv.re) - mu.re;
    const float ci = static_cast<float>(xv.im) - mu.im;
    const float gr = static_cast<float>(gv.re), gi = static_cast<float>(gv.im);
    float ur = gr, ui = gi;
    if (gamma != nullptr) {
        const float grr = gamma[c * 3 + 0], gii = gamma[c * 3 + 1], gri = gamma[c * 3 + 2];
        ur = grr * gr + gri * gi;
        ui = gri * gr + gii * gi;
    }
    const float dur = ur - ubar_r;
    const float dui = ui - ubar_i;
    const float dx_r = wrr * dur + wri * dui + two_inv_NS * (gv11 * cr + gv12 * ci);
    const float dx_i = wri * dur + wii * dui + two_inv_NS * (gv12 * cr + gv22 * ci);
    cplx::internal::cplx_io<Z>::store(grad_x + idx, cplx::cfloat(dx_r, dx_i));
}

// Complex GroupNorm / InstanceNorm: 1 block per (n, g) over D_g = (C / G) * S contiguous elements
template <typename Z, typename BetaZ, int kThreads = 256>
__global__ void complex_groupnorm_fwd_kernel(const Z* __restrict__ x,
                                             const float* __restrict__ gamma,
                                             const BetaZ* __restrict__ beta,
                                             Z* __restrict__ out,
                                             cplx::cfloat* __restrict__ mean_out,
                                             float* __restrict__ w_out,
                                             int64_t N,
                                             int64_t C,
                                             int64_t G,
                                             int64_t S,
                                             float eps) {
    constexpr int kWarps = kThreads / 32;
    const int64_t row = blockIdx.x;
    const int64_t total_groups = N * G;
    if (row >= total_groups) return;

    const int64_t c_per_g = C / G;
    const int64_t g = row % G;
    const int64_t Dg = c_per_g * S;

    __shared__ float smem[kWarps];
    __shared__ float s_mu_r, s_mu_i, s_wrr, s_wii, s_wri;

    const Z* x_row = x + row * Dg;
    Z* out_row = out + row * Dg;

    float sr = 0.0f, si = 0.0f;
    for (int64_t d = threadIdx.x; d < Dg; d += kThreads) {
        const auto v = cplx::internal::cplx_io<Z>::load(x_row + d);
        sr += static_cast<float>(v.re);
        si += static_cast<float>(v.im);
    }
    const float inv_Dg = 1.0f / static_cast<float>(Dg);
    const float tot_r = block_sum<kWarps>(sr, smem);
    const float tot_i = block_sum<kWarps>(si, smem);
    if (threadIdx.x == 0) {
        s_mu_r = tot_r * inv_Dg;
        s_mu_i = tot_i * inv_Dg;
    }
    __syncthreads();
    const float mu_r = s_mu_r, mu_i = s_mu_i;

    float srr = 0.0f, sii = 0.0f, sri = 0.0f;
    for (int64_t d = threadIdx.x; d < Dg; d += kThreads) {
        const auto v = cplx::internal::cplx_io<Z>::load(x_row + d);
        const float cr = static_cast<float>(v.re) - mu_r;
        const float ci = static_cast<float>(v.im) - mu_i;
        srr += cr * cr; sii += ci * ci; sri += cr * ci;
    }
    const float trr = block_sum<kWarps>(srr, smem);
    const float tii = block_sum<kWarps>(sii, smem);
    const float tri = block_sum<kWarps>(sri, smem);

    if (threadIdx.x == 0) {
        float wrr, wii, wri;
        compute_2x2_inv_sqrt(trr * inv_Dg, tii * inv_Dg, tri * inv_Dg, eps, wrr, wii, wri);
        s_wrr = wrr; s_wii = wii; s_wri = wri;
        if (mean_out != nullptr) mean_out[row] = cplx::cfloat(mu_r, mu_i);
        if (w_out != nullptr) {
            w_out[row * 3 + 0] = wrr;
            w_out[row * 3 + 1] = wii;
            w_out[row * 3 + 2] = wri;
        }
    }
    __syncthreads();
    const float wrr = s_wrr, wii = s_wii, wri = s_wri;

    for (int64_t d = threadIdx.x; d < Dg; d += kThreads) {
        const auto v = cplx::internal::cplx_io<Z>::load(x_row + d);
        const float cr = static_cast<float>(v.re) - mu_r;
        const float ci = static_cast<float>(v.im) - mu_i;
        const float nr = wrr * cr + wri * ci;
        const float ni = wri * cr + wii * ci;
        float yr = nr, yi = ni;
        const int64_t c = g * c_per_g + (d / S);
        if (gamma != nullptr) {
            const float grr = gamma[c * 3 + 0], gii = gamma[c * 3 + 1], gri = gamma[c * 3 + 2];
            yr = grr * nr + gri * ni;
            yi = gri * nr + gii * ni;
        }
        if (beta != nullptr) {
            const auto bv = cplx::internal::cplx_io<BetaZ>::load(beta + c);
            yr += static_cast<float>(bv.re);
            yi += static_cast<float>(bv.im);
        }
        cplx::internal::cplx_io<Z>::store(out_row + d, cplx::cfloat(yr, yi));
    }
}

template <typename Z, int kThreads = 256>
__global__ void complex_groupnorm_bwd_dx_kernel(const Z* __restrict__ grad_out,
                                                const Z* __restrict__ x,
                                                const cplx::cfloat* __restrict__ mean,
                                                const float* __restrict__ w,
                                                const float* __restrict__ gamma,
                                                Z* __restrict__ grad_x,
                                                int64_t N,
                                                int64_t C,
                                                int64_t G,
                                                int64_t S) {
    constexpr int kWarps = kThreads / 32;
    const int64_t row = blockIdx.x;
    if (row >= N * G) return;

    const int64_t c_per_g = C / G;
    const int64_t g = row % G;
    const int64_t Dg = c_per_g * S;

    __shared__ float smem[kWarps];
    __shared__ float s_ubar_r, s_ubar_i, s_gv11, s_gv22, s_gv12;

    const cplx::cfloat mu = mean[row];
    const float wrr = w[row * 3 + 0], wii = w[row * 3 + 1], wri = w[row * 3 + 2];
    const Z* x_row = x + row * Dg;
    const Z* go_row = grad_out + row * Dg;
    Z* gx_row = grad_x + row * Dg;

    float sur = 0.0f, sui = 0.0f, s11 = 0.0f, s22 = 0.0f, s12 = 0.0f;
    for (int64_t d = threadIdx.x; d < Dg; d += kThreads) {
        const auto xv = cplx::internal::cplx_io<Z>::load(x_row + d);
        const auto gv = cplx::internal::cplx_io<Z>::load(go_row + d);
        const float cr = static_cast<float>(xv.re) - mu.re;
        const float ci = static_cast<float>(xv.im) - mu.im;
        const float gr = static_cast<float>(gv.re), gi = static_cast<float>(gv.im);
        float ur = gr, ui = gi;
        if (gamma != nullptr) {
            const int64_t c = g * c_per_g + (d / S);
            const float grr = gamma[c * 3 + 0], gii = gamma[c * 3 + 1], gri = gamma[c * 3 + 2];
            ur = grr * gr + gri * gi;
            ui = gri * gr + gii * gi;
        }
        sur += ur; sui += ui;
        s11 += ur * cr; s22 += ui * ci; s12 += 0.5f * (ur * ci + ui * cr);
    }

    const float tot_ur = block_sum<kWarps>(sur, smem);
    const float tot_ui = block_sum<kWarps>(sui, smem);
    const float sw11 = block_sum<kWarps>(s11, smem);
    const float sw22 = block_sum<kWarps>(s22, smem);
    const float sw12 = block_sum<kWarps>(s12, smem);

    const float inv_Dg = 1.0f / static_cast<float>(Dg);
    if (threadIdx.x == 0) {
        s_ubar_r = tot_ur * inv_Dg;
        s_ubar_i = tot_ui * inv_Dg;
        const float t11 = wrr * sw11 + wri * sw12;
        const float t12 = wrr * sw12 + wri * sw22;
        const float t21 = wri * sw11 + wii * sw12;
        const float t22 = wri * sw12 + wii * sw22;
        const float m11 = -(t11 * wrr + t12 * wri);
        const float m22 = -(t21 * wri + t22 * wii);
        const float m12 = -0.5f * ((t11 * wri + t12 * wii) + (t21 * wrr + t22 * wri));

        const float inv_detW = 1.0f / fmaxf(wrr * wii - wri * wri, 1e-30f);
        const float a11 = wii * inv_detW, a22 = wrr * inv_detW, a12 = -wri * inv_detW;
        const float sigma = a11 + a22;
        const float delta = fmaxf(a11 * a22 - a12 * a12, 1e-30f);
        s_gv12 = (2.0f * a11 * a22 * m12 - a12 * (a22 * m11 + a11 * m22)) / (2.0f * sigma * delta);
        s_gv11 = (m11 - 2.0f * a12 * s_gv12) / (2.0f * a11);
        s_gv22 = (m22 - 2.0f * a12 * s_gv12) / (2.0f * a22);
    }
    __syncthreads();

    const float ubar_r = s_ubar_r, ubar_i = s_ubar_i;
    const float gv11 = s_gv11, gv22 = s_gv22, gv12 = s_gv12;
    const float two_inv_Dg = 2.0f * inv_Dg;

    for (int64_t d = threadIdx.x; d < Dg; d += kThreads) {
        const auto xv = cplx::internal::cplx_io<Z>::load(x_row + d);
        const auto gv = cplx::internal::cplx_io<Z>::load(go_row + d);
        const float cr = static_cast<float>(xv.re) - mu.re;
        const float ci = static_cast<float>(xv.im) - mu.im;
        const float gr = static_cast<float>(gv.re), gi = static_cast<float>(gv.im);
        float ur = gr, ui = gi;
        if (gamma != nullptr) {
            const int64_t c = g * c_per_g + (d / S);
            const float grr = gamma[c * 3 + 0], gii = gamma[c * 3 + 1], gri = gamma[c * 3 + 2];
            ur = grr * gr + gri * gi;
            ui = gri * gr + gii * gi;
        }
        const float dur = ur - ubar_r, dui = ui - ubar_i;
        const float dx_r = wrr * dur + wri * dui + two_inv_Dg * (gv11 * cr + gv12 * ci);
        const float dx_i = wri * dur + wii * dui + two_inv_Dg * (gv12 * cr + gv22 * ci);
        cplx::internal::cplx_io<Z>::store(gx_row + d, cplx::cfloat(dx_r, dx_i));
    }
}

template <typename Z>
__global__ void gn_bwd_params_kernel(const Z* __restrict__ grad_out,
                                     const Z* __restrict__ x,
                                     const cplx::cfloat* __restrict__ mean,
                                     const float* __restrict__ w,
                                     float* __restrict__ grad_gamma,
                                     float* __restrict__ grad_beta_f,
                                     int64_t N,
                                     int64_t C,
                                     int64_t G,
                                     int64_t S,
                                     int blocks_per_c) {
    const int c = blockIdx.y;
    const int bx = blockIdx.x;
    const int64_t c_per_g = C / G;
    const int64_t g = c / c_per_g;
    const int64_t NS = N * S;
    const int64_t stride = static_cast<int64_t>(blocks_per_c) * 256;
    const int64_t start = static_cast<int64_t>(bx) * 256 + threadIdx.x;

    float s_ggrr = 0.0f, s_ggii = 0.0f, s_ggri = 0.0f, s_br = 0.0f, s_bi = 0.0f;
    for (int64_t ns = start; ns < NS; ns += stride) {
        const int64_t n_idx = ns / S;
        const int64_t s_idx = ns - n_idx * S;
        const int64_t off = (n_idx * C + c) * S + s_idx;
        const auto xv = cplx::internal::cplx_io<Z>::load(x + off);
        const auto gv = cplx::internal::cplx_io<Z>::load(grad_out + off);
        const float gr = static_cast<float>(gv.re), gi = static_cast<float>(gv.im);
        if (grad_beta_f != nullptr) { s_br += gr; s_bi += gi; }
        if (grad_gamma != nullptr) {
            const int64_t row = n_idx * G + g;
            const cplx::cfloat mu = mean[row];
            const float wrr = w[row * 3 + 0], wii = w[row * 3 + 1], wri = w[row * 3 + 2];
            const float cr = static_cast<float>(xv.re) - mu.re;
            const float ci = static_cast<float>(xv.im) - mu.im;
            const float nr = wrr * cr + wri * ci;
            const float ni = wri * cr + wii * ci;
            s_ggrr += gr * nr; s_ggii += gi * ni; s_ggri += gr * ni + gi * nr;
        }
    }
    __shared__ float smem[8];
    const float t_rr = grad_gamma ? block_sum<8>(s_ggrr, smem) : 0.0f;
    const float t_ii = grad_gamma ? block_sum<8>(s_ggii, smem) : 0.0f;
    const float t_ri = grad_gamma ? block_sum<8>(s_ggri, smem) : 0.0f;
    const float t_br = grad_beta_f ? block_sum<8>(s_br, smem) : 0.0f;
    const float t_bi = grad_beta_f ? block_sum<8>(s_bi, smem) : 0.0f;
    if (threadIdx.x == 0) {
        if (grad_gamma != nullptr) {
            atomicAdd(grad_gamma + c * 3 + 0, t_rr);
            atomicAdd(grad_gamma + c * 3 + 1, t_ii);
            atomicAdd(grad_gamma + c * 3 + 2, t_ri);
        }
        if (grad_beta_f != nullptr) {
            atomicAdd(grad_beta_f + c * 2 + 0, t_br);
            atomicAdd(grad_beta_f + c * 2 + 1, t_bi);
        }
    }
}

// =========================================================================
// 6. Gauss 3M Prep & Combine Kernels (for Tensor Core Linear & Conv2d)
// =========================================================================

template <typename Z, typename R>
__global__ void split_3m_kernel(const Z* __restrict__ z,
                                R* __restrict__ out_re,
                                R* __restrict__ out_im,
                                R* __restrict__ out_sum,
                                int64_t n,
                                float im_sign) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto v = cplx::internal::cplx_io<Z>::load(z + i);
    const float re = static_cast<float>(v.re);
    const float im = static_cast<float>(v.im) * im_sign;
    cplx::internal::storage_io<R>::store(out_re + i, re);
    cplx::internal::storage_io<R>::store(out_im + i, im);
    cplx::internal::storage_io<R>::store(out_sum + i, re + im);
}

template <typename R, typename Z>
__global__ void combine_3m_kernel(const R* __restrict__ p1,
                                  const R* __restrict__ p2,
                                  const R* __restrict__ p3,
                                  const Z* __restrict__ bias,
                                  int64_t bias_len,
                                  int64_t bias_inner,
                                  Z* __restrict__ out_z,
                                  int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v1 = cplx::internal::storage_io<R>::load(p1 + i);
    const float v2 = cplx::internal::storage_io<R>::load(p2 + i);
    const float v3 = cplx::internal::storage_io<R>::load(p3 + i);
    float re = v1 - v2;
    float im = v3 - v1 - v2;
    if (bias != nullptr) {
        const int64_t b_idx = (bias_inner == 1) ? (i % bias_len) : ((i / bias_inner) % bias_len);
        const auto bv = cplx::internal::cplx_io<Z>::load(bias + b_idx);
        re += static_cast<float>(bv.re);
        im += static_cast<float>(bv.im);
    }
    cplx::internal::cplx_io<Z>::store(out_z + i, cplx::cfloat(re, im));
}

bool parse_ncs(const cplx_tensor_desc_t* x, int64_t& N, int64_t& C, int64_t& S) noexcept {
    int64_t numel = 0;
    if (!cplx::internal::validate_contiguous_tensor(x, "x", numel)) return false;
    if (x->ndim < 2) {
        cplx::internal::set_error("norm tensor must have ndim >= 2 ([N, C, ...])");
        return false;
    }
    N = x->shape[0];
    C = x->shape[1];
    int64_t s = 1;
    for (int32_t i = 2; i < x->ndim; ++i) s *= x->shape[i];
    S = s;
    return true;
}

}  // namespace

extern "C" {

CPLX_API int32_t cplx_split_gelu_fwd(const cplx_tensor_desc_t* z, const cplx_tensor_desc_t* out, void* stream_ptr) {
    int64_t n = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (!cplx::internal::same_shape(z, out) || z->dtype != out->dtype) return cplx::internal::fail("shape/dtype mismatch");
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        split_gelu_fwd_kernel<Z><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(z->data), reinterpret_cast<Z*>(out->data), n);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "split_gelu_fwd_kernel");
    });
}

CPLX_API int32_t cplx_split_gelu_bwd(const cplx_tensor_desc_t* grad_out,
                                     const cplx_tensor_desc_t* z,
                                     const cplx_tensor_desc_t* grad_z,
                                     void* stream_ptr) {
    int64_t n = 0, ng = 0, ngz = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", ng) ||
        !cplx::internal::validate_contiguous_tensor(grad_z, "grad_z", ngz)) return -1;
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        split_gelu_bwd_kernel<Z><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grad_out->data), reinterpret_cast<const Z*>(z->data),
            reinterpret_cast<Z*>(grad_z->data), n);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "split_gelu_bwd_kernel");
    });
}

CPLX_API int32_t cplx_mod_silu_fwd(const cplx_tensor_desc_t* z, const cplx_tensor_desc_t* out, float eps, void* stream_ptr) {
    int64_t n = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        mod_silu_fwd_kernel<Z><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(z->data), reinterpret_cast<Z*>(out->data), n, eps);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "mod_silu_fwd_kernel");
    });
}

CPLX_API int32_t cplx_mod_silu_bwd(const cplx_tensor_desc_t* grad_out,
                                   const cplx_tensor_desc_t* z,
                                   const cplx_tensor_desc_t* grad_z,
                                   float eps,
                                   void* stream_ptr) {
    int64_t n = 0, ng = 0, ngz = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", ng) ||
        !cplx::internal::validate_contiguous_tensor(grad_z, "grad_z", ngz)) return -1;
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        mod_silu_bwd_kernel<Z><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grad_out->data), reinterpret_cast<const Z*>(z->data),
            reinterpret_cast<Z*>(grad_z->data), n, eps);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "mod_silu_bwd_kernel");
    });
}

CPLX_API int32_t cplx_mod_tanh_fwd(const cplx_tensor_desc_t* z, const cplx_tensor_desc_t* out, void* stream_ptr) {
    int64_t n = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        mod_tanh_fwd_kernel<Z><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(z->data), reinterpret_cast<Z*>(out->data), n);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "mod_tanh_fwd_kernel");
    });
}

CPLX_API int32_t cplx_mod_tanh_bwd(const cplx_tensor_desc_t* grad_out,
                                   const cplx_tensor_desc_t* z,
                                   const cplx_tensor_desc_t* grad_z,
                                   void* stream_ptr) {
    int64_t n = 0, ng = 0, ngz = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", ng) ||
        !cplx::internal::validate_contiguous_tensor(grad_z, "grad_z", ngz)) return -1;
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        mod_tanh_bwd_kernel<Z><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grad_out->data), reinterpret_cast<const Z*>(z->data),
            reinterpret_cast<Z*>(grad_z->data), n);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "mod_tanh_bwd_kernel");
    });
}

CPLX_API int32_t cplx_mod_swiglu_fwd(const cplx_tensor_desc_t* gate,
                                     const cplx_tensor_desc_t* val,
                                     const cplx_tensor_desc_t* out,
                                     float eps,
                                     void* stream_ptr) {
    (void)eps;
    int64_t ng = 0, nv = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(gate, "gate", ng) ||
        !cplx::internal::validate_contiguous_tensor(val, "val", nv) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (!cplx::internal::same_shape(gate, val) || !cplx::internal::same_shape(gate, out) ||
        gate->dtype != val->dtype || gate->dtype != out->dtype) {
        return cplx::internal::fail("gate, val, out must share shape and dtype");
    }
    if (ng == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(gate->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        mod_swiglu_fwd_kernel<Z><<<grid_for(ng), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(gate->data), reinterpret_cast<const Z*>(val->data),
            reinterpret_cast<Z*>(out->data), ng);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "mod_swiglu_fwd_kernel");
    });
}

CPLX_API int32_t cplx_mod_swiglu_bwd(const cplx_tensor_desc_t* grad_out,
                                     const cplx_tensor_desc_t* gate,
                                     const cplx_tensor_desc_t* val,
                                     const cplx_tensor_desc_t* grad_gate,
                                     const cplx_tensor_desc_t* grad_val,
                                     float eps,
                                     void* stream_ptr) {
    int64_t ngo = 0, ng = 0, nv = 0;
    if (!cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", ngo) ||
        !cplx::internal::validate_contiguous_tensor(gate, "gate", ng) ||
        !cplx::internal::validate_contiguous_tensor(val, "val", nv)) return -1;
    if (ng == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(gate->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        mod_swiglu_bwd_kernel<Z><<<grid_for(ng), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grad_out->data), reinterpret_cast<const Z*>(gate->data),
            reinterpret_cast<const Z*>(val->data),
            grad_gate ? reinterpret_cast<Z*>(grad_gate->data) : nullptr,
            grad_val ? reinterpret_cast<Z*>(grad_val->data) : nullptr,
            ng, eps);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "mod_swiglu_bwd_kernel");
    });
}

CPLX_API int32_t cplx_dropout_fwd(const cplx_tensor_desc_t* z,
                                  const cplx_tensor_desc_t* out,
                                  float p,
                                  uint64_t seed,
                                  int64_t channel_elem_stride,
                                  void* stream_ptr) {
    int64_t n = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (p < 0.0f || p > 1.0f) return cplx::internal::fail("dropout p must be in [0, 1]");
    if (n == 0) return 0;
    const float inv_keep = (p < 1.0f) ? (1.0f / (1.0f - p)) : 0.0f;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        dropout_kernel<Z><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(z->data), reinterpret_cast<Z*>(out->data),
            n, p, inv_keep, seed, channel_elem_stride);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "dropout_kernel");
    });
}

CPLX_API int32_t cplx_dropout_bwd(const cplx_tensor_desc_t* grad_out,
                                  const cplx_tensor_desc_t* grad_z,
                                  float p,
                                  uint64_t seed,
                                  int64_t channel_elem_stride,
                                  void* stream_ptr) {
    return cplx_dropout_fwd(grad_out, grad_z, p, seed, channel_elem_stride, stream_ptr);
}

CPLX_API int32_t cplx_softmax_fwd(const cplx_tensor_desc_t* z,
                                  const cplx_tensor_desc_t* out,
                                  float tau,
                                  int32_t phase_preserve,
                                  float eps,
                                  void* stream_ptr) {
    int64_t n = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (z->ndim < 1 || !cplx::internal::same_shape(z, out)) return cplx::internal::fail("softmax shape mismatch");
    if (tau <= 0.0f) return cplx::internal::fail("tau must be > 0");
    const int64_t D = z->shape[z->ndim - 1];
    if (n == 0 || D == 0) return 0;
    const int64_t M = n / D;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (phase_preserve) {
        if (z->dtype != out->dtype) return cplx::internal::fail("phase_preserve out must match z dtype");
    } else if (out->dtype != CPLX_DTYPE_F32) {
        return cplx::internal::fail("real prob softmax requires float32 out");
    }
    return dispatch_cplx(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        complex_softmax_fwd_kernel<Z, 256><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(z->data), out->data, M, D, 1.0f / tau, phase_preserve, eps);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "complex_softmax_fwd_kernel");
    });
}

CPLX_API int32_t cplx_softmax_bwd(const cplx_tensor_desc_t* grad_out,
                                  const cplx_tensor_desc_t* z,
                                  const cplx_tensor_desc_t* fwd_out,
                                  const cplx_tensor_desc_t* grad_z,
                                  float tau,
                                  int32_t phase_preserve,
                                  float eps,
                                  void* stream_ptr) {
    int64_t n = 0, ngo = 0, nf = 0, ngz = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", n) ||
        !cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", ngo) ||
        !cplx::internal::validate_contiguous_tensor(fwd_out, "fwd_out", nf) ||
        !cplx::internal::validate_contiguous_tensor(grad_z, "grad_z", ngz)) return -1;
    const int64_t D = z->shape[z->ndim - 1];
    if (n == 0 || D == 0) return 0;
    const int64_t M = n / D;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        complex_softmax_bwd_kernel<Z, 256><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
            grad_out->data, reinterpret_cast<const Z*>(z->data), fwd_out->data,
            reinterpret_cast<Z*>(grad_z->data), M, D, 1.0f / tau, phase_preserve, eps);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "complex_softmax_bwd_kernel");
    });
}

CPLX_API int32_t cplx_mod_maxpool2d_fwd(const cplx_tensor_desc_t* in,
                                        const cplx_tensor_desc_t* out,
                                        const cplx_tensor_desc_t* indices_i32,
                                        int32_t kH, int32_t kW,
                                        int32_t sH, int32_t sW,
                                        int32_t pH, int32_t pW,
                                        void* stream_ptr) {
    int64_t ni = 0, no = 0, nidx = 0;
    if (!cplx::internal::validate_contiguous_tensor(in, "in", ni) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no) ||
        !cplx::internal::validate_contiguous_tensor(indices_i32, "indices_i32", nidx)) return -1;
    if (in->ndim != 4 || out->ndim != 4 || indices_i32->ndim != 4 ||
        in->dtype != out->dtype || indices_i32->dtype != CPLX_DTYPE_I32) {
        return cplx::internal::fail("maxpool2d expects [N,C,H,W] complex and int32 indices");
    }
    if (no == 0) return 0;
    const int64_t NC = in->shape[0] * in->shape[1];
    const int H = static_cast<int>(in->shape[2]), W = static_cast<int>(in->shape[3]);
    const int Ho = static_cast<int>(out->shape[2]), Wo = static_cast<int>(out->shape[3]);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(in->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        mod_maxpool2d_fwd_kernel<Z><<<grid_for(no), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(in->data), reinterpret_cast<Z*>(out->data),
            reinterpret_cast<int32_t*>(indices_i32->data),
            NC, H, W, Ho, Wo, kH, kW, sH, sW, pH, pW);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "mod_maxpool2d_fwd_kernel");
    });
}

CPLX_API int32_t cplx_mod_maxpool2d_bwd(const cplx_tensor_desc_t* grad_out,
                                        const cplx_tensor_desc_t* indices_i32,
                                        const cplx_tensor_desc_t* grad_in,
                                        void* stream_ptr) {
    int64_t ngo = 0, nidx = 0, ngi = 0;
    if (!cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", ngo) ||
        !cplx::internal::validate_contiguous_tensor(indices_i32, "indices_i32", nidx) ||
        !cplx::internal::validate_contiguous_tensor(grad_in, "grad_in", ngi)) return -1;
    if (grad_out->ndim != 4 || grad_in->ndim != 4 || indices_i32->dtype != CPLX_DTYPE_I32) {
        return cplx::internal::fail("maxpool2d_bwd expects 4D tensors and i32 indices");
    }
    if (ngi == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int64_t NC = grad_in->shape[0] * grad_in->shape[1];
    const int64_t HW = grad_in->shape[2] * grad_in->shape[3];
    const int64_t HoWo = grad_out->shape[2] * grad_out->shape[3];

    float* gi_f = nullptr;
    const bool is_cf32 = (grad_in->dtype == CPLX_DTYPE_CFLOAT);
    if (is_cf32) {
        gi_f = reinterpret_cast<float*>(grad_in->data);
    } else {
        const cudaError_t aerr = cudaMallocAsync(&gi_f, static_cast<size_t>(ngi * 2) * sizeof(float), stream);
        if (aerr != cudaSuccess) return cplx::internal::fail_cuda(aerr, "cudaMallocAsync grad_in");
    }
    cudaMemsetAsync(gi_f, 0, static_cast<size_t>(ngi * 2) * sizeof(float), stream);

    const int32_t rc = dispatch_cplx(grad_in->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        mod_maxpool2d_bwd_scatter_kernel<Z><<<grid_for(ngo), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grad_out->data),
            reinterpret_cast<const int32_t*>(indices_i32->data),
            gi_f, NC, HoWo, HW);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "mod_maxpool2d_bwd_scatter");
        if (!is_cf32) {
            copy_f32_pairs_to_cplx_kernel<Z><<<grid_for(ngi), 256, 0, stream>>>(
                gi_f, reinterpret_cast<Z*>(grad_in->data), ngi);
            err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "copy_f32_pairs_to_cplx");
        }
        return 0;
    });
    if (!is_cf32) cudaFreeAsync(gi_f, stream);
    return rc;
}

CPLX_API int32_t cplx_avgpool2d_fwd(const cplx_tensor_desc_t* in,
                                    const cplx_tensor_desc_t* out,
                                    int32_t kH, int32_t kW,
                                    int32_t sH, int32_t sW,
                                    int32_t pH, int32_t pW,
                                    int32_t count_include_pad,
                                    void* stream_ptr) {
    int64_t ni = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(in, "in", ni) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (in->ndim != 4 || out->ndim != 4 || in->dtype != out->dtype) return cplx::internal::fail("avgpool2d expects [N,C,H,W]");
    if (no == 0) return 0;
    const int64_t NC = in->shape[0] * in->shape[1];
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(in->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        avgpool2d_fwd_kernel<Z><<<grid_for(no), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(in->data), reinterpret_cast<Z*>(out->data),
            NC, static_cast<int>(in->shape[2]), static_cast<int>(in->shape[3]),
            static_cast<int>(out->shape[2]), static_cast<int>(out->shape[3]),
            kH, kW, sH, sW, pH, pW, count_include_pad);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "avgpool2d_fwd_kernel");
    });
}

CPLX_API int32_t cplx_avgpool2d_bwd(const cplx_tensor_desc_t* grad_out,
                                    const cplx_tensor_desc_t* grad_in,
                                    int32_t kH, int32_t kW,
                                    int32_t sH, int32_t sW,
                                    int32_t pH, int32_t pW,
                                    int32_t count_include_pad,
                                    void* stream_ptr) {
    int64_t ngo = 0, ngi = 0;
    if (!cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", ngo) ||
        !cplx::internal::validate_contiguous_tensor(grad_in, "grad_in", ngi)) return -1;
    if (ngi == 0) return 0;
    const int64_t NC = grad_in->shape[0] * grad_in->shape[1];
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(grad_in->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        avgpool2d_bwd_kernel<Z><<<grid_for(ngi), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grad_out->data), reinterpret_cast<Z*>(grad_in->data),
            NC, static_cast<int>(grad_in->shape[2]), static_cast<int>(grad_in->shape[3]),
            static_cast<int>(grad_out->shape[2]), static_cast<int>(grad_out->shape[3]),
            kH, kW, sH, sW, pH, pW, count_include_pad);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "avgpool2d_bwd_kernel");
    });
}

CPLX_API int32_t cplx_batch_norm_fwd(const cplx_tensor_desc_t* x,
                                     const cplx_tensor_desc_t* gamma,
                                     const cplx_tensor_desc_t* beta,
                                     const cplx_tensor_desc_t* out,
                                     const cplx_tensor_desc_t* running_mean,
                                     const cplx_tensor_desc_t* running_cov,
                                     const cplx_tensor_desc_t* save_mean,
                                     const cplx_tensor_desc_t* save_w,
                                     int32_t training,
                                     float momentum,
                                     float eps,
                                     void* stream_ptr) {
    int64_t N = 0, C = 0, S = 0, no = 0;
    if (!parse_ncs(x, N, C, S) || !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (!cplx::internal::same_shape(x, out) || x->dtype != out->dtype) return cplx::internal::fail("x/out shape/dtype mismatch");
    if (N == 0 || C == 0 || S == 0) return 0;

    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int64_t NS = N * S;
    const int blocks_per_c = training ? static_cast<int>(std::min<int64_t>(32, (NS + 255) / 256)) : 1;

    ChanCov2* d_partial = nullptr;
    cplx::cfloat* d_use_mean = nullptr;
    float* d_use_w = nullptr;
    if (training) {
        if (cudaMallocAsync(&d_partial, static_cast<size_t>(C * blocks_per_c) * sizeof(ChanCov2), stream) != cudaSuccess) {
            return cplx::internal::fail("cudaMallocAsync partial failed");
        }
    }
    if (cudaMallocAsync(&d_use_mean, static_cast<size_t>(C) * sizeof(cplx::cfloat), stream) != cudaSuccess ||
        cudaMallocAsync(&d_use_w, static_cast<size_t>(C * 3) * sizeof(float), stream) != cudaSuccess) {
        if (d_partial) cudaFreeAsync(d_partial, stream);
        if (d_use_mean) cudaFreeAsync(d_use_mean, stream);
        return cplx::internal::fail("cudaMallocAsync bn stats failed");
    }

    const int32_t rc = dispatch_cplx(x->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (training) {
            const dim3 grid_p(static_cast<unsigned int>(blocks_per_c), static_cast<unsigned int>(C));
            bn_stats_partial_kernel<Z, 256><<<grid_p, 256, 0, stream>>>(
                reinterpret_cast<const Z*>(x->data), d_partial, N, C, S, blocks_per_c);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "bn_stats_partial_kernel");
        }
        bn_finalize_stats_kernel<<<static_cast<unsigned int>(C), 32, 0, stream>>>(
            d_partial,
            running_mean ? reinterpret_cast<cplx::cfloat*>(running_mean->data) : nullptr,
            running_cov ? reinterpret_cast<float*>(running_cov->data) : nullptr,
            d_use_mean,
            d_use_w,
            save_mean ? reinterpret_cast<cplx::cfloat*>(save_mean->data) : nullptr,
            save_w ? reinterpret_cast<float*>(save_w->data) : nullptr,
            C, blocks_per_c, training, momentum, eps);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "bn_finalize_stats_kernel");

        bn_apply_kernel<Z, Z><<<grid_for(N * C * S), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(x->data), d_use_mean, d_use_w,
            gamma ? reinterpret_cast<const float*>(gamma->data) : nullptr,
            beta ? reinterpret_cast<const Z*>(beta->data) : nullptr,
            reinterpret_cast<Z*>(out->data), N, C, S);
        err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "bn_apply_kernel");
    });

    if (d_partial) cudaFreeAsync(d_partial, stream);
    cudaFreeAsync(d_use_mean, stream);
    cudaFreeAsync(d_use_w, stream);
    return rc;
}

CPLX_API int32_t cplx_batch_norm_bwd(const cplx_tensor_desc_t* grad_out,
                                     const cplx_tensor_desc_t* x,
                                     const cplx_tensor_desc_t* mean,
                                     const cplx_tensor_desc_t* w,
                                     const cplx_tensor_desc_t* gamma,
                                     const cplx_tensor_desc_t* grad_x,
                                     const cplx_tensor_desc_t* grad_gamma,
                                     const cplx_tensor_desc_t* grad_beta,
                                     void* stream_ptr) {
    int64_t N = 0, C = 0, S = 0, ngo = 0, ngx = 0;
    if (!parse_ncs(x, N, C, S) ||
        !cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", ngo) ||
        !cplx::internal::validate_contiguous_tensor(grad_x, "grad_x", ngx)) return -1;
    if (N == 0 || C == 0 || S == 0) return 0;

    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int64_t NS = N * S;
    const int blocks_per_c = static_cast<int>(std::min<int64_t>(32, (NS + 255) / 256));

    float* d_accum = nullptr;
    float* d_coeffs = nullptr;
    float* tmp_gb = nullptr;
    if (cudaMallocAsync(&d_accum, static_cast<size_t>(C * 5) * sizeof(float), stream) != cudaSuccess ||
        cudaMallocAsync(&d_coeffs, static_cast<size_t>(C * 5) * sizeof(float), stream) != cudaSuccess) {
        if (d_accum) cudaFreeAsync(d_accum, stream);
        return cplx::internal::fail("cudaMallocAsync bn_bwd failed");
    }
    cudaMemsetAsync(d_accum, 0, static_cast<size_t>(C * 5) * sizeof(float), stream);

    if (grad_gamma != nullptr) {
        cudaMemsetAsync(grad_gamma->data, 0, static_cast<size_t>(C * 3) * sizeof(float), stream);
    }
    if (grad_beta != nullptr) {
        if (grad_beta->dtype == CPLX_DTYPE_CFLOAT) {
            tmp_gb = reinterpret_cast<float*>(grad_beta->data);
        } else {
            const cudaError_t aerr = cudaMallocAsync(&tmp_gb, static_cast<size_t>(C * 2) * sizeof(float), stream);
            if (aerr != cudaSuccess) {
                cudaFreeAsync(d_accum, stream);
                cudaFreeAsync(d_coeffs, stream);
                return cplx::internal::fail_cuda(aerr, "cudaMallocAsync bn_bwd grad_beta");
            }
        }
        cudaMemsetAsync(tmp_gb, 0, static_cast<size_t>(C * 2) * sizeof(float), stream);
    }

    const int32_t rc = dispatch_cplx(x->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        const dim3 grid_r(static_cast<unsigned int>(blocks_per_c), static_cast<unsigned int>(C));
        bn_bwd_reduce_kernel<Z, 256><<<grid_r, 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grad_out->data), reinterpret_cast<const Z*>(x->data),
            reinterpret_cast<const cplx::cfloat*>(mean->data), reinterpret_cast<const float*>(w->data),
            gamma ? reinterpret_cast<const float*>(gamma->data) : nullptr,
            d_accum,
            grad_gamma ? reinterpret_cast<float*>(grad_gamma->data) : nullptr,
            tmp_gb,
            N, C, S, blocks_per_c);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "bn_bwd_reduce_kernel");

        bn_bwd_solve_lyap_kernel<<<grid_for(C), 256, 0, stream>>>(
            reinterpret_cast<const float*>(w->data), d_accum, d_coeffs, C, 1.0f / static_cast<float>(NS));
        err = cudaGetLastError();
        if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "bn_bwd_solve_lyap_kernel");

        bn_bwd_dx_kernel<Z><<<grid_for(N * C * S), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grad_out->data), reinterpret_cast<const Z*>(x->data),
            reinterpret_cast<const cplx::cfloat*>(mean->data), reinterpret_cast<const float*>(w->data),
            gamma ? reinterpret_cast<const float*>(gamma->data) : nullptr,
            d_coeffs, reinterpret_cast<Z*>(grad_x->data), N, C, S, 2.0f / static_cast<float>(NS));
        err = cudaGetLastError();
        if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "bn_bwd_dx_kernel");

        if (grad_beta != nullptr && grad_beta->dtype != CPLX_DTYPE_CFLOAT) {
            copy_f32_pairs_to_cplx_kernel<Z><<<grid_for(C), 256, 0, stream>>>(
                tmp_gb, reinterpret_cast<Z*>(grad_beta->data), C);
            err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "copy_f32_pairs_to_cplx");
        }
        return 0;
    });

    cudaFreeAsync(d_accum, stream);
    cudaFreeAsync(d_coeffs, stream);
    if (tmp_gb != nullptr && grad_beta->dtype != CPLX_DTYPE_CFLOAT) cudaFreeAsync(tmp_gb, stream);
    return rc;
}

CPLX_API int32_t cplx_group_norm_fwd(const cplx_tensor_desc_t* x,
                                      const cplx_tensor_desc_t* gamma,
                                      const cplx_tensor_desc_t* beta,
                                      const cplx_tensor_desc_t* out,
                                      const cplx_tensor_desc_t* save_mean,
                                      const cplx_tensor_desc_t* save_w,
                                      int32_t num_groups,
                                      float eps,
                                      void* stream_ptr) {
    int64_t N = 0, C = 0, S = 0, no = 0;
    if (!parse_ncs(x, N, C, S) || !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (num_groups <= 0 || (C % num_groups) != 0) return cplx::internal::fail("C must be divisible by num_groups");
    if (N == 0 || C == 0 || S == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(x->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        complex_groupnorm_fwd_kernel<Z, Z, 256><<<static_cast<unsigned int>(N * num_groups), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(x->data),
            gamma ? reinterpret_cast<const float*>(gamma->data) : nullptr,
            beta ? reinterpret_cast<const Z*>(beta->data) : nullptr,
            reinterpret_cast<Z*>(out->data),
            save_mean ? reinterpret_cast<cplx::cfloat*>(save_mean->data) : nullptr,
            save_w ? reinterpret_cast<float*>(save_w->data) : nullptr,
            N, C, num_groups, S, eps);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "complex_groupnorm_fwd_kernel");
    });
}

CPLX_API int32_t cplx_group_norm_bwd(const cplx_tensor_desc_t* grad_out,
                                      const cplx_tensor_desc_t* x,
                                      const cplx_tensor_desc_t* mean,
                                      const cplx_tensor_desc_t* w,
                                      const cplx_tensor_desc_t* gamma,
                                      const cplx_tensor_desc_t* grad_x,
                                      const cplx_tensor_desc_t* grad_gamma,
                                      const cplx_tensor_desc_t* grad_beta,
                                      int32_t num_groups,
                                      void* stream_ptr) {
    int64_t N = 0, C = 0, S = 0, ngo = 0, ngx = 0;
    if (!parse_ncs(x, N, C, S) ||
        !cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", ngo) ||
        !cplx::internal::validate_contiguous_tensor(grad_x, "grad_x", ngx)) return -1;
    if (num_groups <= 0 || (C % num_groups) != 0) return cplx::internal::fail("C must be divisible by num_groups");
    if (N == 0 || C == 0 || S == 0) return 0;

    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    float* tmp_gb = nullptr;
    if (grad_gamma != nullptr) cudaMemsetAsync(grad_gamma->data, 0, static_cast<size_t>(C * 3) * sizeof(float), stream);
    if (grad_beta != nullptr) {
        if (grad_beta->dtype == CPLX_DTYPE_CFLOAT) {
            tmp_gb = reinterpret_cast<float*>(grad_beta->data);
        } else {
            const cudaError_t aerr = cudaMallocAsync(&tmp_gb, static_cast<size_t>(C * 2) * sizeof(float), stream);
            if (aerr != cudaSuccess) return cplx::internal::fail_cuda(aerr, "cudaMallocAsync gn_bwd grad_beta");
        }
        cudaMemsetAsync(tmp_gb, 0, static_cast<size_t>(C * 2) * sizeof(float), stream);
    }

    const int32_t rc = dispatch_cplx(x->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        complex_groupnorm_bwd_dx_kernel<Z, 256><<<static_cast<unsigned int>(N * num_groups), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grad_out->data), reinterpret_cast<const Z*>(x->data),
            reinterpret_cast<const cplx::cfloat*>(mean->data), reinterpret_cast<const float*>(w->data),
            gamma ? reinterpret_cast<const float*>(gamma->data) : nullptr,
            reinterpret_cast<Z*>(grad_x->data), N, C, num_groups, S);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "complex_groupnorm_bwd_dx_kernel");

        if (grad_gamma != nullptr || tmp_gb != nullptr) {
            const int blocks_per_c = static_cast<int>(std::min<int64_t>(32, (N * S + 255) / 256));
            const dim3 grid_r(static_cast<unsigned int>(blocks_per_c), static_cast<unsigned int>(C));
            gn_bwd_params_kernel<Z><<<grid_r, 256, 0, stream>>>(
                reinterpret_cast<const Z*>(grad_out->data), reinterpret_cast<const Z*>(x->data),
                reinterpret_cast<const cplx::cfloat*>(mean->data), reinterpret_cast<const float*>(w->data),
                grad_gamma ? reinterpret_cast<float*>(grad_gamma->data) : nullptr,
                tmp_gb, N, C, num_groups, S, blocks_per_c);
            err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "gn_bwd_params_kernel");

            if (grad_beta != nullptr && grad_beta->dtype != CPLX_DTYPE_CFLOAT) {
                copy_f32_pairs_to_cplx_kernel<Z><<<grid_for(C), 256, 0, stream>>>(
                    tmp_gb, reinterpret_cast<Z*>(grad_beta->data), C);
                err = cudaGetLastError();
                if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "copy_f32_pairs_to_cplx");
            }
        }
        return 0;
    });
    if (tmp_gb != nullptr && grad_beta->dtype != CPLX_DTYPE_CFLOAT) cudaFreeAsync(tmp_gb, stream);
    return rc;
}

CPLX_API int32_t cplx_split_3m(const cplx_tensor_desc_t* z,
                               const cplx_tensor_desc_t* out_re,
                               const cplx_tensor_desc_t* out_im,
                               const cplx_tensor_desc_t* out_sum,
                               int32_t conj,
                               void* stream_ptr) {
    int64_t nz = 0, nr = 0, ni = 0, ns = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", nz) ||
        !cplx::internal::validate_contiguous_tensor(out_re, "out_re", nr) ||
        !cplx::internal::validate_contiguous_tensor(out_im, "out_im", ni) ||
        !cplx::internal::validate_contiguous_tensor(out_sum, "out_sum", ns)) return -1;
    if (nz != nr || nz != ni || nz != ns) return cplx::internal::fail("split_3m shape mismatch");
    if (nz == 0) return 0;
    const float im_sign = conj ? -1.0f : 1.0f;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        return dispatch_real_lowp(out_re->dtype, [&](auto rtag) {
            using R = decltype(rtag);
            split_3m_kernel<Z, R><<<grid_for(nz), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(z->data),
                reinterpret_cast<R*>(out_re->data),
                reinterpret_cast<R*>(out_im->data),
                reinterpret_cast<R*>(out_sum->data),
                nz, im_sign);
            const cudaError_t err = cudaGetLastError();
            return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "split_3m_kernel");
        });
    });
}

CPLX_API int32_t cplx_combine_3m(const cplx_tensor_desc_t* p1,
                                 const cplx_tensor_desc_t* p2,
                                 const cplx_tensor_desc_t* p3,
                                 const cplx_tensor_desc_t* bias,
                                 const cplx_tensor_desc_t* out_z,
                                 void* stream_ptr) {
    int64_t n1 = 0, n2 = 0, n3 = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(p1, "p1", n1) ||
        !cplx::internal::validate_contiguous_tensor(p2, "p2", n2) ||
        !cplx::internal::validate_contiguous_tensor(p3, "p3", n3) ||
        !cplx::internal::validate_contiguous_tensor(out_z, "out_z", no)) return -1;
    if (n1 != n2 || n1 != n3 || n1 != no) return cplx::internal::fail("combine_3m shape mismatch");
    int64_t bias_len = 1, bias_inner = 1;
    if (bias != nullptr) {
        if (!cplx::internal::parse_axis_broadcast(out_z, bias, bias_len, bias_inner) || bias->dtype != out_z->dtype) {
            return cplx::internal::fail("combine_3m bias must match out_z dtype and broadcast along a single axis");
        }
    }
    if (no == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_real_lowp(p1->dtype, [&](auto rtag) {
        using R = decltype(rtag);
        return dispatch_cplx(out_z->dtype, [&](auto ztag) {
            using Z = decltype(ztag);
            combine_3m_kernel<R, Z><<<grid_for(no), 256, 0, stream>>>(
                reinterpret_cast<const R*>(p1->data), reinterpret_cast<const R*>(p2->data),
                reinterpret_cast<const R*>(p3->data),
                bias ? reinterpret_cast<const Z*>(bias->data) : nullptr,
                bias_len, bias_inner, reinterpret_cast<Z*>(out_z->data), no);
            const cudaError_t err = cudaGetLastError();
            return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "combine_3m_kernel");
        });
    });
}

}  // extern "C"

namespace {

// Ozaki Scheme II (Chinese Remainder Theorem) constants for S=16 pairwise-coprime moduli <= 256
// Product M ~= 4.85736616e37 (~125.19 bits), supporting exact FP64 (beta=53) up to K <= 16384.
__device__ __constant__ int kOzakiMods[16] = {
    256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191
};
__device__ __constant__ int kOzakiInvMj[16] = {
    71, 133, 203, 181, 187, 147, 164, 88, 130, 123, 90, 43, 48, 43, 152, 54
};
__device__ __constant__ double kOzakiInvMHi[16] = {
    3.90625000000000000e-03, 3.92156862745098034e-03, 3.95256916996047404e-03, 3.98406374501992025e-03,
    4.04858299595141705e-03, 4.14937759336099585e-03, 4.18410041841004148e-03, 4.29184549356223174e-03,
    4.36681222707423558e-03, 4.40528634361233521e-03, 4.48430493273542594e-03, 4.73933649289099562e-03,
    5.02512562814070359e-03, 5.07614213197969504e-03, 5.18134715025906755e-03, 5.23560209424083801e-03
};
__device__ __constant__ double kOzakiInvMLo[16] = {
    0.00000000000000000e+00, 5.44226972855468885e-20, 2.67407966652551288e-19, 6.91124890827413173e-20,
    -4.21390318051046262e-20, -3.59901136094773256e-21, 3.59283732472183919e-19, 1.48903302658953398e-20,
    2.27256350564647218e-19, -4.08844519668542641e-19, 6.61217468421652911e-20, -3.61743284089950274e-19,
    -7.40962288733812034e-20, 3.96256631568306173e-19, -1.93246397582908551e-19, -3.17881265231352084e-19
};

__global__ void ozaki_mod_encode_kernel(const double* __restrict__ x,
                                        const int32_t* __restrict__ exps,
                                        int8_t* __restrict__ out_mod,
                                        int64_t R,
                                        int64_t C,
                                        int32_t axis,
                                        int32_t beta) {
    const int64_t rc = R * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rc) return;
    const int64_t r = idx / C;
    const int64_t c = idx - r * C;
    const int32_t e = (axis == 0) ? exps[r] : exps[c];
    const long long vi = llrint(ldexp(x[idx], beta - e));
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int m = kOzakiMods[s];
        int rem = static_cast<int>(vi % static_cast<long long>(m));
        if (rem < 0) rem += m;
        if (rem >= ((m + 1) >> 1)) rem -= m;
        out_mod[static_cast<int64_t>(s) * rc + idx] = static_cast<int8_t>(rem);
    }
}

__global__ void ozaki_crt_decode_kernel(const int32_t* __restrict__ prod_mod,
                                        const int32_t* __restrict__ ea,
                                        const int32_t* __restrict__ eb,
                                        double* __restrict__ out,
                                        int64_t M,
                                        int64_t N,
                                        int32_t beta) {
    const int64_t mn = M * N;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= mn) return;
    const int64_t r = idx / N;
    const int64_t c = idx - r * N;

    double s_hi = 0.0;
    double s_lo = 0.0;
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int m = kOzakiMods[s];
        int rm = prod_mod[static_cast<int64_t>(s) * mn + idx] % m;
        if (rm < 0) rm += m;
        const int u = (rm * kOzakiInvMj[s]) % m;
        const double ud = static_cast<double>(u);
        const double im_hi = kOzakiInvMHi[s];
        const double im_lo = kOzakiInvMLo[s];
        const double p_hi = ud * im_hi;
        const double p_lo = fma(ud, im_hi, -p_hi) + ud * im_lo;
        // Exact TwoSum(s_hi, p_hi)
        const double t = s_hi + p_hi;
        const double v = t - s_hi;
        const double e = (s_hi - (t - v)) + (p_hi - v);
        s_hi = t;
        s_lo += e + p_lo;
    }

    const double q = rint(s_hi + s_lo);
    const double x0 = s_hi - q;
    const double x_hi = x0 + s_lo;
    const double x_lo = (x0 - x_hi) + s_lo;
    constexpr double kMHi = 4.85736616047384582e+37;
    constexpr double kMLo = -1.47640824614815112e+21;
    const double c_int = fma(x_hi, kMHi, fma(x_hi, kMLo, x_lo * kMHi));
    out[idx] = ldexp(c_int, ea[r] + eb[c] - 2 * beta);
}

}  // namespace

extern "C" {

CPLX_API int32_t cplx_ozaki_mod_encode(const cplx_tensor_desc_t* x,
                                       const cplx_tensor_desc_t* exps,
                                       const cplx_tensor_desc_t* out_mod,
                                       int32_t axis,
                                       int32_t beta,
                                       void* stream_ptr) {
    int64_t nx = 0, ne = 0, nm = 0;
    if (!cplx::internal::validate_contiguous_tensor(x, "x", nx) ||
        !cplx::internal::validate_contiguous_tensor(exps, "exps", ne) ||
        !cplx::internal::validate_contiguous_tensor(out_mod, "out_mod", nm)) return -1;
    if (x->ndim != 2 || x->dtype != CPLX_DTYPE_F64 || exps->dtype != CPLX_DTYPE_I32 ||
        out_mod->ndim != 3 || out_mod->dtype != CPLX_DTYPE_I8 || out_mod->shape[0] != 16 ||
        out_mod->shape[1] != x->shape[0] || out_mod->shape[2] != x->shape[1]) {
        return cplx::internal::fail("ozaki_mod_encode expects x[R,C] f64, exps i32, out_mod[16,R,C] i8");
    }
    const int64_t R = x->shape[0], C = x->shape[1];
    if ((axis == 0 && ne != R) || (axis == 1 && ne != C) || (axis != 0 && axis != 1)) {
        return cplx::internal::fail("ozaki_mod_encode exps length / axis mismatch");
    }
    if (nx == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    ozaki_mod_encode_kernel<<<grid_for(nx), 256, 0, stream>>>(
        reinterpret_cast<const double*>(x->data),
        reinterpret_cast<const int32_t*>(exps->data),
        reinterpret_cast<int8_t*>(out_mod->data),
        R, C, axis, beta);
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "ozaki_mod_encode_kernel");
}

CPLX_API int32_t cplx_ozaki_crt_decode(const cplx_tensor_desc_t* prod_mod,
                                       const cplx_tensor_desc_t* ea,
                                       const cplx_tensor_desc_t* eb,
                                       const cplx_tensor_desc_t* out,
                                       int32_t beta,
                                       void* stream_ptr) {
    int64_t np = 0, nea = 0, neb = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(prod_mod, "prod_mod", np) ||
        !cplx::internal::validate_contiguous_tensor(ea, "ea", nea) ||
        !cplx::internal::validate_contiguous_tensor(eb, "eb", neb) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (prod_mod->ndim != 3 || prod_mod->dtype != CPLX_DTYPE_I32 || prod_mod->shape[0] != 16 ||
        out->ndim != 2 || out->dtype != CPLX_DTYPE_F64 ||
        out->shape[0] != prod_mod->shape[1] || out->shape[1] != prod_mod->shape[2] ||
        ea->dtype != CPLX_DTYPE_I32 || eb->dtype != CPLX_DTYPE_I32 ||
        nea != out->shape[0] || neb != out->shape[1]) {
        return cplx::internal::fail("ozaki_crt_decode expects prod_mod[16,M,N] i32, ea[M], eb[N], out[M,N] f64");
    }
    if (no == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    ozaki_crt_decode_kernel<<<grid_for(no), 256, 0, stream>>>(
        reinterpret_cast<const int32_t*>(prod_mod->data),
        reinterpret_cast<const int32_t*>(ea->data),
        reinterpret_cast<const int32_t*>(eb->data),
        reinterpret_cast<double*>(out->data),
        out->shape[0], out->shape[1], beta);
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "ozaki_crt_decode_kernel");
}

}  // extern "C"

// =========================================================================
// Fused ComplexAdamW (Single + Multi-Tensor Batched) & Depthwise ComplexConv1d
// =========================================================================

namespace {

template <typename R>
__device__ __forceinline__ R warp_sum_t(R v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

template <typename R, int kNumWarps = 8>
__device__ __forceinline__ R block_sum_t(R v, R* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum_t<R>(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        R wv = (lane < kNumWarps) ? smem[lane] : static_cast<R>(0);
        wv = warp_sum_t<R>(wv);
        if (lane == 0) smem[0] = wv;
    }
    __syncthreads();
    const R out = smem[0];
    __syncthreads();
    return out;
}

constexpr int kAdamWBatchMax = 32;

struct AdamWBatchArgs {
    void* p[kAdamWBatchMax];
    const void* g[kAdamWBatchMax];
    float* m[kAdamWBatchMax];
    float* v[kAdamWBatchMax];
    int64_t n[kAdamWBatchMax];
    int32_t count;
};

template <typename Z, bool PhaseEquivariant>
__device__ __forceinline__ void adamw_update_elem(
    Z* __restrict__ p_ptr,
    const Z* __restrict__ g_ptr,
    float* __restrict__ m_ptr,
    float* __restrict__ v_ptr,
    int64_t i,
    float decay,
    bool do_wd,
    float beta1,
    float one_m_b1,
    float beta2,
    float one_m_b2,
    float eps,
    float step_size,
    float inv_bc2) {
    const auto pv = cplx::internal::cplx_io<Z>::load(p_ptr + i);
    const auto gv = cplx::internal::cplx_io<Z>::load(g_ptr + i);
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<C>::type;

    R pr = static_cast<R>(pv.re);
    R pi = static_cast<R>(pv.im);
    if (do_wd) {
        pr *= static_cast<R>(decay);
        pi *= static_cast<R>(decay);
    }

    const float gr = static_cast<float>(gv.re);
    const float gi = static_cast<float>(gv.im);

    float mr = beta1 * m_ptr[i * 2 + 0] + one_m_b1 * gr;
    float mi = beta1 * m_ptr[i * 2 + 1] + one_m_b1 * gi;
    m_ptr[i * 2 + 0] = mr;
    m_ptr[i * 2 + 1] = mi;

    if constexpr (PhaseEquivariant) {
        const float g_sq = gr * gr + gi * gi;
        const float v_new = beta2 * v_ptr[i] + one_m_b2 * g_sq;
        v_ptr[i] = v_new;
        const float denom = sqrtf(v_new * inv_bc2) + eps;
        const float scale = step_size / denom;
        pr -= static_cast<R>(mr * scale);
        pi -= static_cast<R>(mi * scale);
    } else {
        const float vr = beta2 * v_ptr[i * 2 + 0] + one_m_b2 * (gr * gr);
        const float vi = beta2 * v_ptr[i * 2 + 1] + one_m_b2 * (gi * gi);
        v_ptr[i * 2 + 0] = vr;
        v_ptr[i * 2 + 1] = vi;
        const float dr = sqrtf(vr * inv_bc2) + eps;
        const float di = sqrtf(vi * inv_bc2) + eps;
        pr -= static_cast<R>((mr / dr) * step_size);
        pi -= static_cast<R>((mi / di) * step_size);
    }

    cplx::internal::cplx_io<Z>::store(p_ptr + i, C(pr, pi));
}

template <typename Z, bool PhaseEquivariant>
__global__ void cplx_adamw_single_kernel(
    Z* __restrict__ p,
    const Z* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    int64_t n,
    float decay,
    bool do_wd,
    float beta1,
    float one_m_b1,
    float beta2,
    float one_m_b2,
    float eps,
    float step_size,
    float inv_bc2) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        adamw_update_elem<Z, PhaseEquivariant>(
            p, g, m, v, i, decay, do_wd, beta1, one_m_b1, beta2, one_m_b2, eps, step_size, inv_bc2);
    }
}

template <typename Z, bool PhaseEquivariant>
__global__ void cplx_adamw_batch_kernel(
    AdamWBatchArgs args,
    float decay,
    bool do_wd,
    float beta1,
    float one_m_b1,
    float beta2,
    float one_m_b2,
    float eps,
    float step_size,
    float inv_bc2) {
    const int k = static_cast<int>(blockIdx.y);
    if (k >= args.count) return;
    const int64_t n = args.n[k];
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    Z* p = reinterpret_cast<Z*>(args.p[k]);
    const Z* g = reinterpret_cast<const Z*>(args.g[k]);
    float* m = args.m[k];
    float* v = args.v[k];
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        adamw_update_elem<Z, PhaseEquivariant>(
            p, g, m, v, i, decay, do_wd, beta1, one_m_b1, beta2, one_m_b2, eps, step_size, inv_bc2);
    }
}

template <typename Z>
__global__ void depthwise_conv1d_fwd_kernel(
    const Z* __restrict__ x,
    const Z* __restrict__ weight,
    const Z* __restrict__ bias,
    Z* __restrict__ out,
    int64_t B,
    int64_t C,
    int64_t L_in,
    int64_t L_out,
    int32_t K,
    int32_t stride,
    int32_t padding,
    int32_t dilation) {
    const int64_t total = B * C * L_out;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t o = idx % L_out;
    const int64_t bc = idx / L_out;
    const int64_t c = bc % C;

    using Comp = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<Comp>::type;

    R acc_r = static_cast<R>(0);
    R acc_i = static_cast<R>(0);
    if (bias != nullptr) {
        const auto bv = cplx::internal::cplx_io<Z>::load(bias + c);
        acc_r = static_cast<R>(bv.re);
        acc_i = static_cast<R>(bv.im);
    }

    const Z* x_bc = x + bc * L_in;
    const Z* w_c = weight + c * K;
    const int64_t base_in = o * stride - padding;
    for (int32_t k = 0; k < K; ++k) {
        const int64_t in_t = base_in + static_cast<int64_t>(k) * dilation;
        if (in_t >= 0 && in_t < L_in) {
            const auto xv = cplx::internal::cplx_io<Z>::load(x_bc + in_t);
            const auto wv = cplx::internal::cplx_io<Z>::load(w_c + k);
            const R xr = static_cast<R>(xv.re), xi = static_cast<R>(xv.im);
            const R wr = static_cast<R>(wv.re), wi = static_cast<R>(wv.im);
            acc_r += xr * wr - xi * wi;
            acc_i += xr * wi + xi * wr;
        }
    }
    cplx::internal::cplx_io<Z>::store(out + idx, Comp(acc_r, acc_i));
}

template <typename Z>
__global__ void depthwise_conv1d_bwd_dx_kernel(
    const Z* __restrict__ grad_out,
    const Z* __restrict__ weight,
    Z* __restrict__ grad_x,
    int64_t B,
    int64_t C,
    int64_t L_in,
    int64_t L_out,
    int32_t K,
    int32_t stride,
    int32_t padding,
    int32_t dilation) {
    const int64_t total = B * C * L_in;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t t = idx % L_in;
    const int64_t bc = idx / L_in;
    const int64_t c = bc % C;

    using Comp = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<Comp>::type;

    R acc_r = static_cast<R>(0);
    R acc_i = static_cast<R>(0);
    const Z* go_bc = grad_out + bc * L_out;
    const Z* w_c = weight + c * K;

    for (int32_t k = 0; k < K; ++k) {
        const int64_t num = t + padding - static_cast<int64_t>(k) * dilation;
        if (num >= 0 && (num % stride) == 0) {
            const int64_t o = num / stride;
            if (o < L_out) {
                const auto gv = cplx::internal::cplx_io<Z>::load(go_bc + o);
                const auto wv = cplx::internal::cplx_io<Z>::load(w_c + k);
                const R gr = static_cast<R>(gv.re), gi = static_cast<R>(gv.im);
                const R wr = static_cast<R>(wv.re), wi = static_cast<R>(wv.im);
                // grad_x += grad_out * conj(w)
                acc_r += gr * wr + gi * wi;
                acc_i += gi * wr - gr * wi;
            }
        }
    }
    cplx::internal::cplx_io<Z>::store(grad_x + idx, Comp(acc_r, acc_i));
}

template <typename Z>
__global__ void depthwise_conv1d_bwd_dw_db_kernel(
    const Z* __restrict__ grad_out,
    const Z* __restrict__ x,
    Z* __restrict__ grad_w,
    Z* __restrict__ grad_b,
    int64_t B,
    int64_t C,
    int64_t L_in,
    int64_t L_out,
    int32_t K,
    int32_t stride,
    int32_t padding,
    int32_t dilation) {
    const int64_t c = static_cast<int64_t>(blockIdx.x);
    const int32_t k = static_cast<int32_t>(blockIdx.y);
    if (c >= C || k >= K) return;

    using Comp = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename real_of<Comp>::type;

    __shared__ R smem[8];

    const int64_t total_bo = B * L_out;
    const int64_t k_dil = static_cast<int64_t>(k) * dilation;
    const bool need_w = (grad_w != nullptr);
    const bool need_b = (grad_b != nullptr && k == 0);

    R wr_acc = static_cast<R>(0), wi_acc = static_cast<R>(0);
    R br_acc = static_cast<R>(0), bi_acc = static_cast<R>(0);

    for (int64_t p = threadIdx.x; p < total_bo; p += blockDim.x) {
        const int64_t b = p / L_out;
        const int64_t o = p - b * L_out;
        const int64_t bc = b * C + c;
        const auto gv = cplx::internal::cplx_io<Z>::load(grad_out + bc * L_out + o);
        const R gr = static_cast<R>(gv.re), gi = static_cast<R>(gv.im);
        if (need_b) {
            br_acc += gr;
            bi_acc += gi;
        }
        if (need_w) {
            const int64_t in_t = o * stride - padding + k_dil;
            if (in_t >= 0 && in_t < L_in) {
                const auto xv = cplx::internal::cplx_io<Z>::load(x + bc * L_in + in_t);
                const R xr = static_cast<R>(xv.re), xi = static_cast<R>(xv.im);
                // grad_w += grad_out * conj(x)
                wr_acc += gr * xr + gi * xi;
                wi_acc += gi * xr - gr * xi;
            }
        }
    }

    if (need_w) {
        const R tot_wr = block_sum_t<R, 8>(wr_acc, smem);
        const R tot_wi = block_sum_t<R, 8>(wi_acc, smem);
        if (threadIdx.x == 0) {
            cplx::internal::cplx_io<Z>::store(grad_w + c * K + k, Comp(tot_wr, tot_wi));
        }
    }
    if (need_b) {
        const R tot_br = block_sum_t<R, 8>(br_acc, smem);
        const R tot_bi = block_sum_t<R, 8>(bi_acc, smem);
        if (threadIdx.x == 0) {
            cplx::internal::cplx_io<Z>::store(grad_b + c, Comp(tot_br, tot_bi));
        }
    }
}

}  // namespace

extern "C" {

CPLX_API int32_t cplx_adamw_step(const cplx_tensor_desc_t* param,
                                 const cplx_tensor_desc_t* grad,
                                 const cplx_tensor_desc_t* exp_avg,
                                 const cplx_tensor_desc_t* exp_avg_sq,
                                 float lr,
                                 float beta1,
                                 float beta2,
                                 float eps,
                                 float weight_decay,
                                 float step_size,
                                 float inv_bc2,
                                 int32_t phase_equivariant,
                                 void* stream_ptr) {
    int64_t np = 0, ng = 0, nm = 0, nv = 0;
    if (!cplx::internal::validate_contiguous_tensor(param, "param", np) ||
        !cplx::internal::validate_contiguous_tensor(grad, "grad", ng) ||
        !cplx::internal::validate_contiguous_tensor(exp_avg, "exp_avg", nm) ||
        !cplx::internal::validate_contiguous_tensor(exp_avg_sq, "exp_avg_sq", nv)) {
        return -1;
    }
    if (!cplx::internal::is_complex_dtype(param->dtype) || param->dtype != grad->dtype ||
        !cplx::internal::same_shape(param, grad) ||
        exp_avg->dtype != CPLX_DTYPE_F32 || exp_avg_sq->dtype != CPLX_DTYPE_F32) {
        return cplx::internal::fail("adamw_step expects matching complex param/grad and f32 exp_avg/exp_avg_sq");
    }
    if (!cplx::internal::same_device(param, grad) ||
        !cplx::internal::same_device(param, exp_avg) ||
        !cplx::internal::same_device(param, exp_avg_sq)) {
        return cplx::internal::fail("adamw_step tensors must reside on the same CUDA device");
    }
    const int64_t expected_nv = phase_equivariant ? np : (2 * np);
    if (nm != 2 * np || nv != expected_nv) {
        return cplx::internal::fail("adamw_step exp_avg/exp_avg_sq numel mismatch");
    }
    if (np == 0) return 0;

    cplx::internal::ScopedCudaDevice dev_guard(param->device_id);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float decay = 1.0f - lr * weight_decay;
    const bool do_wd = (weight_decay != 0.0f);
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const int blocks = std::min(grid_for(np), 4096);

    return dispatch_cplx(param->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (phase_equivariant) {
            cplx_adamw_single_kernel<Z, true><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<Z*>(param->data),
                reinterpret_cast<const Z*>(grad->data),
                reinterpret_cast<float*>(exp_avg->data),
                reinterpret_cast<float*>(exp_avg_sq->data),
                np, decay, do_wd, beta1, one_m_b1, beta2, one_m_b2, eps, step_size, inv_bc2);
        } else {
            cplx_adamw_single_kernel<Z, false><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<Z*>(param->data),
                reinterpret_cast<const Z*>(grad->data),
                reinterpret_cast<float*>(exp_avg->data),
                reinterpret_cast<float*>(exp_avg_sq->data),
                np, decay, do_wd, beta1, one_m_b1, beta2, one_m_b2, eps, step_size, inv_bc2);
        }
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "cplx_adamw_single_kernel");
    });
}

CPLX_API int32_t cplx_adamw_step_multi(int32_t count,
                                       const cplx_tensor_desc_t* const* params,
                                       const cplx_tensor_desc_t* const* grads,
                                       const cplx_tensor_desc_t* const* exp_avgs,
                                       const cplx_tensor_desc_t* const* exp_avg_sqs,
                                       float lr,
                                       float beta1,
                                       float beta2,
                                       float eps,
                                       float weight_decay,
                                       float step_size,
                                       float inv_bc2,
                                       int32_t phase_equivariant,
                                       void* stream_ptr) {
    if (count < 0) return cplx::internal::fail("adamw_step_multi count must be >= 0");
    if (count == 0) return 0;
    if (!params || !grads || !exp_avgs || !exp_avg_sqs) {
        return cplx::internal::fail("adamw_step_multi null descriptor array");
    }

    const int32_t ref_dtype = params[0] ? params[0]->dtype : -1;
    const int32_t ref_dev = params[0] ? params[0]->device_id : -1;
    if (!cplx::internal::is_complex_dtype(ref_dtype)) {
        return cplx::internal::fail("adamw_step_multi expects complex param dtype");
    }

    cplx::internal::ScopedCudaDevice dev_guard(ref_dev);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float decay = 1.0f - lr * weight_decay;
    const bool do_wd = (weight_decay != 0.0f);
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;

    int32_t idx = 0;
    while (idx < count) {
        AdamWBatchArgs args{};
        args.count = 0;
        int64_t max_n = 0;
        while (idx < count && args.count < kAdamWBatchMax) {
            const cplx_tensor_desc_t* p = params[idx];
            const cplx_tensor_desc_t* g = grads[idx];
            const cplx_tensor_desc_t* m = exp_avgs[idx];
            const cplx_tensor_desc_t* v = exp_avg_sqs[idx];
            ++idx;
            int64_t np = 0, ng = 0, nm = 0, nv = 0;
            if (!cplx::internal::validate_contiguous_tensor(p, "param", np) ||
                !cplx::internal::validate_contiguous_tensor(g, "grad", ng) ||
                !cplx::internal::validate_contiguous_tensor(m, "exp_avg", nm) ||
                !cplx::internal::validate_contiguous_tensor(v, "exp_avg_sq", nv)) {
                return -1;
            }
            if (p->dtype != ref_dtype || g->dtype != ref_dtype ||
                !cplx::internal::same_shape(p, g) ||
                m->dtype != CPLX_DTYPE_F32 || v->dtype != CPLX_DTYPE_F32) {
                return cplx::internal::fail("adamw_step_multi dtype/shape mismatch");
            }
            if (p->device_id != ref_dev || g->device_id != ref_dev ||
                m->device_id != ref_dev || v->device_id != ref_dev) {
                return cplx::internal::fail("adamw_step_multi all tensors must be on the same CUDA device");
            }
            const int64_t expected_nv = phase_equivariant ? np : (2 * np);
            if (nm != 2 * np || nv != expected_nv) {
                return cplx::internal::fail("adamw_step_multi state numel mismatch");
            }
            if (np == 0) continue;
            const int slot = args.count++;
            args.p[slot] = p->data;
            args.g[slot] = g->data;
            args.m[slot] = reinterpret_cast<float*>(m->data);
            args.v[slot] = reinterpret_cast<float*>(v->data);
            args.n[slot] = np;
            if (np > max_n) max_n = np;
        }
        if (args.count == 0) continue;
        const int blocks_x = std::min(grid_for(max_n), 512);
        const dim3 grd(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(args.count));
        const int32_t rc = dispatch_cplx(ref_dtype, [&](auto ztag) {
            using Z = decltype(ztag);
            if (phase_equivariant) {
                cplx_adamw_batch_kernel<Z, true><<<grd, 256, 0, stream>>>(
                    args, decay, do_wd, beta1, one_m_b1, beta2, one_m_b2, eps, step_size, inv_bc2);
            } else {
                cplx_adamw_batch_kernel<Z, false><<<grd, 256, 0, stream>>>(
                    args, decay, do_wd, beta1, one_m_b1, beta2, one_m_b2, eps, step_size, inv_bc2);
            }
            const cudaError_t err = cudaGetLastError();
            return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "cplx_adamw_batch_kernel");
        });
        if (rc != 0) return rc;
    }
    return 0;
}

CPLX_API int32_t cplx_depthwise_conv1d_fwd(const cplx_tensor_desc_t* x,
                                           const cplx_tensor_desc_t* weight,
                                           const cplx_tensor_desc_t* bias,
                                           const cplx_tensor_desc_t* out,
                                           int32_t stride,
                                           int32_t padding,
                                           int32_t dilation,
                                           void* stream_ptr) {
    int64_t nx = 0, nw = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(x, "x", nx) ||
        !cplx::internal::validate_contiguous_tensor(weight, "weight", nw) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) {
        return -1;
    }
    if (x->ndim != 3 || weight->ndim != 3 || out->ndim != 3 ||
        weight->shape[1] != 1 || weight->shape[0] != x->shape[1] ||
        out->shape[0] != x->shape[0] || out->shape[1] != x->shape[1] ||
        x->dtype != weight->dtype || x->dtype != out->dtype ||
        stride <= 0 || padding < 0 || dilation <= 0 || weight->shape[2] <= 0) {
        return cplx::internal::fail("depthwise_conv1d_fwd shape/dtype/hyperparameter mismatch");
    }
    if (!cplx::internal::same_device(x, weight) || !cplx::internal::same_device(x, out)) {
        return cplx::internal::fail("depthwise_conv1d_fwd tensors must reside on the same CUDA device");
    }
    const int64_t B = x->shape[0], C = x->shape[1], L_in = x->shape[2];
    const int32_t K = static_cast<int32_t>(weight->shape[2]);
    const int64_t expected_lout = (L_in + 2LL * padding - static_cast<int64_t>(dilation) * (K - 1) - 1) / stride + 1;
    if (expected_lout <= 0 || out->shape[2] != expected_lout) {
        return cplx::internal::fail("depthwise_conv1d_fwd output length mismatch");
    }
    if (bias != nullptr) {
        int64_t nb = 0;
        if (!cplx::internal::validate_contiguous_tensor(bias, "bias", nb) ||
            bias->ndim != 1 || nb != C || bias->dtype != x->dtype ||
            !cplx::internal::same_device(x, bias)) {
            return cplx::internal::fail("depthwise_conv1d_fwd bias shape/dtype/device mismatch");
        }
    }
    if (no == 0) return 0;

    cplx::internal::ScopedCudaDevice dev_guard(x->device_id);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(x->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        depthwise_conv1d_fwd_kernel<Z><<<grid_for(no), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(x->data),
            reinterpret_cast<const Z*>(weight->data),
            bias ? reinterpret_cast<const Z*>(bias->data) : nullptr,
            reinterpret_cast<Z*>(out->data),
            B, C, L_in, expected_lout, K, stride, padding, dilation);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "depthwise_conv1d_fwd_kernel");
    });
}

CPLX_API int32_t cplx_depthwise_conv1d_bwd(const cplx_tensor_desc_t* grad_out,
                                           const cplx_tensor_desc_t* x,
                                           const cplx_tensor_desc_t* weight,
                                           const cplx_tensor_desc_t* grad_x,
                                           const cplx_tensor_desc_t* grad_w,
                                           const cplx_tensor_desc_t* grad_b,
                                           int32_t stride,
                                           int32_t padding,
                                           int32_t dilation,
                                           void* stream_ptr) {
    int64_t ngo = 0, nx = 0, nw = 0;
    if (!cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", ngo) ||
        !cplx::internal::validate_contiguous_tensor(x, "x", nx) ||
        !cplx::internal::validate_contiguous_tensor(weight, "weight", nw)) {
        return -1;
    }
    if (grad_out->ndim != 3 || x->ndim != 3 || weight->ndim != 3 ||
        weight->shape[1] != 1 || weight->shape[0] != x->shape[1] ||
        grad_out->shape[0] != x->shape[0] || grad_out->shape[1] != x->shape[1] ||
        grad_out->dtype != x->dtype || weight->dtype != x->dtype ||
        stride <= 0 || padding < 0 || dilation <= 0 || weight->shape[2] <= 0) {
        return cplx::internal::fail("depthwise_conv1d_bwd shape/dtype/hyperparameter mismatch");
    }
    if (!cplx::internal::same_device(x, grad_out) || !cplx::internal::same_device(x, weight)) {
        return cplx::internal::fail("depthwise_conv1d_bwd tensors must reside on the same CUDA device");
    }
    const int64_t B = x->shape[0], C = x->shape[1], L_in = x->shape[2], L_out = grad_out->shape[2];
    const int32_t K = static_cast<int32_t>(weight->shape[2]);
    if (grad_x != nullptr) {
        int64_t ngx = 0;
        if (!cplx::internal::validate_contiguous_tensor(grad_x, "grad_x", ngx) ||
            !cplx::internal::same_shape(grad_x, x) || grad_x->dtype != x->dtype ||
            !cplx::internal::same_device(x, grad_x)) {
            return cplx::internal::fail("depthwise_conv1d_bwd grad_x mismatch");
        }
    }
    if (grad_w != nullptr) {
        int64_t ngw = 0;
        if (!cplx::internal::validate_contiguous_tensor(grad_w, "grad_w", ngw) ||
            !cplx::internal::same_shape(grad_w, weight) || grad_w->dtype != x->dtype ||
            !cplx::internal::same_device(x, grad_w)) {
            return cplx::internal::fail("depthwise_conv1d_bwd grad_w mismatch");
        }
    }
    if (grad_b != nullptr) {
        int64_t ngb = 0;
        if (!cplx::internal::validate_contiguous_tensor(grad_b, "grad_b", ngb) ||
            grad_b->ndim != 1 || ngb != C || grad_b->dtype != x->dtype ||
            !cplx::internal::same_device(x, grad_b)) {
            return cplx::internal::fail("depthwise_conv1d_bwd grad_b mismatch");
        }
    }
    if (nx == 0 || ngo == 0) return 0;

    cplx::internal::ScopedCudaDevice dev_guard(x->device_id);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(x->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (grad_x != nullptr) {
            depthwise_conv1d_bwd_dx_kernel<Z><<<grid_for(nx), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(grad_out->data),
                reinterpret_cast<const Z*>(weight->data),
                reinterpret_cast<Z*>(grad_x->data),
                B, C, L_in, L_out, K, stride, padding, dilation);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "depthwise_conv1d_bwd_dx_kernel");
        }
        if (grad_w != nullptr || grad_b != nullptr) {
            const dim3 grd(static_cast<unsigned int>(C), grad_w != nullptr ? static_cast<unsigned int>(K) : 1u);
            depthwise_conv1d_bwd_dw_db_kernel<Z><<<grd, 256, 0, stream>>>(
                reinterpret_cast<const Z*>(grad_out->data),
                reinterpret_cast<const Z*>(x->data),
                grad_w ? reinterpret_cast<Z*>(grad_w->data) : nullptr,
                grad_b ? reinterpret_cast<Z*>(grad_b->data) : nullptr,
                B, C, L_in, L_out, K, stride, padding, dilation);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "depthwise_conv1d_bwd_dw_db_kernel");
        }
        return 0;
    });
}

}  // extern "C"
