#include "common.cuh"
#include <cplx/algebras.hpp>
#include <cplx/c_api.h>
#include <cplx/complex.hpp>
#include <cplx/geometry.hpp>
#include <cmath>
#include <mma.h>

namespace {

inline int grid_for(int64_t n, int threads = 256) noexcept {
    return static_cast<int>((n + threads - 1) / threads);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_sum_all(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_all(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

template <typename Fn>
int32_t dispatch_complex(int32_t dtype, Fn&& fn) noexcept {
    switch (dtype) {
        case CPLX_DTYPE_CHALF:   return fn(cplx::chalf{});
        case CPLX_DTYPE_CBF16:   return fn(cplx::cbf16{});
        case CPLX_DTYPE_CFLOAT:  return fn(cplx::cfloat{});
        case CPLX_DTYPE_CDOUBLE: return fn(cplx::cdouble{});
        default: return cplx::internal::fail("expected complex dtype");
    }
}

template <typename Fn>
int32_t dispatch_f32_or_f64(int32_t dtype, Fn&& fn) noexcept {
    switch (dtype) {
        case CPLX_DTYPE_F32: return fn(float{});
        case CPLX_DTYPE_F64: return fn(double{});
        default: return cplx::internal::fail("expected float32 or float64");
    }
}

template <typename Fn>
int32_t dispatch_real(int32_t dtype, Fn&& fn) noexcept {
    switch (dtype) {
        case CPLX_DTYPE_F16:  return fn(__half{});
        case CPLX_DTYPE_BF16: return fn(__nv_bfloat16{});
        case CPLX_DTYPE_F32:  return fn(float{});
        case CPLX_DTYPE_F64:  return fn(double{});
        default: return cplx::internal::fail("expected real dtype (f16/bf16/f32/f64)");
    }
}

// =========================================================================
// 1. Spectral / FNO 2D Gather & Single-Pass Zero-Pad Scatter
// =========================================================================

template <typename Z>
__global__ void spectral_gather_2d_kernel(const Z* __restrict__ x_ft,
                                          Z* __restrict__ out_modes,
                                          int64_t B,
                                          int64_t C,
                                          int64_t H,
                                          int64_t W_half,
                                          int32_t m1,
                                          int32_t m2) {
    const int64_t M = 2LL * m1 * m2;
    const int64_t BC = B * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * BC) return;

    const int64_t bc = idx % BC;
    const int64_t k = idx / BC;
    const int64_t b = bc / C;
    const int64_t c = bc - b * C;

    const int64_t block = k / (static_cast<int64_t>(m1) * m2);
    const int64_t rem = k - block * (static_cast<int64_t>(m1) * m2);
    const int64_t y_loc = rem / m2;
    const int64_t x = rem - y_loc * m2;
    const int64_t y = (block == 0) ? y_loc : (H - m1 + y_loc);

    const int64_t src_idx = ((b * C + c) * H + y) * W_half + x;
    out_modes[k * BC + bc] = x_ft[src_idx];
}

template <typename Z>
__global__ void spectral_scatter_2d_kernel(const Z* __restrict__ in_modes,
                                           Z* __restrict__ out_ft,
                                           int64_t B,
                                           int64_t C,
                                           int64_t H,
                                           int64_t W_half,
                                           int32_t m1,
                                           int32_t m2) {
    const int64_t total = B * C * H * W_half;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t x = idx % W_half;
    const int64_t t1 = idx / W_half;
    const int64_t y = t1 % H;
    const int64_t bc = t1 / H;

    if (x < m2 && y < m1) {
        const int64_t k = y * m2 + x;
        out_ft[idx] = in_modes[k * (B * C) + bc];
    } else if (x < m2 && y >= H - m1) {
        const int64_t y_loc = y - (H - m1);
        const int64_t k = static_cast<int64_t>(m1) * m2 + y_loc * m2 + x;
        out_ft[idx] = in_modes[k * (B * C) + bc];
    } else {
        using C_comp = typename cplx::internal::cplx_io<Z>::compute_t;
        cplx::internal::cplx_io<Z>::store(out_ft + idx, C_comp(0, 0));
    }
}

// =========================================================================
// 2. Complex Modulus Flash-Attention: softmax(|Q K^H| * scale) @ V (Bc=16 SMEM tiled)
// =========================================================================

template <typename Z>
__global__ void complex_attn_abs_fwd_kernel(const Z* __restrict__ q,
                                            const Z* __restrict__ k,
                                            const Z* __restrict__ v,
                                            Z* __restrict__ out,
                                            float* __restrict__ out_lse,
                                            int64_t S,
                                            int32_t D,
                                            float scale,
                                            int32_t causal) {
    // 1 block = 4 warps (128 threads), 2 queries per warp (8 queries/block) sharing Bc=16 K/V SMEM tile.
    // Tile-level online softmax updates acc rescale alpha once per 16 keys instead of per key.
    constexpr int kWarps = 4;
    constexpr int kQw = 2;
    constexpr int kBq = kWarps * kQw;  // 8 queries per block
    constexpr int kBc = 16;

    const int64_t bh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t q_base = static_cast<int64_t>(blockIdx.x) * kBq + warp * kQw;

    extern __shared__ float smem[];
    float* sk_r = smem;
    float* sk_i = sk_r + kBc * D;
    float* sv_r = sk_i + kBc * D;
    float* sv_i = sv_r + kBc * D;

    const int64_t base_bh = bh * S * D;

    float qr[kQw][4]{};
    float qi_reg[kQw][4]{};
    float acc_r[kQw][4]{};
    float acc_i[kQw][4]{};
    bool q_valid[kQw];
    float m_max[kQw];
    float l_sum[kQw];

    #pragma unroll
    for (int qw = 0; qw < kQw; ++qw) {
        const int64_t qi = q_base + qw;
        q_valid[qw] = (qi < S);
        m_max[qw] = -1e38f;
        l_sum[qw] = 0.0f;
        if (q_valid[qw]) {
            const Z* q_row = q + base_bh + qi * D;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int d = lane + c * 32;
                if (d < D) {
                    const auto qv = cplx::internal::cplx_io<Z>::load(q_row + d);
                    qr[qw][c] = static_cast<float>(qv.re);
                    qi_reg[qw][c] = static_cast<float>(qv.im);
                }
            }
        }
    }

    const int64_t block_q_max = static_cast<int64_t>(blockIdx.x) * kBq + (kBq - 1);
    const int64_t max_k_global = causal ? ((block_q_max + 1 < S) ? (block_q_max + 1) : S) : S;

    for (int64_t k0 = 0; k0 < max_k_global; k0 += kBc) {
        const int tile_len = (k0 + kBc <= S) ? kBc : static_cast<int>(S - k0);
        for (int idx = threadIdx.x; idx < tile_len * D; idx += blockDim.x) {
            const int j = idx / D;
            const int d = idx - j * D;
            const auto kv = cplx::internal::cplx_io<Z>::load(k + base_bh + (k0 + j) * D + d);
            const auto vv = cplx::internal::cplx_io<Z>::load(v + base_bh + (k0 + j) * D + d);
            sk_r[j * D + d] = static_cast<float>(kv.re);
            sk_i[j * D + d] = static_cast<float>(kv.im);
            sv_r[j * D + d] = static_cast<float>(vv.re);
            sv_i[j * D + d] = static_cast<float>(vv.im);
        }
        __syncthreads();

        // Compute scores for this tile in registers on lane 0, then rescale acc ONCE per tile
        float scores[kQw][kBc];
        float m_blk[kQw];
        #pragma unroll
        for (int qw = 0; qw < kQw; ++qw) m_blk[qw] = -1e38f;

        for (int j = 0; j < tile_len; ++j) {
            float dr[kQw]{}, di[kQw]{};
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int d = lane + c * 32;
                if (d < D) {
                    const float kr_v = sk_r[j * D + d];
                    const float ki_v = sk_i[j * D + d];
                    #pragma unroll
                    for (int qw = 0; qw < kQw; ++qw) {
                        dr[qw] += qr[qw][c] * kr_v + qi_reg[qw][c] * ki_v;
                        di[qw] += qi_reg[qw][c] * kr_v - qr[qw][c] * ki_v;
                    }
                }
            }
            #pragma unroll
            for (int qw = 0; qw < kQw; ++qw) {
                dr[qw] = warp_sum(dr[qw]);
                di[qw] = warp_sum(di[qw]);
                if (lane == 0) {
                    const int64_t qi = q_base + qw;
                    if (!q_valid[qw] || (causal && (k0 + j) > qi)) {
                        scores[qw][j] = -1e38f;
                    } else {
                        const float ar = fabsf(dr[qw]);
                        const float ai = fabsf(di[qw]);
                        const float sc = ((ar > 1e18f || ai > 1e18f) ? hypotf(dr[qw], di[qw])
                                                                       : sqrtf(dr[qw] * dr[qw] + di[qw] * di[qw])) * scale;
                        scores[qw][j] = sc;
                        m_blk[qw] = fmaxf(m_blk[qw], sc);
                    }
                }
            }
        }

        #pragma unroll
        for (int qw = 0; qw < kQw; ++qw) {
            if (!q_valid[qw]) continue;
            float alpha = 1.0f;
            float m_new = m_max[qw];
            if (lane == 0) {
                m_new = fmaxf(m_max[qw], m_blk[qw]);
                alpha = (l_sum[qw] > 0.0f) ? expf(m_max[qw] - m_new) : 0.0f;
            }
            alpha = __shfl_sync(0xffffffffu, alpha, 0);
            m_new = __shfl_sync(0xffffffffu, m_new, 0);

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc_r[qw][c] *= alpha;
                acc_i[qw][c] *= alpha;
            }
            float p_sum_blk = 0.0f;
            for (int j = 0; j < tile_len; ++j) {
                float p_val = 0.0f;
                if (lane == 0) {
                    p_val = (scores[qw][j] > -1e37f) ? expf(scores[qw][j] - m_new) : 0.0f;
                    p_sum_blk += p_val;
                }
                p_val = __shfl_sync(0xffffffffu, p_val, 0);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int d = lane + c * 32;
                    if (d < D) {
                        acc_r[qw][c] += p_val * sv_r[j * D + d];
                        acc_i[qw][c] += p_val * sv_i[j * D + d];
                    }
                }
            }
            if (lane == 0) {
                l_sum[qw] = l_sum[qw] * alpha + p_sum_blk;
                m_max[qw] = m_new;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int qw = 0; qw < kQw; ++qw) {
        if (!q_valid[qw]) continue;
        if (out_lse != nullptr && lane == 0) {
            out_lse[bh * S + q_base + qw] = (l_sum[qw] > 0.0f) ? (m_max[qw] + logf(l_sum[qw])) : -1e38f;
        }
        const float inv_l = (lane == 0) ? ((l_sum[qw] > 0.0f) ? (1.0f / l_sum[qw]) : 0.0f) : 0.0f;
        const float inv_norm = __shfl_sync(0xffffffffu, inv_l, 0);
        Z* out_row = out + base_bh + (q_base + qw) * D;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d = lane + c * 32;
            if (d < D) {
                cplx::internal::cplx_io<Z>::store(
                    out_row + d, cplx::cfloat(acc_r[qw][c] * inv_norm, acc_i[qw][c] * inv_norm));
            }
        }
    }
}

// WMMA element/shape traits:
// kMode 0 = TF32 (16x16x8, sm_80+), kMode 1 = FP16 (16x16x16, sm_75+), kMode 2 = BF16 (16x16x16, sm_80+)
template <int kMode>
struct WmmaTraits;

template <>
struct WmmaTraits<0> {
    using StorageT = float;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using FragT = nvcuda::wmma::precision::tf32;
#else
    using FragT = __half;
#endif
    [[maybe_unused]] static constexpr int kKStep = 8;
    static constexpr int kPad = 4;
    static constexpr int kSld = 36;
    __device__ __forceinline__ static float to_elem(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        return nvcuda::wmma::__float_to_tf32(x);
#else
        return x;
#endif
    }
    __device__ __forceinline__ static float neg_elem(float x) { return -x; }
};

template <>
struct WmmaTraits<1> {
    using StorageT = __half;
    using FragT = __half;
    static constexpr int kKStep = 16;
    static constexpr int kPad = 8;
    static constexpr int kSld = 40;
    __device__ __forceinline__ static __half to_elem(float x) { return __float2half_rn(x); }
    __device__ __forceinline__ static __half neg_elem(__half x) { return __hneg(x); }
};

template <>
struct WmmaTraits<2> {
    using StorageT = __nv_bfloat16;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using FragT = __nv_bfloat16;
#else
    using FragT = __half;
#endif
    [[maybe_unused]] static constexpr int kKStep = 16;
    static constexpr int kPad = 8;
    static constexpr int kSld = 40;
    __device__ __forceinline__ static __nv_bfloat16 to_elem(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        return __float2bfloat16_rn(x);
#else
        return __nv_bfloat16{};
#endif
    }
    __device__ __forceinline__ static __nv_bfloat16 neg_elem(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        return __hneg(x);
#else
        return x;
#endif
    }
};

// Tensor-Core Flash Modulus Attention Forward (Bq=32, Bc=32, 4 warps = 128 threads, O(1) VRAM).
// Supports TF32 (kMode=0, sm_80+), FP16 (kMode=1, sm_75+), and BF16 (kMode=2, sm_80+) with optional LSE output.
template <typename Z, int kMaxD, int kMode, bool kExactD = true>
__global__ void complex_attn_abs_wmma_fwd_kernel(const Z* __restrict__ q,
                                                 const Z* __restrict__ k,
                                                 const Z* __restrict__ v,
                                                 Z* __restrict__ out,
                                                 float* __restrict__ out_lse,
                                                 int64_t S,
                                                 int32_t D_arg,
                                                 float scale,
                                                 int32_t causal) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if constexpr (kMode != 1 && __CUDA_ARCH__ < 800) {
        return;
    } else {
        using namespace nvcuda;
        using Tr = WmmaTraits<kMode>;
        using Elem = typename Tr::StorageT;
        using FragT = typename Tr::FragT;
        constexpr int kBq = 32;
        constexpr int kBc = 32;
        constexpr int kSldE = (kMode == 0) ? 36 : Tr::kSld;
        constexpr int kSldF = 36;
        constexpr int kKStep = Tr::kKStep;
        constexpr int kMaxWarpDtiles = (kMaxD / 16 + 1) / 2;

        const int D = kExactD ? kMaxD : D_arg;
        const int Dpad = (kExactD ? kMaxD : D_arg) + Tr::kPad;
        const int Dtiles = (kExactD ? kMaxD : D_arg) >> 4;
        const int64_t bh = blockIdx.y;
        const int64_t q_base = static_cast<int64_t>(blockIdx.x) * kBq;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int w_row = warp >> 1;
        const int w_col = warp & 1;

        // Reuse s_re for s_p after reading sr/si in the online softmax step (keeps TF32 D=64 <= 44.4 KB -> 2 blocks/SM).
        extern __shared__ unsigned char smem_raw[];
        float* s_re = reinterpret_cast<float*>(smem_raw);
        float* s_im = s_re + kBq * kSldF;
        float* row_m = s_im + kBq * kSldF;
        float* row_l = row_m + kBq;
        float* row_alpha = row_l + kBq;
        Elem* sq_r = reinterpret_cast<Elem*>(row_alpha + kBq);
        Elem* sq_i = sq_r + kBq * Dpad;
        Elem* skv_r = sq_i + kBq * Dpad;
        Elem* skv_i = skv_r + kBc * Dpad;
        Elem* s_p = reinterpret_cast<Elem*>(s_re);

        const int64_t base_bh = bh * S * D;

        for (int idx = threadIdx.x; idx < kBq * D; idx += 128) {
            const int r = kExactD ? (idx / kMaxD) : (idx / D);
            const int d = kExactD ? (idx - r * kMaxD) : (idx - r * D);
            if (q_base + r < S) {
                const auto qv = cplx::internal::cplx_io<Z>::load(q + base_bh + (q_base + r) * D + d);
                sq_r[r * Dpad + d] = Tr::to_elem(static_cast<float>(qv.re));
                sq_i[r * Dpad + d] = Tr::to_elem(static_cast<float>(qv.im));
            } else {
                sq_r[r * Dpad + d] = Tr::to_elem(0.0f);
                sq_i[r * Dpad + d] = Tr::to_elem(0.0f);
            }
        }
        if (threadIdx.x < kBq) {
            row_m[threadIdx.x] = -1e38f;
            row_l[threadIdx.x] = 0.0f;
            row_alpha[threadIdx.x] = 1.0f;
        }
        __syncthreads();

        float o_re[kMaxWarpDtiles][8];
        float o_im[kMaxWarpDtiles][8];
        #pragma unroll
        for (int dt = 0; dt < kMaxWarpDtiles; ++dt) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                o_re[dt][t] = 0.0f;
                o_im[dt][t] = 0.0f;
            }
        }

        const int64_t block_q_max = q_base + (kBq - 1);
        const int64_t max_k_global = causal ? ((block_q_max + 1 < S) ? (block_q_max + 1) : S) : S;

        for (int64_t k0 = 0; k0 < max_k_global; k0 += kBc) {
            for (int idx = threadIdx.x; idx < kBc * D; idx += 128) {
                const int j = kExactD ? (idx / kMaxD) : (idx / D);
                const int d = kExactD ? (idx - j * kMaxD) : (idx - j * D);
                if (k0 + j < S) {
                    const auto kv = cplx::internal::cplx_io<Z>::load(k + base_bh + (k0 + j) * D + d);
                    skv_r[j * Dpad + d] = Tr::to_elem(static_cast<float>(kv.re));
                    skv_i[j * Dpad + d] = Tr::to_elem(static_cast<float>(kv.im));
                } else {
                    skv_r[j * Dpad + d] = Tr::to_elem(0.0f);
                    skv_i[j * Dpad + d] = Tr::to_elem(0.0f);
                }
            }
            __syncthreads();

            wmma::fragment<wmma::accumulator, 16, 16, kKStep, float> f_sr, f_si;
            wmma::fill_fragment(f_sr, 0.0f);
            wmma::fill_fragment(f_si, 0.0f);
            if constexpr (kExactD) {
                #pragma unroll
                for (int kk = 0; kk < kMaxD; kk += kKStep) {
                    wmma::fragment<wmma::matrix_a, 16, 16, kKStep, FragT, wmma::row_major> a_r, a_i;
                    wmma::fragment<wmma::matrix_b, 16, 16, kKStep, FragT, wmma::col_major> b_r, b_i;
                    wmma::load_matrix_sync(a_r, sq_r + (w_row * 16) * Dpad + kk, Dpad);
                    wmma::load_matrix_sync(a_i, sq_i + (w_row * 16) * Dpad + kk, Dpad);
                    wmma::load_matrix_sync(b_r, skv_r + (w_col * 16) * Dpad + kk, Dpad);
                    wmma::load_matrix_sync(b_i, skv_i + (w_col * 16) * Dpad + kk, Dpad);
                    wmma::mma_sync(f_sr, a_r, b_r, f_sr);
                    wmma::mma_sync(f_sr, a_i, b_i, f_sr);
                    wmma::mma_sync(f_si, a_i, b_r, f_si);
                    #pragma unroll
                    for (int e = 0; e < a_r.num_elements; ++e) a_r.x[e] = Tr::neg_elem(a_r.x[e]);
                    wmma::mma_sync(f_si, a_r, b_i, f_si);
                }
            } else {
                for (int kk = 0; kk < D; kk += kKStep) {
                    wmma::fragment<wmma::matrix_a, 16, 16, kKStep, FragT, wmma::row_major> a_r, a_i;
                    wmma::fragment<wmma::matrix_b, 16, 16, kKStep, FragT, wmma::col_major> b_r, b_i;
                    wmma::load_matrix_sync(a_r, sq_r + (w_row * 16) * Dpad + kk, Dpad);
                    wmma::load_matrix_sync(a_i, sq_i + (w_row * 16) * Dpad + kk, Dpad);
                    wmma::load_matrix_sync(b_r, skv_r + (w_col * 16) * Dpad + kk, Dpad);
                    wmma::load_matrix_sync(b_i, skv_i + (w_col * 16) * Dpad + kk, Dpad);
                    wmma::mma_sync(f_sr, a_r, b_r, f_sr);
                    wmma::mma_sync(f_sr, a_i, b_i, f_sr);
                    wmma::mma_sync(f_si, a_i, b_r, f_si);
                    #pragma unroll
                    for (int e = 0; e < a_r.num_elements; ++e) a_r.x[e] = Tr::neg_elem(a_r.x[e]);
                    wmma::mma_sync(f_si, a_r, b_i, f_si);
                }
            }
            wmma::store_matrix_sync(s_re + (w_row * 16) * kSldF + w_col * 16, f_sr, kSldF, wmma::mem_row_major);
            wmma::store_matrix_sync(s_im + (w_row * 16) * kSldF + w_col * 16, f_si, kSldF, wmma::mem_row_major);
            __syncthreads();

            Elem p_reg[8];
            #pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int r = warp * 8 + rr;
                const int64_t qi = q_base + r;
                const int64_t kj = k0 + lane;
                const bool valid = (qi < S) && (kj < S) && (!causal || kj <= qi);
                float sc = -1e38f;
                if (valid) {
                    const float sr = s_re[r * kSldF + lane];
                    const float si = s_im[r * kSldF + lane];
                    const float ar = fabsf(sr), ai = fabsf(si);
                    sc = ((ar > 1e18f || ai > 1e18f) ? hypotf(sr, si) : sqrtf(sr * sr + si * si)) * scale;
                }
                const float m_blk = warp_max_all(sc);
                const float m_old = row_m[r];
                const float l_old = row_l[r];
                const float m_new = fmaxf(m_old, m_blk);
                const float alpha = (l_old > 0.0f) ? expf(m_old - m_new) : 0.0f;
                const float p = (valid && sc > -1e37f) ? expf(sc - m_new) : 0.0f;
                const float p_sum = warp_sum_all(p);
                if constexpr (kMode == 0) {
                    // For TF32 (4-byte Elem, kSldE == kSldF == 36), each warp owns disjoint rows of s_re.
                    s_p[r * kSldE + lane] = Tr::to_elem(p);
                } else {
                    p_reg[rr] = Tr::to_elem(p);
                }
                if (lane == 0) {
                    row_alpha[r] = alpha;
                    row_m[r] = m_new;
                    row_l[r] = l_old * alpha + p_sum;
                }
            }
            if constexpr (kMode != 0) {
                __syncthreads();
                #pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    s_p[(warp * 8 + rr) * kSldE + lane] = p_reg[rr];
                }
            }

            for (int idx = threadIdx.x; idx < kBc * D; idx += 128) {
                const int j = kExactD ? (idx / kMaxD) : (idx / D);
                const int d = kExactD ? (idx - j * kMaxD) : (idx - j * D);
                if (k0 + j < S) {
                    const auto vv = cplx::internal::cplx_io<Z>::load(v + base_bh + (k0 + j) * D + d);
                    skv_r[j * Dpad + d] = Tr::to_elem(static_cast<float>(vv.re));
                    skv_i[j * Dpad + d] = Tr::to_elem(static_cast<float>(vv.im));
                } else {
                    skv_r[j * Dpad + d] = Tr::to_elem(0.0f);
                    skv_i[j * Dpad + d] = Tr::to_elem(0.0f);
                }
            }
            __syncthreads();

            float* w_tmp = s_im + warp * 256;
            #pragma unroll
            for (int dt_loc = 0; dt_loc < kMaxWarpDtiles; ++dt_loc) {
                const int dt = w_col + dt_loc * 2;
                if (dt >= Dtiles) break;
                const int d_off = dt * 16;
                wmma::fragment<wmma::accumulator, 16, 16, kKStep, float> f_or, f_oi;
                wmma::fill_fragment(f_or, 0.0f);
                wmma::fill_fragment(f_oi, 0.0f);
                #pragma unroll
                for (int kk = 0; kk < kBc; kk += kKStep) {
                    wmma::fragment<wmma::matrix_a, 16, 16, kKStep, FragT, wmma::row_major> a_p;
                    wmma::fragment<wmma::matrix_b, 16, 16, kKStep, FragT, wmma::row_major> b_vr, b_vi;
                    wmma::load_matrix_sync(a_p, s_p + (w_row * 16) * kSldE + kk, kSldE);
                    wmma::load_matrix_sync(b_vr, skv_r + kk * Dpad + d_off, Dpad);
                    wmma::load_matrix_sync(b_vi, skv_i + kk * Dpad + d_off, Dpad);
                    wmma::mma_sync(f_or, a_p, b_vr, f_or);
                    wmma::mma_sync(f_oi, a_p, b_vi, f_oi);
                }
                wmma::store_matrix_sync(w_tmp, f_or, 16, wmma::mem_row_major);
                __syncwarp();
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int idx256 = t * 32 + lane;
                    const int lr = idx256 >> 4;
                    const float alpha = row_alpha[w_row * 16 + lr];
                    o_re[dt_loc][t] = fmaf(o_re[dt_loc][t], alpha, w_tmp[idx256]);
                }
                __syncwarp();
                wmma::store_matrix_sync(w_tmp, f_oi, 16, wmma::mem_row_major);
                __syncwarp();
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int idx256 = t * 32 + lane;
                    const int lr = idx256 >> 4;
                    const float alpha = row_alpha[w_row * 16 + lr];
                    o_im[dt_loc][t] = fmaf(o_im[dt_loc][t], alpha, w_tmp[idx256]);
                }
                __syncwarp();
            }
            __syncthreads();
        }

        if (out_lse != nullptr && threadIdx.x < kBq) {
            const int64_t qi = q_base + threadIdx.x;
            if (qi < S) {
                const float l = row_l[threadIdx.x];
                out_lse[bh * S + qi] = (l > 0.0f) ? (row_m[threadIdx.x] + logf(l)) : -1e38f;
            }
        }

        #pragma unroll
        for (int dt_loc = 0; dt_loc < kMaxWarpDtiles; ++dt_loc) {
            const int dt = w_col + dt_loc * 2;
            if (dt >= Dtiles) break;
            const int d_off = dt * 16;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int idx256 = t * 32 + lane;
                const int lr = idx256 >> 4;
                const int lc = idx256 & 15;
                const int r = w_row * 16 + lr;
                const int64_t qi = q_base + r;
                if (qi < S) {
                    const float l = row_l[r];
                    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                    cplx::internal::cplx_io<Z>::store(
                        out + base_bh + qi * D + d_off + lc,
                        cplx::cfloat(o_re[dt_loc][t] * inv_l, o_im[dt_loc][t] * inv_l));
                }
            }
        }
    }
#else
    (void)q; (void)k; (void)v; (void)out; (void)out_lse; (void)S; (void)D_arg; (void)scale; (void)causal;
#endif
}

// Pre-pass for Flash Modulus Attention backward: D_i = Re(<dO_i, O_i>) = sum_d (dO.re*O.re + dO.im*O.im)
template <typename Z>
__global__ void complex_attn_abs_bwd_pre_D_kernel(const Z* __restrict__ out,
                                                  const Z* __restrict__ grad_out,
                                                  float* __restrict__ D_buf,
                                                  int64_t total_rows,
                                                  int D) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= total_rows) return;
    const int lane = threadIdx.x & 31;
    const Z* o_row = out + row * D;
    const Z* do_row = grad_out + row * D;
    float acc = 0.0f;
    for (int d = lane; d < D; d += 32) {
        const auto ov = cplx::internal::cplx_io<Z>::load(o_row + d);
        const auto dov = cplx::internal::cplx_io<Z>::load(do_row + d);
        acc = fmaf(static_cast<float>(ov.re), static_cast<float>(dov.re), acc);
        acc = fmaf(static_cast<float>(ov.im), static_cast<float>(dov.im), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) D_buf[row] = acc;
}

template <typename Z>
__global__ void copy_f32_pairs_to_cplx_kernel(const float* __restrict__ src, Z* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        cplx::internal::cplx_io<Z>::store(dst + i, cplx::cfloat(src[i * 2], src[i * 2 + 1]));
    }
}

// Tiled O(1)-VRAM FlashAttention-2 WMMA Backward (K/V-outer loop: zero atomics on dK/dV, float atomicAdd on dQ).
template <typename Z, int kMaxD, int kMode>
__global__ void complex_attn_abs_wmma_bwd_kernel(const Z* __restrict__ q,
                                                 const Z* __restrict__ k,
                                                 const Z* __restrict__ v,
                                                 const float* __restrict__ lse,
                                                 const float* __restrict__ D_buf,
                                                 const Z* __restrict__ grad_out,
                                                 float* __restrict__ dq_f32,
                                                 Z* __restrict__ grad_k,
                                                 Z* __restrict__ grad_v,
                                                 int64_t S,
                                                 int32_t D,
                                                 float scale,
                                                 int32_t causal) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if constexpr (kMode != 1 && __CUDA_ARCH__ < 800) {
        return;
    } else {
        using namespace nvcuda;
        using Tr = WmmaTraits<kMode>;
        using Elem = typename Tr::StorageT;
        using FragT = typename Tr::FragT;
        constexpr int kBq = 32;
        constexpr int kBc = 32;
        constexpr int kSldE = Tr::kSld;
        constexpr int kSldF = 36;
        constexpr int kKStep = Tr::kKStep;
        constexpr int kMaxWarpDtiles = (kMaxD / 16 + 1) / 2;

        const int Dpad = D + Tr::kPad;
        const int Dtiles = D >> 4;
        const int64_t bh = blockIdx.y;
        const int64_t k_base = static_cast<int64_t>(blockIdx.x) * kBc;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int w_row = warp >> 1;
        const int w_col = warp & 1;

        extern __shared__ unsigned char smem_raw[];
        float* s_f1 = reinterpret_cast<float*>(smem_raw);
        float* s_f2 = s_f1 + kBq * kSldF;
        float* s_l = s_f2 + kBq * kSldF;
        float* s_d = s_l + kBq;
        Elem* sk_r = reinterpret_cast<Elem*>(s_d + kBq);
        Elem* sk_i = sk_r + kBc * Dpad;
        Elem* sv_r = sk_i + kBc * Dpad;
        Elem* sv_i = sv_r + kBc * Dpad;
        Elem* sq_r = sv_i + kBc * Dpad;
        Elem* sq_i = sq_r + kBq * Dpad;
        Elem* sdo_r = sq_i + kBq * Dpad;
        Elem* sdo_i = sdo_r + kBq * Dpad;
        Elem* s_p = sdo_i + kBq * Dpad;
        Elem* s_gr = s_p + kBq * kSldE;
        Elem* s_gi = s_gr + kBq * kSldE;

        const int64_t base_bh = bh * S * D;

        for (int idx = threadIdx.x; idx < kBc * D; idx += 128) {
            const int j = idx / D;
            const int d = idx - j * D;
            if (k_base + j < S) {
                const auto kv = cplx::internal::cplx_io<Z>::load(k + base_bh + (k_base + j) * D + d);
                const auto vv = cplx::internal::cplx_io<Z>::load(v + base_bh + (k_base + j) * D + d);
                sk_r[j * Dpad + d] = Tr::to_elem(static_cast<float>(kv.re));
                sk_i[j * Dpad + d] = Tr::to_elem(static_cast<float>(kv.im));
                sv_r[j * Dpad + d] = Tr::to_elem(static_cast<float>(vv.re));
                sv_i[j * Dpad + d] = Tr::to_elem(static_cast<float>(vv.im));
            } else {
                sk_r[j * Dpad + d] = Tr::to_elem(0.0f);
                sk_i[j * Dpad + d] = Tr::to_elem(0.0f);
                sv_r[j * Dpad + d] = Tr::to_elem(0.0f);
                sv_i[j * Dpad + d] = Tr::to_elem(0.0f);
            }
        }
        __syncthreads();

        float dk_re[kMaxWarpDtiles][8], dk_im[kMaxWarpDtiles][8];
        float dv_re[kMaxWarpDtiles][8], dv_im[kMaxWarpDtiles][8];
        #pragma unroll
        for (int dt = 0; dt < kMaxWarpDtiles; ++dt) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                dk_re[dt][t] = 0.0f; dk_im[dt][t] = 0.0f;
                dv_re[dt][t] = 0.0f; dv_im[dt][t] = 0.0f;
            }
        }

        const int64_t q_start = causal ? (k_base & ~static_cast<int64_t>(kBq - 1)) : 0;
        for (int64_t q0 = q_start; q0 < S; q0 += kBq) {
            for (int idx = threadIdx.x; idx < kBq * D; idx += 128) {
                const int r = idx / D;
                const int d = idx - r * D;
                if (q0 + r < S) {
                    const auto qv = cplx::internal::cplx_io<Z>::load(q + base_bh + (q0 + r) * D + d);
                    const auto dov = cplx::internal::cplx_io<Z>::load(grad_out + base_bh + (q0 + r) * D + d);
                    sq_r[r * Dpad + d] = Tr::to_elem(static_cast<float>(qv.re));
                    sq_i[r * Dpad + d] = Tr::to_elem(static_cast<float>(qv.im));
                    sdo_r[r * Dpad + d] = Tr::to_elem(static_cast<float>(dov.re));
                    sdo_i[r * Dpad + d] = Tr::to_elem(static_cast<float>(dov.im));
                } else {
                    sq_r[r * Dpad + d] = Tr::to_elem(0.0f);
                    sq_i[r * Dpad + d] = Tr::to_elem(0.0f);
                    sdo_r[r * Dpad + d] = Tr::to_elem(0.0f);
                    sdo_i[r * Dpad + d] = Tr::to_elem(0.0f);
                }
            }
            if (threadIdx.x < kBq) {
                const int64_t qi = q0 + threadIdx.x;
                s_l[threadIdx.x] = (qi < S) ? lse[bh * S + qi] : 0.0f;
                s_d[threadIdx.x] = (qi < S) ? D_buf[bh * S + qi] : 0.0f;
            }
            __syncthreads();

            wmma::fragment<wmma::accumulator, 16, 16, kKStep, float> f_zr, f_zi, f_dp;
            wmma::fill_fragment(f_zr, 0.0f);
            wmma::fill_fragment(f_zi, 0.0f);
            wmma::fill_fragment(f_dp, 0.0f);
            for (int kk = 0; kk < D; kk += kKStep) {
                wmma::fragment<wmma::matrix_a, 16, 16, kKStep, FragT, wmma::row_major> a_r, a_i;
                wmma::fragment<wmma::matrix_b, 16, 16, kKStep, FragT, wmma::col_major> b_r, b_i;
                wmma::load_matrix_sync(a_r, sq_r + (w_row * 16) * Dpad + kk, Dpad);
                wmma::load_matrix_sync(a_i, sq_i + (w_row * 16) * Dpad + kk, Dpad);
                wmma::load_matrix_sync(b_r, sk_r + (w_col * 16) * Dpad + kk, Dpad);
                wmma::load_matrix_sync(b_i, sk_i + (w_col * 16) * Dpad + kk, Dpad);
                wmma::mma_sync(f_zr, a_r, b_r, f_zr);
                wmma::mma_sync(f_zr, a_i, b_i, f_zr);
                wmma::mma_sync(f_zi, a_i, b_r, f_zi);
                #pragma unroll
                for (int e = 0; e < a_r.num_elements; ++e) a_r.x[e] = Tr::neg_elem(a_r.x[e]);
                wmma::mma_sync(f_zi, a_r, b_i, f_zi);

                wmma::load_matrix_sync(a_r, sdo_r + (w_row * 16) * Dpad + kk, Dpad);
                wmma::load_matrix_sync(a_i, sdo_i + (w_row * 16) * Dpad + kk, Dpad);
                wmma::load_matrix_sync(b_r, sv_r + (w_col * 16) * Dpad + kk, Dpad);
                wmma::load_matrix_sync(b_i, sv_i + (w_col * 16) * Dpad + kk, Dpad);
                wmma::mma_sync(f_dp, a_r, b_r, f_dp);
                wmma::mma_sync(f_dp, a_i, b_i, f_dp);
            }
            wmma::store_matrix_sync(s_f1 + (w_row * 16) * kSldF + w_col * 16, f_zr, kSldF, wmma::mem_row_major);
            wmma::store_matrix_sync(s_f2 + (w_row * 16) * kSldF + w_col * 16, f_zi, kSldF, wmma::mem_row_major);
            __syncthreads();

            float zr_loc[8], zi_loc[8];
            #pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int r = warp * 8 + rr;
                zr_loc[rr] = s_f1[r * kSldF + lane];
                zi_loc[rr] = s_f2[r * kSldF + lane];
            }
            __syncthreads();
            wmma::store_matrix_sync(s_f1 + (w_row * 16) * kSldF + w_col * 16, f_dp, kSldF, wmma::mem_row_major);
            __syncthreads();

            #pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int r = warp * 8 + rr;
                const int64_t qi = q0 + r;
                const int64_t kj = k_base + lane;
                const bool valid = (qi < S) && (kj < S) && (!causal || kj <= qi);
                float p_val = 0.0f, gr_val = 0.0f, gi_val = 0.0f;
                if (valid) {
                    const float zr = zr_loc[rr];
                    const float zi = zi_loc[rr];
                    const float ar = fabsf(zr), ai = fabsf(zi);
                    const float rad = (ar > 1e18f || ai > 1e18f) ? hypotf(zr, zi) : sqrtf(zr * zr + zi * zi);
                    const float sc = rad * scale;
                    p_val = expf(sc - s_l[r]);
                    const float dp = s_f1[r * kSldF + lane];
                    const float ds = p_val * (dp - s_d[r]);
                    if (rad > 1e-12f) {
                        const float coeff = (ds * scale) / rad;
                        gr_val = coeff * zr;
                        gi_val = coeff * zi;
                    }
                }
                s_p[r * kSldE + lane] = Tr::to_elem(p_val);
                s_gr[r * kSldE + lane] = Tr::to_elem(gr_val);
                s_gi[r * kSldE + lane] = Tr::to_elem(gi_val);
            }
            __syncthreads();

            float* w_tmp = s_f2 + warp * 256;
            #pragma unroll
            for (int dt_loc = 0; dt_loc < kMaxWarpDtiles; ++dt_loc) {
                const int dt = w_col + dt_loc * 2;
                if (dt >= Dtiles) break;
                const int d_off = dt * 16;

                if (grad_v != nullptr) {
                    wmma::fragment<wmma::accumulator, 16, 16, kKStep, float> f_vr, f_vi;
                    wmma::fill_fragment(f_vr, 0.0f);
                    wmma::fill_fragment(f_vi, 0.0f);
                    #pragma unroll
                    for (int kk = 0; kk < kBq; kk += kKStep) {
                        wmma::fragment<wmma::matrix_a, 16, 16, kKStep, FragT, wmma::col_major> a_pt;
                        wmma::fragment<wmma::matrix_b, 16, 16, kKStep, FragT, wmma::row_major> b_dor, b_doi;
                        wmma::load_matrix_sync(a_pt, s_p + kk * kSldE + w_row * 16, kSldE);
                        wmma::load_matrix_sync(b_dor, sdo_r + kk * Dpad + d_off, Dpad);
                        wmma::load_matrix_sync(b_doi, sdo_i + kk * Dpad + d_off, Dpad);
                        wmma::mma_sync(f_vr, a_pt, b_dor, f_vr);
                        wmma::mma_sync(f_vi, a_pt, b_doi, f_vi);
                    }
                    wmma::store_matrix_sync(w_tmp, f_vr, 16, wmma::mem_row_major);
                    __syncwarp();
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) dv_re[dt_loc][t] += w_tmp[t * 32 + lane];
                    __syncwarp();
                    wmma::store_matrix_sync(w_tmp, f_vi, 16, wmma::mem_row_major);
                    __syncwarp();
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) dv_im[dt_loc][t] += w_tmp[t * 32 + lane];
                    __syncwarp();
                }

                if (grad_k != nullptr) {
                    wmma::fragment<wmma::accumulator, 16, 16, kKStep, float> f_kr, f_ki;
                    wmma::fill_fragment(f_kr, 0.0f);
                    wmma::fill_fragment(f_ki, 0.0f);
                    #pragma unroll
                    for (int kk = 0; kk < kBq; kk += kKStep) {
                        wmma::fragment<wmma::matrix_a, 16, 16, kKStep, FragT, wmma::col_major> a_grt, a_git;
                        wmma::fragment<wmma::matrix_b, 16, 16, kKStep, FragT, wmma::row_major> b_qr, b_qi;
                        wmma::load_matrix_sync(a_grt, s_gr + kk * kSldE + w_row * 16, kSldE);
                        wmma::load_matrix_sync(a_git, s_gi + kk * kSldE + w_row * 16, kSldE);
                        wmma::load_matrix_sync(b_qr, sq_r + kk * Dpad + d_off, Dpad);
                        wmma::load_matrix_sync(b_qi, sq_i + kk * Dpad + d_off, Dpad);
                        wmma::mma_sync(f_kr, a_grt, b_qr, f_kr);
                        wmma::mma_sync(f_kr, a_git, b_qi, f_kr);
                        wmma::mma_sync(f_ki, a_grt, b_qi, f_ki);
                        #pragma unroll
                        for (int e = 0; e < a_git.num_elements; ++e) a_git.x[e] = Tr::neg_elem(a_git.x[e]);
                        wmma::mma_sync(f_ki, a_git, b_qr, f_ki);
                    }
                    wmma::store_matrix_sync(w_tmp, f_kr, 16, wmma::mem_row_major);
                    __syncwarp();
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) dk_re[dt_loc][t] += w_tmp[t * 32 + lane];
                    __syncwarp();
                    wmma::store_matrix_sync(w_tmp, f_ki, 16, wmma::mem_row_major);
                    __syncwarp();
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) dk_im[dt_loc][t] += w_tmp[t * 32 + lane];
                    __syncwarp();
                }

                if (dq_f32 != nullptr) {
                    wmma::fragment<wmma::accumulator, 16, 16, kKStep, float> f_qr, f_qi;
                    wmma::fill_fragment(f_qr, 0.0f);
                    wmma::fill_fragment(f_qi, 0.0f);
                    #pragma unroll
                    for (int kk = 0; kk < kBc; kk += kKStep) {
                        wmma::fragment<wmma::matrix_a, 16, 16, kKStep, FragT, wmma::row_major> a_gr, a_gi;
                        wmma::fragment<wmma::matrix_b, 16, 16, kKStep, FragT, wmma::row_major> b_kr, b_ki;
                        wmma::load_matrix_sync(a_gr, s_gr + (w_row * 16) * kSldE + kk, kSldE);
                        wmma::load_matrix_sync(a_gi, s_gi + (w_row * 16) * kSldE + kk, kSldE);
                        wmma::load_matrix_sync(b_kr, sk_r + kk * Dpad + d_off, Dpad);
                        wmma::load_matrix_sync(b_ki, sk_i + kk * Dpad + d_off, Dpad);
                        wmma::mma_sync(f_qr, a_gr, b_kr, f_qr);
                        wmma::mma_sync(f_qi, a_gr, b_ki, f_qi);
                        wmma::mma_sync(f_qi, a_gi, b_kr, f_qi);
                        #pragma unroll
                        for (int e = 0; e < a_gi.num_elements; ++e) a_gi.x[e] = Tr::neg_elem(a_gi.x[e]);
                        wmma::mma_sync(f_qr, a_gi, b_ki, f_qr);
                    }
                    wmma::store_matrix_sync(w_tmp, f_qr, 16, wmma::mem_row_major);
                    __syncwarp();
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int idx256 = t * 32 + lane;
                        const int lr = idx256 >> 4;
                        const int lc = idx256 & 15;
                        const int64_t qi = q0 + w_row * 16 + lr;
                        if (qi < S) {
                            atomicAdd(dq_f32 + (base_bh + qi * D + d_off + lc) * 2 + 0, w_tmp[idx256]);
                        }
                    }
                    __syncwarp();
                    wmma::store_matrix_sync(w_tmp, f_qi, 16, wmma::mem_row_major);
                    __syncwarp();
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int idx256 = t * 32 + lane;
                        const int lr = idx256 >> 4;
                        const int lc = idx256 & 15;
                        const int64_t qi = q0 + w_row * 16 + lr;
                        if (qi < S) {
                            atomicAdd(dq_f32 + (base_bh + qi * D + d_off + lc) * 2 + 1, w_tmp[idx256]);
                        }
                    }
                    __syncwarp();
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int dt_loc = 0; dt_loc < kMaxWarpDtiles; ++dt_loc) {
            const int dt = w_col + dt_loc * 2;
            if (dt >= Dtiles) break;
            const int d_off = dt * 16;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int idx256 = t * 32 + lane;
                const int lr = idx256 >> 4;
                const int lc = idx256 & 15;
                const int64_t kj = k_base + w_row * 16 + lr;
                if (kj < S) {
                    if (grad_k != nullptr) {
                        cplx::internal::cplx_io<Z>::store(
                            grad_k + base_bh + kj * D + d_off + lc,
                            cplx::cfloat(dk_re[dt_loc][t], dk_im[dt_loc][t]));
                    }
                    if (grad_v != nullptr) {
                        cplx::internal::cplx_io<Z>::store(
                            grad_v + base_bh + kj * D + d_off + lc,
                            cplx::cfloat(dv_re[dt_loc][t], dv_im[dt_loc][t]));
                    }
                }
            }
        }
    }
#else
    (void)q; (void)k; (void)v; (void)lse; (void)D_buf; (void)grad_out;
    (void)dq_f32; (void)grad_k; (void)grad_v; (void)S; (void)D; (void)scale; (void)causal;
#endif
}

// =========================================================================
// 3. Wave & Wavenumber Kernels (cis / Angular Spectrum / 3D Green's Sum)
// =========================================================================

static __device__ __forceinline__ void cplx_fast_sincos2pif(float cycles, float* s, float* c) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13050)
    __sincos2pif(cycles, s, c);
#else
    sincospif(2.0f * cycles, s, c);
#endif
}

template <typename R, typename Z, bool CyclesMode, bool FastApprox>
__global__ void cis_kernel(const R* __restrict__ angles, Z* __restrict__ out_z, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if constexpr (sizeof(Z) == 16 && sizeof(R) == 8) {
        const double x = static_cast<double>(angles[i]);
        double s, c;
        if constexpr (CyclesMode) {
            sincospi(2.0 * x, &s, &c);
        } else {
            sincos(x, &s, &c);
        }
        cplx::internal::cplx_io<Z>::store(out_z + i, cplx::cdouble(c, s));
    } else {
        const float x = cplx::internal::storage_io<R>::load(angles + i);
        float s, c;
        if constexpr (CyclesMode) {
            if constexpr (FastApprox) {
                cplx_fast_sincos2pif(x, &s, &c);
            } else {
                sincosf(x * 6.28318530717958647692f, &s, &c);
            }
        } else {
            if constexpr (FastApprox) {
                __sincosf(x, &s, &c);
            } else {
                sincosf(x, &s, &c);
            }
        }
        cplx::internal::cplx_io<Z>::store(out_z + i, cplx::cfloat(c, s));
    }
}

template <typename Z, bool ConjProp, bool FastPhase>
__global__ void angular_spectrum_fwd_kernel(const Z* __restrict__ field_in,
                                            const float* __restrict__ kx,
                                            const float* __restrict__ ky,
                                            Z* __restrict__ field_out,
                                            int64_t total_elems,
                                            int64_t Ny,
                                            int64_t Nx,
                                            float k_sq,
                                            float z_dist) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;

    const int64_t ix = idx % Nx;
    const int64_t iy = (idx / Nx) % Ny;
    const float kxv = kx[ix];
    const float kyv = ky[iy];
    const float diff = k_sq - (kxv * kxv + kyv * kyv);

    const auto u = cplx::internal::cplx_io<Z>::load(field_in + idx);
    const float ur = static_cast<float>(u.re);
    const float ui = static_cast<float>(u.im);

    if (diff >= 0.0f) {
        const float kz = sqrtf(diff);
        const float phase = kz * z_dist;
        float s, c;
        if constexpr (FastPhase) {
            cplx_fast_sincos2pif(phase * 0.15915494309189533577f, &s, &c);
        } else {
            sincosf(phase, &s, &c);
        }
        if constexpr (ConjProp) {
            s = -s;
        }
        cplx::internal::cplx_io<Z>::store(field_out + idx, cplx::cfloat(ur * c - ui * s, ur * s + ui * c));
    } else {
        const float alpha = sqrtf(-diff);
        const float decay = expf(-alpha * z_dist);
        cplx::internal::cplx_io<Z>::store(field_out + idx, cplx::cfloat(ur * decay, ui * decay));
    }
}

template <typename Z, bool FastPhase>
__global__ void greens_3d_fwd_kernel(const float* __restrict__ targets, /* [M, 3] */
                                     const float* __restrict__ sources, /* [N, 3] */
                                     const Z* __restrict__ weights,     /* [N] */
                                     Z* __restrict__ out,               /* [M] */
                                     int64_t M,
                                     int64_t N,
                                     float k,
                                     float eps) {
    constexpr int kTile = 128;
    __shared__ float sx[kTile], sy[kTile], sz[kTile], swr[kTile], swi[kTile];

    const int64_t m = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    float tx = 0.0f, ty = 0.0f, tz = 0.0f;
    if (m < M) {
        tx = targets[m * 3 + 0];
        ty = targets[m * 3 + 1];
        tz = targets[m * 3 + 2];
    }

    float sum_r = 0.0f;
    float sum_i = 0.0f;

    for (int64_t base = 0; base < N; base += kTile) {
        const int64_t n_idx = base + threadIdx.x;
        if (n_idx < N) {
            sx[threadIdx.x] = sources[n_idx * 3 + 0];
            sy[threadIdx.x] = sources[n_idx * 3 + 1];
            sz[threadIdx.x] = sources[n_idx * 3 + 2];
            const auto wv = cplx::internal::cplx_io<Z>::load(weights + n_idx);
            swr[threadIdx.x] = static_cast<float>(wv.re);
            swi[threadIdx.x] = static_cast<float>(wv.im);
        }
        __syncthreads();

        if (m < M) {
            const int lim = (base + kTile <= N) ? kTile : static_cast<int>(N - base);
            for (int j = 0; j < lim; ++j) {
                const float dx = tx - sx[j];
                const float dy = ty - sy[j];
                const float dz = tz - sz[j];
                const float r_raw = sqrtf(dx * dx + dy * dy + dz * dz);
                const float r = fmaxf(r_raw, eps);
                const float kr = k * r;
                float s, c;
                if constexpr (FastPhase) {
                    cplx_fast_sincos2pif(kr * 0.15915494309189533577f, &s, &c);
                } else {
                    sincosf(kr, &s, &c);
                }
                const float inv_r = 1.0f / r;
                const float gr = c * inv_r;
                const float gi = s * inv_r;
                const float wr = swr[j];
                const float wi = swi[j];
                sum_r += gr * wr - gi * wi;
                sum_i += gr * wi + gi * wr;
            }
        }
        __syncthreads();
    }

    if (m < M) {
        cplx::internal::cplx_io<Z>::store(out + m, cplx::cfloat(sum_r, sum_i));
    }
}

// =========================================================================
// 4. VSA / FHRR Kernels
// =========================================================================

template <typename Z, bool Normalize>
__global__ void fhrr_stack_reduce_kernel(const Z* __restrict__ stack,
                                         Z* __restrict__ out,
                                         int64_t B,
                                         int64_t K,
                                         int64_t D,
                                         float eps) {
    const int64_t bd = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bd >= B * D) return;

    const int64_t b = bd / D;
    const int64_t d = bd - b * D;
    const int64_t base = b * K * D + d;

    if constexpr (Normalize) {
        float sr = 0.0f, si = 0.0f;
        #pragma unroll 4
        for (int64_t k = 0; k < K; ++k) {
            const auto v = cplx::internal::cplx_io<Z>::load(stack + base + k * D);
            sr += static_cast<float>(v.re);
            si += static_cast<float>(v.im);
        }
        const float r = hypotf(sr, si);
        const float inv = (r > eps) ? (1.0f / r) : ((r > 0.0f) ? (1.0f / (r + eps)) : 0.0f);
        cplx::internal::cplx_io<Z>::store(out + bd, cplx::cfloat(sr * inv, si * inv));
    } else {
        float pr = 1.0f, pi = 0.0f;
        #pragma unroll 4
        for (int64_t k = 0; k < K; ++k) {
            const auto v = cplx::internal::cplx_io<Z>::load(stack + base + k * D);
            const float vr = static_cast<float>(v.re);
            const float vi = static_cast<float>(v.im);
            const float nr = fmaf(pr, vr, -pi * vi);
            const float ni = fmaf(pr, vi, pi * vr);
            pr = nr;
            pi = ni;
        }
        cplx::internal::cplx_io<Z>::store(out + bd, cplx::cfloat(pr, pi));
    }
}

// Vectorized 128-bit (float4 = 2x cfloat) fast path for FHRR bundle/multibind when D is even & 16B-aligned.
template <bool Normalize>
__global__ void fhrr_stack_reduce_cfloat_vec2_kernel(const float4* __restrict__ stack,
                                                     float4* __restrict__ out,
                                                     int64_t B,
                                                     int64_t K,
                                                     int64_t D2,
                                                     float eps) {
    const int64_t bd2 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bd2 >= B * D2) return;

    const int64_t b = bd2 / D2;
    const int64_t d2 = bd2 - b * D2;
    const float4* ptr = stack + b * K * D2 + d2;

    if constexpr (Normalize) {
        float sr0 = 0.0f, si0 = 0.0f, sr1 = 0.0f, si1 = 0.0f;
        int64_t k = 0;
        for (; k + 3 < K; k += 4) {
            const float4 v0 = __ldg(ptr + (k + 0) * D2);
            const float4 v1 = __ldg(ptr + (k + 1) * D2);
            const float4 v2 = __ldg(ptr + (k + 2) * D2);
            const float4 v3 = __ldg(ptr + (k + 3) * D2);
            sr0 += (v0.x + v1.x) + (v2.x + v3.x);
            si0 += (v0.y + v1.y) + (v2.y + v3.y);
            sr1 += (v0.z + v1.z) + (v2.z + v3.z);
            si1 += (v0.w + v1.w) + (v2.w + v3.w);
        }
        for (; k < K; ++k) {
            const float4 v = __ldg(ptr + k * D2);
            sr0 += v.x; si0 += v.y; sr1 += v.z; si1 += v.w;
        }
        const float r0 = hypotf(sr0, si0);
        const float r1 = hypotf(sr1, si1);
        const float inv0 = (r0 > eps) ? (1.0f / r0) : ((r0 > 0.0f) ? (1.0f / (r0 + eps)) : 0.0f);
        const float inv1 = (r1 > eps) ? (1.0f / r1) : ((r1 > 0.0f) ? (1.0f / (r1 + eps)) : 0.0f);
        out[bd2] = make_float4(sr0 * inv0, si0 * inv0, sr1 * inv1, si1 * inv1);
    } else {
        float pr0 = 1.0f, pi0 = 0.0f, pr1 = 1.0f, pi1 = 0.0f;
        int64_t k = 0;
        for (; k + 3 < K; k += 4) {
            const float4 v0 = __ldg(ptr + (k + 0) * D2);
            const float4 v1 = __ldg(ptr + (k + 1) * D2);
            const float4 v2 = __ldg(ptr + (k + 2) * D2);
            const float4 v3 = __ldg(ptr + (k + 3) * D2);
            auto mul_step = [&](float4 v) {
                const float nr0 = fmaf(pr0, v.x, -pi0 * v.y);
                const float ni0 = fmaf(pr0, v.y, pi0 * v.x);
                const float nr1 = fmaf(pr1, v.z, -pi1 * v.w);
                const float ni1 = fmaf(pr1, v.w, pi1 * v.z);
                pr0 = nr0; pi0 = ni0; pr1 = nr1; pi1 = ni1;
            };
            mul_step(v0); mul_step(v1); mul_step(v2); mul_step(v3);
        }
        for (; k < K; ++k) {
            const float4 v = __ldg(ptr + k * D2);
            const float nr0 = fmaf(pr0, v.x, -pi0 * v.y);
            const float ni0 = fmaf(pr0, v.y, pi0 * v.x);
            const float nr1 = fmaf(pr1, v.z, -pi1 * v.w);
            const float ni1 = fmaf(pr1, v.w, pi1 * v.z);
            pr0 = nr0; pi0 = ni0; pr1 = nr1; pi1 = ni1;
        }
        out[bd2] = make_float4(pr0, pi0, pr1, pi1);
    }
}

template <typename Z, typename AlphaR>
__global__ void fhrr_power_kernel(const Z* __restrict__ z,
                                  const AlphaR* __restrict__ alpha,
                                  int64_t alpha_len,
                                  Z* __restrict__ out,
                                  int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto zv = cplx::internal::cplx_io<Z>::load(z + i);
    const float zr = static_cast<float>(zv.re);
    const float zi = static_cast<float>(zv.im);
    if (zr == 0.0f && zi == 0.0f) {
        cplx::internal::cplx_io<Z>::store(out + i, cplx::cfloat(0.0f, 0.0f));
        return;
    }
    const float a = cplx::internal::storage_io<AlphaR>::load(alpha + (alpha_len == 1 ? 0 : (i % alpha_len)));
    const float theta = atan2f(zi, zr) * a;
    float s, c;
    sincosf(theta, &s, &c);
    cplx::internal::cplx_io<Z>::store(out + i, cplx::cfloat(c, s));
}

template <typename Z, bool IsComplex, int kThreads = 256>
__global__ void row_norm_kernel(const Z* __restrict__ x, float* __restrict__ out_norm, int64_t M, int64_t D, float eps) {
    constexpr int kWarps = kThreads / 32;
    __shared__ float smem[kWarps];
    const int64_t row = blockIdx.x;
    if (row >= M) return;

    float sum_sq = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += kThreads) {
        if constexpr (IsComplex) {
            const auto v = cplx::internal::cplx_io<Z>::load(x + row * D + d);
            const float r = static_cast<float>(v.re);
            const float i = static_cast<float>(v.im);
            sum_sq += r * r + i * i;
        } else {
            const float v = cplx::internal::storage_io<Z>::load(x + row * D + d);
            sum_sq += v * v;
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    sum_sq = warp_sum(sum_sq);
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? smem[lane] : 0.0f;
        for (int off = kWarps >> 1; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
        if (lane == 0) {
            out_norm[row] = fmaxf(sqrtf(tot), eps);
        }
    }
}

// =========================================================================
// 5. Complex Geometry & Hypercomplex Batch Kernels
// =========================================================================

template <typename Z>
__global__ void mobius_eval_kernel(const Z* __restrict__ a,
                                   const Z* __restrict__ b,
                                   const Z* __restrict__ c,
                                   const Z* __restrict__ d,
                                   const Z* __restrict__ z,
                                   Z* __restrict__ out,
                                   int64_t n,
                                   bool scalar_params) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t pi = scalar_params ? 0 : i;
    const C ca = cplx::internal::cplx_io<Z>::load(a + pi);
    const C cb = cplx::internal::cplx_io<Z>::load(b + pi);
    const C cc = cplx::internal::cplx_io<Z>::load(c + pi);
    const C cd = cplx::internal::cplx_io<Z>::load(d + pi);
    const C cz = cplx::internal::cplx_io<Z>::load(z + i);
    cplx::internal::cplx_io<Z>::store(out + i, cplx::geom::mobius_eval(ca, cb, cc, cd, cz));
}

template <typename Z>
__global__ void poincare_add_kernel(const Z* __restrict__ u,
                                     const Z* __restrict__ v,
                                     Z* __restrict__ out,
                                     int64_t n,
                                     float curv) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename C::value_type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const C cu = cplx::internal::cplx_io<Z>::load(u + i);
    const C cv = cplx::internal::cplx_io<Z>::load(v + i);
    cplx::internal::cplx_io<Z>::store(out + i, cplx::geom::poincare_add(cu, cv, static_cast<R>(curv)));
}

template <typename Z, bool Poincare>
__global__ void pairwise_complex_dist_matrix_kernel(const Z* __restrict__ u,
                                                    const Z* __restrict__ v,
                                                    float* __restrict__ out_dist,
                                                    int64_t N,
                                                    int64_t M,
                                                    float curv) {
    constexpr int kTile = 16;
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename C::value_type;
    __shared__ C su[kTile], sv[kTile];

    const int64_t row = static_cast<int64_t>(blockIdx.y) * kTile + threadIdx.y;
    const int64_t col = static_cast<int64_t>(blockIdx.x) * kTile + threadIdx.x;

    if (threadIdx.x == 0 && row < N) su[threadIdx.y] = cplx::internal::cplx_io<Z>::load(u + row);
    if (threadIdx.y == 0 && col < M) sv[threadIdx.x] = cplx::internal::cplx_io<Z>::load(v + col);
    __syncthreads();

    if (row < N && col < M) {
        const C cu = su[threadIdx.y];
        const C cv = sv[threadIdx.x];
        if constexpr (Poincare) {
            out_dist[row * M + col] = static_cast<float>(cplx::geom::poincare_dist(cu, cv, static_cast<R>(curv)));
        } else {
            out_dist[row * M + col] = static_cast<float>(cplx::geom::fubini_study_cp1_dist(cu, cv));
        }
    }
}

template <typename R>
__global__ void quat_mul_kernel(const R* __restrict__ q1, const R* __restrict__ q2, R* __restrict__ out, int64_t n_quats) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_quats) return;
    if constexpr (sizeof(R) == 4) {
        const float4 a = *reinterpret_cast<const float4*>(q1 + i * 4);
        const float4 b = *reinterpret_cast<const float4*>(q2 + i * 4);
        const cplx::quaternion<float> qa(a.x, a.y, a.z, a.w), qb(b.x, b.y, b.z, b.w);
        const auto qr = qa * qb;
        *reinterpret_cast<float4*>(out + i * 4) = make_float4(qr.w, qr.x, qr.y, qr.z);
    } else {
        const cplx::quaternion<double> qa(q1[i * 4], q1[i * 4 + 1], q1[i * 4 + 2], q1[i * 4 + 3]);
        const cplx::quaternion<double> qb(q2[i * 4], q2[i * 4 + 1], q2[i * 4 + 2], q2[i * 4 + 3]);
        const auto qr = qa * qb;
        out[i * 4 + 0] = qr.w; out[i * 4 + 1] = qr.x; out[i * 4 + 2] = qr.y; out[i * 4 + 3] = qr.z;
    }
}

template <typename R>
__global__ void quat_rotate_kernel(const R* __restrict__ q, const R* __restrict__ v, R* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const cplx::quaternion<R> qa(q[i * 4 + 0], q[i * 4 + 1], q[i * 4 + 2], q[i * 4 + 3]);
    R ox, oy, oz;
    qa.rotate_vec3(v[i * 3 + 0], v[i * 3 + 1], v[i * 3 + 2], ox, oy, oz);
    out[i * 3 + 0] = ox; out[i * 3 + 1] = oy; out[i * 3 + 2] = oz;
}

template <typename R>
__global__ void quat_slerp_kernel(const R* __restrict__ q0, const R* __restrict__ q1, const R* __restrict__ t,
                                  int64_t t_len, R* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const cplx::quaternion<R> qa(q0[i * 4 + 0], q0[i * 4 + 1], q0[i * 4 + 2], q0[i * 4 + 3]);
    const cplx::quaternion<R> qb(q1[i * 4 + 0], q1[i * 4 + 1], q1[i * 4 + 2], q1[i * 4 + 3]);
    const R tv = t[t_len == 1 ? 0 : i];
    const auto qr = cplx::slerp(qa, qb, tv);
    out[i * 4 + 0] = qr.w; out[i * 4 + 1] = qr.x; out[i * 4 + 2] = qr.y; out[i * 4 + 3] = qr.z;
}

template <typename R>
__global__ void split_mul_kernel(const R* __restrict__ a, const R* __restrict__ b, R* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const cplx::split_complex<R> sa(a[i * 2], a[i * 2 + 1]);
    const cplx::split_complex<R> sb(b[i * 2], b[i * 2 + 1]);
    const auto r = sa * sb;
    out[i * 2] = r.x; out[i * 2 + 1] = r.y;
}

template <typename R>
__global__ void split_exp_kernel(const R* __restrict__ z, R* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const cplx::split_complex<R> sz(z[i * 2], z[i * 2 + 1]);
    const auto r = cplx::exp(sz);
    out[i * 2] = r.x; out[i * 2 + 1] = r.y;
}

template <typename Z>
__global__ void dual_complex_exp_kernel(const Z* __restrict__ val,
                                        const Z* __restrict__ eps,
                                        Z* __restrict__ out_val,
                                        Z* __restrict__ out_eps,
                                        int64_t n) {
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    using R = typename C::value_type;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const C v = cplx::internal::cplx_io<Z>::load(val + i);
    const C e = cplx::internal::cplx_io<Z>::load(eps + i);
    const auto res = cplx::exp(cplx::dual_complex<R>(v, e));
    cplx::internal::cplx_io<Z>::store(out_val + i, res.val);
    cplx::internal::cplx_io<Z>::store(out_eps + i, res.eps);
}

}  // namespace

extern "C" {

CPLX_API int32_t cplx_spectral_gather_2d(const cplx_tensor_desc_t* x_ft,
                                          const cplx_tensor_desc_t* out_modes,
                                          int32_t m1,
                                          int32_t m2,
                                          void* stream_ptr) {
    int64_t nx = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(x_ft, "x_ft", nx) ||
        !cplx::internal::validate_contiguous_tensor(out_modes, "out_modes", no)) return -1;
    if (x_ft->ndim != 4 || out_modes->ndim != 3 || x_ft->dtype != out_modes->dtype) {
        return cplx::internal::fail("x_ft must be 4D [B,C,H,W] and out_modes 3D [2*m1*m2,B,C]");
    }
    const int64_t B = x_ft->shape[0], C = x_ft->shape[1], H = x_ft->shape[2], Wh = x_ft->shape[3];
    if (m1 < 0 || m2 < 0 || m1 > H || m2 > Wh ||
        out_modes->shape[0] != 2LL * m1 * m2 || out_modes->shape[1] != B || out_modes->shape[2] != C) {
        return cplx::internal::fail("spectral_gather_2d mode/shape mismatch");
    }
    if (no == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex(x_ft->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        spectral_gather_2d_kernel<Z><<<grid_for(no), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(x_ft->data), reinterpret_cast<Z*>(out_modes->data), B, C, H, Wh, m1, m2);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "spectral_gather_2d");
    });
}

CPLX_API int32_t cplx_spectral_scatter_2d(const cplx_tensor_desc_t* in_modes,
                                           const cplx_tensor_desc_t* out_ft,
                                           int32_t m1,
                                           int32_t m2,
                                           void* stream_ptr) {
    int64_t ni = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(in_modes, "in_modes", ni) ||
        !cplx::internal::validate_contiguous_tensor(out_ft, "out_ft", no)) return -1;
    if (in_modes->ndim != 3 || out_ft->ndim != 4 || in_modes->dtype != out_ft->dtype) {
        return cplx::internal::fail("in_modes must be 3D [2*m1*m2,B,C] and out_ft 4D [B,C,H,W]");
    }
    const int64_t B = out_ft->shape[0], C = out_ft->shape[1], H = out_ft->shape[2], Wh = out_ft->shape[3];
    if (m1 < 0 || m2 < 0 || m1 > H || m2 > Wh ||
        in_modes->shape[0] != 2LL * m1 * m2 || in_modes->shape[1] != B || in_modes->shape[2] != C) {
        return cplx::internal::fail("spectral_scatter_2d mode/shape mismatch");
    }
    if (no == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex(out_ft->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        spectral_scatter_2d_kernel<Z><<<grid_for(no), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(in_modes->data), reinterpret_cast<Z*>(out_ft->data), B, C, H, Wh, m1, m2);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "spectral_scatter_2d");
    });
}

}  // extern "C"

namespace {

inline int current_device_sm_major() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return 0;
    return major * 10 + minor;
}

inline int current_device_max_smem() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 48 * 1024;
    int max_smem = 48 * 1024;
    cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    return max_smem;
}

template <typename Fn>
int32_t dispatch_wmma_complex(int32_t dtype, Fn&& fn) noexcept {
    switch (dtype) {
        case CPLX_DTYPE_CHALF:  return fn(cplx::chalf{});
        case CPLX_DTYPE_CBF16:  return fn(cplx::cbf16{});
        case CPLX_DTYPE_CFLOAT: return fn(cplx::cfloat{});
        default: return cplx::internal::fail("WMMA attention supports chalf/cbf16/cfloat");
    }
}

template <typename Z, int kMaxD, int kMode, bool kExactD>
inline int32_t launch_attn_abs_wmma_fwd(const Z* q, const Z* k, const Z* v, Z* out, float* out_lse,
                                        int64_t BH, int64_t S, int32_t D, float scale, int32_t causal,
                                        cudaStream_t stream) noexcept {
    using Tr = WmmaTraits<kMode>;
    constexpr int kBq = 32;
    constexpr int kBc = 32;
    const int Dpad = D + Tr::kPad;
    constexpr int kSldF = 36;
    // s_p aliases s_re (kBq*kSldF*4 = 4608 B >= kBq*40*2 = 2560 B), keeping TF32 D=64 at 44.4 KB (2 blocks/SM)
    const size_t float_bytes = static_cast<size_t>(2 * kBq * kSldF + 3 * kBq) * sizeof(float);
    const size_t elem_bytes = static_cast<size_t>(2 * kBq * Dpad + 2 * kBc * Dpad) * sizeof(typename Tr::StorageT);
    const size_t smem_bytes = float_bytes + elem_bytes;
    if (smem_bytes > 48 * 1024) {
        const cudaError_t attr_err = cudaFuncSetAttribute(
            complex_attn_abs_wmma_fwd_kernel<Z, kMaxD, kMode, kExactD>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
        if (attr_err != cudaSuccess) {
            return cplx::internal::fail_cuda(attr_err, "complex_attn_abs_wmma_fwd_smem");
        }
    }
    const dim3 grid(static_cast<unsigned int>((S + kBq - 1) / kBq), static_cast<unsigned int>(BH));
    complex_attn_abs_wmma_fwd_kernel<Z, kMaxD, kMode, kExactD><<<grid, 128, smem_bytes, stream>>>(
        q, k, v, out, out_lse, S, D, scale, causal);
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "complex_attn_abs_wmma_fwd");
}

template <typename Z, int kMaxD, int kMode>
inline int32_t launch_attn_abs_wmma_bwd(const Z* q, const Z* k, const Z* v,
                                        const float* lse, const float* D_buf, const Z* grad_out,
                                        float* dq_f32, Z* grad_k, Z* grad_v,
                                        int64_t BH, int64_t S, int32_t D, float scale, int32_t causal,
                                        cudaStream_t stream) noexcept {
    using Tr = WmmaTraits<kMode>;
    constexpr int kBq = 32;
    constexpr int kBc = 32;
    const int Dpad = D + Tr::kPad;
    constexpr int kSldE = Tr::kSld;
    constexpr int kSldF = 36;
    const size_t float_bytes = static_cast<size_t>(2 * kBq * kSldF + 2 * kBq) * sizeof(float);
    const size_t elem_bytes = static_cast<size_t>(4 * kBc * Dpad + 4 * kBq * Dpad + 3 * kBq * kSldE) * sizeof(typename Tr::StorageT);
    const size_t smem_bytes = float_bytes + elem_bytes;
    if (static_cast<int>(smem_bytes) > current_device_max_smem()) {
        return cplx::internal::fail("attn_abs_bwd WMMA shared memory exceeds device opt-in limit for this D/mode");
    }
    if (smem_bytes > 48 * 1024) {
        const cudaError_t attr_err = cudaFuncSetAttribute(
            complex_attn_abs_wmma_bwd_kernel<Z, kMaxD, kMode>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
        if (attr_err != cudaSuccess) {
            return cplx::internal::fail_cuda(attr_err, "complex_attn_abs_wmma_bwd_smem");
        }
    }
    const dim3 grid(static_cast<unsigned int>((S + kBc - 1) / kBc), static_cast<unsigned int>(BH));
    complex_attn_abs_wmma_bwd_kernel<Z, kMaxD, kMode><<<grid, 128, smem_bytes, stream>>>(
        q, k, v, lse, D_buf, grad_out, dq_f32, grad_k, grad_v, S, D, scale, causal);
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "complex_attn_abs_wmma_bwd");
}

template <typename Z, int kMode>
inline int32_t dispatch_wmma_fwd_D(int32_t D, const Z* q, const Z* k, const Z* v, Z* out, float* out_lse,
                                   int64_t BH, int64_t S, float scale, int32_t causal, cudaStream_t stream) noexcept {
    if (D == 64) {
        return launch_attn_abs_wmma_fwd<Z, 64, kMode, true>(q, k, v, out, out_lse, BH, S, D, scale, causal, stream);
    }
    if (D == 128) {
        return launch_attn_abs_wmma_fwd<Z, 128, kMode, true>(q, k, v, out, out_lse, BH, S, D, scale, causal, stream);
    }
    if (D < 64) {
        return launch_attn_abs_wmma_fwd<Z, 64, kMode, false>(q, k, v, out, out_lse, BH, S, D, scale, causal, stream);
    }
    return launch_attn_abs_wmma_fwd<Z, 128, kMode, false>(q, k, v, out, out_lse, BH, S, D, scale, causal, stream);
}

template <typename Z, int kMode>
inline int32_t dispatch_wmma_bwd_D(int32_t D, const Z* q, const Z* k, const Z* v,
                                   const float* lse, const float* D_buf, const Z* grad_out,
                                   float* dq_f32, Z* grad_k, Z* grad_v,
                                   int64_t BH, int64_t S, float scale, int32_t causal, cudaStream_t stream) noexcept {
    if constexpr (kMode == 0) {
        return launch_attn_abs_wmma_bwd<Z, 64, 0>(q, k, v, lse, D_buf, grad_out, dq_f32, grad_k, grad_v, BH, S, D, scale, causal, stream);
    } else {
        if (D <= 64) {
            return launch_attn_abs_wmma_bwd<Z, 64, kMode>(q, k, v, lse, D_buf, grad_out, dq_f32, grad_k, grad_v, BH, S, D, scale, causal, stream);
        }
        return launch_attn_abs_wmma_bwd<Z, 128, kMode>(q, k, v, lse, D_buf, grad_out, dq_f32, grad_k, grad_v, BH, S, D, scale, causal, stream);
    }
}

}  // namespace

extern "C" {

CPLX_API int32_t cplx_attn_abs_fwd_lse(const cplx_tensor_desc_t* q,
                                       const cplx_tensor_desc_t* k,
                                       const cplx_tensor_desc_t* v,
                                       const cplx_tensor_desc_t* out,
                                       const cplx_tensor_desc_t* out_lse,
                                       float scale,
                                       int32_t flags,
                                       void* stream_ptr) {
    int64_t nq = 0, nk = 0, nv = 0, no = 0, nl = 0;
    if (!cplx::internal::validate_contiguous_tensor(q, "q", nq) ||
        !cplx::internal::validate_contiguous_tensor(k, "k", nk) ||
        !cplx::internal::validate_contiguous_tensor(v, "v", nv) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (out_lse != nullptr) {
        if (!cplx::internal::validate_contiguous_tensor(out_lse, "out_lse", nl)) return -1;
        if (out_lse->dtype != CPLX_DTYPE_F32 || out_lse->ndim != 3 ||
            out_lse->shape[0] != q->shape[0] || out_lse->shape[1] != q->shape[1] || out_lse->shape[2] != q->shape[2]) {
            return cplx::internal::fail("out_lse must be [B, H, S] f32");
        }
    }
    if (q->ndim != 4 || !cplx::internal::same_shape(q, k) || !cplx::internal::same_shape(q, v) ||
        !cplx::internal::same_shape(q, out) || q->dtype != k->dtype || q->dtype != v->dtype || q->dtype != out->dtype) {
        return cplx::internal::fail("q, k, v, out must be 4D [B, H, S, D] matching shape and dtype");
    }
    const int64_t BH = q->shape[0] * q->shape[1];
    const int64_t S = q->shape[2];
    const int64_t D64 = q->shape[3];
    if (D64 <= 0 || D64 > 128) {
        return cplx::internal::fail("attn_abs_fwd supports head dim D in [1, 128]");
    }
    if (nq == 0) return 0;
    const int32_t D = static_cast<int32_t>(D64);
    const int32_t is_causal = (flags & 1);
    const bool want_tf32 = (flags & 2) != 0;
    const bool want_fp16 = (flags & 4) != 0;
    const bool want_bf16 = (flags & 8) != 0;
    const int sm = current_device_sm_major();
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    float* lse_ptr = out_lse ? reinterpret_cast<float*>(out_lse->data) : nullptr;

    if (q->dtype != CPLX_DTYPE_CDOUBLE && (D % 16 == 0)) {
        int mode = -1;
        if (want_bf16 && sm >= 80) mode = 2;
        else if (want_fp16 && sm >= 75) mode = 1;
        else if (want_tf32 && sm >= 80) mode = 0;
        else if (want_bf16 && sm >= 75) mode = 1;  // Turing fallback: BF16 -> FP16 WMMA

        if (mode >= 0) {
            return dispatch_wmma_complex(q->dtype, [&](auto ztag) -> int32_t {
                using Z = decltype(ztag);
                const auto* qp = reinterpret_cast<const Z*>(q->data);
                const auto* kp = reinterpret_cast<const Z*>(k->data);
                const auto* vp = reinterpret_cast<const Z*>(v->data);
                auto* op = reinterpret_cast<Z*>(out->data);
                if (mode == 2) return dispatch_wmma_fwd_D<Z, 2>(D, qp, kp, vp, op, lse_ptr, BH, S, scale, is_causal, stream);
                if (mode == 1) return dispatch_wmma_fwd_D<Z, 1>(D, qp, kp, vp, op, lse_ptr, BH, S, scale, is_causal, stream);
                return dispatch_wmma_fwd_D<Z, 0>(D, qp, kp, vp, op, lse_ptr, BH, S, scale, is_causal, stream);
            });
        }
    }
    const dim3 grid(static_cast<unsigned int>((S + 7) / 8), static_cast<unsigned int>(BH));
    const size_t smem_bytes = static_cast<size_t>(4 * 16 * D) * sizeof(float);
    return dispatch_complex(q->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        complex_attn_abs_fwd_kernel<Z><<<grid, 128, smem_bytes, stream>>>(
            reinterpret_cast<const Z*>(q->data), reinterpret_cast<const Z*>(k->data),
            reinterpret_cast<const Z*>(v->data), reinterpret_cast<Z*>(out->data),
            lse_ptr, S, D, scale, is_causal);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "complex_attn_abs_fwd");
    });
}

CPLX_API int32_t cplx_attn_abs_fwd(const cplx_tensor_desc_t* q,
                                   const cplx_tensor_desc_t* k,
                                   const cplx_tensor_desc_t* v,
                                   const cplx_tensor_desc_t* out,
                                   float scale,
                                   int32_t causal,
                                   void* stream_ptr) {
    return cplx_attn_abs_fwd_lse(q, k, v, out, nullptr, scale, causal, stream_ptr);
}

CPLX_API int32_t cplx_attn_abs_bwd(const cplx_tensor_desc_t* q,
                                   const cplx_tensor_desc_t* k,
                                   const cplx_tensor_desc_t* v,
                                   const cplx_tensor_desc_t* out,
                                   const cplx_tensor_desc_t* lse,
                                   const cplx_tensor_desc_t* grad_out,
                                   const cplx_tensor_desc_t* grad_q,
                                   const cplx_tensor_desc_t* grad_k,
                                   const cplx_tensor_desc_t* grad_v,
                                   float scale,
                                   int32_t flags,
                                   void* stream_ptr) {
    int64_t nq = 0, nk = 0, nv = 0, no = 0, nl = 0, ngo = 0;
    if (!cplx::internal::validate_contiguous_tensor(q, "q", nq) ||
        !cplx::internal::validate_contiguous_tensor(k, "k", nk) ||
        !cplx::internal::validate_contiguous_tensor(v, "v", nv) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no) ||
        !cplx::internal::validate_contiguous_tensor(lse, "lse", nl) ||
        !cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", ngo)) return -1;
    if (q->ndim != 4 || !cplx::internal::same_shape(q, k) || !cplx::internal::same_shape(q, v) ||
        !cplx::internal::same_shape(q, out) || !cplx::internal::same_shape(q, grad_out) ||
        q->dtype != k->dtype || q->dtype != v->dtype || q->dtype != out->dtype || q->dtype != grad_out->dtype ||
        lse->dtype != CPLX_DTYPE_F32 || lse->ndim != 3 ||
        lse->shape[0] != q->shape[0] || lse->shape[1] != q->shape[1] || lse->shape[2] != q->shape[2]) {
        return cplx::internal::fail("attn_abs_bwd shape/dtype mismatch");
    }
    if (nq == 0) return 0;
    const int64_t BH = q->shape[0] * q->shape[1];
    const int64_t S = q->shape[2];
    const int32_t D = static_cast<int32_t>(q->shape[3]);
    if (D <= 0 || D > 128 || (D % 16) != 0 || q->dtype == CPLX_DTYPE_CDOUBLE) {
        return cplx::internal::fail("attn_abs_bwd WMMA requires D multiple of 16 in [16, 128] and non-cdouble dtype");
    }
    const int sm = current_device_sm_major();
    const int32_t is_causal = (flags & 1);
    const bool want_fp16 = (flags & 4) != 0;
    const bool want_bf16 = (flags & 8) != 0;
    int mode = 0;
    if (want_bf16 && sm >= 80) mode = 2;
    else if (want_fp16 && sm >= 75) mode = 1;
    else if (sm >= 80 && D <= 64) mode = 0;
    else if (sm >= 75) mode = 1;  // D > 64 or Turing sm_75: use 2-byte FP16 WMMA SMEM
    else return cplx::internal::fail("attn_abs_bwd WMMA requires sm_75+");

    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    float* D_buf = nullptr;
    cudaError_t err = cudaMallocAsync(&D_buf, static_cast<size_t>(BH * S) * sizeof(float), stream);
    if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "attn_abs_bwd_alloc_D");

    float* dq_f32 = nullptr;
    const bool dq_is_cfloat = (grad_q != nullptr && grad_q->dtype == CPLX_DTYPE_CFLOAT);
    if (grad_q != nullptr) {
        if (dq_is_cfloat) {
            dq_f32 = reinterpret_cast<float*>(grad_q->data);
        } else {
            err = cudaMallocAsync(&dq_f32, static_cast<size_t>(nq * 2) * sizeof(float), stream);
            if (err != cudaSuccess) {
                cudaFreeAsync(D_buf, stream);
                return cplx::internal::fail_cuda(err, "attn_abs_bwd_alloc_dq");
            }
        }
        cudaMemsetAsync(dq_f32, 0, static_cast<size_t>(nq * 2) * sizeof(float), stream);
    }

    const int32_t rc = dispatch_wmma_complex(q->dtype, [&](auto ztag) -> int32_t {
        using Z = decltype(ztag);
        const int64_t total_rows = BH * S;
        const int warps_per_blk = 4;
        const unsigned int d_blocks = static_cast<unsigned int>((total_rows + warps_per_blk - 1) / warps_per_blk);
        complex_attn_abs_bwd_pre_D_kernel<Z><<<d_blocks, warps_per_blk * 32, 0, stream>>>(
            reinterpret_cast<const Z*>(out->data), reinterpret_cast<const Z*>(grad_out->data),
            D_buf, total_rows, D);
        cudaError_t e2 = cudaGetLastError();
        if (e2 != cudaSuccess) return cplx::internal::fail_cuda(e2, "attn_abs_bwd_pre_D");

        const auto* qp = reinterpret_cast<const Z*>(q->data);
        const auto* kp = reinterpret_cast<const Z*>(k->data);
        const auto* vp = reinterpret_cast<const Z*>(v->data);
        const auto* lp = reinterpret_cast<const float*>(lse->data);
        const auto* dop = reinterpret_cast<const Z*>(grad_out->data);
        auto* gkp = grad_k ? reinterpret_cast<Z*>(grad_k->data) : nullptr;
        auto* gvp = grad_v ? reinterpret_cast<Z*>(grad_v->data) : nullptr;

        int32_t r_bwd = 0;
        if (mode == 2) r_bwd = dispatch_wmma_bwd_D<Z, 2>(D, qp, kp, vp, lp, D_buf, dop, dq_f32, gkp, gvp, BH, S, scale, is_causal, stream);
        else if (mode == 1) r_bwd = dispatch_wmma_bwd_D<Z, 1>(D, qp, kp, vp, lp, D_buf, dop, dq_f32, gkp, gvp, BH, S, scale, is_causal, stream);
        else r_bwd = dispatch_wmma_bwd_D<Z, 0>(D, qp, kp, vp, lp, D_buf, dop, dq_f32, gkp, gvp, BH, S, scale, is_causal, stream);
        if (r_bwd != 0) return r_bwd;

        if (grad_q != nullptr && !dq_is_cfloat) {
            copy_f32_pairs_to_cplx_kernel<Z><<<grid_for(nq), 256, 0, stream>>>(
                dq_f32, reinterpret_cast<Z*>(grad_q->data), nq);
            e2 = cudaGetLastError();
            if (e2 != cudaSuccess) return cplx::internal::fail_cuda(e2, "attn_abs_bwd_copy_dq");
        }
        return 0;
    });

    if (grad_q != nullptr && !dq_is_cfloat) cudaFreeAsync(dq_f32, stream);
    cudaFreeAsync(D_buf, stream);
    return rc;
}

CPLX_API int32_t cplx_cis(const cplx_tensor_desc_t* angles,
                          const cplx_tensor_desc_t* out_z,
                          int32_t cycles_mode,
                          int32_t fast_approx,
                          void* stream_ptr) {
    int64_t na = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(angles, "angles", na) ||
        !cplx::internal::validate_contiguous_tensor(out_z, "out_z", no)) return -1;
    if (!cplx::internal::same_shape(angles, out_z)) return cplx::internal::fail("angles and out_z shape mismatch");
    if (na == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex(out_z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        return dispatch_real(angles->dtype, [&](auto rtag) {
            using R = decltype(rtag);
            if (cycles_mode && fast_approx) {
                cis_kernel<R, Z, true, true><<<grid_for(na), 256, 0, stream>>>(
                    reinterpret_cast<const R*>(angles->data), reinterpret_cast<Z*>(out_z->data), na);
            } else if (cycles_mode) {
                cis_kernel<R, Z, true, false><<<grid_for(na), 256, 0, stream>>>(
                    reinterpret_cast<const R*>(angles->data), reinterpret_cast<Z*>(out_z->data), na);
            } else if (fast_approx) {
                cis_kernel<R, Z, false, true><<<grid_for(na), 256, 0, stream>>>(
                    reinterpret_cast<const R*>(angles->data), reinterpret_cast<Z*>(out_z->data), na);
            } else {
                cis_kernel<R, Z, false, false><<<grid_for(na), 256, 0, stream>>>(
                    reinterpret_cast<const R*>(angles->data), reinterpret_cast<Z*>(out_z->data), na);
            }
            const cudaError_t err = cudaGetLastError();
            return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "cis_kernel");
        });
    });
}

CPLX_API int32_t cplx_angular_spectrum_fwd(const cplx_tensor_desc_t* field_in,
                                           const cplx_tensor_desc_t* kx,
                                           const cplx_tensor_desc_t* ky,
                                           const cplx_tensor_desc_t* field_out,
                                           float k_wavenumber,
                                           float z_dist,
                                           int32_t conj_prop,
                                           int32_t fast_phase,
                                           void* stream_ptr) {
    int64_t n = 0, n_out = 0, nkx = 0, nky = 0;
    if (!cplx::internal::validate_contiguous_tensor(field_in, "field_in", n) ||
        !cplx::internal::validate_contiguous_tensor(field_out, "field_out", n_out) ||
        !cplx::internal::validate_contiguous_tensor(kx, "kx", nkx) ||
        !cplx::internal::validate_contiguous_tensor(ky, "ky", nky)) return -1;
    if (field_in->ndim < 2 || !cplx::internal::same_shape(field_in, field_out) ||
        field_in->dtype != field_out->dtype || kx->dtype != CPLX_DTYPE_F32 || ky->dtype != CPLX_DTYPE_F32) {
        return cplx::internal::fail("angular_spectrum input/output/wavenumber mismatch");
    }
    const int64_t Ny = field_in->shape[field_in->ndim - 2];
    const int64_t Nx = field_in->shape[field_in->ndim - 1];
    if (nky != Ny || nkx != Nx) return cplx::internal::fail("kx/ky must match last two dims [Ny, Nx]");
    if (n == 0) return 0;
    const float k_sq = k_wavenumber * k_wavenumber;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex(field_in->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (conj_prop && fast_phase) {
            angular_spectrum_fwd_kernel<Z, true, true><<<grid_for(n), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(field_in->data), reinterpret_cast<const float*>(kx->data),
                reinterpret_cast<const float*>(ky->data), reinterpret_cast<Z*>(field_out->data),
                n, Ny, Nx, k_sq, z_dist);
        } else if (conj_prop) {
            angular_spectrum_fwd_kernel<Z, true, false><<<grid_for(n), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(field_in->data), reinterpret_cast<const float*>(kx->data),
                reinterpret_cast<const float*>(ky->data), reinterpret_cast<Z*>(field_out->data),
                n, Ny, Nx, k_sq, z_dist);
        } else if (fast_phase) {
            angular_spectrum_fwd_kernel<Z, false, true><<<grid_for(n), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(field_in->data), reinterpret_cast<const float*>(kx->data),
                reinterpret_cast<const float*>(ky->data), reinterpret_cast<Z*>(field_out->data),
                n, Ny, Nx, k_sq, z_dist);
        } else {
            angular_spectrum_fwd_kernel<Z, false, false><<<grid_for(n), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(field_in->data), reinterpret_cast<const float*>(kx->data),
                reinterpret_cast<const float*>(ky->data), reinterpret_cast<Z*>(field_out->data),
                n, Ny, Nx, k_sq, z_dist);
        }
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "angular_spectrum_fwd");
    });
}

CPLX_API int32_t cplx_greens_3d_fwd(const cplx_tensor_desc_t* targets,
                                    const cplx_tensor_desc_t* sources,
                                    const cplx_tensor_desc_t* weights,
                                    const cplx_tensor_desc_t* out,
                                    float k_wavenumber,
                                    float eps,
                                    int32_t fast_phase,
                                    void* stream_ptr) {
    int64_t nt = 0, ns = 0, nw = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(targets, "targets", nt) ||
        !cplx::internal::validate_contiguous_tensor(sources, "sources", ns) ||
        !cplx::internal::validate_contiguous_tensor(weights, "weights", nw) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (targets->ndim != 2 || targets->shape[1] != 3 || sources->ndim != 2 || sources->shape[1] != 3 ||
        targets->dtype != CPLX_DTYPE_F32 || sources->dtype != CPLX_DTYPE_F32 ||
        nw != sources->shape[0] || no != targets->shape[0] || weights->dtype != out->dtype) {
        return cplx::internal::fail("greens_3d shape/dtype mismatch");
    }
    const int64_t M = targets->shape[0], N = sources->shape[0];
    if (M == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex(weights->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (fast_phase) {
            greens_3d_fwd_kernel<Z, true><<<grid_for(M, 128), 128, 0, stream>>>(
                reinterpret_cast<const float*>(targets->data), reinterpret_cast<const float*>(sources->data),
                reinterpret_cast<const Z*>(weights->data), reinterpret_cast<Z*>(out->data), M, N, k_wavenumber, eps);
        } else {
            greens_3d_fwd_kernel<Z, false><<<grid_for(M, 128), 128, 0, stream>>>(
                reinterpret_cast<const float*>(targets->data), reinterpret_cast<const float*>(sources->data),
                reinterpret_cast<const Z*>(weights->data), reinterpret_cast<Z*>(out->data), M, N, k_wavenumber, eps);
        }
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "greens_3d_fwd");
    });
}

CPLX_API int32_t cplx_fhrr_bundle_norm(const cplx_tensor_desc_t* stack,
                                       const cplx_tensor_desc_t* out,
                                       float eps,
                                       void* stream_ptr) {
    int64_t ns = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(stack, "stack", ns) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (stack->ndim < 2 || out->ndim != stack->ndim - 1 || stack->dtype != out->dtype) {
        return cplx::internal::fail("stack [..., K, D] and out [..., D] shape/dtype mismatch");
    }
    const int64_t K = stack->shape[stack->ndim - 2], D = stack->shape[stack->ndim - 1];
    if (out->shape[out->ndim - 1] != D || (no * K != ns && ns != 0)) {
        return cplx::internal::fail("fhrr_bundle_norm dimension mismatch");
    }
    if (no == 0) return 0;
    const int64_t B = no / (D > 0 ? D : 1);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (stack->dtype == CPLX_DTYPE_CFLOAT && (D % 2 == 0) &&
        (reinterpret_cast<std::uintptr_t>(stack->data) % 16 == 0) &&
        (reinterpret_cast<std::uintptr_t>(out->data) % 16 == 0)) {
        const int64_t D2 = D / 2;
        fhrr_stack_reduce_cfloat_vec2_kernel<true><<<grid_for(B * D2), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(stack->data), reinterpret_cast<float4*>(out->data), B, K, D2, eps);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "fhrr_bundle_norm_vec2");
    }
    return dispatch_complex(stack->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        fhrr_stack_reduce_kernel<Z, true><<<grid_for(no), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(stack->data), reinterpret_cast<Z*>(out->data), B, K, D, eps);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "fhrr_bundle_norm");
    });
}

CPLX_API int32_t cplx_fhrr_multibind(const cplx_tensor_desc_t* stack,
                                     const cplx_tensor_desc_t* out,
                                     void* stream_ptr) {
    int64_t ns = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(stack, "stack", ns) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (stack->ndim < 2 || out->ndim != stack->ndim - 1 || stack->dtype != out->dtype) {
        return cplx::internal::fail("stack [..., K, D] and out [..., D] shape/dtype mismatch");
    }
    const int64_t K = stack->shape[stack->ndim - 2], D = stack->shape[stack->ndim - 1];
    if (out->shape[out->ndim - 1] != D || (no * K != ns && ns != 0)) {
        return cplx::internal::fail("fhrr_multibind dimension mismatch");
    }
    if (no == 0) return 0;
    const int64_t B = no / (D > 0 ? D : 1);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (stack->dtype == CPLX_DTYPE_CFLOAT && (D % 2 == 0) &&
        (reinterpret_cast<std::uintptr_t>(stack->data) % 16 == 0) &&
        (reinterpret_cast<std::uintptr_t>(out->data) % 16 == 0)) {
        const int64_t D2 = D / 2;
        fhrr_stack_reduce_cfloat_vec2_kernel<false><<<grid_for(B * D2), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(stack->data), reinterpret_cast<float4*>(out->data), B, K, D2, 0.0f);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "fhrr_multibind_vec2");
    }
    return dispatch_complex(stack->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        fhrr_stack_reduce_kernel<Z, false><<<grid_for(no), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(stack->data), reinterpret_cast<Z*>(out->data), B, K, D, 0.0f);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "fhrr_multibind");
    });
}

CPLX_API int32_t cplx_fhrr_power(const cplx_tensor_desc_t* z,
                                 const cplx_tensor_desc_t* alpha,
                                 const cplx_tensor_desc_t* out,
                                 void* stream_ptr) {
    int64_t nz = 0, na = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", nz) ||
        !cplx::internal::validate_contiguous_tensor(alpha, "alpha", na) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (!cplx::internal::same_shape(z, out) || z->dtype != out->dtype) {
        return cplx::internal::fail("z and out must match shape/dtype");
    }
    if (na != 1 && (z->ndim < 1 || na != z->shape[z->ndim - 1])) {
        return cplx::internal::fail("alpha must be [1] or match last dim of z");
    }
    if (nz == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        return dispatch_real(alpha->dtype, [&](auto rtag) {
            using R = decltype(rtag);
            fhrr_power_kernel<Z, R><<<grid_for(nz), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(z->data), reinterpret_cast<const R*>(alpha->data), na,
                reinterpret_cast<Z*>(out->data), nz);
            const cudaError_t err = cudaGetLastError();
            return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "fhrr_power");
        });
    });
}

CPLX_API int32_t cplx_row_norm(const cplx_tensor_desc_t* x,
                               const cplx_tensor_desc_t* out_norm,
                               float eps,
                               void* stream_ptr) {
    int64_t nx = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(x, "x", nx) ||
        !cplx::internal::validate_contiguous_tensor(out_norm, "out_norm", no)) return -1;
    if (x->ndim < 1 || out_norm->dtype != CPLX_DTYPE_F32) return cplx::internal::fail("invalid x or out_norm");
    const int64_t D = x->shape[x->ndim - 1];
    const int64_t M = (D > 0) ? (nx / D) : 0;
    if (no != M) return cplx::internal::fail("out_norm size must match M");
    if (M == 0 || D == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (cplx::internal::is_complex_dtype(x->dtype)) {
        return dispatch_complex(x->dtype, [&](auto ztag) {
            using Z = decltype(ztag);
            row_norm_kernel<Z, true, 256><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(x->data), reinterpret_cast<float*>(out_norm->data), M, D, eps);
            const cudaError_t err = cudaGetLastError();
            return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "row_norm");
        });
    }
    return dispatch_real(x->dtype, [&](auto rtag) {
        using R = decltype(rtag);
        row_norm_kernel<R, false, 256><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
            reinterpret_cast<const R*>(x->data), reinterpret_cast<float*>(out_norm->data), M, D, eps);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "row_norm");
    });
}

CPLX_API int32_t cplx_mobius_eval(const cplx_tensor_desc_t* a,
                                  const cplx_tensor_desc_t* b,
                                  const cplx_tensor_desc_t* c,
                                  const cplx_tensor_desc_t* d,
                                  const cplx_tensor_desc_t* z,
                                  const cplx_tensor_desc_t* out,
                                  void* stream_ptr) {
    int64_t na = 0, nb = 0, nc = 0, nd = 0, nz = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(a, "a", na) ||
        !cplx::internal::validate_contiguous_tensor(b, "b", nb) ||
        !cplx::internal::validate_contiguous_tensor(c, "c", nc) ||
        !cplx::internal::validate_contiguous_tensor(d, "d", nd) ||
        !cplx::internal::validate_contiguous_tensor(z, "z", nz) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    const bool scalar_params = (na == 1 && nb == 1 && nc == 1 && nd == 1);
    const bool exact_params = (na == nz && nb == nz && nc == nz && nd == nz);
    if ((!scalar_params && !exact_params) || !cplx::internal::same_shape(z, out) ||
        z->dtype != out->dtype || a->dtype != z->dtype || b->dtype != z->dtype || c->dtype != z->dtype || d->dtype != z->dtype) {
        return cplx::internal::fail("mobius_eval shape/dtype mismatch");
    }
    if (nz == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        mobius_eval_kernel<Z><<<grid_for(nz), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(a->data), reinterpret_cast<const Z*>(b->data),
            reinterpret_cast<const Z*>(c->data), reinterpret_cast<const Z*>(d->data),
            reinterpret_cast<const Z*>(z->data), reinterpret_cast<Z*>(out->data), nz, scalar_params && (nz != 1));
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "mobius_eval");
    });
}

CPLX_API int32_t cplx_poincare_add(const cplx_tensor_desc_t* u,
                                   const cplx_tensor_desc_t* v,
                                   const cplx_tensor_desc_t* out,
                                   float curvature,
                                   void* stream_ptr) {
    int64_t nu = 0, nv = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(u, "u", nu) ||
        !cplx::internal::validate_contiguous_tensor(v, "v", nv) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (!cplx::internal::same_shape(u, v) || !cplx::internal::same_shape(u, out) ||
        u->dtype != v->dtype || u->dtype != out->dtype || curvature <= 0.0f) {
        return cplx::internal::fail("poincare_add requires matching complex tensors and curvature > 0");
    }
    if (nu == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex(u->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        poincare_add_kernel<Z><<<grid_for(nu), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(u->data), reinterpret_cast<const Z*>(v->data),
            reinterpret_cast<Z*>(out->data), nu, curvature);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "poincare_add");
    });
}

CPLX_API int32_t cplx_poincare_dist_matrix(const cplx_tensor_desc_t* u,
                                           const cplx_tensor_desc_t* v,
                                           const cplx_tensor_desc_t* out_dist,
                                           float curvature,
                                           void* stream_ptr) {
    int64_t N = 0, M = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(u, "u", N) ||
        !cplx::internal::validate_contiguous_tensor(v, "v", M) ||
        !cplx::internal::validate_contiguous_tensor(out_dist, "out_dist", no)) return -1;
    if (u->ndim != 1 || v->ndim != 1 || out_dist->ndim != 2 ||
        out_dist->shape[0] != N || out_dist->shape[1] != M ||
        u->dtype != v->dtype || out_dist->dtype != CPLX_DTYPE_F32 || curvature <= 0.0f) {
        return cplx::internal::fail("poincare_dist_matrix shape/dtype mismatch");
    }
    if (no == 0) return 0;
    const dim3 threads(16, 16);
    const dim3 grid(static_cast<unsigned int>((M + 15) / 16), static_cast<unsigned int>((N + 15) / 16));
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex(u->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        pairwise_complex_dist_matrix_kernel<Z, true><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const Z*>(u->data), reinterpret_cast<const Z*>(v->data),
            reinterpret_cast<float*>(out_dist->data), N, M, curvature);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "poincare_dist_matrix");
    });
}

CPLX_API int32_t cplx_fubini_study_cp1_matrix(const cplx_tensor_desc_t* z1,
                                              const cplx_tensor_desc_t* z2,
                                              const cplx_tensor_desc_t* out_dist,
                                              void* stream_ptr) {
    int64_t N = 0, M = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(z1, "z1", N) ||
        !cplx::internal::validate_contiguous_tensor(z2, "z2", M) ||
        !cplx::internal::validate_contiguous_tensor(out_dist, "out_dist", no)) return -1;
    if (z1->ndim != 1 || z2->ndim != 1 || out_dist->ndim != 2 ||
        out_dist->shape[0] != N || out_dist->shape[1] != M ||
        z1->dtype != z2->dtype || out_dist->dtype != CPLX_DTYPE_F32) {
        return cplx::internal::fail("fubini_study_cp1_matrix shape/dtype mismatch");
    }
    if (no == 0) return 0;
    const dim3 threads(16, 16);
    const dim3 grid(static_cast<unsigned int>((M + 15) / 16), static_cast<unsigned int>((N + 15) / 16));
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex(z1->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        pairwise_complex_dist_matrix_kernel<Z, false><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const Z*>(z1->data), reinterpret_cast<const Z*>(z2->data),
            reinterpret_cast<float*>(out_dist->data), N, M, 1.0f);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "fubini_study_cp1_matrix");
    });
}

CPLX_API int32_t cplx_quat_mul(const cplx_tensor_desc_t* q1,
                               const cplx_tensor_desc_t* q2,
                               const cplx_tensor_desc_t* out,
                               void* stream_ptr) {
    int64_t n1 = 0, n2 = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(q1, "q1", n1) ||
        !cplx::internal::validate_contiguous_tensor(q2, "q2", n2) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (q1->ndim < 1 || q1->shape[q1->ndim - 1] != 4 || !cplx::internal::same_shape(q1, q2) ||
        !cplx::internal::same_shape(q1, out) || q1->dtype != q2->dtype || q1->dtype != out->dtype) {
        return cplx::internal::fail("quat_mul requires matching [..., 4] f32/f64 tensors");
    }
    const int64_t nq = n1 / 4;
    if (nq == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_f32_or_f64(q1->dtype, [&](auto rtag) {
        using R = decltype(rtag);
        quat_mul_kernel<R><<<grid_for(nq), 256, 0, stream>>>(
            reinterpret_cast<const R*>(q1->data), reinterpret_cast<const R*>(q2->data),
            reinterpret_cast<R*>(out->data), nq);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "quat_mul");
    });
}

CPLX_API int32_t cplx_quat_rotate(const cplx_tensor_desc_t* q,
                                  const cplx_tensor_desc_t* vec,
                                  const cplx_tensor_desc_t* out,
                                  void* stream_ptr) {
    int64_t nq = 0, nv = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(q, "q", nq) ||
        !cplx::internal::validate_contiguous_tensor(vec, "vec", nv) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (q->ndim < 1 || q->ndim != vec->ndim || q->shape[q->ndim - 1] != 4 ||
        vec->shape[vec->ndim - 1] != 3 || !cplx::internal::same_shape(vec, out) ||
        q->dtype != vec->dtype || q->dtype != out->dtype || nq / 4 != nv / 3) {
        return cplx::internal::fail("quat_rotate shape/dtype mismatch ([...,4], [...,3])");
    }
    const int64_t n = nv / 3;
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_f32_or_f64(q->dtype, [&](auto rtag) {
        using R = decltype(rtag);
        quat_rotate_kernel<R><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const R*>(q->data), reinterpret_cast<const R*>(vec->data),
            reinterpret_cast<R*>(out->data), n);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "quat_rotate");
    });
}

CPLX_API int32_t cplx_quat_slerp(const cplx_tensor_desc_t* q0,
                                 const cplx_tensor_desc_t* q1,
                                 const cplx_tensor_desc_t* t,
                                 const cplx_tensor_desc_t* out,
                                 void* stream_ptr) {
    int64_t n0 = 0, n1 = 0, nt = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(q0, "q0", n0) ||
        !cplx::internal::validate_contiguous_tensor(q1, "q1", n1) ||
        !cplx::internal::validate_contiguous_tensor(t, "t", nt) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (q0->ndim < 1 || q0->shape[q0->ndim - 1] != 4 || !cplx::internal::same_shape(q0, q1) ||
        !cplx::internal::same_shape(q0, out) || q0->dtype != q1->dtype || q0->dtype != out->dtype || t->dtype != q0->dtype) {
        return cplx::internal::fail("quat_slerp shape/dtype mismatch");
    }
    const int64_t nq = n0 / 4;
    if (nt != 1 && nt != nq) return cplx::internal::fail("t must be scalar [1] or match batch count");
    if (nq == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_f32_or_f64(q0->dtype, [&](auto rtag) {
        using R = decltype(rtag);
        quat_slerp_kernel<R><<<grid_for(nq), 256, 0, stream>>>(
            reinterpret_cast<const R*>(q0->data), reinterpret_cast<const R*>(q1->data),
            reinterpret_cast<const R*>(t->data), nt, reinterpret_cast<R*>(out->data), nq);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "quat_slerp");
    });
}

CPLX_API int32_t cplx_split_mul(const cplx_tensor_desc_t* a,
                                const cplx_tensor_desc_t* b,
                                const cplx_tensor_desc_t* out,
                                void* stream_ptr) {
    int64_t na = 0, nb = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(a, "a", na) ||
        !cplx::internal::validate_contiguous_tensor(b, "b", nb) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (a->ndim < 1 || a->shape[a->ndim - 1] != 2 || !cplx::internal::same_shape(a, b) ||
        !cplx::internal::same_shape(a, out) || a->dtype != b->dtype || a->dtype != out->dtype) {
        return cplx::internal::fail("split_mul requires matching [..., 2] f32/f64");
    }
    const int64_t n = na / 2;
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_f32_or_f64(a->dtype, [&](auto rtag) {
        using R = decltype(rtag);
        split_mul_kernel<R><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const R*>(a->data), reinterpret_cast<const R*>(b->data),
            reinterpret_cast<R*>(out->data), n);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "split_mul");
    });
}

CPLX_API int32_t cplx_split_exp(const cplx_tensor_desc_t* z,
                                const cplx_tensor_desc_t* out,
                                void* stream_ptr) {
    int64_t nz = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", nz) ||
        !cplx::internal::validate_contiguous_tensor(out, "out", no)) return -1;
    if (z->ndim < 1 || z->shape[z->ndim - 1] != 2 || !cplx::internal::same_shape(z, out) || z->dtype != out->dtype) {
        return cplx::internal::fail("split_exp requires matching [..., 2] f32/f64");
    }
    const int64_t n = nz / 2;
    if (n == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_f32_or_f64(z->dtype, [&](auto rtag) {
        using R = decltype(rtag);
        split_exp_kernel<R><<<grid_for(n), 256, 0, stream>>>(
            reinterpret_cast<const R*>(z->data), reinterpret_cast<R*>(out->data), n);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "split_exp");
    });
}

CPLX_API int32_t cplx_dual_complex_exp(const cplx_tensor_desc_t* val,
                                       const cplx_tensor_desc_t* eps,
                                       const cplx_tensor_desc_t* out_val,
                                       const cplx_tensor_desc_t* out_eps,
                                       void* stream_ptr) {
    int64_t nv = 0, ne = 0, nov = 0, noe = 0;
    if (!cplx::internal::validate_contiguous_tensor(val, "val", nv) ||
        !cplx::internal::validate_contiguous_tensor(eps, "eps", ne) ||
        !cplx::internal::validate_contiguous_tensor(out_val, "out_val", nov) ||
        !cplx::internal::validate_contiguous_tensor(out_eps, "out_eps", noe)) return -1;
    if (!cplx::internal::same_shape(val, eps) || !cplx::internal::same_shape(val, out_val) ||
        !cplx::internal::same_shape(val, out_eps) ||
        val->dtype != eps->dtype || val->dtype != out_val->dtype || val->dtype != out_eps->dtype) {
        return cplx::internal::fail("dual_complex_exp requires matching complex tensors");
    }
    if (nv == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_complex(val->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        dual_complex_exp_kernel<Z><<<grid_for(nv), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(val->data), reinterpret_cast<const Z*>(eps->data),
            reinterpret_cast<Z*>(out_val->data), reinterpret_cast<Z*>(out_eps->data), nv);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "dual_complex_exp");
    });
}

}  // extern "C"
