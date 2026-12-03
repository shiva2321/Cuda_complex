#include "common.cuh"
#include <cplx/c_api.h>
#include <cplx/complex.hpp>
#include <cub/block/block_scan.cuh>
#include <cmath>
#include <algorithm>

namespace {

inline int grid_for(int64_t n, int threads = 256) noexcept {
    return static_cast<int>((n + threads - 1) / threads);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

template <int kNumWarps>
__device__ __forceinline__ float block_sum_f32(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum_f32(v);
    if (lane == 0) {
        smem[warp] = v;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < kNumWarps) ? smem[lane] : 0.0f;
        for (int offset = kNumWarps >> 1; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, offset);
        }
        if (lane == 0) {
            smem[0] = total;
        }
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

// =========================================================================
// Complex Whitening LayerNorm (2x2 covariance whitening)
// =========================================================================

template <typename Z, typename BetaZ, int kThreads = 256>
__global__ void complex_layernorm_fwd_kernel(const Z* __restrict__ x,
                                             const float* __restrict__ gamma, /* [D, 3] or nullptr */
                                             const BetaZ* __restrict__ beta,  /* [D] or nullptr */
                                             Z* __restrict__ out,
                                             cplx::cfloat* __restrict__ mean_out, /* [M] or nullptr */
                                             float* __restrict__ w_out,           /* [M, 3] or nullptr */
                                             int64_t M,
                                             int64_t D,
                                             float eps) {
    constexpr int kWarps = kThreads / 32;
    const int64_t row = blockIdx.x;
    if (row >= M) return;

    __shared__ float smem[kWarps];
    __shared__ float s_mu_r, s_mu_i, s_wrr, s_wii, s_wri;

    const Z* x_row = x + row * D;
    Z* out_row = out + row * D;

    // Fast path caches up to 4 elements per thread in registers (zero second global read for D <= 1024)
    float reg_r[4], reg_i[4];
    const bool use_reg_cache = (D <= 4 * kThreads);

    float sum_r = 0.0f;
    float sum_i = 0.0f;
    if (use_reg_cache) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t d = threadIdx.x + static_cast<int64_t>(k) * kThreads;
            if (d < D) {
                const auto v = cplx::internal::cplx_io<Z>::load(x_row + d);
                reg_r[k] = static_cast<float>(v.re);
                reg_i[k] = static_cast<float>(v.im);
                sum_r += reg_r[k];
                sum_i += reg_i[k];
            }
        }
    } else {
        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            const auto v = cplx::internal::cplx_io<Z>::load(x_row + d);
            sum_r += static_cast<float>(v.re);
            sum_i += static_cast<float>(v.im);
        }
    }

    const float tot_r = block_sum_f32<kWarps>(sum_r, smem);
    const float tot_i = block_sum_f32<kWarps>(sum_i, smem);
    const float inv_D = 1.0f / static_cast<float>(D);
    if (threadIdx.x == 0) {
        s_mu_r = tot_r * inv_D;
        s_mu_i = tot_i * inv_D;
    }
    __syncthreads();

    const float mu_r = s_mu_r;
    const float mu_i = s_mu_i;

    float sum_rr = 0.0f;
    float sum_ii = 0.0f;
    float sum_ri = 0.0f;
    if (use_reg_cache) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t d = threadIdx.x + static_cast<int64_t>(k) * kThreads;
            if (d < D) {
                const float cr = reg_r[k] - mu_r;
                const float ci = reg_i[k] - mu_i;
                reg_r[k] = cr;
                reg_i[k] = ci;
                sum_rr += cr * cr;
                sum_ii += ci * ci;
                sum_ri += cr * ci;
            }
        }
    } else {
        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            const auto v = cplx::internal::cplx_io<Z>::load(x_row + d);
            const float cr = static_cast<float>(v.re) - mu_r;
            const float ci = static_cast<float>(v.im) - mu_i;
            sum_rr += cr * cr;
            sum_ii += ci * ci;
            sum_ri += cr * ci;
        }
    }

    const float tot_rr = block_sum_f32<kWarps>(sum_rr, smem);
    const float tot_ii = block_sum_f32<kWarps>(sum_ii, smem);
    const float tot_ri = block_sum_f32<kWarps>(sum_ri, smem);

    if (threadIdx.x == 0) {
        const float vrr = tot_rr * inv_D + eps;
        const float vii = tot_ii * inv_D + eps;
        const float vri = tot_ri * inv_D;
        const float tr = vrr + vii;
        const float det = fmaxf(vrr * vii - vri * vri, 1e-30f);
        const float s = sqrtf(det);
        const float t = sqrtf(fmaxf(tr + 2.0f * s, 1e-30f));
        const float inv_st = 1.0f / (s * t);
        const float wrr = (vii + s) * inv_st;
        const float wii = (vrr + s) * inv_st;
        const float wri = -vri * inv_st;
        s_wrr = wrr;
        s_wii = wii;
        s_wri = wri;
        if (mean_out != nullptr) {
            mean_out[row] = cplx::cfloat(mu_r, mu_i);
        }
        if (w_out != nullptr) {
            w_out[row * 3 + 0] = wrr;
            w_out[row * 3 + 1] = wii;
            w_out[row * 3 + 2] = wri;
        }
    }
    __syncthreads();

    const float wrr = s_wrr;
    const float wii = s_wii;
    const float wri = s_wri;

    auto apply_and_store = [&](int64_t d, float cr, float ci) {
        const float nr = wrr * cr + wri * ci;
        const float ni = wri * cr + wii * ci;
        float yr = nr;
        float yi = ni;
        if (gamma != nullptr) {
            const float grr = gamma[d * 3 + 0];
            const float gii = gamma[d * 3 + 1];
            const float gri = gamma[d * 3 + 2];
            yr = grr * nr + gri * ni;
            yi = gri * nr + gii * ni;
        }
        if (beta != nullptr) {
            const auto b = cplx::internal::cplx_io<BetaZ>::load(beta + d);
            yr += static_cast<float>(b.re);
            yi += static_cast<float>(b.im);
        }
        cplx::internal::cplx_io<Z>::store(out_row + d, cplx::cfloat(yr, yi));
    };

    if (use_reg_cache) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t d = threadIdx.x + static_cast<int64_t>(k) * kThreads;
            if (d < D) {
                apply_and_store(d, reg_r[k], reg_i[k]);
            }
        }
    } else {
        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            const auto v = cplx::internal::cplx_io<Z>::load(x_row + d);
            apply_and_store(d, static_cast<float>(v.re) - mu_r, static_cast<float>(v.im) - mu_i);
        }
    }
}

template <typename Z, int kThreads = 256>
__global__ void complex_layernorm_bwd_dx_kernel(const Z* __restrict__ grad_out,
                                                const Z* __restrict__ x,
                                                const cplx::cfloat* __restrict__ mean,
                                                const float* __restrict__ w,
                                                const float* __restrict__ gamma, /* nullable [D, 3] */
                                                Z* __restrict__ grad_x,
                                                int64_t M,
                                                int64_t D) {
    constexpr int kWarps = kThreads / 32;
    const int64_t row = blockIdx.x;
    if (row >= M) return;

    __shared__ float smem[kWarps];
    __shared__ float s_ubar_r, s_ubar_i, s_gv11, s_gv22, s_gv12;

    const cplx::cfloat mu = mean[row];
    const float wrr = w[row * 3 + 0];
    const float wii = w[row * 3 + 1];
    const float wri = w[row * 3 + 2];

    const Z* x_row = x + row * D;
    const Z* go_row = grad_out + row * D;
    Z* gx_row = grad_x + row * D;

    float reg_cr[4], reg_ci[4], reg_ur[4], reg_ui[4];
    const bool use_reg_cache = (D <= 4 * kThreads);

    float sum_ur = 0.0f, sum_ui = 0.0f;
    float sum_sw11 = 0.0f, sum_sw22 = 0.0f, sum_sw12 = 0.0f;

    auto accum_elem = [&](float xr, float xi, float gr, float gi, int64_t d, float& cr, float& ci, float& ur, float& ui) {
        cr = xr - mu.re;
        ci = xi - mu.im;
        if (gamma != nullptr) {
            const float grr = gamma[d * 3 + 0];
            const float gii = gamma[d * 3 + 1];
            const float gri = gamma[d * 3 + 2];
            ur = grr * gr + gri * gi;
            ui = gri * gr + gii * gi;
        } else {
            ur = gr;
            ui = gi;
        }
        sum_ur += ur;
        sum_ui += ui;
        sum_sw11 += ur * cr;
        sum_sw22 += ui * ci;
        sum_sw12 += 0.5f * (ur * ci + ui * cr);
    };

    if (use_reg_cache) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t d = threadIdx.x + static_cast<int64_t>(k) * kThreads;
            if (d < D) {
                const auto xv = cplx::internal::cplx_io<Z>::load(x_row + d);
                const auto gv = cplx::internal::cplx_io<Z>::load(go_row + d);
                accum_elem(static_cast<float>(xv.re), static_cast<float>(xv.im),
                           static_cast<float>(gv.re), static_cast<float>(gv.im),
                           d, reg_cr[k], reg_ci[k], reg_ur[k], reg_ui[k]);
            }
        }
    } else {
        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            const auto xv = cplx::internal::cplx_io<Z>::load(x_row + d);
            const auto gv = cplx::internal::cplx_io<Z>::load(go_row + d);
            float cr, ci, ur, ui;
            accum_elem(static_cast<float>(xv.re), static_cast<float>(xv.im),
                       static_cast<float>(gv.re), static_cast<float>(gv.im),
                       d, cr, ci, ur, ui);
        }
    }

    const float tot_ur = block_sum_f32<kWarps>(sum_ur, smem);
    const float tot_ui = block_sum_f32<kWarps>(sum_ui, smem);
    const float sw11 = block_sum_f32<kWarps>(sum_sw11, smem);
    const float sw22 = block_sum_f32<kWarps>(sum_sw22, smem);
    const float sw12 = block_sum_f32<kWarps>(sum_sw12, smem);

    const float inv_D = 1.0f / static_cast<float>(D);
    if (threadIdx.x == 0) {
        s_ubar_r = tot_ur * inv_D;
        s_ubar_i = tot_ui * inv_D;

        // M = -W * S_W * W
        const float t11 = wrr * sw11 + wri * sw12;
        const float t12 = wrr * sw12 + wri * sw22;
        const float t21 = wri * sw11 + wii * sw12;
        const float t22 = wri * sw12 + wii * sw22;
        const float m11 = -(t11 * wrr + t12 * wri);
        const float m22 = -(t21 * wri + t22 * wii);
        const float m12 = -0.5f * ((t11 * wri + t12 * wii) + (t21 * wrr + t22 * wri));

        // A = W^{-1}
        const float detW = fmaxf(wrr * wii - wri * wri, 1e-30f);
        const float inv_detW = 1.0f / detW;
        const float a11 = wii * inv_detW;
        const float a22 = wrr * inv_detW;
        const float a12 = -wri * inv_detW;

        // Solve A G_V + G_V A = M cleanly in closed form
        const float sigma = a11 + a22;
        const float delta = fmaxf(a11 * a22 - a12 * a12, 1e-30f);
        const float gv12 = (2.0f * a11 * a22 * m12 - a12 * (a22 * m11 + a11 * m22)) / (2.0f * sigma * delta);
        const float gv11 = (m11 - 2.0f * a12 * gv12) / (2.0f * a11);
        const float gv22 = (m22 - 2.0f * a12 * gv12) / (2.0f * a22);

        s_gv11 = gv11;
        s_gv22 = gv22;
        s_gv12 = gv12;
    }
    __syncthreads();

    const float ubar_r = s_ubar_r;
    const float ubar_i = s_ubar_i;
    const float gv11 = s_gv11;
    const float gv22 = s_gv22;
    const float gv12 = s_gv12;
    const float two_inv_D = 2.0f * inv_D;

    auto store_dx = [&](int64_t d, float cr, float ci, float ur, float ui) {
        const float dur = ur - ubar_r;
        const float dui = ui - ubar_i;
        const float dx_r = wrr * dur + wri * dui + two_inv_D * (gv11 * cr + gv12 * ci);
        const float dx_i = wri * dur + wii * dui + two_inv_D * (gv12 * cr + gv22 * ci);
        cplx::internal::cplx_io<Z>::store(gx_row + d, cplx::cfloat(dx_r, dx_i));
    };

    if (use_reg_cache) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t d = threadIdx.x + static_cast<int64_t>(k) * kThreads;
            if (d < D) {
                store_dx(d, reg_cr[k], reg_ci[k], reg_ur[k], reg_ui[k]);
            }
        }
    } else {
        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            const auto xv = cplx::internal::cplx_io<Z>::load(x_row + d);
            const auto gv = cplx::internal::cplx_io<Z>::load(go_row + d);
            const float cr = static_cast<float>(xv.re) - mu.re;
            const float ci = static_cast<float>(xv.im) - mu.im;
            float ur = static_cast<float>(gv.re);
            float ui = static_cast<float>(gv.im);
            if (gamma != nullptr) {
                const float grr = gamma[d * 3 + 0];
                const float gii = gamma[d * 3 + 1];
                const float gri = gamma[d * 3 + 2];
                const float tr = grr * ur + gri * ui;
                const float ti = gri * ur + gii * ui;
                ur = tr;
                ui = ti;
            }
            store_dx(d, cr, ci, ur, ui);
        }
    }
}

// 2D column-wise tiled reduction for grad_gamma [D, 3] and grad_beta [D] with minimal atomic traffic
template <typename Z>
__global__ void complex_layernorm_bwd_params_kernel(const Z* __restrict__ grad_out,
                                                    const Z* __restrict__ x,
                                                    const cplx::cfloat* __restrict__ mean,
                                                    const float* __restrict__ w,
                                                    float* __restrict__ grad_gamma_f32, /* nullable [D, 3] */
                                                    float* __restrict__ grad_beta_f32,  /* nullable [D, 2] */
                                                    int64_t M,
                                                    int64_t D,
                                                    int rows_per_block) {
    const int64_t d = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= D) return;

    const int64_t m_start = static_cast<int64_t>(blockIdx.y) * rows_per_block;
    const int64_t m_end = (m_start + rows_per_block < M) ? (m_start + rows_per_block) : M;

    float dgrr = 0.0f, dgii = 0.0f, dgri = 0.0f;
    float dbr = 0.0f, dbi = 0.0f;

    for (int64_t m = m_start; m < m_end; ++m) {
        const auto gv = cplx::internal::cplx_io<Z>::load(grad_out + m * D + d);
        const float gr = static_cast<float>(gv.re);
        const float gi = static_cast<float>(gv.im);
        if (grad_beta_f32 != nullptr) {
            dbr += gr;
            dbi += gi;
        }
        if (grad_gamma_f32 != nullptr) {
            const auto xv = cplx::internal::cplx_io<Z>::load(x + m * D + d);
            const cplx::cfloat mu = mean[m];
            const float cr = static_cast<float>(xv.re) - mu.re;
            const float ci = static_cast<float>(xv.im) - mu.im;
            const float wrr = w[m * 3 + 0];
            const float wii = w[m * 3 + 1];
            const float wri = w[m * 3 + 2];
            const float nr = wrr * cr + wri * ci;
            const float ni = wri * cr + wii * ci;
            dgrr += gr * nr;
            dgii += gi * ni;
            dgri += gr * ni + gi * nr;
        }
    }

    if (grad_gamma_f32 != nullptr) {
        atomicAdd(grad_gamma_f32 + d * 3 + 0, dgrr);
        atomicAdd(grad_gamma_f32 + d * 3 + 1, dgii);
        atomicAdd(grad_gamma_f32 + d * 3 + 2, dgri);
    }
    if (grad_beta_f32 != nullptr) {
        atomicAdd(grad_beta_f32 + d * 2 + 0, dbr);
        atomicAdd(grad_beta_f32 + d * 2 + 1, dbi);
    }
}

template <typename BetaZ>
__global__ void copy_cfloat_to_beta_kernel(const float* __restrict__ src_pairs,
                                           BetaZ* __restrict__ dst,
                                           int64_t D) {
    const int64_t d = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d < D) {
        cplx::internal::cplx_io<BetaZ>::store(
            dst + d, cplx::cfloat(src_pairs[d * 2 + 0], src_pairs[d * 2 + 1]));
    }
}

// =========================================================================
// Complex RMSNorm (real or complex gamma)
// =========================================================================

template <typename Z, typename GammaT, bool ComplexGamma, int kThreads = 256>
__global__ void complex_rmsnorm_fwd_kernel(const Z* __restrict__ x,
                                           const GammaT* __restrict__ gamma,
                                           Z* __restrict__ out,
                                           float* __restrict__ inv_rms_out,
                                           int64_t M,
                                           int64_t D,
                                           float eps) {
    constexpr int kWarps = kThreads / 32;
    const int64_t row = blockIdx.x;
    if (row >= M) return;

    __shared__ float smem[kWarps];
    __shared__ float s_inv;

    const Z* x_row = x + row * D;
    Z* out_row = out + row * D;

    float reg_r[4], reg_i[4];
    const bool use_reg_cache = (D <= 4 * kThreads);

    float sum_sq = 0.0f;
    if (use_reg_cache) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t d = threadIdx.x + static_cast<int64_t>(k) * kThreads;
            if (d < D) {
                const auto v = cplx::internal::cplx_io<Z>::load(x_row + d);
                reg_r[k] = static_cast<float>(v.re);
                reg_i[k] = static_cast<float>(v.im);
                sum_sq += reg_r[k] * reg_r[k] + reg_i[k] * reg_i[k];
            }
        }
    } else {
        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            const auto v = cplx::internal::cplx_io<Z>::load(x_row + d);
            const float xr = static_cast<float>(v.re);
            const float xi = static_cast<float>(v.im);
            sum_sq += xr * xr + xi * xi;
        }
    }

    const float tot_sq = block_sum_f32<kWarps>(sum_sq, smem);
    if (threadIdx.x == 0) {
        const float inv = rsqrtf(tot_sq / static_cast<float>(D) + eps);
        s_inv = inv;
        if (inv_rms_out != nullptr) {
            inv_rms_out[row] = inv;
        }
    }
    __syncthreads();
    const float inv = s_inv;

    auto store_rms = [&](int64_t d, float xr, float xi) {
        const float hr = xr * inv;
        const float hi = xi * inv;
        float yr = hr, yi = hi;
        if (gamma != nullptr) {
            if constexpr (ComplexGamma) {
                const auto gv = cplx::internal::cplx_io<GammaT>::load(gamma + d);
                const float gr = static_cast<float>(gv.re);
                const float gi = static_cast<float>(gv.im);
                yr = gr * hr - gi * hi;
                yi = gr * hi + gi * hr;
            } else {
                const float gr = cplx::internal::storage_io<GammaT>::load(gamma + d);
                yr = gr * hr;
                yi = gr * hi;
            }
        }
        cplx::internal::cplx_io<Z>::store(out_row + d, cplx::cfloat(yr, yi));
    };

    if (use_reg_cache) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t d = threadIdx.x + static_cast<int64_t>(k) * kThreads;
            if (d < D) store_rms(d, reg_r[k], reg_i[k]);
        }
    } else {
        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            const auto v = cplx::internal::cplx_io<Z>::load(x_row + d);
            store_rms(d, static_cast<float>(v.re), static_cast<float>(v.im));
        }
    }
}

template <typename Z, typename GammaT, bool ComplexGamma, int kThreads = 256>
__global__ void complex_rmsnorm_bwd_dx_kernel(const Z* __restrict__ grad_out,
                                              const Z* __restrict__ x,
                                              const float* __restrict__ inv_rms,
                                              const GammaT* __restrict__ gamma,
                                              Z* __restrict__ grad_x,
                                              int64_t M,
                                              int64_t D) {
    constexpr int kWarps = kThreads / 32;
    const int64_t row = blockIdx.x;
    if (row >= M) return;

    __shared__ float smem[kWarps];
    const float inv = inv_rms[row];
    const Z* x_row = x + row * D;
    const Z* go_row = grad_out + row * D;
    Z* gx_row = grad_x + row * D;

    float reg_hr[4], reg_hi[4], reg_ur[4], reg_ui[4];
    const bool use_reg_cache = (D <= 4 * kThreads);

    float sum_alpha = 0.0f;
    auto load_elem = [&](int64_t d, float& hr, float& hi, float& ur, float& ui) {
        const auto xv = cplx::internal::cplx_io<Z>::load(x_row + d);
        const auto gv = cplx::internal::cplx_io<Z>::load(go_row + d);
        hr = static_cast<float>(xv.re) * inv;
        hi = static_cast<float>(xv.im) * inv;
        const float gr = static_cast<float>(gv.re);
        const float gi = static_cast<float>(gv.im);
        if (gamma != nullptr) {
            if constexpr (ComplexGamma) {
                const auto gmv = cplx::internal::cplx_io<GammaT>::load(gamma + d);
                const float gmr = static_cast<float>(gmv.re);
                const float gmi = static_cast<float>(gmv.im);
                // u = conj(gamma) * g
                ur = gmr * gr + gmi * gi;
                ui = gmr * gi - gmi * gr;
            } else {
                const float gmr = cplx::internal::storage_io<GammaT>::load(gamma + d);
                ur = gmr * gr;
                ui = gmr * gi;
            }
        } else {
            ur = gr;
            ui = gi;
        }
        sum_alpha += ur * hr + ui * hi;
    };

    if (use_reg_cache) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t d = threadIdx.x + static_cast<int64_t>(k) * kThreads;
            if (d < D) load_elem(d, reg_hr[k], reg_hi[k], reg_ur[k], reg_ui[k]);
        }
    } else {
        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            float hr, hi, ur, ui;
            load_elem(d, hr, hi, ur, ui);
        }
    }

    const float mean_alpha = block_sum_f32<kWarps>(sum_alpha, smem) / static_cast<float>(D);

    if (use_reg_cache) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t d = threadIdx.x + static_cast<int64_t>(k) * kThreads;
            if (d < D) {
                const float dxr = inv * (reg_ur[k] - mean_alpha * reg_hr[k]);
                const float dxi = inv * (reg_ui[k] - mean_alpha * reg_hi[k]);
                cplx::internal::cplx_io<Z>::store(gx_row + d, cplx::cfloat(dxr, dxi));
            }
        }
    } else {
        for (int64_t d = threadIdx.x; d < D; d += kThreads) {
            float hr, hi, ur, ui;
            load_elem(d, hr, hi, ur, ui);
            const float dxr = inv * (ur - mean_alpha * hr);
            const float dxi = inv * (ui - mean_alpha * hi);
            cplx::internal::cplx_io<Z>::store(gx_row + d, cplx::cfloat(dxr, dxi));
        }
    }
}

// Warp-per-row Complex RMSNorm for small D <= 128 (8 rows per 256-thread block, zero smem/syncthreads)
template <typename Z, typename GammaT, bool ComplexGamma>
__global__ void complex_rmsnorm_fwd_warp_kernel(const Z* __restrict__ x,
                                                const GammaT* __restrict__ gamma,
                                                Z* __restrict__ out,
                                                float* __restrict__ inv_rms_out,
                                                int64_t M,
                                                int64_t D,
                                                float eps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + warp;
    if (row >= M) return;

    const Z* x_row = x + row * D;
    Z* out_row = out + row * D;

    float reg_r[4], reg_i[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int64_t d = lane + k * 32;
        if (d < D) {
            const auto v = cplx::internal::cplx_io<Z>::load(x_row + d);
            reg_r[k] = static_cast<float>(v.re);
            reg_i[k] = static_cast<float>(v.im);
            sum_sq += reg_r[k] * reg_r[k] + reg_i[k] * reg_i[k];
        }
    }

    const float tot_sq = warp_allreduce_sum_f32(sum_sq);
    const float inv = rsqrtf(tot_sq / static_cast<float>(D) + eps);
    if (lane == 0 && inv_rms_out != nullptr) {
        inv_rms_out[row] = inv;
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int64_t d = lane + k * 32;
        if (d < D) {
            const float hr = reg_r[k] * inv;
            const float hi = reg_i[k] * inv;
            float yr = hr, yi = hi;
            if (gamma != nullptr) {
                if constexpr (ComplexGamma) {
                    const auto gv = cplx::internal::cplx_io<GammaT>::load(gamma + d);
                    const float gr = static_cast<float>(gv.re);
                    const float gi = static_cast<float>(gv.im);
                    yr = gr * hr - gi * hi;
                    yi = gr * hi + gi * hr;
                } else {
                    const float gr = cplx::internal::storage_io<GammaT>::load(gamma + d);
                    yr = gr * hr;
                    yi = gr * hi;
                }
            }
            cplx::internal::cplx_io<Z>::store(out_row + d, cplx::cfloat(yr, yi));
        }
    }
}

template <typename Z, typename GammaT, bool ComplexGamma>
__global__ void complex_rmsnorm_bwd_dx_warp_kernel(const Z* __restrict__ grad_out,
                                                   const Z* __restrict__ x,
                                                   const float* __restrict__ inv_rms,
                                                   const GammaT* __restrict__ gamma,
                                                   Z* __restrict__ grad_x,
                                                   int64_t M,
                                                   int64_t D) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + warp;
    if (row >= M) return;

    const float inv = inv_rms[row];
    const Z* x_row = x + row * D;
    const Z* go_row = grad_out + row * D;
    Z* gx_row = grad_x + row * D;

    float reg_hr[4], reg_hi[4], reg_ur[4], reg_ui[4];
    float sum_alpha = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int64_t d = lane + k * 32;
        if (d < D) {
            const auto xv = cplx::internal::cplx_io<Z>::load(x_row + d);
            const auto gv = cplx::internal::cplx_io<Z>::load(go_row + d);
            const float hr = static_cast<float>(xv.re) * inv;
            const float hi = static_cast<float>(xv.im) * inv;
            const float gr = static_cast<float>(gv.re);
            const float gi = static_cast<float>(gv.im);
            float ur = gr, ui = gi;
            if (gamma != nullptr) {
                if constexpr (ComplexGamma) {
                    const auto gmv = cplx::internal::cplx_io<GammaT>::load(gamma + d);
                    const float gmr = static_cast<float>(gmv.re);
                    const float gmi = static_cast<float>(gmv.im);
                    ur = gmr * gr + gmi * gi;
                    ui = gmr * gi - gmi * gr;
                } else {
                    const float gmr = cplx::internal::storage_io<GammaT>::load(gamma + d);
                    ur = gmr * gr;
                    ui = gmr * gi;
                }
            }
            reg_hr[k] = hr; reg_hi[k] = hi;
            reg_ur[k] = ur; reg_ui[k] = ui;
            sum_alpha += ur * hr + ui * hi;
        }
    }

    const float mean_alpha = warp_allreduce_sum_f32(sum_alpha) / static_cast<float>(D);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int64_t d = lane + k * 32;
        if (d < D) {
            const float dxr = inv * (reg_ur[k] - mean_alpha * reg_hr[k]);
            const float dxi = inv * (reg_ui[k] - mean_alpha * reg_hi[k]);
            cplx::internal::cplx_io<Z>::store(gx_row + d, cplx::cfloat(dxr, dxi));
        }
    }
}

template <typename Z, bool ComplexGamma>
__global__ void complex_rmsnorm_bwd_gamma_kernel(const Z* __restrict__ grad_out,
                                                 const Z* __restrict__ x,
                                                 const float* __restrict__ inv_rms,
                                                 float* __restrict__ grad_gamma_f32,
                                                 int64_t M,
                                                 int64_t D,
                                                 int rows_per_block) {
    const int64_t d = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const int64_t m_start = static_cast<int64_t>(blockIdx.y) * rows_per_block;
    const int64_t m_end = (m_start + rows_per_block < M) ? (m_start + rows_per_block) : M;

    float acc_r = 0.0f, acc_i = 0.0f;
    for (int64_t m = m_start; m < m_end; ++m) {
        const float inv = inv_rms[m];
        const auto xv = cplx::internal::cplx_io<Z>::load(x + m * D + d);
        const auto gv = cplx::internal::cplx_io<Z>::load(grad_out + m * D + d);
        const float hr = static_cast<float>(xv.re) * inv;
        const float hi = static_cast<float>(xv.im) * inv;
        const float gr = static_cast<float>(gv.re);
        const float gi = static_cast<float>(gv.im);
        if constexpr (ComplexGamma) {
            // grad_gamma = g * conj(x_hat)
            acc_r += gr * hr + gi * hi;
            acc_i += gi * hr - gr * hi;
        } else {
            acc_r += gr * hr + gi * hi;
        }
    }
    if constexpr (ComplexGamma) {
        atomicAdd(grad_gamma_f32 + d * 2 + 0, acc_r);
        atomicAdd(grad_gamma_f32 + d * 2 + 1, acc_i);
    } else {
        atomicAdd(grad_gamma_f32 + d, acc_r);
    }
}

template <typename GammaT>
__global__ void copy_real_gamma_kernel(const float* __restrict__ src, GammaT* __restrict__ dst, int64_t D) {
    const int64_t d = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d < D) cplx::internal::storage_io<GammaT>::store(dst + d, src[d]);
}

// =========================================================================
// Parallel & Coalesced Complex Diagonal Recurrence Scan
// =========================================================================

struct AffinePair {
    float ar, ai, ur, ui;
};

struct AffineCompose {
    __device__ __forceinline__ AffinePair operator()(const AffinePair& left, const AffinePair& right) const {
        return AffinePair{
            right.ar * left.ar - right.ai * left.ai,
            right.ar * left.ai + right.ai * left.ar,
            (right.ar * left.ur - right.ai * left.ui) + right.ur,
            (right.ar * left.ui + right.ai * left.ur) + right.ui,
        };
    }
};

template <typename Z>
__global__ void diag_scan_fwd_t_outer_coalesced_kernel(const Z* __restrict__ a,
                                                         const Z* __restrict__ u,
                                                         const Z* __restrict__ h0_opt,
                                                         Z* __restrict__ out_h,
                                                         int64_t B,
                                                         int64_t T,
                                                         int64_t D) {
    const int64_t lane = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t BD = B * D;
    if (lane >= BD) return;

    const int64_t b = lane / D;
    const int64_t d = lane - b * D;
    const int64_t base = (b * T) * D + d;

    float hr = 0.0f, hi = 0.0f;
    if (h0_opt != nullptr) {
        const auto h0v = cplx::internal::cplx_io<Z>::load(h0_opt + lane);
        hr = static_cast<float>(h0v.re);
        hi = static_cast<float>(h0v.im);
    }

    for (int64_t t = 0; t < T; ++t) {
        const int64_t idx = base + t * D;
        const auto av = cplx::internal::cplx_io<Z>::load(a + idx);
        const auto uv = cplx::internal::cplx_io<Z>::load(u + idx);
        const float ar = static_cast<float>(av.re);
        const float ai = static_cast<float>(av.im);
        const float nr = (ar * hr - ai * hi) + static_cast<float>(uv.re);
        const float ni = (ar * hi + ai * hr) + static_cast<float>(uv.im);
        hr = nr;
        hi = ni;
        cplx::internal::cplx_io<Z>::store(out_h + idx, cplx::cfloat(hr, hi));
    }
}

template <typename Z>
__global__ void diag_scan_bwd_t_outer_coalesced_kernel(const Z* __restrict__ a,
                                                         const Z* __restrict__ h_fwd,
                                                         const Z* __restrict__ h0_opt,
                                                         const Z* __restrict__ grad_h,
                                                         Z* __restrict__ grad_a,
                                                         Z* __restrict__ grad_u,
                                                         Z* __restrict__ grad_h0_opt,
                                                         int64_t B,
                                                         int64_t T,
                                                         int64_t D) {
    const int64_t lane = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t BD = B * D;
    if (lane >= BD) return;

    const int64_t b = lane / D;
    const int64_t d = lane - b * D;
    const int64_t base = (b * T) * D + d;

    float dr = 0.0f, di = 0.0f;
    float next_ar = 0.0f, next_ai = 0.0f;

    for (int64_t t = T - 1; t >= 0; --t) {
        const int64_t idx = base + t * D;
        const auto ghv = cplx::internal::cplx_io<Z>::load(grad_h + idx);
        // delta_t = conj(a_{t+1}) * delta_{t+1} + gh_t
        const float cur_dr = (next_ar * dr + next_ai * di) + static_cast<float>(ghv.re);
        const float cur_di = (next_ar * di - next_ai * dr) + static_cast<float>(ghv.im);
        dr = cur_dr;
        di = cur_di;

        cplx::internal::cplx_io<Z>::store(grad_u + idx, cplx::cfloat(dr, di));

        float hprev_r = 0.0f, hprev_i = 0.0f;
        if (t > 0) {
            const auto hpv = cplx::internal::cplx_io<Z>::load(h_fwd + base + (t - 1) * D);
            hprev_r = static_cast<float>(hpv.re);
            hprev_i = static_cast<float>(hpv.im);
        } else if (h0_opt != nullptr) {
            const auto h0v = cplx::internal::cplx_io<Z>::load(h0_opt + lane);
            hprev_r = static_cast<float>(h0v.re);
            hprev_i = static_cast<float>(h0v.im);
        }
        // grad_a = delta_t * conj(h_{t-1})
        cplx::internal::cplx_io<Z>::store(
            grad_a + idx,
            cplx::cfloat(dr * hprev_r + di * hprev_i, di * hprev_r - dr * hprev_i));

        const auto av = cplx::internal::cplx_io<Z>::load(a + idx);
        next_ar = static_cast<float>(av.re);
        next_ai = static_cast<float>(av.im);
    }

    if (grad_h0_opt != nullptr) {
        cplx::internal::cplx_io<Z>::store(
            grad_h0_opt + lane,
            cplx::cfloat(next_ar * dr + next_ai * di, next_ar * di - next_ai * dr));
    }
}

struct alignas(32) ScanTileState {
    int32_t status;  // 0 = INVALID, 1 = AGGREGATE, 2 = PREFIX
    float ar, ai, ur, ui;
    float pad0, pad1, pad2;
};

template <typename Z, bool TInner, int kThreads = 256, int kItems = 4>
__global__ void diag_scan_fwd_decoupled_kernel(const Z* __restrict__ a,
                                               const Z* __restrict__ u,
                                               const Z* __restrict__ h0_opt,
                                               Z* __restrict__ out_h,
                                               ScanTileState* __restrict__ states,
                                               int32_t* __restrict__ tile_counters,
                                               int64_t B,
                                               int64_t T,
                                               int64_t D,
                                               int64_t num_tiles) {
    using BlockScan = cub::BlockScan<AffinePair, kThreads>;
    __shared__ typename BlockScan::TempStorage temp_storage;
    __shared__ int64_t s_tile_id;
    __shared__ AffinePair s_excl_prefix;

    const int64_t lane = blockIdx.y;
    if (lane >= B * D) return;
    if (threadIdx.x == 0) {
        s_tile_id = static_cast<int64_t>(atomicAdd(tile_counters + lane, 1));
    }
    __syncthreads();
    const int64_t tile_id = s_tile_id;
    if (tile_id >= num_tiles) return;

    const int64_t b = lane / D;
    const int64_t d = lane - b * D;
    const int64_t stride_t = TInner ? 1 : D;
    const int64_t base = TInner ? (lane * T) : ((b * T) * D + d);
    const int64_t t_tile = tile_id * (kThreads * kItems);
    const int64_t t_base = t_tile + static_cast<int64_t>(threadIdx.x) * kItems;

    AffinePair local[kItems];
    AffinePair thread_agg{1.0f, 0.0f, 0.0f, 0.0f};
    const AffineCompose op{};
    #pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int64_t t = t_base + i;
        AffinePair item{1.0f, 0.0f, 0.0f, 0.0f};
        if (t < T) {
            const int64_t idx = base + t * stride_t;
            const auto av = cplx::internal::cplx_io<Z>::load(a + idx);
            const auto uv = cplx::internal::cplx_io<Z>::load(u + idx);
            item = AffinePair{static_cast<float>(av.re), static_cast<float>(av.im),
                              static_cast<float>(uv.re), static_cast<float>(uv.im)};
        }
        thread_agg = (i == 0) ? item : op(thread_agg, item);
        local[i] = thread_agg;
    }

    AffinePair block_excl{};
    AffinePair block_agg{};
    BlockScan(temp_storage).ExclusiveScan(thread_agg, block_excl, AffinePair{1.0f, 0.0f, 0.0f, 0.0f}, op, block_agg);

    if (threadIdx.x == 0) {
        ScanTileState* lane_states = states + lane * num_tiles;
        if (tile_id == 0) {
            AffinePair init_p{1.0f, 0.0f, 0.0f, 0.0f};
            if (h0_opt != nullptr) {
                const auto h0v = cplx::internal::cplx_io<Z>::load(h0_opt + lane);
                init_p.ur = static_cast<float>(h0v.re);
                init_p.ui = static_cast<float>(h0v.im);
            }
            const AffinePair inc = op(init_p, block_agg);
            lane_states[0].ar = inc.ar;
            lane_states[0].ai = inc.ai;
            lane_states[0].ur = inc.ur;
            lane_states[0].ui = inc.ui;
            __threadfence();
            atomicExch(&lane_states[0].status, 2);
            s_excl_prefix = init_p;
        } else {
            lane_states[tile_id].ar = block_agg.ar;
            lane_states[tile_id].ai = block_agg.ai;
            lane_states[tile_id].ur = block_agg.ur;
            lane_states[tile_id].ui = block_agg.ui;
            __threadfence();
            atomicExch(&lane_states[tile_id].status, 1);

            // Decoupled look-back across preceding tiles
            AffinePair running{1.0f, 0.0f, 0.0f, 0.0f};
            int64_t look = tile_id - 1;
            while (look >= 0) {
                int32_t st = 0;
                do {
                    st = atomicAdd(&lane_states[look].status, 0);
                } while (st == 0);
                __threadfence();
                const AffinePair prev_val{
                    lane_states[look].ar, lane_states[look].ai,
                    lane_states[look].ur, lane_states[look].ui};
                running = op(prev_val, running);
                if (st == 2) break;
                --look;
            }
            const AffinePair inc = op(running, block_agg);
            lane_states[tile_id].ar = inc.ar;
            lane_states[tile_id].ai = inc.ai;
            lane_states[tile_id].ur = inc.ur;
            lane_states[tile_id].ui = inc.ui;
            __threadfence();
            atomicExch(&lane_states[tile_id].status, 2);
            s_excl_prefix = running;
        }
    }
    __syncthreads();

    const AffinePair thread_prefix = op(s_excl_prefix, block_excl);
    #pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int64_t t = t_base + i;
        if (t < T) {
            const AffinePair res = op(thread_prefix, local[i]);
            cplx::internal::cplx_io<Z>::store(out_h + base + t * stride_t, cplx::cfloat(res.ur, res.ui));
        }
    }
}

template <typename Z, bool TInner, int kThreads = 256, int kItems = 4>
__global__ void diag_scan_bwd_decoupled_kernel(const Z* __restrict__ a,
                                               const Z* __restrict__ h_fwd,
                                               const Z* __restrict__ h0_opt,
                                               const Z* __restrict__ grad_h,
                                               Z* __restrict__ grad_a,
                                               Z* __restrict__ grad_u,
                                               Z* __restrict__ grad_h0_opt,
                                               ScanTileState* __restrict__ states,
                                               int32_t* __restrict__ tile_counters,
                                               int64_t B,
                                               int64_t T,
                                               int64_t D,
                                               int64_t num_tiles) {
    using BlockScan = cub::BlockScan<AffinePair, kThreads>;
    __shared__ typename BlockScan::TempStorage temp_storage;
    __shared__ int64_t s_tile_id;
    __shared__ AffinePair s_excl_prefix;

    const int64_t lane = blockIdx.y;
    if (lane >= B * D) return;
    if (threadIdx.x == 0) {
        s_tile_id = static_cast<int64_t>(atomicAdd(tile_counters + lane, 1));
    }
    __syncthreads();
    const int64_t tile_id = s_tile_id;
    if (tile_id >= num_tiles) return;

    const int64_t b = lane / D;
    const int64_t d = lane - b * D;
    const int64_t stride_t = TInner ? 1 : D;
    const int64_t base = TInner ? (lane * T) : ((b * T) * D + d);
    const int64_t rev_tile = tile_id * (kThreads * kItems);
    const int64_t rev_base = rev_tile + static_cast<int64_t>(threadIdx.x) * kItems;

    AffinePair local[kItems];
    AffinePair thread_agg{1.0f, 0.0f, 0.0f, 0.0f};
    const AffineCompose op{};
    #pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int64_t rev_t = rev_base + i;
        AffinePair item{1.0f, 0.0f, 0.0f, 0.0f};
        if (rev_t < T) {
            const int64_t t = (T - 1) - rev_t;
            const auto ghv = cplx::internal::cplx_io<Z>::load(grad_h + base + t * stride_t);
            float ar = 0.0f, ai = 0.0f;
            if (t + 1 < T) {
                const auto anext = cplx::internal::cplx_io<Z>::load(a + base + (t + 1) * stride_t);
                ar = static_cast<float>(anext.re);
                ai = -static_cast<float>(anext.im);  // conj(a_{t+1})
            }
            item = AffinePair{ar, ai, static_cast<float>(ghv.re), static_cast<float>(ghv.im)};
        }
        thread_agg = (i == 0) ? item : op(thread_agg, item);
        local[i] = thread_agg;
    }

    AffinePair block_excl{};
    AffinePair block_agg{};
    BlockScan(temp_storage).ExclusiveScan(thread_agg, block_excl, AffinePair{1.0f, 0.0f, 0.0f, 0.0f}, op, block_agg);

    if (threadIdx.x == 0) {
        ScanTileState* lane_states = states + lane * num_tiles;
        if (tile_id == 0) {
            const AffinePair init_p{1.0f, 0.0f, 0.0f, 0.0f};
            const AffinePair inc = op(init_p, block_agg);
            lane_states[0].ar = inc.ar;
            lane_states[0].ai = inc.ai;
            lane_states[0].ur = inc.ur;
            lane_states[0].ui = inc.ui;
            __threadfence();
            atomicExch(&lane_states[0].status, 2);
            s_excl_prefix = init_p;
        } else {
            lane_states[tile_id].ar = block_agg.ar;
            lane_states[tile_id].ai = block_agg.ai;
            lane_states[tile_id].ur = block_agg.ur;
            lane_states[tile_id].ui = block_agg.ui;
            __threadfence();
            atomicExch(&lane_states[tile_id].status, 1);

            AffinePair running{1.0f, 0.0f, 0.0f, 0.0f};
            int64_t look = tile_id - 1;
            while (look >= 0) {
                int32_t st = 0;
                do {
                    st = atomicAdd(&lane_states[look].status, 0);
                } while (st == 0);
                __threadfence();
                const AffinePair prev_val{
                    lane_states[look].ar, lane_states[look].ai,
                    lane_states[look].ur, lane_states[look].ui};
                running = op(prev_val, running);
                if (st == 2) break;
                --look;
            }
            const AffinePair inc = op(running, block_agg);
            lane_states[tile_id].ar = inc.ar;
            lane_states[tile_id].ai = inc.ai;
            lane_states[tile_id].ur = inc.ur;
            lane_states[tile_id].ui = inc.ui;
            __threadfence();
            atomicExch(&lane_states[tile_id].status, 2);
            s_excl_prefix = running;
        }
    }
    __syncthreads();

    const AffinePair thread_prefix = op(s_excl_prefix, block_excl);
    #pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int64_t rev_t = rev_base + i;
        if (rev_t < T) {
            const int64_t t = (T - 1) - rev_t;
            const AffinePair res = op(thread_prefix, local[i]);
            const float gr = res.ur, gi = res.ui;
            const int64_t idx = base + t * stride_t;
            cplx::internal::cplx_io<Z>::store(grad_u + idx, cplx::cfloat(gr, gi));

            float hpr = 0.0f, hpi = 0.0f;
            if (t > 0) {
                const auto hpv = cplx::internal::cplx_io<Z>::load(h_fwd + base + (t - 1) * stride_t);
                hpr = static_cast<float>(hpv.re);
                hpi = static_cast<float>(hpv.im);
            } else if (h0_opt != nullptr) {
                const auto h0v = cplx::internal::cplx_io<Z>::load(h0_opt + lane);
                hpr = static_cast<float>(h0v.re);
                hpi = static_cast<float>(h0v.im);
            }
            // grad_a[t] = g[t] * conj(h[t-1])
            cplx::internal::cplx_io<Z>::store(
                grad_a + idx, cplx::cfloat(gr * hpr + gi * hpi, gi * hpr - gr * hpi));

            if (t == 0 && grad_h0_opt != nullptr) {
                const auto a0v = cplx::internal::cplx_io<Z>::load(a + base);
                const float a0r = static_cast<float>(a0v.re), a0i = static_cast<float>(a0v.im);
                // grad_h0 = conj(a[0]) * g[0]
                cplx::internal::cplx_io<Z>::store(
                    grad_h0_opt + lane, cplx::cfloat(a0r * gr + a0i * gi, a0r * gi - a0i * gr));
            }
        }
    }
}

// Block-parallel CUB scan for [B, D, T] (t_inner == 1) or small B*D [B, T, D] (t_inner == 0)
template <typename Z, bool TInner, int kThreads = 256>
__global__ void diag_scan_fwd_block_kernel(const Z* __restrict__ a,
                                           const Z* __restrict__ u,
                                           const Z* __restrict__ h0_opt,
                                           Z* __restrict__ out_h,
                                           int64_t B,
                                           int64_t T,
                                           int64_t D) {
    using BlockScan = cub::BlockScan<AffinePair, kThreads>;
    __shared__ typename BlockScan::TempStorage temp_storage;
    __shared__ float s_hr, s_hi;

    const int64_t lane = blockIdx.x;
    if (lane >= B * D) return;
    const int64_t b = lane / D;
    const int64_t d = lane - b * D;
    const int64_t stride_t = TInner ? 1 : D;
    const int64_t base = TInner ? (lane * T) : ((b * T) * D + d);

    if (threadIdx.x == 0) {
        if (h0_opt != nullptr) {
            const auto h0v = cplx::internal::cplx_io<Z>::load(h0_opt + lane);
            s_hr = static_cast<float>(h0v.re);
            s_hi = static_cast<float>(h0v.im);
        } else {
            s_hr = 0.0f;
            s_hi = 0.0f;
        }
    }
    __syncthreads();

    for (int64_t t0 = 0; t0 < T; t0 += kThreads) {
        const int64_t t = t0 + threadIdx.x;
        AffinePair item{1.0f, 0.0f, 0.0f, 0.0f};
        if (t < T) {
            const int64_t idx = base + t * stride_t;
            const auto av = cplx::internal::cplx_io<Z>::load(a + idx);
            const auto uv = cplx::internal::cplx_io<Z>::load(u + idx);
            item = AffinePair{static_cast<float>(av.re), static_cast<float>(av.im),
                              static_cast<float>(uv.re), static_cast<float>(uv.im)};
        }

        AffinePair scanned{};
        BlockScan(temp_storage).InclusiveScan(item, scanned, AffineCompose{});
        __syncthreads();

        const float prev_hr = s_hr;
        const float prev_hi = s_hi;
        if (t < T) {
            const float nr = (scanned.ar * prev_hr - scanned.ai * prev_hi) + scanned.ur;
            const float ni = (scanned.ar * prev_hi + scanned.ai * prev_hr) + scanned.ui;
            cplx::internal::cplx_io<Z>::store(out_h + base + t * stride_t, cplx::cfloat(nr, ni));
        }
        __syncthreads();
        if (threadIdx.x == kThreads - 1) {
            s_hr = (scanned.ar * prev_hr - scanned.ai * prev_hi) + scanned.ur;
            s_hi = (scanned.ar * prev_hi + scanned.ai * prev_hr) + scanned.ui;
        }
        __syncthreads();
    }
}

template <typename Z, bool TInner, int kThreads = 256>
__global__ void diag_scan_bwd_block_kernel(const Z* __restrict__ a,
                                           const Z* __restrict__ h_fwd,
                                           const Z* __restrict__ h0_opt,
                                           const Z* __restrict__ grad_h,
                                           Z* __restrict__ grad_a,
                                           Z* __restrict__ grad_u,
                                           Z* __restrict__ grad_h0_opt,
                                           int64_t B,
                                           int64_t T,
                                           int64_t D) {
    using BlockScan = cub::BlockScan<AffinePair, kThreads>;
    __shared__ typename BlockScan::TempStorage temp_storage;
    __shared__ float s_dr, s_di;

    const int64_t lane = blockIdx.x;
    if (lane >= B * D) return;
    const int64_t b = lane / D;
    const int64_t d = lane - b * D;
    const int64_t stride_t = TInner ? 1 : D;
    const int64_t base = TInner ? (lane * T) : ((b * T) * D + d);

    if (threadIdx.x == 0) {
        s_dr = 0.0f;
        s_di = 0.0f;
    }
    __syncthreads();

    for (int64_t rt0 = 0; rt0 < T; rt0 += kThreads) {
        const int64_t rt = rt0 + threadIdx.x;
        const int64_t t = T - 1 - rt;
        AffinePair item{1.0f, 0.0f, 0.0f, 0.0f};
        if (rt < T) {
            const auto ghv = cplx::internal::cplx_io<Z>::load(grad_h + base + t * stride_t);
            if (rt == 0) {
                item = AffinePair{0.0f, 0.0f, static_cast<float>(ghv.re), static_cast<float>(ghv.im)};
            } else {
                const auto av_next = cplx::internal::cplx_io<Z>::load(a + base + (t + 1) * stride_t);
                // conj(a_{t+1})
                item = AffinePair{static_cast<float>(av_next.re), -static_cast<float>(av_next.im),
                                  static_cast<float>(ghv.re), static_cast<float>(ghv.im)};
            }
        }

        AffinePair scanned{};
        BlockScan(temp_storage).InclusiveScan(item, scanned, AffineCompose{});
        __syncthreads();

        const float prev_dr = s_dr;
        const float prev_di = s_di;
        if (rt < T) {
            const float cur_dr = (scanned.ar * prev_dr - scanned.ai * prev_di) + scanned.ur;
            const float cur_di = (scanned.ar * prev_di + scanned.ai * prev_dr) + scanned.ui;
            const int64_t idx = base + t * stride_t;
            cplx::internal::cplx_io<Z>::store(grad_u + idx, cplx::cfloat(cur_dr, cur_di));

            float hprev_r = 0.0f, hprev_i = 0.0f;
            if (t > 0) {
                const auto hpv = cplx::internal::cplx_io<Z>::load(h_fwd + base + (t - 1) * stride_t);
                hprev_r = static_cast<float>(hpv.re);
                hprev_i = static_cast<float>(hpv.im);
            } else if (h0_opt != nullptr) {
                const auto h0v = cplx::internal::cplx_io<Z>::load(h0_opt + lane);
                hprev_r = static_cast<float>(h0v.re);
                hprev_i = static_cast<float>(h0v.im);
            }
            cplx::internal::cplx_io<Z>::store(
                grad_a + idx,
                cplx::cfloat(cur_dr * hprev_r + cur_di * hprev_i, cur_di * hprev_r - cur_dr * hprev_i));

            if (t == 0 && grad_h0_opt != nullptr) {
                const auto av0 = cplx::internal::cplx_io<Z>::load(a + idx);
                const float a0r = static_cast<float>(av0.re);
                const float a0i = static_cast<float>(av0.im);
                cplx::internal::cplx_io<Z>::store(
                    grad_h0_opt + lane,
                    cplx::cfloat(a0r * cur_dr + a0i * cur_di, a0r * cur_di - a0i * cur_dr));
            }
        }
        __syncthreads();
        if (threadIdx.x == kThreads - 1) {
            s_dr = (scanned.ar * prev_dr - scanned.ai * prev_di) + scanned.ur;
            s_di = (scanned.ar * prev_di + scanned.ai * prev_dr) + scanned.ui;
        }
        __syncthreads();
    }
}

template <typename Fn>
int32_t dispatch_norm_scan_dtype(int32_t dtype, Fn&& fn) noexcept {
    switch (dtype) {
        case CPLX_DTYPE_CHALF:   return fn(cplx::chalf{});
        case CPLX_DTYPE_CBF16:   return fn(cplx::cbf16{});
        case CPLX_DTYPE_CFLOAT:  return fn(cplx::cfloat{});
        case CPLX_DTYPE_CDOUBLE: return fn(cplx::cdouble{});
        default: return cplx::internal::fail("expected complex dtype (chalf/cbf16/cfloat/cdouble)");
    }
}

bool validate_norm_shape(const cplx_tensor_desc_t* x, int64_t& out_M, int64_t& out_D) noexcept {
    int64_t numel = 0;
    if (!cplx::internal::validate_contiguous_tensor(x, "x", numel)) return false;
    if (x->ndim < 1) {
        cplx::internal::set_error("norm input must have ndim >= 1");
        return false;
    }
    out_D = x->shape[x->ndim - 1];
    if (out_D <= 0) {
        out_M = 0;
        return true;
    }
    out_M = numel / out_D;
    return true;
}

bool parse_scan_dims(const cplx_tensor_desc_t* d,
                     int32_t layout_t_inner,
                     int64_t& out_B,
                     int64_t& out_T,
                     int64_t& out_D) noexcept {
    int64_t numel = 0;
    if (!cplx::internal::validate_contiguous_tensor(d, "scan_tensor", numel)) return false;
    if (d->ndim == 2) {
        out_B = 1;
        out_T = layout_t_inner ? d->shape[1] : d->shape[0];
        out_D = layout_t_inner ? d->shape[0] : d->shape[1];
        return true;
    }
    if (d->ndim >= 3) {
        if (layout_t_inner) {
            out_T = d->shape[d->ndim - 1];
            out_D = d->shape[d->ndim - 2];
            int64_t b = 1;
            for (int32_t i = 0; i < d->ndim - 2; ++i) b *= d->shape[i];
            out_B = b;
        } else {
            out_D = d->shape[d->ndim - 1];
            out_T = d->shape[d->ndim - 2];
            int64_t b = 1;
            for (int32_t i = 0; i < d->ndim - 2; ++i) b *= d->shape[i];
            out_B = b;
        }
        return true;
    }
    cplx::internal::set_error("scan tensors must have ndim >= 2");
    return false;
}

}  // namespace

extern "C" {

CPLX_API int32_t cplx_layernorm_fwd(const cplx_tensor_desc_t* x,
                                    const cplx_tensor_desc_t* gamma,
                                    const cplx_tensor_desc_t* beta,
                                    const cplx_tensor_desc_t* out,
                                    const cplx_tensor_desc_t* mean_out,
                                    const cplx_tensor_desc_t* w_out,
                                    float eps,
                                    void* stream_ptr) {
    int64_t M = 0, D = 0, n_out = 0;
    if (!validate_norm_shape(x, M, D) || !cplx::internal::validate_contiguous_tensor(out, "out", n_out)) {
        return -1;
    }
    if (!cplx::internal::same_shape(x, out) || x->dtype != out->dtype) {
        return cplx::internal::fail("x and out must match shape and dtype");
    }
    if (gamma != nullptr) {
        int64_t ng = 0;
        if (!cplx::internal::validate_contiguous_tensor(gamma, "gamma", ng) ||
            gamma->dtype != CPLX_DTYPE_F32 || ng != D * 3) {
            return cplx::internal::fail("gamma must be contiguous float32 with [D, 3] elements");
        }
    }
    if (beta != nullptr) {
        int64_t nb = 0;
        if (!cplx::internal::validate_contiguous_tensor(beta, "beta", nb) ||
            beta->dtype != x->dtype || nb != D) {
            return cplx::internal::fail("beta must be contiguous [D] complex matching x dtype");
        }
    }
    if (mean_out != nullptr) {
        int64_t nm = 0;
        if (!cplx::internal::validate_contiguous_tensor(mean_out, "mean_out", nm) ||
            mean_out->dtype != CPLX_DTYPE_CFLOAT || nm != M) {
            return cplx::internal::fail("mean_out must be contiguous [M] cfloat");
        }
    }
    if (w_out != nullptr) {
        int64_t nw = 0;
        if (!cplx::internal::validate_contiguous_tensor(w_out, "w_out", nw) ||
            w_out->dtype != CPLX_DTYPE_F32 || nw != M * 3) {
            return cplx::internal::fail("w_out must be contiguous [M, 3] float32");
        }
    }
    if (M == 0 || D == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_norm_scan_dtype(x->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        complex_layernorm_fwd_kernel<Z, Z, 256><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(x->data),
            gamma ? reinterpret_cast<const float*>(gamma->data) : nullptr,
            beta ? reinterpret_cast<const Z*>(beta->data) : nullptr,
            reinterpret_cast<Z*>(out->data),
            mean_out ? reinterpret_cast<cplx::cfloat*>(mean_out->data) : nullptr,
            w_out ? reinterpret_cast<float*>(w_out->data) : nullptr,
            M,
            D,
            eps);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "complex_layernorm_fwd_kernel");
    });
}

CPLX_API int32_t cplx_layernorm_bwd(const cplx_tensor_desc_t* grad_out,
                                    const cplx_tensor_desc_t* x,
                                    const cplx_tensor_desc_t* mean,
                                    const cplx_tensor_desc_t* w,
                                    const cplx_tensor_desc_t* gamma,
                                    const cplx_tensor_desc_t* grad_x,
                                    const cplx_tensor_desc_t* grad_gamma,
                                    const cplx_tensor_desc_t* grad_beta,
                                    void* stream_ptr) {
    int64_t M = 0, D = 0, n_go = 0, n_gx = 0, nm = 0, nw = 0;
    if (!validate_norm_shape(x, M, D) ||
        !cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", n_go) ||
        !cplx::internal::validate_contiguous_tensor(grad_x, "grad_x", n_gx) ||
        !cplx::internal::validate_contiguous_tensor(mean, "mean", nm) ||
        !cplx::internal::validate_contiguous_tensor(w, "w", nw)) {
        return -1;
    }
    if (!cplx::internal::same_shape(x, grad_out) || !cplx::internal::same_shape(x, grad_x) ||
        x->dtype != grad_out->dtype || x->dtype != grad_x->dtype) {
        return cplx::internal::fail("grad_out, x, grad_x must share shape and dtype");
    }
    if (mean->dtype != CPLX_DTYPE_CFLOAT || nm != M || w->dtype != CPLX_DTYPE_F32 || nw != M * 3) {
        return cplx::internal::fail("mean ([M] cfloat) or w ([M, 3] f32) mismatch");
    }
    if (gamma != nullptr) {
        int64_t ng = 0;
        if (!cplx::internal::validate_contiguous_tensor(gamma, "gamma", ng) ||
            gamma->dtype != CPLX_DTYPE_F32 || ng != D * 3) {
            return cplx::internal::fail("gamma must be [D, 3] float32");
        }
    }
    if (grad_gamma != nullptr) {
        int64_t ngg = 0;
        if (!cplx::internal::validate_contiguous_tensor(grad_gamma, "grad_gamma", ngg) ||
            grad_gamma->dtype != CPLX_DTYPE_F32 || ngg != D * 3) {
            return cplx::internal::fail("grad_gamma must be [D, 3] float32");
        }
    }
    if (grad_beta != nullptr) {
        int64_t ngb = 0;
        if (!cplx::internal::validate_contiguous_tensor(grad_beta, "grad_beta", ngb) ||
            grad_beta->dtype != x->dtype || ngb != D) {
            return cplx::internal::fail("grad_beta must match x complex dtype and [D]");
        }
    }
    if (M == 0 || D == 0) return 0;

    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    float* tmp_gb = nullptr;
    if (grad_gamma != nullptr) {
        cudaMemsetAsync(grad_gamma->data, 0, static_cast<size_t>(D * 3) * sizeof(float), stream);
    }
    if (grad_beta != nullptr) {
        if (grad_beta->dtype == CPLX_DTYPE_CFLOAT) {
            tmp_gb = reinterpret_cast<float*>(grad_beta->data);
        } else {
            const cudaError_t aerr = cudaMallocAsync(&tmp_gb, static_cast<size_t>(D * 2) * sizeof(float), stream);
            if (aerr != cudaSuccess) return cplx::internal::fail_cuda(aerr, "cudaMallocAsync grad_beta");
        }
        cudaMemsetAsync(tmp_gb, 0, static_cast<size_t>(D * 2) * sizeof(float), stream);
    }

    const int32_t rc = dispatch_norm_scan_dtype(x->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        complex_layernorm_bwd_dx_kernel<Z, 256><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grad_out->data),
            reinterpret_cast<const Z*>(x->data),
            reinterpret_cast<const cplx::cfloat*>(mean->data),
            reinterpret_cast<const float*>(w->data),
            gamma ? reinterpret_cast<const float*>(gamma->data) : nullptr,
            reinterpret_cast<Z*>(grad_x->data),
            M,
            D);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "complex_layernorm_bwd_dx_kernel");

        if (grad_gamma != nullptr || tmp_gb != nullptr) {
            const int rows_per_block = 256;
            const dim3 threads(64, 1);
            const dim3 blocks(
                static_cast<unsigned int>((D + threads.x - 1) / threads.x),
                static_cast<unsigned int>((M + rows_per_block - 1) / rows_per_block));
            complex_layernorm_bwd_params_kernel<Z><<<blocks, threads, 0, stream>>>(
                reinterpret_cast<const Z*>(grad_out->data),
                reinterpret_cast<const Z*>(x->data),
                reinterpret_cast<const cplx::cfloat*>(mean->data),
                reinterpret_cast<const float*>(w->data),
                grad_gamma ? reinterpret_cast<float*>(grad_gamma->data) : nullptr,
                tmp_gb,
                M,
                D,
                rows_per_block);
            err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "complex_layernorm_bwd_params_kernel");

            if (grad_beta != nullptr && grad_beta->dtype != CPLX_DTYPE_CFLOAT) {
                copy_cfloat_to_beta_kernel<Z><<<grid_for(D), 256, 0, stream>>>(
                    tmp_gb, reinterpret_cast<Z*>(grad_beta->data), D);
                err = cudaGetLastError();
                if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "copy_cfloat_to_beta_kernel");
            }
        }
        return 0;
    });

    if (tmp_gb != nullptr && grad_beta->dtype != CPLX_DTYPE_CFLOAT) {
        cudaFreeAsync(tmp_gb, stream);
    }
    return rc;
}

CPLX_API int32_t cplx_rmsnorm_fwd(const cplx_tensor_desc_t* x,
                                  const cplx_tensor_desc_t* gamma,
                                  const cplx_tensor_desc_t* out,
                                  const cplx_tensor_desc_t* inv_rms_out,
                                  float eps,
                                  void* stream_ptr) {
    int64_t M = 0, D = 0, n_out = 0;
    if (!validate_norm_shape(x, M, D) || !cplx::internal::validate_contiguous_tensor(out, "out", n_out)) {
        return -1;
    }
    if (!cplx::internal::same_shape(x, out) || x->dtype != out->dtype) {
        return cplx::internal::fail("x and out must match shape and dtype");
    }
    if (inv_rms_out != nullptr) {
        int64_t nr = 0;
        if (!cplx::internal::validate_contiguous_tensor(inv_rms_out, "inv_rms_out", nr) ||
            inv_rms_out->dtype != CPLX_DTYPE_F32 || nr != M) {
            return cplx::internal::fail("inv_rms_out must be contiguous [M] float32");
        }
    }
    if (gamma != nullptr) {
        int64_t ng = 0;
        if (!cplx::internal::validate_contiguous_tensor(gamma, "gamma", ng) || ng != D) {
            return cplx::internal::fail("gamma must be contiguous [D]");
        }
        if (gamma->dtype != CPLX_DTYPE_F32 && gamma->dtype != x->dtype) {
            return cplx::internal::fail("gamma must be float32 or complex matching x dtype");
        }
    }
    if (M == 0 || D == 0) return 0;
    cplx::internal::ScopedCudaDevice dev_guard(x->device_id);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_norm_scan_dtype(x->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (D <= 128) {
            const unsigned int blocks = static_cast<unsigned int>((M + 7) / 8);
            if (gamma == nullptr || gamma->dtype == CPLX_DTYPE_F32) {
                complex_rmsnorm_fwd_warp_kernel<Z, float, false><<<blocks, 256, 0, stream>>>(
                    reinterpret_cast<const Z*>(x->data),
                    gamma ? reinterpret_cast<const float*>(gamma->data) : nullptr,
                    reinterpret_cast<Z*>(out->data),
                    inv_rms_out ? reinterpret_cast<float*>(inv_rms_out->data) : nullptr,
                    M, D, eps);
            } else {
                complex_rmsnorm_fwd_warp_kernel<Z, Z, true><<<blocks, 256, 0, stream>>>(
                    reinterpret_cast<const Z*>(x->data),
                    reinterpret_cast<const Z*>(gamma->data),
                    reinterpret_cast<Z*>(out->data),
                    inv_rms_out ? reinterpret_cast<float*>(inv_rms_out->data) : nullptr,
                    M, D, eps);
            }
        } else if (gamma == nullptr || gamma->dtype == CPLX_DTYPE_F32) {
            complex_rmsnorm_fwd_kernel<Z, float, false, 256><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(x->data),
                gamma ? reinterpret_cast<const float*>(gamma->data) : nullptr,
                reinterpret_cast<Z*>(out->data),
                inv_rms_out ? reinterpret_cast<float*>(inv_rms_out->data) : nullptr,
                M, D, eps);
        } else {
            complex_rmsnorm_fwd_kernel<Z, Z, true, 256><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(x->data),
                reinterpret_cast<const Z*>(gamma->data),
                reinterpret_cast<Z*>(out->data),
                inv_rms_out ? reinterpret_cast<float*>(inv_rms_out->data) : nullptr,
                M, D, eps);
        }
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "complex_rmsnorm_fwd_kernel");
    });
}

CPLX_API int32_t cplx_rmsnorm_bwd(const cplx_tensor_desc_t* grad_out,
                                  const cplx_tensor_desc_t* x,
                                  const cplx_tensor_desc_t* inv_rms,
                                  const cplx_tensor_desc_t* gamma,
                                  const cplx_tensor_desc_t* grad_x,
                                  const cplx_tensor_desc_t* grad_gamma,
                                  void* stream_ptr) {
    int64_t M = 0, D = 0, n_go = 0, n_gx = 0, nr = 0;
    if (!validate_norm_shape(x, M, D) ||
        !cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", n_go) ||
        !cplx::internal::validate_contiguous_tensor(grad_x, "grad_x", n_gx) ||
        !cplx::internal::validate_contiguous_tensor(inv_rms, "inv_rms", nr)) {
        return -1;
    }
    if (!cplx::internal::same_shape(x, grad_out) || !cplx::internal::same_shape(x, grad_x) ||
        x->dtype != grad_out->dtype || x->dtype != grad_x->dtype ||
        inv_rms->dtype != CPLX_DTYPE_F32 || nr != M) {
        return cplx::internal::fail("shape or dtype mismatch in rmsnorm_bwd");
    }
    if (gamma != nullptr) {
        int64_t ng = 0;
        if (!cplx::internal::validate_contiguous_tensor(gamma, "gamma", ng) || ng != D ||
            (gamma->dtype != CPLX_DTYPE_F32 && gamma->dtype != x->dtype)) {
            return cplx::internal::fail("gamma must be [D] f32 or complex matching x");
        }
    }
    if (grad_gamma != nullptr) {
        if (!gamma) return cplx::internal::fail("grad_gamma provided without gamma");
        int64_t ngg = 0;
        if (!cplx::internal::validate_contiguous_tensor(grad_gamma, "grad_gamma", ngg) ||
            ngg != D || grad_gamma->dtype != gamma->dtype) {
            return cplx::internal::fail("grad_gamma must match gamma shape and dtype");
        }
    }
    if (M == 0 || D == 0) return 0;

    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool complex_gamma = (gamma != nullptr && gamma->dtype != CPLX_DTYPE_F32);
    float* tmp_gg = nullptr;
    if (grad_gamma != nullptr) {
        const size_t fcount = static_cast<size_t>(D) * (complex_gamma ? 2u : 1u);
        if ((complex_gamma && grad_gamma->dtype == CPLX_DTYPE_CFLOAT) ||
            (!complex_gamma && grad_gamma->dtype == CPLX_DTYPE_F32)) {
            tmp_gg = reinterpret_cast<float*>(grad_gamma->data);
        } else {
            const cudaError_t aerr = cudaMallocAsync(&tmp_gg, fcount * sizeof(float), stream);
            if (aerr != cudaSuccess) return cplx::internal::fail_cuda(aerr, "cudaMallocAsync grad_gamma");
        }
        cudaMemsetAsync(tmp_gg, 0, fcount * sizeof(float), stream);
    }

    cplx::internal::ScopedCudaDevice dev_guard(x->device_id);
    const int32_t rc = dispatch_norm_scan_dtype(x->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (D <= 128) {
            const unsigned int blocks = static_cast<unsigned int>((M + 7) / 8);
            if (!complex_gamma) {
                complex_rmsnorm_bwd_dx_warp_kernel<Z, float, false><<<blocks, 256, 0, stream>>>(
                    reinterpret_cast<const Z*>(grad_out->data),
                    reinterpret_cast<const Z*>(x->data),
                    reinterpret_cast<const float*>(inv_rms->data),
                    gamma ? reinterpret_cast<const float*>(gamma->data) : nullptr,
                    reinterpret_cast<Z*>(grad_x->data), M, D);
            } else {
                complex_rmsnorm_bwd_dx_warp_kernel<Z, Z, true><<<blocks, 256, 0, stream>>>(
                    reinterpret_cast<const Z*>(grad_out->data),
                    reinterpret_cast<const Z*>(x->data),
                    reinterpret_cast<const float*>(inv_rms->data),
                    reinterpret_cast<const Z*>(gamma->data),
                    reinterpret_cast<Z*>(grad_x->data), M, D);
            }
        } else if (!complex_gamma) {
            complex_rmsnorm_bwd_dx_kernel<Z, float, false, 256><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(grad_out->data),
                reinterpret_cast<const Z*>(x->data),
                reinterpret_cast<const float*>(inv_rms->data),
                gamma ? reinterpret_cast<const float*>(gamma->data) : nullptr,
                reinterpret_cast<Z*>(grad_x->data), M, D);
        } else {
            complex_rmsnorm_bwd_dx_kernel<Z, Z, true, 256><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(grad_out->data),
                reinterpret_cast<const Z*>(x->data),
                reinterpret_cast<const float*>(inv_rms->data),
                reinterpret_cast<const Z*>(gamma->data),
                reinterpret_cast<Z*>(grad_x->data), M, D);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "complex_rmsnorm_bwd_dx_kernel");

        if (tmp_gg != nullptr) {
            const int rows_per_block = 256;
            const dim3 threads(64, 1);
            const dim3 blocks(
                static_cast<unsigned int>((D + threads.x - 1) / threads.x),
                static_cast<unsigned int>((M + rows_per_block - 1) / rows_per_block));
            if (complex_gamma) {
                complex_rmsnorm_bwd_gamma_kernel<Z, true><<<blocks, threads, 0, stream>>>(
                    reinterpret_cast<const Z*>(grad_out->data),
                    reinterpret_cast<const Z*>(x->data),
                    reinterpret_cast<const float*>(inv_rms->data),
                    tmp_gg, M, D, rows_per_block);
                err = cudaGetLastError();
                if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "complex_rmsnorm_bwd_gamma_kernel");
                if (grad_gamma->dtype != CPLX_DTYPE_CFLOAT) {
                    copy_cfloat_to_beta_kernel<Z><<<grid_for(D), 256, 0, stream>>>(
                        tmp_gg, reinterpret_cast<Z*>(grad_gamma->data), D);
                }
            } else {
                complex_rmsnorm_bwd_gamma_kernel<Z, false><<<blocks, threads, 0, stream>>>(
                    reinterpret_cast<const Z*>(grad_out->data),
                    reinterpret_cast<const Z*>(x->data),
                    reinterpret_cast<const float*>(inv_rms->data),
                    tmp_gg, M, D, rows_per_block);
                err = cudaGetLastError();
                if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "complex_rmsnorm_bwd_gamma_kernel");
                if (grad_gamma->dtype != CPLX_DTYPE_F32) {
                    copy_real_gamma_kernel<float><<<grid_for(D), 256, 0, stream>>>(
                        tmp_gg, reinterpret_cast<float*>(grad_gamma->data), D);
                }
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "rmsnorm grad_gamma copy");
        }
        return 0;
    });

    if (tmp_gg != nullptr && tmp_gg != reinterpret_cast<float*>(grad_gamma->data)) {
        cudaFreeAsync(tmp_gg, stream);
    }
    return rc;
}

CPLX_API int32_t cplx_diag_scan_fwd(const cplx_tensor_desc_t* a,
                                    const cplx_tensor_desc_t* u,
                                    const cplx_tensor_desc_t* h0,
                                    const cplx_tensor_desc_t* out_h,
                                    int32_t layout_t_inner,
                                    void* stream_ptr) {
    int64_t B = 0, T = 0, D = 0, nu = 0, no = 0;
    if (!parse_scan_dims(a, layout_t_inner, B, T, D) ||
        !cplx::internal::validate_contiguous_tensor(u, "u", nu) ||
        !cplx::internal::validate_contiguous_tensor(out_h, "out_h", no)) {
        return -1;
    }
    if (!cplx::internal::same_shape(a, u) || !cplx::internal::same_shape(a, out_h) ||
        a->dtype != u->dtype || a->dtype != out_h->dtype) {
        return cplx::internal::fail("a, u, and out_h must match shape and dtype");
    }
    if (h0 != nullptr) {
        int64_t nh0 = 0;
        if (!cplx::internal::validate_contiguous_tensor(h0, "h0", nh0) ||
            h0->dtype != a->dtype || nh0 != B * D) {
            return cplx::internal::fail("h0 must be contiguous [..., D] with B*D elements matching dtype");
        }
    }
    if (B == 0 || T == 0 || D == 0) return 0;

    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int64_t BD = B * D;
    if (T >= 1024 && BD <= 512) {
        constexpr int kTileT = 1024;  // 256 threads * 4 items/thread
        const int64_t num_tiles = (T + kTileT - 1) / kTileT;
        ScanTileState* states = nullptr;
        int32_t* counters = nullptr;
        const size_t st_bytes = static_cast<size_t>(BD * num_tiles) * sizeof(ScanTileState);
        const size_t ct_bytes = static_cast<size_t>(BD) * sizeof(int32_t);
        if (cudaMallocAsync(&states, st_bytes, stream) == cudaSuccess) {
            if (cudaMallocAsync(&counters, ct_bytes, stream) == cudaSuccess) {
                cudaMemsetAsync(states, 0, st_bytes, stream);
                cudaMemsetAsync(counters, 0, ct_bytes, stream);
                const dim3 grd(static_cast<unsigned int>(num_tiles), static_cast<unsigned int>(BD));
                const int32_t rc = dispatch_norm_scan_dtype(a->dtype, [&](auto ztag) {
                    using Z = decltype(ztag);
                    if (layout_t_inner) {
                        diag_scan_fwd_decoupled_kernel<Z, true, 256, 4><<<grd, 256, 0, stream>>>(
                            reinterpret_cast<const Z*>(a->data), reinterpret_cast<const Z*>(u->data),
                            h0 ? reinterpret_cast<const Z*>(h0->data) : nullptr,
                            reinterpret_cast<Z*>(out_h->data), states, counters, B, T, D, num_tiles);
                    } else {
                        diag_scan_fwd_decoupled_kernel<Z, false, 256, 4><<<grd, 256, 0, stream>>>(
                            reinterpret_cast<const Z*>(a->data), reinterpret_cast<const Z*>(u->data),
                            h0 ? reinterpret_cast<const Z*>(h0->data) : nullptr,
                            reinterpret_cast<Z*>(out_h->data), states, counters, B, T, D, num_tiles);
                    }
                    const cudaError_t err = cudaGetLastError();
                    return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "diag_scan_fwd_decoupled");
                });
                cudaFreeAsync(counters, stream);
                cudaFreeAsync(states, stream);
                return rc;
            }
            cudaFreeAsync(states, stream);
        }
    }
    return dispatch_norm_scan_dtype(a->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (!layout_t_inner && BD >= 1024) {
            diag_scan_fwd_t_outer_coalesced_kernel<Z><<<grid_for(BD), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(a->data),
                reinterpret_cast<const Z*>(u->data),
                h0 ? reinterpret_cast<const Z*>(h0->data) : nullptr,
                reinterpret_cast<Z*>(out_h->data),
                B, T, D);
        } else if (layout_t_inner) {
            diag_scan_fwd_block_kernel<Z, true, 256><<<static_cast<unsigned int>(BD), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(a->data),
                reinterpret_cast<const Z*>(u->data),
                h0 ? reinterpret_cast<const Z*>(h0->data) : nullptr,
                reinterpret_cast<Z*>(out_h->data),
                B, T, D);
        } else {
            diag_scan_fwd_block_kernel<Z, false, 256><<<static_cast<unsigned int>(BD), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(a->data),
                reinterpret_cast<const Z*>(u->data),
                h0 ? reinterpret_cast<const Z*>(h0->data) : nullptr,
                reinterpret_cast<Z*>(out_h->data),
                B, T, D);
        }
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "diag_scan_fwd");
    });
}

CPLX_API int32_t cplx_diag_scan_bwd(const cplx_tensor_desc_t* a,
                                    const cplx_tensor_desc_t* h_fwd,
                                    const cplx_tensor_desc_t* h0,
                                    const cplx_tensor_desc_t* grad_h,
                                    const cplx_tensor_desc_t* grad_a,
                                    const cplx_tensor_desc_t* grad_u,
                                    const cplx_tensor_desc_t* grad_h0,
                                    int32_t layout_t_inner,
                                    void* stream_ptr) {
    int64_t B = 0, T = 0, D = 0, nh = 0, ngh = 0, nga = 0, ngu = 0;
    if (!parse_scan_dims(a, layout_t_inner, B, T, D) ||
        !cplx::internal::validate_contiguous_tensor(h_fwd, "h_fwd", nh) ||
        !cplx::internal::validate_contiguous_tensor(grad_h, "grad_h", ngh) ||
        !cplx::internal::validate_contiguous_tensor(grad_a, "grad_a", nga) ||
        !cplx::internal::validate_contiguous_tensor(grad_u, "grad_u", ngu)) {
        return -1;
    }
    if (!cplx::internal::same_shape(a, h_fwd) || !cplx::internal::same_shape(a, grad_h) ||
        !cplx::internal::same_shape(a, grad_a) || !cplx::internal::same_shape(a, grad_u) ||
        a->dtype != h_fwd->dtype || a->dtype != grad_h->dtype ||
        a->dtype != grad_a->dtype || a->dtype != grad_u->dtype) {
        return cplx::internal::fail("a, h_fwd, grad_h, grad_a, grad_u must match shape and dtype");
    }
    if (h0 != nullptr) {
        int64_t nh0 = 0;
        if (!cplx::internal::validate_contiguous_tensor(h0, "h0", nh0) ||
            h0->dtype != a->dtype || nh0 != B * D) {
            return cplx::internal::fail("h0 mismatch");
        }
    }
    if (grad_h0 != nullptr) {
        int64_t ngh0 = 0;
        if (!cplx::internal::validate_contiguous_tensor(grad_h0, "grad_h0", ngh0) ||
            grad_h0->dtype != a->dtype || ngh0 != B * D) {
            return cplx::internal::fail("grad_h0 mismatch");
        }
    }
    if (B == 0 || T == 0 || D == 0) return 0;

    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int64_t BD = B * D;
    if (T >= 1024 && BD <= 512) {
        constexpr int kTileT = 1024;  // 256 threads * 4 items/thread
        const int64_t num_tiles = (T + kTileT - 1) / kTileT;
        ScanTileState* states = nullptr;
        int32_t* counters = nullptr;
        const size_t st_bytes = static_cast<size_t>(BD * num_tiles) * sizeof(ScanTileState);
        const size_t ct_bytes = static_cast<size_t>(BD) * sizeof(int32_t);
        if (cudaMallocAsync(&states, st_bytes, stream) == cudaSuccess) {
            if (cudaMallocAsync(&counters, ct_bytes, stream) == cudaSuccess) {
                cudaMemsetAsync(states, 0, st_bytes, stream);
                cudaMemsetAsync(counters, 0, ct_bytes, stream);
                const dim3 grd(static_cast<unsigned int>(num_tiles), static_cast<unsigned int>(BD));
                const int32_t rc = dispatch_norm_scan_dtype(a->dtype, [&](auto ztag) {
                    using Z = decltype(ztag);
                    if (layout_t_inner) {
                        diag_scan_bwd_decoupled_kernel<Z, true, 256, 4><<<grd, 256, 0, stream>>>(
                            reinterpret_cast<const Z*>(a->data),
                            reinterpret_cast<const Z*>(h_fwd->data),
                            h0 ? reinterpret_cast<const Z*>(h0->data) : nullptr,
                            reinterpret_cast<const Z*>(grad_h->data),
                            reinterpret_cast<Z*>(grad_a->data),
                            reinterpret_cast<Z*>(grad_u->data),
                            grad_h0 ? reinterpret_cast<Z*>(grad_h0->data) : nullptr,
                            states, counters, B, T, D, num_tiles);
                    } else {
                        diag_scan_bwd_decoupled_kernel<Z, false, 256, 4><<<grd, 256, 0, stream>>>(
                            reinterpret_cast<const Z*>(a->data),
                            reinterpret_cast<const Z*>(h_fwd->data),
                            h0 ? reinterpret_cast<const Z*>(h0->data) : nullptr,
                            reinterpret_cast<const Z*>(grad_h->data),
                            reinterpret_cast<Z*>(grad_a->data),
                            reinterpret_cast<Z*>(grad_u->data),
                            grad_h0 ? reinterpret_cast<Z*>(grad_h0->data) : nullptr,
                            states, counters, B, T, D, num_tiles);
                    }
                    const cudaError_t err = cudaGetLastError();
                    return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "diag_scan_bwd_decoupled");
                });
                cudaFreeAsync(counters, stream);
                cudaFreeAsync(states, stream);
                return rc;
            }
            cudaFreeAsync(states, stream);
        }
    }
    return dispatch_norm_scan_dtype(a->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (!layout_t_inner && BD >= 1024) {
            diag_scan_bwd_t_outer_coalesced_kernel<Z><<<grid_for(BD), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(a->data),
                reinterpret_cast<const Z*>(h_fwd->data),
                h0 ? reinterpret_cast<const Z*>(h0->data) : nullptr,
                reinterpret_cast<const Z*>(grad_h->data),
                reinterpret_cast<Z*>(grad_a->data),
                reinterpret_cast<Z*>(grad_u->data),
                grad_h0 ? reinterpret_cast<Z*>(grad_h0->data) : nullptr,
                B, T, D);
        } else if (layout_t_inner) {
            diag_scan_bwd_block_kernel<Z, true, 256><<<static_cast<unsigned int>(BD), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(a->data),
                reinterpret_cast<const Z*>(h_fwd->data),
                h0 ? reinterpret_cast<const Z*>(h0->data) : nullptr,
                reinterpret_cast<const Z*>(grad_h->data),
                reinterpret_cast<Z*>(grad_a->data),
                reinterpret_cast<Z*>(grad_u->data),
                grad_h0 ? reinterpret_cast<Z*>(grad_h0->data) : nullptr,
                B, T, D);
        } else {
            diag_scan_bwd_block_kernel<Z, false, 256><<<static_cast<unsigned int>(BD), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(a->data),
                reinterpret_cast<const Z*>(h_fwd->data),
                h0 ? reinterpret_cast<const Z*>(h0->data) : nullptr,
                reinterpret_cast<const Z*>(grad_h->data),
                reinterpret_cast<Z*>(grad_a->data),
                reinterpret_cast<Z*>(grad_u->data),
                grad_h0 ? reinterpret_cast<Z*>(grad_h0->data) : nullptr,
                B, T, D);
        }
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "diag_scan_bwd");
    });
}

}  // extern "C"

// =========================================================================
// Fused Selective Complex Wave SSM Scan (Gates + Polar + Norm-Scale + Scan)
// =========================================================================

namespace {

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

template <typename Z>
__global__ void selective_scan_fwd_coalesced_kernel(
    const float* __restrict__ r_raw,
    const float* __restrict__ dtheta_raw,
    const float* __restrict__ i_raw,
    const float* __restrict__ base_omega,
    const Z* __restrict__ v_in,
    const Z* __restrict__ h0_opt,
    Z* __restrict__ out_h,
    int64_t B,
    int64_t T,
    int64_t D,
    float r_min,
    float r_span,
    float theta_scale) {
    const int64_t lane = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (lane >= B * D) return;
    const int64_t b = lane / D;
    const int64_t d = lane - b * D;
    const int64_t base = b * T * D + d;
    const float omega0 = base_omega[d];

    float hr = 0.0f, hi = 0.0f;
    if (h0_opt != nullptr) {
        const auto h0v = cplx::internal::cplx_io<Z>::load(h0_opt + lane);
        hr = static_cast<float>(h0v.re);
        hi = static_cast<float>(h0v.im);
    }

    for (int64_t t = 0; t < T; ++t) {
        const int64_t idx = base + t * D;
        const float sr = fast_sigmoid_f32(r_raw[idx]);
        const float r = r_min + r_span * sr;
        const float th = omega0 + theta_scale * tanhf(dtheta_raw[idx]);
        float sn = 0.0f, cs = 1.0f;
        sincosf(th, &sn, &cs);
        const float ar = r * cs;
        const float ai = r * sn;
        const float it = fast_sigmoid_f32(i_raw[idx]);
        const float nt = sqrtf(fmaxf(1.0f - r * r, 1e-4f));
        const float scale = nt * it;

        const auto vv = cplx::internal::cplx_io<Z>::load(v_in + idx);
        const float ur = static_cast<float>(vv.re) * scale;
        const float ui = static_cast<float>(vv.im) * scale;

        const float nr = ar * hr - ai * hi + ur;
        const float ni = ar * hi + ai * hr + ui;
        hr = nr;
        hi = ni;
        cplx::internal::cplx_io<Z>::store(out_h + idx, cplx::cfloat(hr, hi));
    }
}

template <typename Z, int kThreads = 256>
__global__ void selective_scan_fwd_block_kernel(
    const float* __restrict__ r_raw,
    const float* __restrict__ dtheta_raw,
    const float* __restrict__ i_raw,
    const float* __restrict__ base_omega,
    const Z* __restrict__ v_in,
    const Z* __restrict__ h0_opt,
    Z* __restrict__ out_h,
    int64_t B,
    int64_t T,
    int64_t D,
    float r_min,
    float r_span,
    float theta_scale) {
    using BlockScan = cub::BlockScan<AffinePair, kThreads>;
    __shared__ typename BlockScan::TempStorage temp_storage;
    __shared__ float s_hr, s_hi;

    const int64_t lane = blockIdx.x;
    if (lane >= B * D) return;
    const int64_t b = lane / D;
    const int64_t d = lane - b * D;
    const int64_t base = b * T * D + d;
    const float omega0 = base_omega[d];

    if (threadIdx.x == 0) {
        if (h0_opt != nullptr) {
            const auto h0v = cplx::internal::cplx_io<Z>::load(h0_opt + lane);
            s_hr = static_cast<float>(h0v.re);
            s_hi = static_cast<float>(h0v.im);
        } else {
            s_hr = 0.0f;
            s_hi = 0.0f;
        }
    }
    __syncthreads();

    for (int64_t t0 = 0; t0 < T; t0 += kThreads) {
        const int64_t t = t0 + threadIdx.x;
        AffinePair item{1.0f, 0.0f, 0.0f, 0.0f};
        if (t < T) {
            const int64_t idx = base + t * D;
            const float sr = fast_sigmoid_f32(r_raw[idx]);
            const float r = r_min + r_span * sr;
            const float th = omega0 + theta_scale * tanhf(dtheta_raw[idx]);
            float sn = 0.0f, cs = 1.0f;
            sincosf(th, &sn, &cs);
            const float it = fast_sigmoid_f32(i_raw[idx]);
            const float scale = sqrtf(fmaxf(1.0f - r * r, 1e-4f)) * it;
            const auto vv = cplx::internal::cplx_io<Z>::load(v_in + idx);
            item = AffinePair{r * cs, r * sn, static_cast<float>(vv.re) * scale, static_cast<float>(vv.im) * scale};
        }

        AffinePair scanned{};
        BlockScan(temp_storage).InclusiveScan(item, scanned, AffineCompose{});
        __syncthreads();

        const float prev_hr = s_hr;
        const float prev_hi = s_hi;
        if (t < T) {
            const float nr = (scanned.ar * prev_hr - scanned.ai * prev_hi) + scanned.ur;
            const float ni = (scanned.ar * prev_hi + scanned.ai * prev_hr) + scanned.ui;
            cplx::internal::cplx_io<Z>::store(out_h + base + t * D, cplx::cfloat(nr, ni));
        }
        __syncthreads();
        if (threadIdx.x == kThreads - 1) {
            s_hr = (scanned.ar * prev_hr - scanned.ai * prev_hi) + scanned.ur;
            s_hi = (scanned.ar * prev_hi + scanned.ai * prev_hr) + scanned.ui;
        }
        __syncthreads();
    }
}

template <typename Z>
__global__ void selective_scan_bwd_coalesced_kernel(
    const float* __restrict__ r_raw,
    const float* __restrict__ dtheta_raw,
    const float* __restrict__ i_raw,
    const float* __restrict__ base_omega,
    const Z* __restrict__ v_in,
    const Z* __restrict__ h_fwd,
    const Z* __restrict__ h0_opt,
    const Z* __restrict__ grad_h,
    float* __restrict__ grad_r_raw,
    float* __restrict__ grad_dtheta_raw,
    float* __restrict__ grad_i_raw,
    float* __restrict__ grad_base_omega,
    Z* __restrict__ grad_v_in,
    Z* __restrict__ grad_h0_opt,
    int64_t B,
    int64_t T,
    int64_t D,
    float r_min,
    float r_span,
    float theta_scale) {
    const int64_t lane = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (lane >= B * D) return;
    const int64_t b = lane / D;
    const int64_t d = lane - b * D;
    const int64_t base = b * T * D + d;
    const float omega0 = base_omega[d];

    float cur_gr = 0.0f, cur_gi = 0.0f;
    float domega_acc = 0.0f;

    for (int64_t t = T - 1; t >= 0; --t) {
        const int64_t idx = base + t * D;
        const auto ghv = cplx::internal::cplx_io<Z>::load(grad_h + idx);
        cur_gr += static_cast<float>(ghv.re);
        cur_gi += static_cast<float>(ghv.im);

        const float sr = fast_sigmoid_f32(r_raw[idx]);
        const float r = r_min + r_span * sr;
        const float tt = tanhf(dtheta_raw[idx]);
        const float th = omega0 + theta_scale * tt;
        float sn = 0.0f, cs = 1.0f;
        sincosf(th, &sn, &cs);
        const float ar = r * cs;
        const float ai = r * sn;

        const float it = fast_sigmoid_f32(i_raw[idx]);
        const float q_raw = 1.0f - r * r;
        const float nt = sqrtf(fmaxf(q_raw, 1e-4f));
        const float scale = nt * it;

        // grad_v_in[t] = scale * g_t
        cplx::internal::cplx_io<Z>::store(grad_v_in + idx, cplx::cfloat(scale * cur_gr, scale * cur_gi));

        const auto vv = cplx::internal::cplx_io<Z>::load(v_in + idx);
        const float vr = static_cast<float>(vv.re);
        const float vi = static_cast<float>(vv.im);
        const float d_scale = cur_gr * vr + cur_gi * vi;

        grad_i_raw[idx] = d_scale * nt * it * (1.0f - it);

        float hpr = 0.0f, hpi = 0.0f;
        if (t > 0) {
            const auto hpv = cplx::internal::cplx_io<Z>::load(h_fwd + base + (t - 1) * D);
            hpr = static_cast<float>(hpv.re);
            hpi = static_cast<float>(hpv.im);
        } else if (h0_opt != nullptr) {
            const auto h0v = cplx::internal::cplx_io<Z>::load(h0_opt + lane);
            hpr = static_cast<float>(h0v.re);
            hpi = static_cast<float>(h0v.im);
        }

        // g_a = g_t * conj(h_{t-1})
        const float gar = cur_gr * hpr + cur_gi * hpi;
        const float gai = cur_gi * hpr - cur_gr * hpi;

        const float dr_a = gar * cs + gai * sn;
        const float dtheta = r * (-gar * sn + gai * cs);
        const float dr_u = (q_raw > 1e-4f) ? (d_scale * it * (-r / nt)) : 0.0f;

        grad_r_raw[idx] = (dr_a + dr_u) * r_span * sr * (1.0f - sr);
        grad_dtheta_raw[idx] = dtheta * theta_scale * (1.0f - tt * tt);
        domega_acc += dtheta;

        // Propagate conj(a_t) * g_t to step t - 1
        const float next_gr = ar * cur_gr + ai * cur_gi;
        const float next_gi = ar * cur_gi - ai * cur_gr;
        cur_gr = next_gr;
        cur_gi = next_gi;
    }

    if (grad_h0_opt != nullptr) {
        cplx::internal::cplx_io<Z>::store(grad_h0_opt + lane, cplx::cfloat(cur_gr, cur_gi));
    }
    if (grad_base_omega != nullptr) {
        atomicAdd(grad_base_omega + d, domega_acc);
    }
}

template <typename Z, int kThreads = 256>
__global__ void selective_scan_bwd_block_kernel(
    const float* __restrict__ r_raw,
    const float* __restrict__ dtheta_raw,
    const float* __restrict__ i_raw,
    const float* __restrict__ base_omega,
    const Z* __restrict__ v_in,
    const Z* __restrict__ h_fwd,
    const Z* __restrict__ h0_opt,
    const Z* __restrict__ grad_h,
    float* __restrict__ grad_r_raw,
    float* __restrict__ grad_dtheta_raw,
    float* __restrict__ grad_i_raw,
    float* __restrict__ grad_base_omega,
    Z* __restrict__ grad_v_in,
    Z* __restrict__ grad_h0_opt,
    int64_t B,
    int64_t T,
    int64_t D,
    float r_min,
    float r_span,
    float theta_scale) {
    constexpr int kWarps = kThreads / 32;
    using BlockScan = cub::BlockScan<AffinePair, kThreads>;
    __shared__ typename BlockScan::TempStorage temp_storage;
    __shared__ float s_dr, s_di;
    __shared__ float s_omega_red[kWarps];

    const int64_t lane = blockIdx.x;
    if (lane >= B * D) return;
    const int64_t b = lane / D;
    const int64_t d = lane - b * D;
    const int64_t base = b * T * D + d;
    const float omega0 = base_omega[d];

    if (threadIdx.x == 0) {
        s_dr = 0.0f;
        s_di = 0.0f;
    }
    __syncthreads();

    float domega_acc = 0.0f;

    for (int64_t rt0 = 0; rt0 < T; rt0 += kThreads) {
        const int64_t rt = rt0 + threadIdx.x;
        const int64_t t = T - 1 - rt;
        AffinePair item{1.0f, 0.0f, 0.0f, 0.0f};
        if (rt < T) {
            const auto ghv = cplx::internal::cplx_io<Z>::load(grad_h + base + t * D);
            if (rt == 0) {
                item = AffinePair{0.0f, 0.0f, static_cast<float>(ghv.re), static_cast<float>(ghv.im)};
            } else {
                const int64_t nidx = base + (t + 1) * D;
                const float r_next = r_min + r_span * fast_sigmoid_f32(r_raw[nidx]);
                const float th_next = omega0 + theta_scale * tanhf(dtheta_raw[nidx]);
                float sn_n = 0.0f, cs_n = 1.0f;
                sincosf(th_next, &sn_n, &cs_n);
                // conj(a_{t+1})
                item = AffinePair{r_next * cs_n, -r_next * sn_n,
                                  static_cast<float>(ghv.re), static_cast<float>(ghv.im)};
            }
        }

        AffinePair scanned{};
        BlockScan(temp_storage).InclusiveScan(item, scanned, AffineCompose{});
        __syncthreads();

        const float prev_dr = s_dr;
        const float prev_di = s_di;
        if (rt < T) {
            const float cur_dr = (scanned.ar * prev_dr - scanned.ai * prev_di) + scanned.ur;
            const float cur_di = (scanned.ar * prev_di + scanned.ai * prev_dr) + scanned.ui;
            const int64_t idx = base + t * D;

            const float sr = fast_sigmoid_f32(r_raw[idx]);
            const float r = r_min + r_span * sr;
            const float tt = tanhf(dtheta_raw[idx]);
            const float th = omega0 + theta_scale * tt;
            float sn = 0.0f, cs = 1.0f;
            sincosf(th, &sn, &cs);
            const float it = fast_sigmoid_f32(i_raw[idx]);
            const float q_raw = 1.0f - r * r;
            const float nt = sqrtf(fmaxf(q_raw, 1e-4f));
            const float scale = nt * it;

            cplx::internal::cplx_io<Z>::store(grad_v_in + idx, cplx::cfloat(scale * cur_dr, scale * cur_di));

            const auto vv = cplx::internal::cplx_io<Z>::load(v_in + idx);
            const float d_scale = cur_dr * static_cast<float>(vv.re) + cur_di * static_cast<float>(vv.im);
            grad_i_raw[idx] = d_scale * nt * it * (1.0f - it);

            float hpr = 0.0f, hpi = 0.0f;
            if (t > 0) {
                const auto hpv = cplx::internal::cplx_io<Z>::load(h_fwd + base + (t - 1) * D);
                hpr = static_cast<float>(hpv.re);
                hpi = static_cast<float>(hpv.im);
            } else if (h0_opt != nullptr) {
                const auto h0v = cplx::internal::cplx_io<Z>::load(h0_opt + lane);
                hpr = static_cast<float>(h0v.re);
                hpi = static_cast<float>(h0v.im);
            }

            const float gar = cur_dr * hpr + cur_di * hpi;
            const float gai = cur_di * hpr - cur_dr * hpi;
            const float dr_a = gar * cs + gai * sn;
            const float dtheta = r * (-gar * sn + gai * cs);
            const float dr_u = (q_raw > 1e-4f) ? (d_scale * it * (-r / nt)) : 0.0f;

            grad_r_raw[idx] = (dr_a + dr_u) * r_span * sr * (1.0f - sr);
            grad_dtheta_raw[idx] = dtheta * theta_scale * (1.0f - tt * tt);
            domega_acc += dtheta;

            if (t == 0 && grad_h0_opt != nullptr) {
                const float a0r = r * cs, a0i = r * sn;
                cplx::internal::cplx_io<Z>::store(
                    grad_h0_opt + lane,
                    cplx::cfloat(a0r * cur_dr + a0i * cur_di, a0r * cur_di - a0i * cur_dr));
            }
        }
        __syncthreads();
        if (threadIdx.x == kThreads - 1) {
            s_dr = (scanned.ar * prev_dr - scanned.ai * prev_di) + scanned.ur;
            s_di = (scanned.ar * prev_di + scanned.ai * prev_dr) + scanned.ui;
        }
        __syncthreads();
    }

    if (grad_base_omega != nullptr) {
        const float tot = block_sum_f32<kWarps>(domega_acc, s_omega_red);
        if (threadIdx.x == 0) {
            atomicAdd(grad_base_omega + d, tot);
        }
    }
}

}  // namespace

extern "C" {

CPLX_API int32_t cplx_selective_scan_fwd(const cplx_tensor_desc_t* r_raw,
                                         const cplx_tensor_desc_t* dtheta_raw,
                                         const cplx_tensor_desc_t* i_raw,
                                         const cplx_tensor_desc_t* base_omega,
                                         const cplx_tensor_desc_t* v_in,
                                         const cplx_tensor_desc_t* h0,
                                         const cplx_tensor_desc_t* out_h,
                                         float r_min,
                                         float r_max,
                                         float theta_scale,
                                         void* stream_ptr) {
    int64_t nr = 0, ndt = 0, ni = 0, nbo = 0, nv = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(r_raw, "r_raw", nr) ||
        !cplx::internal::validate_contiguous_tensor(dtheta_raw, "dtheta_raw", ndt) ||
        !cplx::internal::validate_contiguous_tensor(i_raw, "i_raw", ni) ||
        !cplx::internal::validate_contiguous_tensor(base_omega, "base_omega", nbo) ||
        !cplx::internal::validate_contiguous_tensor(v_in, "v_in", nv) ||
        !cplx::internal::validate_contiguous_tensor(out_h, "out_h", no)) {
        return -1;
    }
    if (v_in->ndim < 2 || r_raw->dtype != CPLX_DTYPE_F32 || dtheta_raw->dtype != CPLX_DTYPE_F32 ||
        i_raw->dtype != CPLX_DTYPE_F32 || base_omega->dtype != CPLX_DTYPE_F32 ||
        !cplx::internal::is_complex_dtype(v_in->dtype) || v_in->dtype != out_h->dtype ||
        !cplx::internal::same_shape(v_in, r_raw) || !cplx::internal::same_shape(v_in, dtheta_raw) ||
        !cplx::internal::same_shape(v_in, i_raw) || !cplx::internal::same_shape(v_in, out_h)) {
        return cplx::internal::fail("selective_scan_fwd shape or dtype mismatch");
    }
    if (!cplx::internal::same_device(v_in, r_raw) || !cplx::internal::same_device(v_in, dtheta_raw) ||
        !cplx::internal::same_device(v_in, i_raw) || !cplx::internal::same_device(v_in, base_omega) ||
        !cplx::internal::same_device(v_in, out_h)) {
        return cplx::internal::fail("selective_scan_fwd tensors must reside on the same CUDA device");
    }
    int64_t B = 1;
    for (int32_t k = 0; k < v_in->ndim - 2; ++k) B *= v_in->shape[k];
    const int64_t T = v_in->shape[v_in->ndim - 2];
    const int64_t D = v_in->shape[v_in->ndim - 1];
    if (nbo != D) return cplx::internal::fail("selective_scan_fwd base_omega must have D elements");
    if (h0 != nullptr) {
        int64_t nh0 = 0;
        if (!cplx::internal::validate_contiguous_tensor(h0, "h0", nh0) ||
            h0->dtype != v_in->dtype || nh0 != B * D || !cplx::internal::same_device(v_in, h0)) {
            return cplx::internal::fail("selective_scan_fwd h0 mismatch");
        }
    }
    if (B == 0 || T == 0 || D == 0) return 0;

    cplx::internal::ScopedCudaDevice dev_guard(v_in->device_id);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float r_span = r_max - r_min;
    const int64_t BD = B * D;

    return dispatch_norm_scan_dtype(v_in->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (BD >= 1024 && T < 256) {
            selective_scan_fwd_coalesced_kernel<Z><<<grid_for(BD, 64), 64, 0, stream>>>(
                reinterpret_cast<const float*>(r_raw->data),
                reinterpret_cast<const float*>(dtheta_raw->data),
                reinterpret_cast<const float*>(i_raw->data),
                reinterpret_cast<const float*>(base_omega->data),
                reinterpret_cast<const Z*>(v_in->data),
                h0 ? reinterpret_cast<const Z*>(h0->data) : nullptr,
                reinterpret_cast<Z*>(out_h->data),
                B, T, D, r_min, r_span, theta_scale);
        } else {
            selective_scan_fwd_block_kernel<Z, 256><<<static_cast<unsigned int>(BD), 256, 0, stream>>>(
                reinterpret_cast<const float*>(r_raw->data),
                reinterpret_cast<const float*>(dtheta_raw->data),
                reinterpret_cast<const float*>(i_raw->data),
                reinterpret_cast<const float*>(base_omega->data),
                reinterpret_cast<const Z*>(v_in->data),
                h0 ? reinterpret_cast<const Z*>(h0->data) : nullptr,
                reinterpret_cast<Z*>(out_h->data),
                B, T, D, r_min, r_span, theta_scale);
        }
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "selective_scan_fwd");
    });
}

CPLX_API int32_t cplx_selective_scan_bwd(const cplx_tensor_desc_t* r_raw,
                                         const cplx_tensor_desc_t* dtheta_raw,
                                         const cplx_tensor_desc_t* i_raw,
                                         const cplx_tensor_desc_t* base_omega,
                                         const cplx_tensor_desc_t* v_in,
                                         const cplx_tensor_desc_t* h_fwd,
                                         const cplx_tensor_desc_t* h0,
                                         const cplx_tensor_desc_t* grad_h,
                                         const cplx_tensor_desc_t* grad_r_raw,
                                         const cplx_tensor_desc_t* grad_dtheta_raw,
                                         const cplx_tensor_desc_t* grad_i_raw,
                                         const cplx_tensor_desc_t* grad_base_omega,
                                         const cplx_tensor_desc_t* grad_v_in,
                                         const cplx_tensor_desc_t* grad_h0,
                                         float r_min,
                                         float r_max,
                                         float theta_scale,
                                         void* stream_ptr) {
    int64_t nr = 0, ndt = 0, ni = 0, nbo = 0, nv = 0, nh = 0, ngh = 0;
    int64_t ngr = 0, ngdt = 0, ngi = 0, ngv = 0;
    if (!cplx::internal::validate_contiguous_tensor(r_raw, "r_raw", nr) ||
        !cplx::internal::validate_contiguous_tensor(dtheta_raw, "dtheta_raw", ndt) ||
        !cplx::internal::validate_contiguous_tensor(i_raw, "i_raw", ni) ||
        !cplx::internal::validate_contiguous_tensor(base_omega, "base_omega", nbo) ||
        !cplx::internal::validate_contiguous_tensor(v_in, "v_in", nv) ||
        !cplx::internal::validate_contiguous_tensor(h_fwd, "h_fwd", nh) ||
        !cplx::internal::validate_contiguous_tensor(grad_h, "grad_h", ngh) ||
        !cplx::internal::validate_contiguous_tensor(grad_r_raw, "grad_r_raw", ngr) ||
        !cplx::internal::validate_contiguous_tensor(grad_dtheta_raw, "grad_dtheta_raw", ngdt) ||
        !cplx::internal::validate_contiguous_tensor(grad_i_raw, "grad_i_raw", ngi) ||
        !cplx::internal::validate_contiguous_tensor(grad_v_in, "grad_v_in", ngv)) {
        return -1;
    }
    if (v_in->ndim < 2 || r_raw->dtype != CPLX_DTYPE_F32 || dtheta_raw->dtype != CPLX_DTYPE_F32 ||
        i_raw->dtype != CPLX_DTYPE_F32 || base_omega->dtype != CPLX_DTYPE_F32 ||
        grad_r_raw->dtype != CPLX_DTYPE_F32 || grad_dtheta_raw->dtype != CPLX_DTYPE_F32 ||
        grad_i_raw->dtype != CPLX_DTYPE_F32 ||
        !cplx::internal::is_complex_dtype(v_in->dtype) || v_in->dtype != h_fwd->dtype ||
        v_in->dtype != grad_h->dtype || v_in->dtype != grad_v_in->dtype ||
        !cplx::internal::same_shape(v_in, r_raw) || !cplx::internal::same_shape(v_in, dtheta_raw) ||
        !cplx::internal::same_shape(v_in, i_raw) || !cplx::internal::same_shape(v_in, h_fwd) ||
        !cplx::internal::same_shape(v_in, grad_h) || !cplx::internal::same_shape(v_in, grad_r_raw) ||
        !cplx::internal::same_shape(v_in, grad_dtheta_raw) || !cplx::internal::same_shape(v_in, grad_i_raw) ||
        !cplx::internal::same_shape(v_in, grad_v_in)) {
        return cplx::internal::fail("selective_scan_bwd shape or dtype mismatch");
    }
    int64_t B = 1;
    for (int32_t k = 0; k < v_in->ndim - 2; ++k) B *= v_in->shape[k];
    const int64_t T = v_in->shape[v_in->ndim - 2];
    const int64_t D = v_in->shape[v_in->ndim - 1];
    if (nbo != D) return cplx::internal::fail("selective_scan_bwd base_omega mismatch");
    if (h0 != nullptr) {
        int64_t nh0 = 0;
        if (!cplx::internal::validate_contiguous_tensor(h0, "h0", nh0) ||
            h0->dtype != v_in->dtype || nh0 != B * D) {
            return cplx::internal::fail("selective_scan_bwd h0 mismatch");
        }
    }
    if (grad_base_omega != nullptr) {
        int64_t ngbo = 0;
        if (!cplx::internal::validate_contiguous_tensor(grad_base_omega, "grad_base_omega", ngbo) ||
            grad_base_omega->dtype != CPLX_DTYPE_F32 || ngbo != D) {
            return cplx::internal::fail("selective_scan_bwd grad_base_omega mismatch");
        }
    }
    if (grad_h0 != nullptr) {
        int64_t ngh0 = 0;
        if (!cplx::internal::validate_contiguous_tensor(grad_h0, "grad_h0", ngh0) ||
            grad_h0->dtype != v_in->dtype || ngh0 != B * D) {
            return cplx::internal::fail("selective_scan_bwd grad_h0 mismatch");
        }
    }
    if (B == 0 || T == 0 || D == 0) return 0;

    cplx::internal::ScopedCudaDevice dev_guard(v_in->device_id);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (grad_base_omega != nullptr) {
        const cudaError_t merr = cudaMemsetAsync(grad_base_omega->data, 0, static_cast<size_t>(D) * sizeof(float), stream);
        if (merr != cudaSuccess) return cplx::internal::fail_cuda(merr, "selective_scan_bwd memset");
    }

    const float r_span = r_max - r_min;
    const int64_t BD = B * D;

    return dispatch_norm_scan_dtype(v_in->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (BD >= 1024 && T < 256) {
            selective_scan_bwd_coalesced_kernel<Z><<<grid_for(BD, 64), 64, 0, stream>>>(
                reinterpret_cast<const float*>(r_raw->data),
                reinterpret_cast<const float*>(dtheta_raw->data),
                reinterpret_cast<const float*>(i_raw->data),
                reinterpret_cast<const float*>(base_omega->data),
                reinterpret_cast<const Z*>(v_in->data),
                reinterpret_cast<const Z*>(h_fwd->data),
                h0 ? reinterpret_cast<const Z*>(h0->data) : nullptr,
                reinterpret_cast<const Z*>(grad_h->data),
                reinterpret_cast<float*>(grad_r_raw->data),
                reinterpret_cast<float*>(grad_dtheta_raw->data),
                reinterpret_cast<float*>(grad_i_raw->data),
                grad_base_omega ? reinterpret_cast<float*>(grad_base_omega->data) : nullptr,
                reinterpret_cast<Z*>(grad_v_in->data),
                grad_h0 ? reinterpret_cast<Z*>(grad_h0->data) : nullptr,
                B, T, D, r_min, r_span, theta_scale);
        } else {
            selective_scan_bwd_block_kernel<Z, 256><<<static_cast<unsigned int>(BD), 256, 0, stream>>>(
                reinterpret_cast<const float*>(r_raw->data),
                reinterpret_cast<const float*>(dtheta_raw->data),
                reinterpret_cast<const float*>(i_raw->data),
                reinterpret_cast<const float*>(base_omega->data),
                reinterpret_cast<const Z*>(v_in->data),
                reinterpret_cast<const Z*>(h_fwd->data),
                h0 ? reinterpret_cast<const Z*>(h0->data) : nullptr,
                reinterpret_cast<const Z*>(grad_h->data),
                reinterpret_cast<float*>(grad_r_raw->data),
                reinterpret_cast<float*>(grad_dtheta_raw->data),
                reinterpret_cast<float*>(grad_i_raw->data),
                grad_base_omega ? reinterpret_cast<float*>(grad_base_omega->data) : nullptr,
                reinterpret_cast<Z*>(grad_v_in->data),
                grad_h0 ? reinterpret_cast<Z*>(grad_h0->data) : nullptr,
                B, T, D, r_min, r_span, theta_scale);
        }
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "selective_scan_bwd");
    });
}

}  // extern "C"
