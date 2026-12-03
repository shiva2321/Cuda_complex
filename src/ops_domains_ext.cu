#include "common.cuh"
#include <cplx/c_api.h>
#include <cplx/complex.hpp>
#include <cmath>
#include <algorithm>

namespace {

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

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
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

template <typename Z>
__global__ void copy_f32_pairs_kernel(const float* __restrict__ src, Z* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        cplx::internal::cplx_io<Z>::store(dst + i, cplx::cfloat(src[i * 2], src[i * 2 + 1]));
    }
}

// =========================================================================
// 1. MRI / Radio Astronomy 2D Kaiser-Bessel NUFFT (Interp & Spread)
// =========================================================================

__device__ __forceinline__ float bessel_i0f(float x) {
    const float ax = fabsf(x);
    if (ax < 3.75f) {
        float y = x / 3.75f;
        y *= y;
        return 1.0f + y * (3.5156229f + y * (3.0899424f + y * (1.2067492f
               + y * (0.2659732f + y * (0.0360768f + y * 0.0045813f)))));
    }
    const float y = 3.75f / ax;
    return (expf(ax) / sqrtf(ax)) * (0.39894228f + y * (0.01328592f + y * (0.00225319f
           + y * (-0.00157565f + y * (0.00916281f + y * (-0.02057706f
           + y * (0.02635537f + y * (-0.01647633f + y * 0.00392377f))))))));
}

__device__ __forceinline__ int wrap_coord(int v, int size) {
    int r = v % size;
    return (r < 0) ? (r + size) : r;
}

template <typename Z>
__global__ void nufft2d_interp_kernel(const Z* __restrict__ grid,
                                      const float* __restrict__ traj_yx,
                                      Z* __restrict__ out_vals,
                                      int64_t B,
                                      int Hg,
                                      int Wg,
                                      int64_t M,
                                      int J,
                                      float beta,
                                      float inv_i0_beta) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * M) return;
    const int64_t b = idx / M;
    const int64_t m = idx % M;

    const float py = traj_yx[m * 2 + 0];
    const float px = traj_yx[m * 2 + 1];
    const float half_j = 0.5f * static_cast<float>(J);
    const int cy0 = static_cast<int>(ceilf(py - half_j));
    const int cx0 = static_cast<int>(ceilf(px - half_j));
    const float inv_hj = 1.0f / half_j;

    float wy[8], wx[8];
    int iy_wrap[8], ix_wrap[8];
    for (int k = 0; k < J; ++k) {
        const float dy = static_cast<float>(cy0 + k) - py;
        const float ay = 1.0f - (dy * inv_hj) * (dy * inv_hj);
        wy[k] = (ay >= 0.0f) ? (bessel_i0f(beta * sqrtf(ay)) * inv_i0_beta) : 0.0f;
        iy_wrap[k] = wrap_coord(cy0 + k, Hg);

        const float dx = static_cast<float>(cx0 + k) - px;
        const float ax = 1.0f - (dx * inv_hj) * (dx * inv_hj);
        wx[k] = (ax >= 0.0f) ? (bessel_i0f(beta * sqrtf(ax)) * inv_i0_beta) : 0.0f;
        ix_wrap[k] = wrap_coord(cx0 + k, Wg);
    }

    const Z* g_b = grid + b * (static_cast<int64_t>(Hg) * Wg);
    float acc_r = 0.0f, acc_i = 0.0f;
    for (int ky = 0; ky < J; ++ky) {
        const Z* row = g_b + iy_wrap[ky] * Wg;
        const float w_y = wy[ky];
        float row_r = 0.0f, row_i = 0.0f;
        for (int kx = 0; kx < J; ++kx) {
            const auto gv = cplx::internal::cplx_io<Z>::load(row + ix_wrap[kx]);
            row_r += static_cast<float>(gv.re) * wx[kx];
            row_i += static_cast<float>(gv.im) * wx[kx];
        }
        acc_r += row_r * w_y;
        acc_i += row_i * w_y;
    }
    cplx::internal::cplx_io<Z>::store(out_vals + idx, cplx::cfloat(acc_r, acc_i));
}

template <typename Z>
__global__ void nufft2d_spread_kernel(const Z* __restrict__ vals,
                                      const float* __restrict__ traj_yx,
                                      float* __restrict__ grid_f32,
                                      int64_t B,
                                      int Hg,
                                      int Wg,
                                      int64_t M,
                                      int J,
                                      float beta,
                                      float inv_i0_beta) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * M) return;
    const int64_t b = idx / M;
    const int64_t m = idx % M;

    const auto vv = cplx::internal::cplx_io<Z>::load(vals + idx);
    const float vr = static_cast<float>(vv.re), vi = static_cast<float>(vv.im);
    const float py = traj_yx[m * 2 + 0];
    const float px = traj_yx[m * 2 + 1];
    const float half_j = 0.5f * static_cast<float>(J);
    const int cy0 = static_cast<int>(ceilf(py - half_j));
    const int cx0 = static_cast<int>(ceilf(px - half_j));
    const float inv_hj = 1.0f / half_j;

    float wy[8], wx[8];
    int iy_wrap[8], ix_wrap[8];
    for (int k = 0; k < J; ++k) {
        const float dy = static_cast<float>(cy0 + k) - py;
        const float ay = 1.0f - (dy * inv_hj) * (dy * inv_hj);
        wy[k] = (ay >= 0.0f) ? (bessel_i0f(beta * sqrtf(ay)) * inv_i0_beta) : 0.0f;
        iy_wrap[k] = wrap_coord(cy0 + k, Hg);

        const float dx = static_cast<float>(cx0 + k) - px;
        const float ax = 1.0f - (dx * inv_hj) * (dx * inv_hj);
        wx[k] = (ax >= 0.0f) ? (bessel_i0f(beta * sqrtf(ax)) * inv_i0_beta) : 0.0f;
        ix_wrap[k] = wrap_coord(cx0 + k, Wg);
    }

    float* g_b = grid_f32 + b * (static_cast<int64_t>(Hg) * Wg * 2);
    for (int ky = 0; ky < J; ++ky) {
        float* row = g_b + iy_wrap[ky] * Wg * 2;
        const float vr_y = vr * wy[ky];
        const float vi_y = vi * wy[ky];
        for (int kx = 0; kx < J; ++kx) {
            const float w = wx[kx];
            atomicAdd(row + ix_wrap[kx] * 2 + 0, vr_y * w);
            atomicAdd(row + ix_wrap[kx] * 2 + 1, vi_y * w);
        }
    }
}

// =========================================================================
// 2. Radar / Sonar 2D Time-Domain SAR Backprojection (tiled shared memory)
// =========================================================================

template <typename Z, int kTile = 256>
__global__ void sar_bp_2d_kernel(const float* __restrict__ pixels,
                                 const float* __restrict__ ant_pos,
                                 const Z* __restrict__ range_profiles,
                                 Z* __restrict__ out_img,
                                 int64_t Npix,
                                 int64_t Npulses,
                                 int Nr,
                                 float r0,
                                 float inv_dr,
                                 float k_two_way,
                                 int fast_phase) {
    __shared__ float s_ax[kTile];
    __shared__ float s_ay[kTile];
    __shared__ float s_az[kTile];

    const int64_t pidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool active = (pidx < Npix);
    const float px = active ? pixels[pidx * 3 + 0] : 0.0f;
    const float py = active ? pixels[pidx * 3 + 1] : 0.0f;
    const float pz = active ? pixels[pidx * 3 + 2] : 0.0f;

    float acc_r = 0.0f, acc_i = 0.0f;
    for (int64_t base = 0; base < Npulses; base += kTile) {
        const int64_t p_load = base + threadIdx.x;
        if (p_load < Npulses) {
            s_ax[threadIdx.x] = ant_pos[p_load * 3 + 0];
            s_ay[threadIdx.x] = ant_pos[p_load * 3 + 1];
            s_az[threadIdx.x] = ant_pos[p_load * 3 + 2];
        }
        __syncthreads();

        if (active) {
            const int lim = static_cast<int>(min(static_cast<int64_t>(kTile), Npulses - base));
            for (int t = 0; t < lim; ++t) {
                const float dx = px - s_ax[t];
                const float dy = py - s_ay[t];
                const float dz = pz - s_az[t];
                const float r = sqrtf(dx * dx + dy * dy + dz * dz);
                const float bin_f = (r - r0) * inv_dr;
                const int b0 = static_cast<int>(floorf(bin_f));
                if (b0 >= 0 && b0 < Nr - 1) {
                    const float frac = bin_f - static_cast<float>(b0);
                    const Z* prof = range_profiles + (base + t) * Nr;
                    const auto v0 = cplx::internal::cplx_io<Z>::load(prof + b0);
                    const auto v1 = cplx::internal::cplx_io<Z>::load(prof + b0 + 1);
                    const float sr = static_cast<float>(v0.re) + frac * (static_cast<float>(v1.re) - static_cast<float>(v0.re));
                    const float si = static_cast<float>(v0.im) + frac * (static_cast<float>(v1.im) - static_cast<float>(v0.im));
                    float sp, cp;
                    if (fast_phase) {
                        __sincosf(k_two_way * r, &sp, &cp);
                    } else {
                        sincosf(k_two_way * r, &sp, &cp);
                    }
                    acc_r += sr * cp - si * sp;
                    acc_i += sr * sp + si * cp;
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        cplx::internal::cplx_io<Z>::store(out_img + pidx, cplx::cfloat(acc_r, acc_i));
    }
}

// =========================================================================
// 3. Wireless MIMO / MVDR Batched Hermitian Gram Cholesky Solve (1 warp/sys, K <= 16)
// =========================================================================

template <typename Z, int kWarpsPerBlock = 4>
__global__ void hermitian_gram_solve_warp_kernel(const Z* __restrict__ H,     /* [B, R, K] */
                                                 const Z* __restrict__ y,     /* [B, R, M] */
                                                 Z* __restrict__ out_x,       /* [B, K, M] */
                                                 int64_t B,
                                                 int R,
                                                 int K,
                                                 int M,
                                                 float alpha) {
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    const int64_t b = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (b >= B) return;

    __shared__ float s_gr[kWarpsPerBlock][16][17];
    __shared__ float s_gi[kWarpsPerBlock][16][17];

    const Z* Hb = H + b * (static_cast<int64_t>(R) * K);
    const Z* yb = y + b * (static_cast<int64_t>(R) * M);
    Z* xb = out_x + b * (static_cast<int64_t>(K) * M);

    // Compute G = H^H H + alpha I across 32 threads
    const int KK = K * K;
    for (int idx = lane; idx < KK; idx += 32) {
        const int i = idx / K;
        const int j = idx - i * K;
        float ar = (i == j) ? alpha : 0.0f;
        float ai = 0.0f;
        if (i >= j) {
            for (int r = 0; r < R; ++r) {
                const auto hi = cplx::internal::cplx_io<Z>::load(Hb + r * K + i);
                const auto hj = cplx::internal::cplx_io<Z>::load(Hb + r * K + j);
                // conj(hi) * hj
                ar += static_cast<float>(hi.re) * static_cast<float>(hj.re) +
                      static_cast<float>(hi.im) * static_cast<float>(hj.im);
                ai += static_cast<float>(hi.re) * static_cast<float>(hj.im) -
                      static_cast<float>(hi.im) * static_cast<float>(hj.re);
            }
            s_gr[warp_id][i][j] = ar;
            s_gi[warp_id][i][j] = ai;
        }
    }
    __syncwarp();

    // Hermitian Cholesky L L^H = G on lower triangle of s_g
    for (int k = 0; k < K; ++k) {
        if (lane == 0) {
            s_gr[warp_id][k][k] = sqrtf(fmaxf(s_gr[warp_id][k][k], 1e-24f));
            s_gi[warp_id][k][k] = 0.0f;
        }
        __syncwarp();
        const float diag = s_gr[warp_id][k][k];
        const float inv_diag = 1.0f / diag;
        for (int i = k + 1 + lane; i < K; i += 32) {
            s_gr[warp_id][i][k] *= inv_diag;
            s_gi[warp_id][i][k] *= inv_diag;
        }
        __syncwarp();
        for (int idx = lane; idx < KK; idx += 32) {
            const int i = idx / K;
            const int j = idx - i * K;
            if (i > k && j > k && j <= i) {
                const float lir = s_gr[warp_id][i][k], lii = s_gi[warp_id][i][k];
                const float ljr = s_gr[warp_id][j][k], lji = s_gi[warp_id][j][k];
                // -= L[i, k] * conj(L[j, k])
                s_gr[warp_id][i][j] -= (lir * ljr + lii * lji);
                s_gi[warp_id][i][j] -= (lii * ljr - lir * lji);
            }
        }
        __syncwarp();
    }

    // Solve RHS in column chunks of up to 16 columns
    __shared__ float s_xr[kWarpsPerBlock][16][17];
    __shared__ float s_xi[kWarpsPerBlock][16][17];

    for (int m0 = 0; m0 < M; m0 += 16) {
        const int mc = min(16, M - m0);
        for (int idx = lane; idx < K * mc; idx += 32) {
            const int i = idx / mc;
            const int m = idx - i * mc;
            float br = 0.0f, bi = 0.0f;
            for (int r = 0; r < R; ++r) {
                const auto hi = cplx::internal::cplx_io<Z>::load(Hb + r * K + i);
                const auto ym = cplx::internal::cplx_io<Z>::load(yb + r * M + m0 + m);
                br += static_cast<float>(hi.re) * static_cast<float>(ym.re) +
                      static_cast<float>(hi.im) * static_cast<float>(ym.im);
                bi += static_cast<float>(hi.re) * static_cast<float>(ym.im) -
                      static_cast<float>(hi.im) * static_cast<float>(ym.re);
            }
            s_xr[warp_id][i][m] = br;
            s_xi[warp_id][i][m] = bi;
        }
        __syncwarp();

        // Forward solve L z = rhs
        for (int i = 0; i < K; ++i) {
            for (int m = lane; m < mc; m += 32) {
                float zr = s_xr[warp_id][i][m];
                float zi = s_xi[warp_id][i][m];
                for (int k = 0; k < i; ++k) {
                    const float lr = s_gr[warp_id][i][k], li = s_gi[warp_id][i][k];
                    const float xr = s_xr[warp_id][k][m], xi = s_xi[warp_id][k][m];
                    zr -= (lr * xr - li * xi);
                    zi -= (lr * xi + li * xr);
                }
                const float invd = 1.0f / s_gr[warp_id][i][i];
                s_xr[warp_id][i][m] = zr * invd;
                s_xi[warp_id][i][m] = zi * invd;
            }
            __syncwarp();
        }

        // Backward solve L^H x = z
        for (int i = K - 1; i >= 0; --i) {
            for (int m = lane; m < mc; m += 32) {
                float xr = s_xr[warp_id][i][m];
                float xi = s_xi[warp_id][i][m];
                for (int k = i + 1; k < K; ++k) {
                    // conj(L[k, i]) * x[k]
                    const float lr = s_gr[warp_id][k][i], li = s_gi[warp_id][k][i];
                    const float xkr = s_xr[warp_id][k][m], xki = s_xi[warp_id][k][m];
                    xr -= (lr * xkr + li * xki);
                    xi -= (lr * xki - li * xkr);
                }
                const float invd = 1.0f / s_gr[warp_id][i][i];
                const float fxr = xr * invd;
                const float fxi = xi * invd;
                s_xr[warp_id][i][m] = fxr;
                s_xi[warp_id][i][m] = fxi;
                cplx::internal::cplx_io<Z>::store(xb + i * M + m0 + m, cplx::cfloat(fxr, fxi));
            }
            __syncwarp();
        }
    }
}

// =========================================================================
// 4. RF Digital Predistortion Memory Polynomial
// =========================================================================

template <typename Z>
__global__ void rf_memory_poly_fwd_kernel(const Z* __restrict__ x,
                                          const Z* __restrict__ coef,
                                          Z* __restrict__ out_y,
                                          int64_t B,
                                          int64_t T,
                                          int M_taps,
                                          int P_orders) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * T) return;
    const int64_t b = idx / T;
    const int64_t t = idx - b * T;
    const Z* xb = x + b * T;

    float yr = 0.0f, yi = 0.0f;
    const int m_lim = (t + 1 < M_taps) ? static_cast<int>(t + 1) : M_taps;
    for (int m = 0; m < m_lim; ++m) {
        const auto xv = cplx::internal::cplx_io<Z>::load(xb + t - m);
        const float xr = static_cast<float>(xv.re), xi = static_cast<float>(xv.im);
        const float r2 = xr * xr + xi * xi;
        float poly_r = 0.0f, poly_i = 0.0f;
        float pow_r2 = 1.0f;
        for (int p = 0; p < P_orders; ++p) {
            const auto cv = cplx::internal::cplx_io<Z>::load(coef + m * P_orders + p);
            poly_r += static_cast<float>(cv.re) * pow_r2;
            poly_i += static_cast<float>(cv.im) * pow_r2;
            pow_r2 *= r2;
        }
        yr += xr * poly_r - xi * poly_i;
        yi += xr * poly_i + xi * poly_r;
    }
    cplx::internal::cplx_io<Z>::store(out_y + idx, cplx::cfloat(yr, yi));
}

template <typename Z>
__global__ void rf_memory_poly_bwd_dx_kernel(const Z* __restrict__ grad_out,
                                             const Z* __restrict__ x,
                                             const Z* __restrict__ coef,
                                             Z* __restrict__ grad_x,
                                             int64_t B,
                                             int64_t T,
                                             int M_taps,
                                             int P_orders) {
    // At index (b, s), x[b, s] contributes to y[b, t] for t = s + m (m = 0..M_taps-1 if t < T)
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * T) return;
    const int64_t b = idx / T;
    const int64_t s = idx - b * T;

    const auto xs = cplx::internal::cplx_io<Z>::load(x + idx);
    const float xr = static_cast<float>(xs.re), xi = static_cast<float>(xs.im);
    const float r2 = xr * xr + xi * xi;

    const Z* gb = grad_out + b * T;
    float gxr = 0.0f, gxi = 0.0f;
    const int m_lim = (T - s < M_taps) ? static_cast<int>(T - s) : M_taps;
    for (int m = 0; m < m_lim; ++m) {
        const auto gv = cplx::internal::cplx_io<Z>::load(gb + s + m);
        const float gr = static_cast<float>(gv.re), gi = static_cast<float>(gv.im);
        // Phi_p = x * |x|^{2p}: Phi = sum c_p x (|x|^2)^p = A(r2) * x
        // Let A = sum c_p r2^p, B = sum p c_p r2^{p-1}
        // d(Re(g^H y)) / dx* -> term1: gr+i*gi times conj(A) + ...
        float Ar = 0.0f, Ai = 0.0f, Br = 0.0f, Bi = 0.0f;
        float pow_r2 = 1.0f;
        float pow_prev = 0.0f;
        for (int p = 0; p < P_orders; ++p) {
            const auto cv = cplx::internal::cplx_io<Z>::load(coef + m * P_orders + p);
            const float cr = static_cast<float>(cv.re), ci = static_cast<float>(cv.im);
            Ar += cr * pow_r2;
            Ai += ci * pow_r2;
            if (p > 0) {
                const float pf = static_cast<float>(p) * pow_prev;
                Br += cr * pf;
                Bi += ci * pf;
            }
            pow_prev = pow_r2;
            pow_r2 *= r2;
        }
        // term1 = g * conj(A)
        gxr += gr * Ar + gi * Ai;
        gxi += gi * Ar - gr * Ai;
        // term2 = 2 * Re(conj(g) * (B * x))? Check Wirtinger derivative wrt (xr, xi):
        // y_m = A * x -> d(|x|^2)/dx_r = 2 xr => dA/dx_r * x = 2 * B * xr * x
        // dot_gx = Re(conj(g) * B * x) = gr * (Br*xr - Bi*xi) + gi * (Br*xi + Bi*xr)
        const float bxr = Br * xr - Bi * xi;
        const float bxi = Br * xi + Bi * xr;
        const float dot_g_bx = gr * bxr + gi * bxi;
        gxr += 2.0f * dot_g_bx * xr;
        gxi += 2.0f * dot_g_bx * xi;
    }
    cplx::internal::cplx_io<Z>::store(grad_x + idx, cplx::cfloat(gxr, gxi));
}

template <typename Z>
__global__ void rf_memory_poly_bwd_dcoef_kernel(const Z* __restrict__ grad_out,
                                                const Z* __restrict__ x,
                                                float* __restrict__ grad_coef_f32,
                                                int64_t B,
                                                int64_t T,
                                                int M_taps,
                                                int P_orders) {
    const int mp = blockIdx.y;
    const int m = mp / P_orders;
    const int p = mp - m * P_orders;
    const int64_t total = B * T;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float s_re = 0.0f, s_im = 0.0f;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int64_t t = idx % T;
        if (t < m) continue;
        const auto xv = cplx::internal::cplx_io<Z>::load(x + idx - m);
        const auto gv = cplx::internal::cplx_io<Z>::load(grad_out + idx);
        const float xr = static_cast<float>(xv.re), xi = static_cast<float>(xv.im);
        const float r2 = xr * xr + xi * xi;
        float pr = 1.0f;
        for (int k = 0; k < p; ++k) pr *= r2;
        const float br = xr * pr, bi = xi * pr;
        // g * conj(basis)
        s_re += static_cast<float>(gv.re) * br + static_cast<float>(gv.im) * bi;
        s_im += static_cast<float>(gv.im) * br - static_cast<float>(gv.re) * bi;
    }

    __shared__ float smem[8];
    const float tr = block_sum<8>(s_re, smem);
    const float ti = block_sum<8>(s_im, smem);
    if (threadIdx.x == 0) {
        atomicAdd(grad_coef_f32 + mp * 2 + 0, tr);
        atomicAdd(grad_coef_f32 + mp * 2 + 1, ti);
    }
}

// =========================================================================
// 5. Quantum Statevector Gate Kernels (1Q, 2Q, Zero-Copy Pauli Exp)
// =========================================================================

template <typename Z>
__global__ void quantum_gate_1q_kernel(const Z* __restrict__ sv_in,
                                       Z* __restrict__ sv_out,
                                       const Z* __restrict__ u2x2,
                                       int64_t B,
                                       int64_t dim_n,
                                       int target_q) {
    const int64_t half_dim = dim_n >> 1;
    const int64_t total_pairs = B * half_dim;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_pairs) return;

    const int64_t b = tid / half_dim;
    const int64_t pidx = tid - b * half_dim;
    const int64_t mask = 1LL << target_q;
    const int64_t low = mask - 1;
    const int64_t i0 = ((pidx & ~low) << 1) | (pidx & low);
    const int64_t i1 = i0 | mask;

    const auto u00 = cplx::internal::cplx_io<Z>::load(u2x2 + 0);
    const auto u01 = cplx::internal::cplx_io<Z>::load(u2x2 + 1);
    const auto u10 = cplx::internal::cplx_io<Z>::load(u2x2 + 2);
    const auto u11 = cplx::internal::cplx_io<Z>::load(u2x2 + 3);

    const Z* in_b = sv_in + b * dim_n;
    Z* out_b = sv_out + b * dim_n;
    const auto p0 = cplx::internal::cplx_io<Z>::load(in_b + i0);
    const auto p1 = cplx::internal::cplx_io<Z>::load(in_b + i1);

    const auto out0 = u00 * p0 + u01 * p1;
    const auto out1 = u10 * p0 + u11 * p1;
    cplx::internal::cplx_io<Z>::store(out_b + i0, out0);
    cplx::internal::cplx_io<Z>::store(out_b + i1, out1);
}

template <typename Z>
__global__ void quantum_gate_2q_kernel(const Z* __restrict__ sv_in,
                                       Z* __restrict__ sv_out,
                                       const Z* __restrict__ u4x4,
                                       int64_t B,
                                       int64_t dim_n,
                                       int q0,
                                       int q1) {
    const int64_t quarter_dim = dim_n >> 2;
    const int64_t total_q = B * quarter_dim;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_q) return;

    const int64_t b = tid / quarter_dim;
    const int64_t qidx = tid - b * quarter_dim;
    const int lo = (q0 < q1) ? q0 : q1;
    const int hi = (q0 > q1) ? q0 : q1;
    const int64_t lo_low = (1LL << lo) - 1;
    const int64_t hi_low = (1LL << hi) - 1;
    const int64_t tmp = ((qidx & ~lo_low) << 1) | (qidx & lo_low);
    const int64_t base = ((tmp & ~hi_low) << 1) | (tmp & hi_low);

    const int64_t m0 = 1LL << q0;
    const int64_t m1 = 1LL << q1;
    const int64_t idx4[4] = { base, base | m1, base | m0, base | m0 | m1 };

    const Z* in_b = sv_in + b * dim_n;
    Z* out_b = sv_out + b * dim_n;
    using C = typename cplx::internal::cplx_io<Z>::compute_t;
    C psi[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) psi[k] = cplx::internal::cplx_io<Z>::load(in_b + idx4[k]);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        C acc{};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const C u = cplx::internal::cplx_io<Z>::load(u4x4 + r * 4 + c);
            acc = acc + u * psi[c];
        }
        cplx::internal::cplx_io<Z>::store(out_b + idx4[r], acc);
    }
}

template <typename Z, int kThreads = 256>
__global__ void quantum_pauli_exp_kernel(const Z* __restrict__ sv,
                                         float* __restrict__ partial_exp,
                                         int64_t B,
                                         int64_t dim_n,
                                         uint64_t z_mask,
                                         uint64_t x_mask,
                                         int y_mod4,
                                         int blocks_per_b) {
    const int64_t b = blockIdx.y;
    const int bx = blockIdx.x;
    const Z* sv_b = sv + b * dim_n;
    const int64_t stride = static_cast<int64_t>(blocks_per_b) * kThreads;

    // i^{y_mod4}: 0 -> (1, 0), 1 -> (0, 1), 2 -> (-1, 0), 3 -> (0, -1)
    const float yr = (y_mod4 == 0) ? 1.0f : ((y_mod4 == 2) ? -1.0f : 0.0f);
    const float yi = (y_mod4 == 1) ? 1.0f : ((y_mod4 == 3) ? -1.0f : 0.0f);

    float s = 0.0f;
    for (int64_t i = static_cast<int64_t>(bx) * kThreads + threadIdx.x; i < dim_n; i += stride) {
        const uint64_t partner = static_cast<uint64_t>(i) ^ x_mask;
        const int z_par = __popcll(partner & z_mask) & 1;
        const float sgn = z_par ? -1.0f : 1.0f;
        const auto a = cplx::internal::cplx_io<Z>::load(sv_b + i);
        const auto p = cplx::internal::cplx_io<Z>::load(sv_b + partner);
        // Re(conj(a) * sgn * (yr + i*yi) * p)
        const float cr = static_cast<float>(p.re) * yr - static_cast<float>(p.im) * yi;
        const float ci = static_cast<float>(p.re) * yi + static_cast<float>(p.im) * yr;
        s += sgn * (static_cast<float>(a.re) * cr + static_cast<float>(a.im) * ci);
    }

    constexpr int kWarps = kThreads / 32;
    __shared__ float smem[kWarps];
    const float btot = block_sum<kWarps>(s, smem);
    if (threadIdx.x == 0) {
        atomicAdd(partial_exp + b, btot);
    }
}

// =========================================================================
// 6. Audio / STFT DeepFilter 2D Filtering
// =========================================================================

template <typename Z>
__global__ void deep_filter_2d_fwd_kernel(const Z* __restrict__ x,
                                          const Z* __restrict__ w,
                                          Z* __restrict__ out_y,
                                          int64_t B,
                                          int64_t T,
                                          int64_t F,
                                          int kT,
                                          int kF,
                                          int center_t) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * T * F) return;
    const int64_t f = idx % F;
    const int64_t tmp = idx / F;
    const int64_t t = tmp % T;
    const int64_t b = tmp / T;

    const int n_taps = kT * kF;
    const Z* xb = x + b * T * F;
    const Z* w_pt = w + idx * n_taps;
    const int center_f = kF / 2;

    float yr = 0.0f, yi = 0.0f;
    for (int dt = 0; dt < kT; ++dt) {
        const int64_t tt = t - (dt - center_t);
        if (tt < 0 || tt >= T) continue;
        for (int df = 0; df < kF; ++df) {
            const int64_t ff = f + (df - center_f);
            if (ff < 0 || ff >= F) continue;
            const auto xv = cplx::internal::cplx_io<Z>::load(xb + tt * F + ff);
            const auto wv = cplx::internal::cplx_io<Z>::load(w_pt + dt * kF + df);
            yr += static_cast<float>(wv.re) * static_cast<float>(xv.re) -
                  static_cast<float>(wv.im) * static_cast<float>(xv.im);
            yi += static_cast<float>(wv.re) * static_cast<float>(xv.im) +
                  static_cast<float>(wv.im) * static_cast<float>(xv.re);
        }
    }
    cplx::internal::cplx_io<Z>::store(out_y + idx, cplx::cfloat(yr, yi));
}

template <typename Z>
__global__ void deep_filter_2d_bwd_kernel(const Z* __restrict__ grad_out,
                                          const Z* __restrict__ x,
                                          const Z* __restrict__ w,
                                          Z* __restrict__ grad_x,
                                          Z* __restrict__ grad_w,
                                          int64_t B,
                                          int64_t T,
                                          int64_t F,
                                          int kT,
                                          int kF,
                                          int center_t) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * T * F) return;
    const int64_t f = idx % F;
    const int64_t tmp = idx / F;
    const int64_t t = tmp % T;
    const int64_t b = tmp / T;

    const int n_taps = kT * kF;
    const int center_f = kF / 2;

    if (grad_w != nullptr) {
        const auto gv = cplx::internal::cplx_io<Z>::load(grad_out + idx);
        const float gr = static_cast<float>(gv.re), gi = static_cast<float>(gv.im);
        const Z* xb = x + b * T * F;
        Z* gw_pt = grad_w + idx * n_taps;
        for (int dt = 0; dt < kT; ++dt) {
            const int64_t tt = t - (dt - center_t);
            const bool t_ok = (tt >= 0 && tt < T);
            for (int df = 0; df < kF; ++df) {
                const int64_t ff = f + (df - center_f);
                if (t_ok && ff >= 0 && ff < F) {
                    const auto xv = cplx::internal::cplx_io<Z>::load(xb + tt * F + ff);
                    const float xr = static_cast<float>(xv.re), xi = static_cast<float>(xv.im);
                    cplx::internal::cplx_io<Z>::store(
                        gw_pt + dt * kF + df, cplx::cfloat(gr * xr + gi * xi, gi * xr - gr * xi));
                } else {
                    cplx::internal::cplx_io<Z>::store(gw_pt + dt * kF + df, cplx::cfloat(0.0f, 0.0f));
                }
            }
        }
    }

    if (grad_x != nullptr) {
        // Y[t_out, f_out] = sum_{dt, df} W[t_out, f_out, dt, df] * X[t_out - (dt - center_t), f_out + (df - center_f)]
        // So X[t, f] appears at t_out = t + (dt - center_t), f_out = f - (df - center_f)
        const Z* gb = grad_out + b * T * F;
        const Z* wb = w + b * T * F * n_taps;
        float gxr = 0.0f, gxi = 0.0f;
        for (int dt = 0; dt < kT; ++dt) {
            const int64_t t_out = t + (dt - center_t);
            if (t_out < 0 || t_out >= T) continue;
            for (int df = 0; df < kF; ++df) {
                const int64_t f_out = f - (df - center_f);
                if (f_out < 0 || f_out >= F) continue;
                const int64_t out_off = t_out * F + f_out;
                const auto gv = cplx::internal::cplx_io<Z>::load(gb + out_off);
                const auto wv = cplx::internal::cplx_io<Z>::load(wb + out_off * n_taps + dt * kF + df);
                // g * conj(w)
                gxr += static_cast<float>(gv.re) * static_cast<float>(wv.re) +
                       static_cast<float>(gv.im) * static_cast<float>(wv.im);
                gxi += static_cast<float>(gv.im) * static_cast<float>(wv.re) -
                       static_cast<float>(gv.re) * static_cast<float>(wv.im);
            }
        }
        cplx::internal::cplx_io<Z>::store(grad_x + idx, cplx::cfloat(gxr, gxi));
    }
}

}  // namespace

extern "C" {

CPLX_API int32_t cplx_nufft2d_interp(const cplx_tensor_desc_t* grid,
                                    const cplx_tensor_desc_t* traj_yx,
                                    const cplx_tensor_desc_t* out_vals,
                                    int32_t width_j,
                                    float beta,
                                    void* stream_ptr) {
    int64_t ng = 0, nt = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(grid, "grid", ng) ||
        !cplx::internal::validate_contiguous_tensor(traj_yx, "traj_yx", nt) ||
        !cplx::internal::validate_contiguous_tensor(out_vals, "out_vals", no)) return -1;
    if (grid->ndim != 3 || traj_yx->ndim != 2 || traj_yx->shape[1] != 2 ||
        out_vals->ndim != 2 || grid->dtype != out_vals->dtype || traj_yx->dtype != CPLX_DTYPE_F32) {
        return cplx::internal::fail("nufft2d_interp expects grid[B,Hg,Wg], traj[M,2] f32, out[B,M]");
    }
    if (width_j < 1 || width_j > 8) return cplx::internal::fail("width_j must be in [1, 8]");
    const int64_t B = grid->shape[0], Hg = grid->shape[1], Wg = grid->shape[2], M = traj_yx->shape[0];
    if (out_vals->shape[0] != B || out_vals->shape[1] != M) return cplx::internal::fail("out_vals shape mismatch");
    if (B == 0 || M == 0) return 0;

    // Host I0(beta) inverse (beta usually ~ 2.34 * J)
    // Simple series for I0(beta) accurate on host
    double sum = 1.0, term = 1.0, y2 = 0.25 * static_cast<double>(beta) * static_cast<double>(beta);
    for (int k = 1; k < 30; ++k) {
        term *= y2 / (static_cast<double>(k) * k);
        sum += term;
        if (term < 1e-14 * sum) break;
    }
    const float inv_i0 = static_cast<float>(1.0 / sum);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    return dispatch_cplx(grid->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        nufft2d_interp_kernel<Z><<<grid_for(B * M), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grid->data),
            reinterpret_cast<const float*>(traj_yx->data),
            reinterpret_cast<Z*>(out_vals->data),
            B, static_cast<int>(Hg), static_cast<int>(Wg), M, width_j, beta, inv_i0);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "nufft2d_interp_kernel");
    });
}

CPLX_API int32_t cplx_nufft2d_spread(const cplx_tensor_desc_t* vals,
                                    const cplx_tensor_desc_t* traj_yx,
                                    const cplx_tensor_desc_t* out_grid,
                                    int32_t width_j,
                                    float beta,
                                    void* stream_ptr) {
    int64_t nv = 0, nt = 0, ng = 0;
    if (!cplx::internal::validate_contiguous_tensor(vals, "vals", nv) ||
        !cplx::internal::validate_contiguous_tensor(traj_yx, "traj_yx", nt) ||
        !cplx::internal::validate_contiguous_tensor(out_grid, "out_grid", ng)) return -1;
    if (out_grid->ndim != 3 || traj_yx->ndim != 2 || traj_yx->shape[1] != 2 ||
        vals->ndim != 2 || vals->dtype != out_grid->dtype || traj_yx->dtype != CPLX_DTYPE_F32) {
        return cplx::internal::fail("nufft2d_spread expects vals[B,M], traj[M,2] f32, out_grid[B,Hg,Wg]");
    }
    if (width_j < 1 || width_j > 8) return cplx::internal::fail("width_j must be in [1, 8]");
    const int64_t B = out_grid->shape[0], Hg = out_grid->shape[1], Wg = out_grid->shape[2], M = traj_yx->shape[0];
    if (vals->shape[0] != B || vals->shape[1] != M) return cplx::internal::fail("vals shape mismatch");
    if (ng == 0) return 0;

    double sum = 1.0, term = 1.0, y2 = 0.25 * static_cast<double>(beta) * static_cast<double>(beta);
    for (int k = 1; k < 30; ++k) {
        term *= y2 / (static_cast<double>(k) * k);
        sum += term;
        if (term < 1e-14 * sum) break;
    }
    const float inv_i0 = static_cast<float>(1.0 / sum);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    float* g_f = nullptr;
    const bool is_cf32 = (out_grid->dtype == CPLX_DTYPE_CFLOAT);
    if (is_cf32) {
        g_f = reinterpret_cast<float*>(out_grid->data);
    } else {
        if (cudaMallocAsync(&g_f, static_cast<size_t>(ng * 2) * sizeof(float), stream) != cudaSuccess) {
            return cplx::internal::fail("cudaMallocAsync nufft_spread failed");
        }
    }
    cudaMemsetAsync(g_f, 0, static_cast<size_t>(ng * 2) * sizeof(float), stream);

    const int32_t rc = dispatch_cplx(vals->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (M > 0) {
            nufft2d_spread_kernel<Z><<<grid_for(B * M), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(vals->data),
                reinterpret_cast<const float*>(traj_yx->data),
                g_f, B, static_cast<int>(Hg), static_cast<int>(Wg), M, width_j, beta, inv_i0);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "nufft2d_spread_kernel");
        }
        if (!is_cf32) {
            copy_f32_pairs_kernel<Z><<<grid_for(ng), 256, 0, stream>>>(g_f, reinterpret_cast<Z*>(out_grid->data), ng);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "copy_f32_pairs_kernel");
        }
        return 0;
    });
    if (!is_cf32) cudaFreeAsync(g_f, stream);
    return rc;
}

CPLX_API int32_t cplx_sar_bp_2d(const cplx_tensor_desc_t* pixels,
                                const cplx_tensor_desc_t* ant_pos,
                                const cplx_tensor_desc_t* range_profiles,
                                const cplx_tensor_desc_t* out_img,
                                float r0,
                                float dr,
                                float k_two_way,
                                int32_t fast_phase,
                                void* stream_ptr) {
    int64_t npix_n = 0, nant_n = 0, nrp_n = 0, no_n = 0;
    if (!cplx::internal::validate_contiguous_tensor(pixels, "pixels", npix_n) ||
        !cplx::internal::validate_contiguous_tensor(ant_pos, "ant_pos", nant_n) ||
        !cplx::internal::validate_contiguous_tensor(range_profiles, "range_profiles", nrp_n) ||
        !cplx::internal::validate_contiguous_tensor(out_img, "out_img", no_n)) return -1;
    if (pixels->ndim != 2 || pixels->shape[1] != 3 || ant_pos->ndim != 2 || ant_pos->shape[1] != 3 ||
        range_profiles->ndim != 2 || range_profiles->shape[0] != ant_pos->shape[0] ||
        out_img->shape[0] != pixels->shape[0] || range_profiles->dtype != out_img->dtype) {
        return cplx::internal::fail("sar_bp_2d shape/dtype mismatch");
    }
    const int64_t Npix = pixels->shape[0], Npulses = ant_pos->shape[0], Nr = range_profiles->shape[1];
    if (Npix == 0 || Npulses == 0 || Nr < 2) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(out_img->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        sar_bp_2d_kernel<Z, 256><<<grid_for(Npix, 256), 256, 0, stream>>>(
            reinterpret_cast<const float*>(pixels->data),
            reinterpret_cast<const float*>(ant_pos->data),
            reinterpret_cast<const Z*>(range_profiles->data),
            reinterpret_cast<Z*>(out_img->data),
            Npix, Npulses, static_cast<int>(Nr), r0, 1.0f / dr, k_two_way, fast_phase);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "sar_bp_2d_kernel");
    });
}

CPLX_API int32_t cplx_hermitian_gram_solve(const cplx_tensor_desc_t* H,
                                           const cplx_tensor_desc_t* y,
                                           const cplx_tensor_desc_t* out_x,
                                           float alpha,
                                           void* stream_ptr) {
    int64_t nh = 0, ny = 0, nx = 0;
    if (!cplx::internal::validate_contiguous_tensor(H, "H", nh) ||
        !cplx::internal::validate_contiguous_tensor(y, "y", ny) ||
        !cplx::internal::validate_contiguous_tensor(out_x, "out_x", nx)) return -1;
    if (H->ndim != 3 || y->ndim != 3 || out_x->ndim != 3 ||
        H->shape[0] != y->shape[0] || H->shape[1] != y->shape[1] ||
        out_x->shape[0] != H->shape[0] || out_x->shape[1] != H->shape[2] || out_x->shape[2] != y->shape[2] ||
        H->dtype != y->dtype || H->dtype != out_x->dtype) {
        return cplx::internal::fail("hermitian_gram_solve expects H[B,R,K], y[B,R,M], out[B,K,M]");
    }
    const int64_t B = H->shape[0], R = H->shape[1], K = H->shape[2], M = y->shape[2];
    if (K < 1 || K > 16) return cplx::internal::fail("hermitian_gram_solve fast kernel supports 1 <= K <= 16");
    if (B == 0 || R == 0 || M == 0) return 0;

    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int kWarps = 4;
    const dim3 threads(32, kWarps);
    const unsigned int blocks = static_cast<unsigned int>((B + kWarps - 1) / kWarps);
    return dispatch_cplx(H->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        hermitian_gram_solve_warp_kernel<Z, kWarps><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const Z*>(H->data), reinterpret_cast<const Z*>(y->data),
            reinterpret_cast<Z*>(out_x->data),
            B, static_cast<int>(R), static_cast<int>(K), static_cast<int>(M), alpha);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "hermitian_gram_solve_warp_kernel");
    });
}

CPLX_API int32_t cplx_rf_memory_poly_fwd(const cplx_tensor_desc_t* x,
                                          const cplx_tensor_desc_t* coef,
                                          const cplx_tensor_desc_t* out_y,
                                          void* stream_ptr) {
    int64_t nx = 0, nc = 0, ny = 0;
    if (!cplx::internal::validate_contiguous_tensor(x, "x", nx) ||
        !cplx::internal::validate_contiguous_tensor(coef, "coef", nc) ||
        !cplx::internal::validate_contiguous_tensor(out_y, "out_y", ny)) return -1;
    if (x->ndim != 2 || coef->ndim != 2 || !cplx::internal::same_shape(x, out_y) ||
        x->dtype != coef->dtype || x->dtype != out_y->dtype) {
        return cplx::internal::fail("rf_memory_poly expects x[B,T], coef[M,P], out[B,T]");
    }
    if (nx == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(x->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        rf_memory_poly_fwd_kernel<Z><<<grid_for(nx), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(x->data), reinterpret_cast<const Z*>(coef->data),
            reinterpret_cast<Z*>(out_y->data), x->shape[0], x->shape[1],
            static_cast<int>(coef->shape[0]), static_cast<int>(coef->shape[1]));
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "rf_memory_poly_fwd_kernel");
    });
}

CPLX_API int32_t cplx_rf_memory_poly_bwd(const cplx_tensor_desc_t* grad_out,
                                          const cplx_tensor_desc_t* x,
                                          const cplx_tensor_desc_t* coef,
                                          const cplx_tensor_desc_t* grad_x,
                                          const cplx_tensor_desc_t* grad_coef,
                                          void* stream_ptr) {
    int64_t ngo = 0, nx = 0, nc = 0;
    if (!cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", ngo) ||
        !cplx::internal::validate_contiguous_tensor(x, "x", nx) ||
        !cplx::internal::validate_contiguous_tensor(coef, "coef", nc)) return -1;
    if (nx == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int M_taps = static_cast<int>(coef->shape[0]), P_orders = static_cast<int>(coef->shape[1]);

    float* gc_f = nullptr;
    const bool gc_cf32 = (grad_coef != nullptr && grad_coef->dtype == CPLX_DTYPE_CFLOAT);
    if (grad_coef != nullptr) {
        if (gc_cf32) {
            gc_f = reinterpret_cast<float*>(grad_coef->data);
        } else {
            const cudaError_t aerr = cudaMallocAsync(&gc_f, static_cast<size_t>(nc * 2) * sizeof(float), stream);
            if (aerr != cudaSuccess) return cplx::internal::fail_cuda(aerr, "cudaMallocAsync rf_mem_poly grad_coef");
        }
        cudaMemsetAsync(gc_f, 0, static_cast<size_t>(nc * 2) * sizeof(float), stream);
    }

    const int32_t rc = dispatch_cplx(x->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (grad_x != nullptr) {
            rf_memory_poly_bwd_dx_kernel<Z><<<grid_for(nx), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(grad_out->data), reinterpret_cast<const Z*>(x->data),
                reinterpret_cast<const Z*>(coef->data), reinterpret_cast<Z*>(grad_x->data),
                x->shape[0], x->shape[1], M_taps, P_orders);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "rf_memory_poly_bwd_dx_kernel");
        }
        if (grad_coef != nullptr) {
            const int blocks_x = static_cast<int>(std::min<int64_t>(32, (nx + 255) / 256));
            const dim3 grid_c(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(M_taps * P_orders));
            rf_memory_poly_bwd_dcoef_kernel<Z><<<grid_c, 256, 0, stream>>>(
                reinterpret_cast<const Z*>(grad_out->data), reinterpret_cast<const Z*>(x->data),
                gc_f, x->shape[0], x->shape[1], M_taps, P_orders);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "rf_memory_poly_bwd_dcoef_kernel");
            if (!gc_cf32) {
                copy_f32_pairs_kernel<Z><<<grid_for(nc), 256, 0, stream>>>(
                    gc_f, reinterpret_cast<Z*>(grad_coef->data), nc);
                err = cudaGetLastError();
                if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "copy_f32_pairs_kernel");
            }
        }
        return 0;
    });
    if (grad_coef != nullptr && !gc_cf32) cudaFreeAsync(gc_f, stream);
    return rc;
}

CPLX_API int32_t cplx_quantum_gate_1q(const cplx_tensor_desc_t* sv_in,
                                      const cplx_tensor_desc_t* sv_out,
                                      const cplx_tensor_desc_t* u2x2,
                                      int32_t num_qubits,
                                      int32_t target_qubit,
                                      void* stream_ptr) {
    int64_t ni = 0, no = 0, nu = 0;
    if (!cplx::internal::validate_contiguous_tensor(sv_in, "sv_in", ni) ||
        !cplx::internal::validate_contiguous_tensor(sv_out, "sv_out", no) ||
        !cplx::internal::validate_contiguous_tensor(u2x2, "u2x2", nu)) return -1;
    if (num_qubits < 1 || num_qubits > 30 || target_qubit < 0 || target_qubit >= num_qubits || nu != 4) {
        return cplx::internal::fail("quantum_gate_1q invalid qubits or u2x2");
    }
    const int64_t dim_n = 1LL << num_qubits;
    if (ni != no || (ni % dim_n) != 0 || sv_in->dtype != sv_out->dtype || sv_in->dtype != u2x2->dtype) {
        return cplx::internal::fail("quantum_gate_1q shape/dtype mismatch");
    }
    const int64_t B = ni / dim_n;
    const int64_t pairs = B * (dim_n >> 1);
    if (pairs == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(sv_in->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        quantum_gate_1q_kernel<Z><<<grid_for(pairs), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(sv_in->data), reinterpret_cast<Z*>(sv_out->data),
            reinterpret_cast<const Z*>(u2x2->data), B, dim_n, target_qubit);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "quantum_gate_1q_kernel");
    });
}

CPLX_API int32_t cplx_quantum_gate_2q(const cplx_tensor_desc_t* sv_in,
                                      const cplx_tensor_desc_t* sv_out,
                                      const cplx_tensor_desc_t* u4x4,
                                      int32_t num_qubits,
                                      int32_t q0,
                                      int32_t q1,
                                      void* stream_ptr) {
    int64_t ni = 0, no = 0, nu = 0;
    if (!cplx::internal::validate_contiguous_tensor(sv_in, "sv_in", ni) ||
        !cplx::internal::validate_contiguous_tensor(sv_out, "sv_out", no) ||
        !cplx::internal::validate_contiguous_tensor(u4x4, "u4x4", nu)) return -1;
    if (num_qubits < 2 || num_qubits > 30 || q0 < 0 || q1 < 0 || q0 >= num_qubits || q1 >= num_qubits || q0 == q1 || nu != 16) {
        return cplx::internal::fail("quantum_gate_2q invalid qubits or u4x4");
    }
    const int64_t dim_n = 1LL << num_qubits;
    if (ni != no || (ni % dim_n) != 0 || sv_in->dtype != sv_out->dtype || sv_in->dtype != u4x4->dtype) {
        return cplx::internal::fail("quantum_gate_2q shape/dtype mismatch");
    }
    const int64_t B = ni / dim_n;
    const int64_t quads = B * (dim_n >> 2);
    if (quads == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(sv_in->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        quantum_gate_2q_kernel<Z><<<grid_for(quads), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(sv_in->data), reinterpret_cast<Z*>(sv_out->data),
            reinterpret_cast<const Z*>(u4x4->data), B, dim_n, q0, q1);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "quantum_gate_2q_kernel");
    });
}

CPLX_API int32_t cplx_quantum_pauli_exp(const cplx_tensor_desc_t* sv,
                                        const cplx_tensor_desc_t* out_exp,
                                        uint64_t z_mask,
                                        uint64_t x_mask,
                                        int32_t y_count,
                                        void* stream_ptr) {
    int64_t nsv = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(sv, "sv", nsv) ||
        !cplx::internal::validate_contiguous_tensor(out_exp, "out_exp", no)) return -1;
    if (out_exp->dtype != CPLX_DTYPE_F32 || no <= 0 || (nsv % no) != 0) {
        return cplx::internal::fail("quantum_pauli_exp expects sv[B,2^n] and out[B] f32");
    }
    const int64_t B = no, dim_n = nsv / B;
    if (dim_n <= 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(out_exp->data, 0, static_cast<size_t>(B) * sizeof(float), stream);
    const int blocks_per_b = static_cast<int>(std::min<int64_t>(256, (dim_n + 255) / 256));
    const dim3 grid_e(static_cast<unsigned int>(blocks_per_b), static_cast<unsigned int>(B));
    const int y_mod4 = ((y_count % 4) + 4) % 4;
    return dispatch_cplx(sv->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        quantum_pauli_exp_kernel<Z, 256><<<grid_e, 256, 0, stream>>>(
            reinterpret_cast<const Z*>(sv->data), reinterpret_cast<float*>(out_exp->data),
            B, dim_n, z_mask, x_mask, y_mod4, blocks_per_b);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "quantum_pauli_exp_kernel");
    });
}

CPLX_API int32_t cplx_deep_filter_2d_fwd(const cplx_tensor_desc_t* x,
                                          const cplx_tensor_desc_t* w,
                                          const cplx_tensor_desc_t* out_y,
                                          int32_t k_time,
                                          int32_t k_freq,
                                          int32_t center_t,
                                          void* stream_ptr) {
    int64_t nx = 0, nw = 0, ny = 0;
    if (!cplx::internal::validate_contiguous_tensor(x, "x", nx) ||
        !cplx::internal::validate_contiguous_tensor(w, "w", nw) ||
        !cplx::internal::validate_contiguous_tensor(out_y, "out_y", ny)) return -1;
    if (x->ndim != 3 || w->ndim != 4 || w->shape[3] != static_cast<int64_t>(k_time) * k_freq ||
        !cplx::internal::same_shape(x, out_y) || x->dtype != w->dtype || x->dtype != out_y->dtype) {
        return cplx::internal::fail("deep_filter_2d expects x[B,T,F], w[B,T,F,kT*kF], out[B,T,F]");
    }
    if (nx == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(x->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        deep_filter_2d_fwd_kernel<Z><<<grid_for(nx), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(x->data), reinterpret_cast<const Z*>(w->data),
            reinterpret_cast<Z*>(out_y->data),
            x->shape[0], x->shape[1], x->shape[2], k_time, k_freq, center_t);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "deep_filter_2d_fwd_kernel");
    });
}

CPLX_API int32_t cplx_deep_filter_2d_bwd(const cplx_tensor_desc_t* grad_out,
                                          const cplx_tensor_desc_t* x,
                                          const cplx_tensor_desc_t* w,
                                          const cplx_tensor_desc_t* grad_x,
                                          const cplx_tensor_desc_t* grad_w,
                                          int32_t k_time,
                                          int32_t k_freq,
                                          int32_t center_t,
                                          void* stream_ptr) {
    int64_t ngo = 0, nx = 0, nw = 0;
    if (!cplx::internal::validate_contiguous_tensor(grad_out, "grad_out", ngo) ||
        !cplx::internal::validate_contiguous_tensor(x, "x", nx) ||
        !cplx::internal::validate_contiguous_tensor(w, "w", nw)) return -1;
    if (nx == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(x->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        deep_filter_2d_bwd_kernel<Z><<<grid_for(nx), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grad_out->data), reinterpret_cast<const Z*>(x->data),
            reinterpret_cast<const Z*>(w->data),
            grad_x ? reinterpret_cast<Z*>(grad_x->data) : nullptr,
            grad_w ? reinterpret_cast<Z*>(grad_w->data) : nullptr,
            x->shape[0], x->shape[1], x->shape[2], k_time, k_freq, center_t);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "deep_filter_2d_bwd_kernel");
    });
}

}  // extern "C"

namespace {

// =========================================================================
// 7. 3D Kaiser-Bessel NUFFT (Interpolation & Adjoint Spreading)
// =========================================================================

template <typename Z>
__global__ void nufft3d_interp_kernel(const Z* __restrict__ grid,
                                      const float* __restrict__ traj_zyx,
                                      Z* __restrict__ out_vals,
                                      int64_t B,
                                      int Dg,
                                      int Hg,
                                      int Wg,
                                      int64_t M,
                                      int J,
                                      float beta,
                                      float inv_i0_beta) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * M) return;
    const int64_t b = idx / M;
    const int64_t m = idx % M;

    const float pz = traj_zyx[m * 3 + 0];
    const float py = traj_zyx[m * 3 + 1];
    const float px = traj_zyx[m * 3 + 2];
    const float half_j = 0.5f * static_cast<float>(J);
    const int cz0 = static_cast<int>(ceilf(pz - half_j));
    const int cy0 = static_cast<int>(ceilf(py - half_j));
    const int cx0 = static_cast<int>(ceilf(px - half_j));
    const float inv_hj = 1.0f / half_j;

    float wz[8], wy[8], wx[8];
    int iz_wrap[8], iy_wrap[8], ix_wrap[8];
    for (int k = 0; k < J; ++k) {
        const float dz = static_cast<float>(cz0 + k) - pz;
        const float az = 1.0f - (dz * inv_hj) * (dz * inv_hj);
        wz[k] = (az >= 0.0f) ? (bessel_i0f(beta * sqrtf(az)) * inv_i0_beta) : 0.0f;
        iz_wrap[k] = wrap_coord(cz0 + k, Dg);

        const float dy = static_cast<float>(cy0 + k) - py;
        const float ay = 1.0f - (dy * inv_hj) * (dy * inv_hj);
        wy[k] = (ay >= 0.0f) ? (bessel_i0f(beta * sqrtf(ay)) * inv_i0_beta) : 0.0f;
        iy_wrap[k] = wrap_coord(cy0 + k, Hg);

        const float dx = static_cast<float>(cx0 + k) - px;
        const float ax = 1.0f - (dx * inv_hj) * (dx * inv_hj);
        wx[k] = (ax >= 0.0f) ? (bessel_i0f(beta * sqrtf(ax)) * inv_i0_beta) : 0.0f;
        ix_wrap[k] = wrap_coord(cx0 + k, Wg);
    }

    const int64_t plane_stride = static_cast<int64_t>(Hg) * Wg;
    const Z* g_b = grid + b * (static_cast<int64_t>(Dg) * plane_stride);
    float acc_r = 0.0f, acc_i = 0.0f;
    for (int kz = 0; kz < J; ++kz) {
        const Z* slice = g_b + static_cast<int64_t>(iz_wrap[kz]) * plane_stride;
        float sl_r = 0.0f, sl_i = 0.0f;
        for (int ky = 0; ky < J; ++ky) {
            const Z* row = slice + static_cast<int64_t>(iy_wrap[ky]) * Wg;
            float row_r = 0.0f, row_i = 0.0f;
            for (int kx = 0; kx < J; ++kx) {
                const auto gv = cplx::internal::cplx_io<Z>::load(row + ix_wrap[kx]);
                row_r = fmaf(static_cast<float>(gv.re), wx[kx], row_r);
                row_i = fmaf(static_cast<float>(gv.im), wx[kx], row_i);
            }
            sl_r = fmaf(row_r, wy[ky], sl_r);
            sl_i = fmaf(row_i, wy[ky], sl_i);
        }
        acc_r = fmaf(sl_r, wz[kz], acc_r);
        acc_i = fmaf(sl_i, wz[kz], acc_i);
    }
    cplx::internal::cplx_io<Z>::store(out_vals + idx, cplx::cfloat(acc_r, acc_i));
}

template <typename Z>
__global__ void nufft3d_spread_kernel(const Z* __restrict__ vals,
                                      const float* __restrict__ traj_zyx,
                                      float* __restrict__ grid_f32,
                                      int64_t B,
                                      int Dg,
                                      int Hg,
                                      int Wg,
                                      int64_t M,
                                      int J,
                                      float beta,
                                      float inv_i0_beta) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * M) return;
    const int64_t b = idx / M;
    const int64_t m = idx % M;

    const auto vv = cplx::internal::cplx_io<Z>::load(vals + idx);
    const float vr = static_cast<float>(vv.re), vi = static_cast<float>(vv.im);
    const float pz = traj_zyx[m * 3 + 0];
    const float py = traj_zyx[m * 3 + 1];
    const float px = traj_zyx[m * 3 + 2];
    const float half_j = 0.5f * static_cast<float>(J);
    const int cz0 = static_cast<int>(ceilf(pz - half_j));
    const int cy0 = static_cast<int>(ceilf(py - half_j));
    const int cx0 = static_cast<int>(ceilf(px - half_j));
    const float inv_hj = 1.0f / half_j;

    float wz[8], wy[8], wx[8];
    int iz_wrap[8], iy_wrap[8], ix_wrap[8];
    for (int k = 0; k < J; ++k) {
        const float dz = static_cast<float>(cz0 + k) - pz;
        const float az = 1.0f - (dz * inv_hj) * (dz * inv_hj);
        wz[k] = (az >= 0.0f) ? (bessel_i0f(beta * sqrtf(az)) * inv_i0_beta) : 0.0f;
        iz_wrap[k] = wrap_coord(cz0 + k, Dg);

        const float dy = static_cast<float>(cy0 + k) - py;
        const float ay = 1.0f - (dy * inv_hj) * (dy * inv_hj);
        wy[k] = (ay >= 0.0f) ? (bessel_i0f(beta * sqrtf(ay)) * inv_i0_beta) : 0.0f;
        iy_wrap[k] = wrap_coord(cy0 + k, Hg);

        const float dx = static_cast<float>(cx0 + k) - px;
        const float ax = 1.0f - (dx * inv_hj) * (dx * inv_hj);
        wx[k] = (ax >= 0.0f) ? (bessel_i0f(beta * sqrtf(ax)) * inv_i0_beta) : 0.0f;
        ix_wrap[k] = wrap_coord(cx0 + k, Wg);
    }

    const int64_t plane_stride = static_cast<int64_t>(Hg) * Wg * 2;
    float* g_b = grid_f32 + b * (static_cast<int64_t>(Dg) * plane_stride);
    for (int kz = 0; kz < J; ++kz) {
        float* slice = g_b + static_cast<int64_t>(iz_wrap[kz]) * plane_stride;
        const float vr_z = vr * wz[kz];
        const float vi_z = vi * wz[kz];
        for (int ky = 0; ky < J; ++ky) {
            float* row = slice + static_cast<int64_t>(iy_wrap[ky]) * (Wg * 2);
            const float vr_zy = vr_z * wy[ky];
            const float vi_zy = vi_z * wy[ky];
            for (int kx = 0; kx < J; ++kx) {
                const float w = wx[kx];
                atomicAdd(row + ix_wrap[kx] * 2 + 0, vr_zy * w);
                atomicAdd(row + ix_wrap[kx] * 2 + 1, vi_zy * w);
            }
        }
    }
}

// =========================================================================
// 8. Batched Small-Matrix Hermitian Eigensolver
//    - 2 <= N <= 8: Parallel Brent-Luk Round-Robin Warp Jacobi (N/2 concurrent rotations)
//    - 1 or 9 <= N <= 16: Warp-Cooperative Cyclic Jacobi
// =========================================================================

template <typename Z, typename RealOut, int kWarps = 4>
__global__ void hermitian_eigh_brent_luk_kernel(const Z* __restrict__ A_in,
                                                RealOut* __restrict__ evals_out,
                                                Z* __restrict__ evecs_out,
                                                int64_t B,
                                                int N,
                                                int max_sweeps) {
    using CompT = typename std::conditional<sizeof(Z) == 16, double, float>::type;
    __shared__ CompT s_ar[kWarps][8][9];
    __shared__ CompT s_ai[kWarps][8][9];
    __shared__ CompT s_vr[kWarps][8][9];
    __shared__ CompT s_vi[kWarps][8][9];
    __shared__ CompT s_c[kWarps][4];
    __shared__ CompT s_sur[kWarps][4];
    __shared__ CompT s_sui[kWarps][4];
    __shared__ int s_do[kWarps][4];
    __shared__ int s_p[kWarps][4];
    __shared__ int s_q[kWarps][4];

    const int lane = threadIdx.x;  // 0..31
    const int warp = threadIdx.y;  // 0..kWarps-1
    const int64_t b = static_cast<int64_t>(blockIdx.x) * kWarps + warp;
    if (b >= B) return;

    const Z* Ab = A_in + b * (N * N);
    for (int idx = lane; idx < N * N; idx += 32) {
        const int r = idx / N;
        const int c = idx - r * N;
        const auto a_rc = cplx::internal::cplx_io<Z>::load(Ab + r * N + c);
        const auto a_cr = cplx::internal::cplx_io<Z>::load(Ab + c * N + r);
        s_ar[warp][r][c] = CompT(0.5) * (static_cast<CompT>(a_rc.re) + static_cast<CompT>(a_cr.re));
        s_ai[warp][r][c] = (r == c) ? CompT(0) : CompT(0.5) * (static_cast<CompT>(a_rc.im) - static_cast<CompT>(a_cr.im));
        s_vr[warp][r][c] = (r == c) ? CompT(1) : CompT(0);
        s_vi[warp][r][c] = CompT(0);
    }
    __syncwarp();

    const int M = (N + 1) & ~1;      // even in {2, 4, 6, 8}
    const int n_pairs = M >> 1;      // in {1, 2, 3, 4}
    const int n_rounds = M - 1;      // in {1, 3, 5, 7}
    int top[4], bot[4];
    for (int j = 0; j < n_pairs; ++j) {
        top[j] = 2 * j;
        bot[j] = 2 * j + 1;
    }

    const CompT eps_tol = (sizeof(CompT) == 8) ? CompT(1e-14) : CompT(1e-7f);
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        int any_rot_sweep = 0;
        for (int rnd = 0; rnd < n_rounds; ++rnd) {
            if (lane < n_pairs) {
                int p = top[lane];
                int q = bot[lane];
                if (p > q) { int tmp = p; p = q; q = tmp; }
                s_p[warp][lane] = p;
                s_q[warp][lane] = q;
                int do_rot = 0;
                CompT c_rot = CompT(1), su_r = CompT(0), su_i = CompT(0);
                if (p < N && q < N) {
                    const CompT app = s_ar[warp][p][p];
                    const CompT aqq = s_ar[warp][q][q];
                    const CompT zr = s_ar[warp][p][q];
                    const CompT zi = s_ai[warp][p][q];
                    const CompT r = hypot(zr, zi);
                    const CompT scale_ref = fabs(app) + fabs(aqq);
                    if (r > eps_tol * (scale_ref > CompT(1) ? scale_ref : CompT(1))) {
                        const CompT ur = zr / r;
                        const CompT ui = zi / r;
                        const CompT tau = (aqq - app) / (CompT(2) * r);
                        const CompT t = (tau >= CompT(0) ? CompT(1) : CompT(-1)) / (fabs(tau) + sqrt(CompT(1) + tau * tau));
                        c_rot = CompT(1) / sqrt(CompT(1) + t * t);
                        const CompT s = t * c_rot;
                        su_r = s * ur;
                        su_i = s * ui;
                        do_rot = 1;
                    }
                }
                s_c[warp][lane] = c_rot;
                s_sur[warp][lane] = su_r;
                s_sui[warp][lane] = su_i;
                s_do[warp][lane] = do_rot;
            }
            __syncwarp();

            const unsigned active_mask = __ballot_sync(0xffffffffu, (lane < n_pairs) && (s_do[warp][lane] != 0));
            if (active_mask != 0u) {
                any_rot_sweep = 1;
                // Step 1: Right-multiply A <- A * J and V <- V * J across ALL n_pairs * N entries in parallel!
                // Because pairs (p_j, q_j) are disjoint, all column pairs update with zero data races.
                const int total_work = n_pairs * N;
                if (lane < total_work) {
                    const int pair_id = lane / N;
                    const int k = lane - pair_id * N;
                    if (s_do[warp][pair_id]) {
                        const int p = s_p[warp][pair_id];
                        const int q = s_q[warp][pair_id];
                        const CompT c_rot = s_c[warp][pair_id];
                        const CompT su_r = s_sur[warp][pair_id];
                        const CompT su_i = s_sui[warp][pair_id];

                        // V[:, p] = c*V[:, p] - conj(su)*V[:, q], V[:, q] = su*V[:, p] + c*V[:, q]
                        const CompT vpr = s_vr[warp][k][p], vpi = s_vi[warp][k][p];
                        const CompT vqr = s_vr[warp][k][q], vqi = s_vi[warp][k][q];
                        s_vr[warp][k][p] = c_rot * vpr - (su_r * vqr + su_i * vqi);
                        s_vi[warp][k][p] = c_rot * vpi - (su_r * vqi - su_i * vqr);
                        s_vr[warp][k][q] = (su_r * vpr - su_i * vpi) + c_rot * vqr;
                        s_vi[warp][k][q] = (su_r * vpi + su_i * vpr) + c_rot * vqi;

                        // A[:, p] and A[:, q]
                        const CompT apr = s_ar[warp][k][p], api = s_ai[warp][k][p];
                        const CompT aqr = s_ar[warp][k][q], aqi = s_ai[warp][k][q];
                        s_ar[warp][k][p] = c_rot * apr - (su_r * aqr + su_i * aqi);
                        s_ai[warp][k][p] = c_rot * api - (su_r * aqi - su_i * aqr);
                        s_ar[warp][k][q] = (su_r * apr - su_i * api) + c_rot * aqr;
                        s_ai[warp][k][q] = (su_r * api + su_i * apr) + c_rot * aqi;
                    }
                }
                __syncwarp();

                // Step 2: Left-multiply A <- J^H * A across ALL n_pairs * N entries in parallel!
                // J^H rows: row_p' = c*row_p - su*row_q, row_q' = conj(su)*row_p + c*row_q
                if (lane < total_work) {
                    const int pair_id = lane / N;
                    const int k = lane - pair_id * N;
                    if (s_do[warp][pair_id]) {
                        const int p = s_p[warp][pair_id];
                        const int q = s_q[warp][pair_id];
                        const CompT c_rot = s_c[warp][pair_id];
                        const CompT su_r = s_sur[warp][pair_id];
                        const CompT su_i = s_sui[warp][pair_id];

                        const CompT apr = s_ar[warp][p][k], api = s_ai[warp][p][k];
                        const CompT aqr = s_ar[warp][q][k], aqi = s_ai[warp][q][k];
                        // su * a_qk = (su_r*aqr - su_i*aqi) + i*(su_r*aqi + su_i*aqr)
                        // conj(su) * a_pk = (su_r*apr + su_i*api) + i*(su_r*api - su_i*apr)
                        s_ar[warp][p][k] = c_rot * apr - (su_r * aqr - su_i * aqi);
                        s_ai[warp][p][k] = c_rot * api - (su_r * aqi + su_i * aqr);
                        s_ar[warp][q][k] = (su_r * apr + su_i * api) + c_rot * aqr;
                        s_ai[warp][q][k] = (su_r * api - su_i * apr) + c_rot * aqi;
                    }
                }
                __syncwarp();

                // Enforce exact zero on annihilated diagonal-imaginary & (p, q) entries
                if (lane < n_pairs && s_do[warp][lane]) {
                    const int p = s_p[warp][lane];
                    const int q = s_q[warp][lane];
                    s_ai[warp][p][p] = CompT(0);
                    s_ai[warp][q][q] = CompT(0);
                    s_ar[warp][p][q] = CompT(0); s_ai[warp][p][q] = CompT(0);
                    s_ar[warp][q][p] = CompT(0); s_ai[warp][q][p] = CompT(0);
                }
                __syncwarp();
            }

            // Round-robin Brent-Luk tournament shift (top[0] fixed at 0)
            if (n_pairs > 1) {
                const int saved_bot0 = bot[0];
                const int saved_top_last = top[n_pairs - 1];
                for (int j = n_pairs - 1; j >= 2; --j) top[j] = top[j - 1];
                top[1] = saved_bot0;
                for (int j = 0; j < n_pairs - 1; ++j) bot[j] = bot[j + 1];
                bot[n_pairs - 1] = saved_top_last;
            }
        }
        if (!any_rot_sweep) break;
    }

    __shared__ int s_order[kWarps][8];
    if (lane == 0) {
        for (int i = 0; i < N; ++i) s_order[warp][i] = i;
        for (int i = 1; i < N; ++i) {
            const int key = s_order[warp][i];
            const CompT val = s_ar[warp][key][key];
            int j = i - 1;
            while (j >= 0 && s_ar[warp][s_order[warp][j]][s_order[warp][j]] > val) {
                s_order[warp][j + 1] = s_order[warp][j];
                --j;
            }
            s_order[warp][j + 1] = key;
        }
    }
    __syncwarp();

    RealOut* eb = evals_out + b * N;
    Z* vb = evecs_out + b * (N * N);
    if (lane < N) {
        const int src = s_order[warp][lane];
        eb[lane] = static_cast<RealOut>(s_ar[warp][src][src]);
    }
    for (int idx = lane; idx < N * N; idx += 32) {
        const int r = idx / N;
        const int c = idx - r * N;
        const int src_c = s_order[warp][c];
        if constexpr (sizeof(Z) == 16) {
            cplx::internal::cplx_io<Z>::store(vb + idx, cplx::cdouble(s_vr[warp][r][src_c], s_vi[warp][r][src_c]));
        } else {
            cplx::internal::cplx_io<Z>::store(vb + idx, cplx::cfloat(static_cast<float>(s_vr[warp][r][src_c]),
                                                                     static_cast<float>(s_vi[warp][r][src_c])));
        }
    }
}

template <typename Z, typename RealOut, int kWarps = 4>
__global__ void hermitian_eigh_warp_kernel(const Z* __restrict__ A_in,
                                           RealOut* __restrict__ evals_out,
                                           Z* __restrict__ evecs_out,
                                           int64_t B,
                                           int N,
                                           int max_sweeps) {
    using CompT = typename std::conditional<sizeof(Z) == 16, double, float>::type;
    __shared__ CompT s_ar[kWarps][16][16];
    __shared__ CompT s_ai[kWarps][16][16];
    __shared__ CompT s_vr[kWarps][16][16];
    __shared__ CompT s_vi[kWarps][16][16];

    const int lane = threadIdx.x;  // 0..31
    const int warp = threadIdx.y;  // 0..kWarps-1
    const int64_t b = static_cast<int64_t>(blockIdx.x) * kWarps + warp;
    if (b >= B) return;

    const Z* Ab = A_in + b * (N * N);
    // Load Hermitian A (symmetrize (A + A^H)/2) and initialize V = I
    for (int idx = lane; idx < N * N; idx += 32) {
        const int r = idx / N;
        const int c = idx - r * N;
        const auto a_rc = cplx::internal::cplx_io<Z>::load(Ab + r * N + c);
        const auto a_cr = cplx::internal::cplx_io<Z>::load(Ab + c * N + r);
        s_ar[warp][r][c] = CompT(0.5) * (static_cast<CompT>(a_rc.re) + static_cast<CompT>(a_cr.re));
        s_ai[warp][r][c] = (r == c) ? CompT(0) : CompT(0.5) * (static_cast<CompT>(a_rc.im) - static_cast<CompT>(a_cr.im));
        s_vr[warp][r][c] = (r == c) ? CompT(1) : CompT(0);
        s_vi[warp][r][c] = CompT(0);
    }
    __syncwarp();

    const CompT eps_tol = (sizeof(CompT) == 8) ? CompT(1e-14) : CompT(1e-7f);
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        CompT max_off = CompT(0);
        for (int p = 0; p < N - 1; ++p) {
            for (int q = p + 1; q < N; ++q) {
                CompT c_rot = CompT(1), su_r = CompT(0), su_i = CompT(0);
                CompT new_app = CompT(0), new_aqq = CompT(0);
                int do_rot = 0;
                if (lane == 0) {
                    const CompT app = s_ar[warp][p][p];
                    const CompT aqq = s_ar[warp][q][q];
                    const CompT zr = s_ar[warp][p][q];
                    const CompT zi = s_ai[warp][p][q];
                    const CompT r = hypot(zr, zi);
                    if (r > max_off) max_off = r;
                    const CompT scale_ref = fabs(app) + fabs(aqq);
                    if (r > eps_tol * (scale_ref > CompT(1) ? scale_ref : CompT(1))) {
                        const CompT ur = zr / r;
                        const CompT ui = zi / r;
                        const CompT tau = (aqq - app) / (CompT(2) * r);
                        const CompT t = (tau >= CompT(0) ? CompT(1) : CompT(-1)) / (fabs(tau) + sqrt(CompT(1) + tau * tau));
                        c_rot = CompT(1) / sqrt(CompT(1) + t * t);
                        const CompT s = t * c_rot;
                        su_r = s * ur;
                        su_i = s * ui;
                        new_app = app - t * r;
                        new_aqq = aqq + t * r;
                        do_rot = 1;
                    }
                }
                do_rot = __shfl_sync(0xffffffffu, do_rot, 0);
                if (!do_rot) continue;
                c_rot = __shfl_sync(0xffffffffu, c_rot, 0);
                su_r = __shfl_sync(0xffffffffu, su_r, 0);
                su_i = __shfl_sync(0xffffffffu, su_i, 0);

                // Parallel update over all rows k in [0..N-1]
                if (lane < N) {
                    const int k = lane;
                    // V'[:, p] = c*V[:, p] - conj(s*u)*V[:, q], V'[:, q] = (s*u)*V[:, p] + c*V[:, q]
                    const CompT vpr = s_vr[warp][k][p], vpi = s_vi[warp][k][p];
                    const CompT vqr = s_vr[warp][k][q], vqi = s_vi[warp][k][q];
                    // conj(s*u) = (su_r, -su_i)
                    s_vr[warp][k][p] = c_rot * vpr - (su_r * vqr + su_i * vqi);
                    s_vi[warp][k][p] = c_rot * vpi - (su_r * vqi - su_i * vqr);
                    s_vr[warp][k][q] = (su_r * vpr - su_i * vpi) + c_rot * vqr;
                    s_vi[warp][k][q] = (su_r * vpi + su_i * vpr) + c_rot * vqi;

                    if (k != p && k != q) {
                        const CompT apr = s_ar[warp][k][p], api = s_ai[warp][k][p];
                        const CompT aqr = s_ar[warp][k][q], aqi = s_ai[warp][k][q];
                        const CompT npr = c_rot * apr - (su_r * aqr + su_i * aqi);
                        const CompT npi = c_rot * api - (su_r * aqi - su_i * aqr);
                        const CompT nqr = (su_r * apr - su_i * api) + c_rot * aqr;
                        const CompT nqi = (su_r * api + su_i * apr) + c_rot * aqi;
                        s_ar[warp][k][p] = npr; s_ai[warp][k][p] = npi;
                        s_ar[warp][p][k] = npr; s_ai[warp][p][k] = -npi;
                        s_ar[warp][k][q] = nqr; s_ai[warp][k][q] = nqi;
                        s_ar[warp][q][k] = nqr; s_ai[warp][q][k] = -nqi;
                    }
                }
                if (lane == 0) {
                    s_ar[warp][p][p] = new_app; s_ai[warp][p][p] = CompT(0);
                    s_ar[warp][q][q] = new_aqq; s_ai[warp][q][q] = CompT(0);
                    s_ar[warp][p][q] = CompT(0); s_ai[warp][p][q] = CompT(0);
                    s_ar[warp][q][p] = CompT(0); s_ai[warp][q][p] = CompT(0);
                }
                __syncwarp();
            }
        }
        const int done = __shfl_sync(0xffffffffu, (max_off <= eps_tol) ? 1 : 0, 0);
        if (done) break;
    }

    // Sort eigenvalues ascending (indices 0..N-1) in lane 0
    __shared__ int s_order[kWarps][16];
    if (lane == 0) {
        for (int i = 0; i < N; ++i) s_order[warp][i] = i;
        for (int i = 1; i < N; ++i) {
            const int key = s_order[warp][i];
            const CompT val = s_ar[warp][key][key];
            int j = i - 1;
            while (j >= 0 && s_ar[warp][s_order[warp][j]][s_order[warp][j]] > val) {
                s_order[warp][j + 1] = s_order[warp][j];
                --j;
            }
            s_order[warp][j + 1] = key;
        }
    }
    __syncwarp();

    RealOut* eb = evals_out + b * N;
    Z* vb = evecs_out + b * (N * N);
    if (lane < N) {
        const int src = s_order[warp][lane];
        eb[lane] = static_cast<RealOut>(s_ar[warp][src][src]);
    }
    for (int idx = lane; idx < N * N; idx += 32) {
        const int r = idx / N;
        const int c = idx - r * N;
        const int src_c = s_order[warp][c];
        if constexpr (sizeof(Z) == 16) {
            cplx::internal::cplx_io<Z>::store(vb + idx, cplx::cdouble(s_vr[warp][r][src_c], s_vi[warp][r][src_c]));
        } else {
            cplx::internal::cplx_io<Z>::store(vb + idx, cplx::cfloat(static_cast<float>(s_vr[warp][r][src_c]),
                                                                     static_cast<float>(s_vi[warp][r][src_c])));
        }
    }
}

// =========================================================================
// 9. Polar / Phase-Amplitude Complex Quantization & Dequantization
// =========================================================================

template <typename Z>
__global__ void polar_quantize_kernel(const Z* __restrict__ z,
                                      uint8_t* __restrict__ codes,
                                      float* __restrict__ scales,
                                      int64_t num_groups,
                                      int group_size,
                                      int mode) {
    // 1 warp per group (or multiple elements per lane for large group_size)
    const int64_t g = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (g >= num_groups) return;
    const int lane = threadIdx.x & 31;
    const int64_t base = g * group_size;

    float max_mag = 0.0f;
    if (mode != 2) {
        for (int i = lane; i < group_size; i += 32) {
            const auto zv = cplx::internal::cplx_io<Z>::load(z + base + i);
            const float re = static_cast<float>(zv.re), im = static_cast<float>(zv.im);
            const float mag = hypotf(re, im);
            if (mag > max_mag) max_mag = mag;
        }
        for (int off = 16; off > 0; off >>= 1) {
            max_mag = fmaxf(max_mag, __shfl_xor_sync(0xffffffffu, max_mag, off));
        }
    } else {
        max_mag = 1.0f;
    }
    if (lane == 0) scales[g] = max_mag;
    const float inv_s = (max_mag > 1e-12f) ? (1.0f / max_mag) : 0.0f;
    constexpr float kInvTwoPi = 0.15915494309189533577f;

    for (int i = lane; i < group_size; i += 32) {
        const auto zv = cplx::internal::cplx_io<Z>::load(z + base + i);
        const float re = static_cast<float>(zv.re), im = static_cast<float>(zv.im);
        float ang = atan2f(im, re) * kInvTwoPi;  // [-0.5, 0.5]
        if (ang < 0.0f) ang += 1.0f;             // [0, 1)
        if (mode == 0) {
            // 8-bit polar: high 4 bits = mag [0..15], low 4 bits = phase [0..15]
            const float mag_n = fminf(1.0f, hypotf(re, im) * inv_s);
            const int mq = static_cast<int>(rintf(mag_n * 15.0f));
            const int pq = static_cast<int>(rintf(ang * 16.0f)) & 15;
            codes[base + i] = static_cast<uint8_t>(((mq & 15) << 4) | pq);
        } else if (mode == 1) {
            // 16-bit polar: byte 0 = 8-bit mag [0..255], byte 1 = 8-bit phase [0..255]
            const float mag_n = fminf(1.0f, hypotf(re, im) * inv_s);
            const int mq = static_cast<int>(rintf(mag_n * 255.0f));
            const int pq = static_cast<int>(rintf(ang * 256.0f)) & 255;
            codes[(base + i) * 2 + 0] = static_cast<uint8_t>(mq & 255);
            codes[(base + i) * 2 + 1] = static_cast<uint8_t>(pq & 255);
        } else {
            // 8-bit phase-only (unit circle)
            const int pq = static_cast<int>(rintf(ang * 256.0f)) & 255;
            codes[base + i] = static_cast<uint8_t>(pq);
        }
    }
}

template <typename Z>
__global__ void polar_dequantize_kernel(const uint8_t* __restrict__ codes,
                                        const float* __restrict__ scales,
                                        Z* __restrict__ out_z,
                                        int64_t total_n,
                                        int group_size,
                                        int mode) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_n) return;
    const int64_t g = idx / group_size;
    float mag = 1.0f;
    float cycles = 0.0f;
    if (mode == 0) {
        const uint8_t b = codes[idx];
        mag = (static_cast<float>(b >> 4) * (1.0f / 15.0f)) * scales[g];
        cycles = static_cast<float>(b & 15) * (1.0f / 16.0f);
    } else if (mode == 1) {
        const uint8_t mq = codes[idx * 2 + 0];
        const uint8_t pq = codes[idx * 2 + 1];
        mag = (static_cast<float>(mq) * (1.0f / 255.0f)) * scales[g];
        cycles = static_cast<float>(pq) * (1.0f / 256.0f);
    } else {
        cycles = static_cast<float>(codes[idx]) * (1.0f / 256.0f);
    }
    float s, c;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13050)
    __sincos2pif(cycles, &s, &c);
#else
    sincospif(2.0f * cycles, &s, &c);
#endif
    cplx::internal::cplx_io<Z>::store(out_z + idx, cplx::cfloat(mag * c, mag * s));
}

// =========================================================================
// 10. Fused Shared-Memory Radix-2 1D Spectral Filter: ifft(fft(x) * h_ft)
// =========================================================================

template <typename Z, int kL, int kLogL>
__global__ void spectral_filter_1d_fused_kernel(const Z* __restrict__ x,
                                                const Z* __restrict__ h_ft,
                                                Z* __restrict__ out_y,
                                                int64_t B,
                                                int64_t C,
                                                int h_mode) {
    // 1 block per (b, c) row; kL/2 threads per block; zero global-memory round-trips!
    __shared__ float s_re[kL];
    __shared__ float s_im[kL];

    const int64_t row = blockIdx.x;
    if (row >= B * C) return;
    const int tid = threadIdx.x;  // 0 .. kL/2 - 1
    const Z* x_row = x + row * kL;
    const Z* h_row = (h_mode == 0) ? h_ft
                   : ((h_mode == 1) ? (h_ft + (row % C) * kL) : (h_ft + row * kL));

    // Bit-reversed load into SMEM
    const int i0 = tid;
    const int i1 = tid + (kL >> 1);
    const int r0 = __brev(static_cast<unsigned int>(i0)) >> (32 - kLogL);
    const int r1 = __brev(static_cast<unsigned int>(i1)) >> (32 - kLogL);
    const auto v0 = cplx::internal::cplx_io<Z>::load(x_row + i0);
    const auto v1 = cplx::internal::cplx_io<Z>::load(x_row + i1);
    s_re[r0] = static_cast<float>(v0.re); s_im[r0] = static_cast<float>(v0.im);
    s_re[r1] = static_cast<float>(v1.re); s_im[r1] = static_cast<float>(v1.im);
    __syncthreads();

    // Forward radix-2 Cooley-Tukey FFT in SMEM
    #pragma unroll
    for (int stage = 0; stage < kLogL; ++stage) {
        const int half = 1 << stage;
        const int span = half << 1;
        const int group = tid >> stage;
        const int j = tid & (half - 1);
        const int a_idx = group * span + j;
        const int b_idx = a_idx + half;
        float wr, wi;
        sincospif(-static_cast<float>(j) / static_cast<float>(half), &wi, &wr);
        const float ar = s_re[a_idx], ai = s_im[a_idx];
        const float br = s_re[b_idx], bi = s_im[b_idx];
        const float tr = wr * br - wi * bi;
        const float ti = wr * bi + wi * br;
        s_re[a_idx] = ar + tr; s_im[a_idx] = ai + ti;
        s_re[b_idx] = ar - tr; s_im[b_idx] = ai - ti;
        __syncthreads();
    }

    // Pointwise spectral multiply in SMEM + bit-reverse permutation for IFFT
    const auto h0 = cplx::internal::cplx_io<Z>::load(h_row + i0);
    const auto h1 = cplx::internal::cplx_io<Z>::load(h_row + i1);
    const float xr0 = s_re[i0], xi0 = s_im[i0];
    const float xr1 = s_re[i1], xi1 = s_im[i1];
    const float p0r = xr0 * static_cast<float>(h0.re) - xi0 * static_cast<float>(h0.im);
    const float p0i = xr0 * static_cast<float>(h0.im) + xi0 * static_cast<float>(h0.re);
    const float p1r = xr1 * static_cast<float>(h1.re) - xi1 * static_cast<float>(h1.im);
    const float p1i = xr1 * static_cast<float>(h1.im) + xi1 * static_cast<float>(h1.re);
    __syncthreads();
    s_re[r0] = p0r; s_im[r0] = p0i;
    s_re[r1] = p1r; s_im[r1] = p1i;
    __syncthreads();

    // Inverse radix-2 Cooley-Tukey IFFT in SMEM
    #pragma unroll
    for (int stage = 0; stage < kLogL; ++stage) {
        const int half = 1 << stage;
        const int span = half << 1;
        const int group = tid >> stage;
        const int j = tid & (half - 1);
        const int a_idx = group * span + j;
        const int b_idx = a_idx + half;
        float wr, wi;
        sincospif(static_cast<float>(j) / static_cast<float>(half), &wi, &wr);
        const float ar = s_re[a_idx], ai = s_im[a_idx];
        const float br = s_re[b_idx], bi = s_im[b_idx];
        const float tr = wr * br - wi * bi;
        const float ti = wr * bi + wi * br;
        s_re[a_idx] = ar + tr; s_im[a_idx] = ai + ti;
        s_re[b_idx] = ar - tr; s_im[b_idx] = ai - ti;
        __syncthreads();
    }

    constexpr float kInvL = 1.0f / static_cast<float>(kL);
    Z* out_row = out_y + row * kL;
    cplx::internal::cplx_io<Z>::store(out_row + i0, cplx::cfloat(s_re[i0] * kInvL, s_im[i0] * kInvL));
    cplx::internal::cplx_io<Z>::store(out_row + i1, cplx::cfloat(s_re[i1] * kInvL, s_im[i1] * kInvL));
}

inline float host_bessel_i0(float beta) {
    double sum = 1.0, term = 1.0;
    const double y2 = 0.25 * static_cast<double>(beta) * static_cast<double>(beta);
    for (int k = 1; k < 40; ++k) {
        term *= y2 / (static_cast<double>(k) * static_cast<double>(k));
        sum += term;
        if (term < 1e-14 * sum) break;
    }
    return static_cast<float>(sum);
}

}  // namespace

extern "C" {

CPLX_API int32_t cplx_nufft3d_interp(const cplx_tensor_desc_t* grid,
                                     const cplx_tensor_desc_t* traj_zyx,
                                     const cplx_tensor_desc_t* out_vals,
                                     int32_t J,
                                     float beta,
                                     void* stream_ptr) {
    int64_t ng = 0, nt = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(grid, "grid", ng) ||
        !cplx::internal::validate_contiguous_tensor(traj_zyx, "traj_zyx", nt) ||
        !cplx::internal::validate_contiguous_tensor(out_vals, "out_vals", no)) return -1;
    if (grid->ndim != 4 || traj_zyx->ndim != 2 || traj_zyx->shape[1] != 3 ||
        traj_zyx->dtype != CPLX_DTYPE_F32 || out_vals->ndim != 2 ||
        out_vals->shape[0] != grid->shape[0] || out_vals->shape[1] != traj_zyx->shape[0] ||
        grid->dtype != out_vals->dtype) {
        return cplx::internal::fail("nufft3d_interp expects grid[B,Dg,Hg,Wg], traj[M,3] f32, out[B,M]");
    }
    if (J < 2 || J > 8) return cplx::internal::fail("nufft3d_interp requires 2 <= J <= 8");
    if (no == 0) return 0;
    const float inv_i0 = 1.0f / host_bessel_i0(beta);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(grid->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        nufft3d_interp_kernel<Z><<<grid_for(no), 256, 0, stream>>>(
            reinterpret_cast<const Z*>(grid->data), reinterpret_cast<const float*>(traj_zyx->data),
            reinterpret_cast<Z*>(out_vals->data),
            grid->shape[0], static_cast<int>(grid->shape[1]), static_cast<int>(grid->shape[2]),
            static_cast<int>(grid->shape[3]), traj_zyx->shape[0], J, beta, inv_i0);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "nufft3d_interp_kernel");
    });
}

CPLX_API int32_t cplx_nufft3d_spread(const cplx_tensor_desc_t* vals,
                                     const cplx_tensor_desc_t* traj_zyx,
                                     const cplx_tensor_desc_t* out_grid,
                                     int32_t J,
                                     float beta,
                                     void* stream_ptr) {
    int64_t nv = 0, nt = 0, ng = 0;
    if (!cplx::internal::validate_contiguous_tensor(vals, "vals", nv) ||
        !cplx::internal::validate_contiguous_tensor(traj_zyx, "traj_zyx", nt) ||
        !cplx::internal::validate_contiguous_tensor(out_grid, "out_grid", ng)) return -1;
    if (vals->ndim != 2 || traj_zyx->ndim != 2 || traj_zyx->shape[1] != 3 ||
        traj_zyx->dtype != CPLX_DTYPE_F32 || out_grid->ndim != 4 ||
        out_grid->shape[0] != vals->shape[0] || vals->shape[1] != traj_zyx->shape[0] ||
        vals->dtype != out_grid->dtype) {
        return cplx::internal::fail("nufft3d_spread expects vals[B,M], traj[M,3] f32, out_grid[B,Dg,Hg,Wg]");
    }
    if (J < 2 || J > 8) return cplx::internal::fail("nufft3d_spread requires 2 <= J <= 8");
    if (ng == 0) return 0;
    const float inv_i0 = 1.0f / host_bessel_i0(beta);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool direct_cf32 = (out_grid->dtype == CPLX_DTYPE_CFLOAT);
    float* g_buf = nullptr;
    if (direct_cf32) {
        g_buf = reinterpret_cast<float*>(out_grid->data);
    } else {
        const cudaError_t aerr = cudaMallocAsync(&g_buf, static_cast<size_t>(ng * 2) * sizeof(float), stream);
        if (aerr != cudaSuccess) return cplx::internal::fail_cuda(aerr, "nufft3d_spread_alloc");
    }
    cudaMemsetAsync(g_buf, 0, static_cast<size_t>(ng * 2) * sizeof(float), stream);

    const int32_t rc = dispatch_cplx(vals->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (nv > 0) {
            nufft3d_spread_kernel<Z><<<grid_for(nv), 256, 0, stream>>>(
                reinterpret_cast<const Z*>(vals->data), reinterpret_cast<const float*>(traj_zyx->data),
                g_buf, vals->shape[0], static_cast<int>(out_grid->shape[1]), static_cast<int>(out_grid->shape[2]),
                static_cast<int>(out_grid->shape[3]), vals->shape[1], J, beta, inv_i0);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "nufft3d_spread_kernel");
        }
        if (!direct_cf32) {
            copy_f32_pairs_kernel<Z><<<grid_for(ng), 256, 0, stream>>>(g_buf, reinterpret_cast<Z*>(out_grid->data), ng);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "nufft3d_spread_copy");
        }
        return 0;
    });
    if (!direct_cf32) cudaFreeAsync(g_buf, stream);
    return rc;
}

CPLX_API int32_t cplx_hermitian_eigh(const cplx_tensor_desc_t* A,
                                     const cplx_tensor_desc_t* out_evals,
                                     const cplx_tensor_desc_t* out_evecs,
                                     int32_t max_sweeps,
                                     void* stream_ptr) {
    int64_t na = 0, nw = 0, nv = 0;
    if (!cplx::internal::validate_contiguous_tensor(A, "A", na) ||
        !cplx::internal::validate_contiguous_tensor(out_evals, "out_evals", nw) ||
        !cplx::internal::validate_contiguous_tensor(out_evecs, "out_evecs", nv)) return -1;
    if (A->ndim != 3 || A->shape[1] != A->shape[2] || !cplx::internal::same_shape(A, out_evecs) ||
        A->dtype != out_evecs->dtype || out_evals->ndim != 2 ||
        out_evals->shape[0] != A->shape[0] || out_evals->shape[1] != A->shape[1]) {
        return cplx::internal::fail("hermitian_eigh expects A[B,N,N], evals[B,N], evecs[B,N,N]");
    }
    const int64_t B = A->shape[0], N = A->shape[1];
    if (N < 1 || N > 16) return cplx::internal::fail("hermitian_eigh warp kernel supports 1 <= N <= 16");
    if (B == 0) return 0;
    const int sweeps = (max_sweeps > 0) ? max_sweeps : 15;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int kWarps = 4;
    const dim3 threads(32, kWarps);
    const unsigned int blocks = static_cast<unsigned int>((B + kWarps - 1) / kWarps);
    return dispatch_cplx(A->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (N >= 2 && N <= 8) {
            if (out_evals->dtype == CPLX_DTYPE_F64) {
                hermitian_eigh_brent_luk_kernel<Z, double, kWarps><<<blocks, threads, 0, stream>>>(
                    reinterpret_cast<const Z*>(A->data), reinterpret_cast<double*>(out_evals->data),
                    reinterpret_cast<Z*>(out_evecs->data), B, static_cast<int>(N), sweeps);
            } else if (out_evals->dtype == CPLX_DTYPE_F32) {
                hermitian_eigh_brent_luk_kernel<Z, float, kWarps><<<blocks, threads, 0, stream>>>(
                    reinterpret_cast<const Z*>(A->data), reinterpret_cast<float*>(out_evals->data),
                    reinterpret_cast<Z*>(out_evecs->data), B, static_cast<int>(N), sweeps);
            } else {
                return cplx::internal::fail("hermitian_eigh out_evals must be f32 or f64");
            }
            const cudaError_t err = cudaGetLastError();
            return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "hermitian_eigh_brent_luk_kernel");
        }
        if (out_evals->dtype == CPLX_DTYPE_F64) {
            hermitian_eigh_warp_kernel<Z, double, kWarps><<<blocks, threads, 0, stream>>>(
                reinterpret_cast<const Z*>(A->data), reinterpret_cast<double*>(out_evals->data),
                reinterpret_cast<Z*>(out_evecs->data), B, static_cast<int>(N), sweeps);
        } else if (out_evals->dtype == CPLX_DTYPE_F32) {
            hermitian_eigh_warp_kernel<Z, float, kWarps><<<blocks, threads, 0, stream>>>(
                reinterpret_cast<const Z*>(A->data), reinterpret_cast<float*>(out_evals->data),
                reinterpret_cast<Z*>(out_evecs->data), B, static_cast<int>(N), sweeps);
        } else {
            return cplx::internal::fail("hermitian_eigh out_evals must be f32 or f64");
        }
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "hermitian_eigh_warp_kernel");
    });
}

CPLX_API int32_t cplx_polar_quantize(const cplx_tensor_desc_t* z,
                                     const cplx_tensor_desc_t* out_codes,
                                     const cplx_tensor_desc_t* out_scales,
                                     int32_t group_size,
                                     int32_t mode,
                                     void* stream_ptr) {
    int64_t nz = 0, nc = 0, ns = 0;
    if (!cplx::internal::validate_contiguous_tensor(z, "z", nz) ||
        !cplx::internal::validate_contiguous_tensor(out_codes, "out_codes", nc) ||
        !cplx::internal::validate_contiguous_tensor(out_scales, "out_scales", ns)) return -1;
    if (group_size <= 0 || mode < 0 || mode > 2 || out_codes->dtype != CPLX_DTYPE_U8 || out_scales->dtype != CPLX_DTYPE_F32) {
        return cplx::internal::fail("polar_quantize invalid group_size, mode, or output dtypes");
    }
    if ((nz % group_size) != 0 || ns != (nz / group_size)) {
        return cplx::internal::fail("polar_quantize numel/group_size/scales mismatch");
    }
    const int64_t expected_codes = (mode == 1) ? (nz * 2) : nz;
    if (nc != expected_codes) return cplx::internal::fail("polar_quantize out_codes size mismatch");
    if (nz == 0) return 0;
    const int64_t num_groups = ns;
    const int warps_per_blk = 4;
    const unsigned int blocks = static_cast<unsigned int>((num_groups + warps_per_blk - 1) / warps_per_blk);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        polar_quantize_kernel<Z><<<blocks, warps_per_blk * 32, 0, stream>>>(
            reinterpret_cast<const Z*>(z->data), reinterpret_cast<uint8_t*>(out_codes->data),
            reinterpret_cast<float*>(out_scales->data), num_groups, group_size, mode);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "polar_quantize_kernel");
    });
}

CPLX_API int32_t cplx_polar_dequantize(const cplx_tensor_desc_t* codes,
                                       const cplx_tensor_desc_t* scales,
                                       const cplx_tensor_desc_t* out_z,
                                       int32_t group_size,
                                       int32_t mode,
                                       void* stream_ptr) {
    int64_t nc = 0, ns = 0, nz = 0;
    if (!cplx::internal::validate_contiguous_tensor(codes, "codes", nc) ||
        !cplx::internal::validate_contiguous_tensor(scales, "scales", ns) ||
        !cplx::internal::validate_contiguous_tensor(out_z, "out_z", nz)) return -1;
    if (group_size <= 0 || mode < 0 || mode > 2 || codes->dtype != CPLX_DTYPE_U8 || scales->dtype != CPLX_DTYPE_F32) {
        return cplx::internal::fail("polar_dequantize invalid group_size, mode, or input dtypes");
    }
    if ((nz % group_size) != 0 || ns != (nz / group_size)) {
        return cplx::internal::fail("polar_dequantize numel/group_size/scales mismatch");
    }
    const int64_t expected_codes = (mode == 1) ? (nz * 2) : nz;
    if (nc != expected_codes) return cplx::internal::fail("polar_dequantize codes size mismatch");
    if (nz == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_cplx(out_z->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        polar_dequantize_kernel<Z><<<grid_for(nz), 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(codes->data), reinterpret_cast<const float*>(scales->data),
            reinterpret_cast<Z*>(out_z->data), nz, group_size, mode);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "polar_dequantize_kernel");
    });
}

CPLX_API int32_t cplx_spectral_filter_1d_fused(const cplx_tensor_desc_t* x,
                                               const cplx_tensor_desc_t* h_ft,
                                               const cplx_tensor_desc_t* out_y,
                                               void* stream_ptr) {
    int64_t nx = 0, nh = 0, ny = 0;
    if (!cplx::internal::validate_contiguous_tensor(x, "x", nx) ||
        !cplx::internal::validate_contiguous_tensor(h_ft, "h_ft", nh) ||
        !cplx::internal::validate_contiguous_tensor(out_y, "out_y", ny)) return -1;
    if (x->ndim != 3 || !cplx::internal::same_shape(x, out_y) ||
        x->dtype != h_ft->dtype || x->dtype != out_y->dtype) {
        return cplx::internal::fail("spectral_filter_1d_fused expects x[B,C,L], out[B,C,L], matching dtype");
    }
    const int64_t B = x->shape[0], C = x->shape[1], L = x->shape[2];
    int h_mode = -1;
    if (nh == L) h_mode = 0;
    else if (nh == C * L) h_mode = 1;
    else if (nh == B * C * L) h_mode = 2;
    else return cplx::internal::fail("h_ft must have L, C*L, or B*C*L elements");
    if (nx == 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const unsigned int blocks = static_cast<unsigned int>(B * C);
    return dispatch_cplx(x->dtype, [&](auto ztag) -> int32_t {
        using Z = decltype(ztag);
        const auto* xp = reinterpret_cast<const Z*>(x->data);
        const auto* hp = reinterpret_cast<const Z*>(h_ft->data);
        auto* op = reinterpret_cast<Z*>(out_y->data);
        switch (L) {
            case 32:   spectral_filter_1d_fused_kernel<Z, 32, 5><<<blocks, 16, 0, stream>>>(xp, hp, op, B, C, h_mode); break;
            case 64:   spectral_filter_1d_fused_kernel<Z, 64, 6><<<blocks, 32, 0, stream>>>(xp, hp, op, B, C, h_mode); break;
            case 128:  spectral_filter_1d_fused_kernel<Z, 128, 7><<<blocks, 64, 0, stream>>>(xp, hp, op, B, C, h_mode); break;
            case 256:  spectral_filter_1d_fused_kernel<Z, 256, 8><<<blocks, 128, 0, stream>>>(xp, hp, op, B, C, h_mode); break;
            case 512:  spectral_filter_1d_fused_kernel<Z, 512, 9><<<blocks, 256, 0, stream>>>(xp, hp, op, B, C, h_mode); break;
            case 1024: spectral_filter_1d_fused_kernel<Z, 1024, 10><<<blocks, 512, 0, stream>>>(xp, hp, op, B, C, h_mode); break;
            default: return cplx::internal::fail("spectral_filter_1d_fused supports L in {32, 64, 128, 256, 512, 1024}");
        }
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "spectral_filter_1d_fused_kernel");
    });
}

}  // extern "C"

// =========================================================================
// 11. 2D & 3D Exponential-of-Semicircle (ES) Bin-Sorted Shared-Memory NUFFT
// =========================================================================

namespace {

__device__ __forceinline__ float es_window_f(float u, float beta) {
    const float a = 1.0f - u * u;
    return (a > 0.0f) ? __expf(beta * (sqrtf(a) - 1.0f)) : 0.0f;
}

template <typename Z>
__global__ void nufft2d_es_interp_smem_kernel(const Z* __restrict__ grid,
                                              const float* __restrict__ traj_yx,
                                              const int32_t* __restrict__ pt_order,
                                              const int32_t* __restrict__ bin_offsets,
                                              Z* __restrict__ out_vals,
                                              int64_t B,
                                              int Hg,
                                              int Wg,
                                              int64_t M,
                                              int J,
                                              float beta,
                                              int tile_h,
                                              int tile_w,
                                              int nbx) {
    const int bin_idx = blockIdx.x;
    const int64_t b = blockIdx.y;
    const int p_start = max(0, bin_offsets[bin_idx]);
    const int p_end = min(static_cast<int>(M), bin_offsets[bin_idx + 1]);
    if (p_start >= p_end) return;

    const int by = bin_idx / nbx;
    const int bx = bin_idx - by * nbx;
    const int halo = (J + 1) >> 1;
    const int sh = tile_h + 2 * halo;
    const int sw = tile_w + 2 * halo;
    const int y_origin = by * tile_h - halo;
    const int x_origin = bx * tile_w - halo;

    extern __shared__ float smem[];
    float* s_re = smem;
    float* s_im = smem + sh * sw;

    const Z* g_b = grid + b * (static_cast<int64_t>(Hg) * Wg);
    const int n_tile = sh * sw;
    for (int idx = threadIdx.x; idx < n_tile; idx += blockDim.x) {
        const int ly = idx / sw;
        const int lx = idx - ly * sw;
        const int gy = wrap_coord(y_origin + ly, Hg);
        const int gx = wrap_coord(x_origin + lx, Wg);
        const auto gv = cplx::internal::cplx_io<Z>::load(g_b + static_cast<int64_t>(gy) * Wg + gx);
        s_re[idx] = static_cast<float>(gv.re);
        s_im[idx] = static_cast<float>(gv.im);
    }
    __syncthreads();

    const float half_j = 0.5f * static_cast<float>(J);
    const float inv_hj = 1.0f / half_j;
    Z* out_b = out_vals + b * M;

    for (int p = p_start + threadIdx.x; p < p_end; p += blockDim.x) {
        const int m = pt_order[p];
        if (m < 0 || static_cast<int64_t>(m) >= M) continue;
        const float py = traj_yx[m * 2 + 0];
        const float px = traj_yx[m * 2 + 1];
        if (!isfinite(py) || !isfinite(px)) {
            cplx::internal::cplx_io<Z>::store(out_b + m, cplx::cfloat(NAN, NAN));
            continue;
        }
        const int cy0 = static_cast<int>(ceilf(py - half_j));
        const int cx0 = static_cast<int>(ceilf(px - half_j));
        const int ly0 = cy0 - y_origin;
        const int lx0 = cx0 - x_origin;
        if (ly0 < 0 || ly0 + J > sh || lx0 < 0 || lx0 + J > sw) {
            cplx::internal::cplx_io<Z>::store(out_b + m, cplx::cfloat(0.0f, 0.0f));
            continue;
        }

        float wy[8], wx[8];
        for (int k = 0; k < J; ++k) {
            wy[k] = es_window_f((static_cast<float>(cy0 + k) - py) * inv_hj, beta);
            wx[k] = es_window_f((static_cast<float>(cx0 + k) - px) * inv_hj, beta);
        }

        float acc_r = 0.0f, acc_i = 0.0f;
        for (int ky = 0; ky < J; ++ky) {
            const int row_off = (ly0 + ky) * sw + lx0;
            float rr = 0.0f, ri = 0.0f;
            for (int kx = 0; kx < J; ++kx) {
                const float w = wx[kx];
                rr = fmaf(s_re[row_off + kx], w, rr);
                ri = fmaf(s_im[row_off + kx], w, ri);
            }
            acc_r = fmaf(rr, wy[ky], acc_r);
            acc_i = fmaf(ri, wy[ky], acc_i);
        }
        cplx::internal::cplx_io<Z>::store(out_b + m, cplx::cfloat(acc_r, acc_i));
    }
}

template <typename Z>
__global__ void nufft2d_es_spread_smem_kernel(const Z* __restrict__ vals,
                                              const float* __restrict__ traj_yx,
                                              const int32_t* __restrict__ pt_order,
                                              const int32_t* __restrict__ bin_offsets,
                                              float* __restrict__ grid_f32,
                                              int64_t B,
                                              int Hg,
                                              int Wg,
                                              int64_t M,
                                              int J,
                                              float beta,
                                              int tile_h,
                                              int tile_w,
                                              int nbx) {
    const int bin_idx = blockIdx.x;
    const int64_t b = blockIdx.y;
    const int p_start = max(0, bin_offsets[bin_idx]);
    const int p_end = min(static_cast<int>(M), bin_offsets[bin_idx + 1]);
    if (p_start >= p_end) return;

    const int by = bin_idx / nbx;
    const int bx = bin_idx - by * nbx;
    const int halo = (J + 1) >> 1;
    const int sh = tile_h + 2 * halo;
    const int sw = tile_w + 2 * halo;
    const int y_origin = by * tile_h - halo;
    const int x_origin = bx * tile_w - halo;

    extern __shared__ float smem[];
    float* s_re = smem;
    float* s_im = smem + sh * sw;

    const int n_tile = sh * sw;
    for (int idx = threadIdx.x; idx < n_tile; idx += blockDim.x) {
        s_re[idx] = 0.0f;
        s_im[idx] = 0.0f;
    }
    __syncthreads();

    const float half_j = 0.5f * static_cast<float>(J);
    const float inv_hj = 1.0f / half_j;
    const Z* vals_b = vals + b * M;

    for (int p = p_start + threadIdx.x; p < p_end; p += blockDim.x) {
        const int m = pt_order[p];
        if (m < 0 || static_cast<int64_t>(m) >= M) continue;
        const float py = traj_yx[m * 2 + 0];
        const float px = traj_yx[m * 2 + 1];
        if (!isfinite(py) || !isfinite(px)) continue;
        const int cy0 = static_cast<int>(ceilf(py - half_j));
        const int cx0 = static_cast<int>(ceilf(px - half_j));
        const int ly0 = cy0 - y_origin;
        const int lx0 = cx0 - x_origin;
        if (ly0 < 0 || ly0 + J > sh || lx0 < 0 || lx0 + J > sw) continue;
        const auto vv = cplx::internal::cplx_io<Z>::load(vals_b + m);
        const float vr = static_cast<float>(vv.re), vi = static_cast<float>(vv.im);

        float wy[8], wx[8];
        for (int k = 0; k < J; ++k) {
            wy[k] = es_window_f((static_cast<float>(cy0 + k) - py) * inv_hj, beta);
            wx[k] = es_window_f((static_cast<float>(cx0 + k) - px) * inv_hj, beta);
        }

        for (int ky = 0; ky < J; ++ky) {
            const int row_off = (ly0 + ky) * sw + lx0;
            const float vr_y = vr * wy[ky];
            const float vi_y = vi * wy[ky];
            for (int kx = 0; kx < J; ++kx) {
                const float w = wx[kx];
                atomicAdd(s_re + row_off + kx, vr_y * w);
                atomicAdd(s_im + row_off + kx, vi_y * w);
            }
        }
    }
    __syncthreads();

    float* g_b = grid_f32 + b * (static_cast<int64_t>(Hg) * Wg * 2);
    for (int idx = threadIdx.x; idx < n_tile; idx += blockDim.x) {
        const float sr = s_re[idx];
        const float si = s_im[idx];
        if (sr != 0.0f || si != 0.0f) {
            const int ly = idx / sw;
            const int lx = idx - ly * sw;
            const int gy = wrap_coord(y_origin + ly, Hg);
            const int gx = wrap_coord(x_origin + lx, Wg);
            float* dst = g_b + (static_cast<int64_t>(gy) * Wg + gx) * 2;
            atomicAdd(dst + 0, sr);
            atomicAdd(dst + 1, si);
        }
    }
}

template <typename Z>
__global__ void nufft3d_es_interp_smem_kernel(const Z* __restrict__ grid,
                                              const float* __restrict__ traj_zyx,
                                              const int32_t* __restrict__ pt_order,
                                              const int32_t* __restrict__ bin_offsets,
                                              Z* __restrict__ out_vals,
                                              int64_t B,
                                              int Dg,
                                              int Hg,
                                              int Wg,
                                              int64_t M,
                                              int J,
                                              float beta,
                                              int tile_d,
                                              int tile_h,
                                              int tile_w,
                                              int nby,
                                              int nbx) {
    const int bin_idx = blockIdx.x;
    const int64_t b = blockIdx.y;
    const int p_start = max(0, bin_offsets[bin_idx]);
    const int p_end = min(static_cast<int>(M), bin_offsets[bin_idx + 1]);
    if (p_start >= p_end) return;

    const int nbyx = nby * nbx;
    const int bz = bin_idx / nbyx;
    const int rem = bin_idx - bz * nbyx;
    const int by = rem / nbx;
    const int bx = rem - by * nbx;

    const int halo = (J + 1) >> 1;
    const int sd = tile_d + 2 * halo;
    const int sh = tile_h + 2 * halo;
    const int sw = tile_w + 2 * halo;
    const int z_origin = bz * tile_d - halo;
    const int y_origin = by * tile_h - halo;
    const int x_origin = bx * tile_w - halo;

    extern __shared__ float smem[];
    const int n_tile = sd * sh * sw;
    float* s_re = smem;
    float* s_im = smem + n_tile;

    const int64_t plane_stride = static_cast<int64_t>(Hg) * Wg;
    const Z* g_b = grid + b * (static_cast<int64_t>(Dg) * plane_stride);
    const int shw = sh * sw;
    for (int idx = threadIdx.x; idx < n_tile; idx += blockDim.x) {
        const int lz = idx / shw;
        const int r2 = idx - lz * shw;
        const int ly = r2 / sw;
        const int lx = r2 - ly * sw;
        const int gz = wrap_coord(z_origin + lz, Dg);
        const int gy = wrap_coord(y_origin + ly, Hg);
        const int gx = wrap_coord(x_origin + lx, Wg);
        const auto gv = cplx::internal::cplx_io<Z>::load(g_b + static_cast<int64_t>(gz) * plane_stride + static_cast<int64_t>(gy) * Wg + gx);
        s_re[idx] = static_cast<float>(gv.re);
        s_im[idx] = static_cast<float>(gv.im);
    }
    __syncthreads();

    const float half_j = 0.5f * static_cast<float>(J);
    const float inv_hj = 1.0f / half_j;
    Z* out_b = out_vals + b * M;

    for (int p = p_start + threadIdx.x; p < p_end; p += blockDim.x) {
        const int m = pt_order[p];
        if (m < 0 || static_cast<int64_t>(m) >= M) continue;
        const float pz = traj_zyx[m * 3 + 0];
        const float py = traj_zyx[m * 3 + 1];
        const float px = traj_zyx[m * 3 + 2];
        if (!isfinite(pz) || !isfinite(py) || !isfinite(px)) {
            cplx::internal::cplx_io<Z>::store(out_b + m, cplx::cfloat(NAN, NAN));
            continue;
        }
        const int cz0 = static_cast<int>(ceilf(pz - half_j));
        const int cy0 = static_cast<int>(ceilf(py - half_j));
        const int cx0 = static_cast<int>(ceilf(px - half_j));
        const int lz0 = cz0 - z_origin;
        const int ly0 = cy0 - y_origin;
        const int lx0 = cx0 - x_origin;
        if (lz0 < 0 || lz0 + J > sd || ly0 < 0 || ly0 + J > sh || lx0 < 0 || lx0 + J > sw) {
            cplx::internal::cplx_io<Z>::store(out_b + m, cplx::cfloat(0.0f, 0.0f));
            continue;
        }

        float wz[8], wy[8], wx[8];
        for (int k = 0; k < J; ++k) {
            wz[k] = es_window_f((static_cast<float>(cz0 + k) - pz) * inv_hj, beta);
            wy[k] = es_window_f((static_cast<float>(cy0 + k) - py) * inv_hj, beta);
            wx[k] = es_window_f((static_cast<float>(cx0 + k) - px) * inv_hj, beta);
        }

        float acc_r = 0.0f, acc_i = 0.0f;
        for (int kz = 0; kz < J; ++kz) {
            const int z_off = (lz0 + kz) * shw;
            float sl_r = 0.0f, sl_i = 0.0f;
            for (int ky = 0; ky < J; ++ky) {
                const int row_off = z_off + (ly0 + ky) * sw + lx0;
                float rr = 0.0f, ri = 0.0f;
                for (int kx = 0; kx < J; ++kx) {
                    const float w = wx[kx];
                    rr = fmaf(s_re[row_off + kx], w, rr);
                    ri = fmaf(s_im[row_off + kx], w, ri);
                }
                sl_r = fmaf(rr, wy[ky], sl_r);
                sl_i = fmaf(ri, wy[ky], sl_i);
            }
            acc_r = fmaf(sl_r, wz[kz], acc_r);
            acc_i = fmaf(sl_i, wz[kz], acc_i);
        }
        cplx::internal::cplx_io<Z>::store(out_b + m, cplx::cfloat(acc_r, acc_i));
    }
}

template <typename Z>
__global__ void nufft3d_es_spread_smem_kernel(const Z* __restrict__ vals,
                                              const float* __restrict__ traj_zyx,
                                              const int32_t* __restrict__ pt_order,
                                              const int32_t* __restrict__ bin_offsets,
                                              float* __restrict__ grid_f32,
                                              int64_t B,
                                              int Dg,
                                              int Hg,
                                              int Wg,
                                              int64_t M,
                                              int J,
                                              float beta,
                                              int tile_d,
                                              int tile_h,
                                              int tile_w,
                                              int nby,
                                              int nbx) {
    const int bin_idx = blockIdx.x;
    const int64_t b = blockIdx.y;
    const int p_start = max(0, bin_offsets[bin_idx]);
    const int p_end = min(static_cast<int>(M), bin_offsets[bin_idx + 1]);
    if (p_start >= p_end) return;

    const int nbyx = nby * nbx;
    const int bz = bin_idx / nbyx;
    const int rem = bin_idx - bz * nbyx;
    const int by = rem / nbx;
    const int bx = rem - by * nbx;

    const int halo = (J + 1) >> 1;
    const int sd = tile_d + 2 * halo;
    const int sh = tile_h + 2 * halo;
    const int sw = tile_w + 2 * halo;
    const int z_origin = bz * tile_d - halo;
    const int y_origin = by * tile_h - halo;
    const int x_origin = bx * tile_w - halo;

    extern __shared__ float smem[];
    const int n_tile = sd * sh * sw;
    float* s_re = smem;
    float* s_im = smem + n_tile;

    for (int idx = threadIdx.x; idx < n_tile; idx += blockDim.x) {
        s_re[idx] = 0.0f;
        s_im[idx] = 0.0f;
    }
    __syncthreads();

    const float half_j = 0.5f * static_cast<float>(J);
    const float inv_hj = 1.0f / half_j;
    const Z* vals_b = vals + b * M;
    const int shw = sh * sw;

    for (int p = p_start + threadIdx.x; p < p_end; p += blockDim.x) {
        const int m = pt_order[p];
        if (m < 0 || static_cast<int64_t>(m) >= M) continue;
        const float pz = traj_zyx[m * 3 + 0];
        const float py = traj_zyx[m * 3 + 1];
        const float px = traj_zyx[m * 3 + 2];
        if (!isfinite(pz) || !isfinite(py) || !isfinite(px)) continue;
        const int cz0 = static_cast<int>(ceilf(pz - half_j));
        const int cy0 = static_cast<int>(ceilf(py - half_j));
        const int cx0 = static_cast<int>(ceilf(px - half_j));
        const int lz0 = cz0 - z_origin;
        const int ly0 = cy0 - y_origin;
        const int lx0 = cx0 - x_origin;
        if (lz0 < 0 || lz0 + J > sd || ly0 < 0 || ly0 + J > sh || lx0 < 0 || lx0 + J > sw) continue;
        const auto vv = cplx::internal::cplx_io<Z>::load(vals_b + m);
        const float vr = static_cast<float>(vv.re), vi = static_cast<float>(vv.im);

        float wz[8], wy[8], wx[8];
        for (int k = 0; k < J; ++k) {
            wz[k] = es_window_f((static_cast<float>(cz0 + k) - pz) * inv_hj, beta);
            wy[k] = es_window_f((static_cast<float>(cy0 + k) - py) * inv_hj, beta);
            wx[k] = es_window_f((static_cast<float>(cx0 + k) - px) * inv_hj, beta);
        }

        for (int kz = 0; kz < J; ++kz) {
            const int z_off = (lz0 + kz) * shw;
            const float vr_z = vr * wz[kz];
            const float vi_z = vi * wz[kz];
            for (int ky = 0; ky < J; ++ky) {
                const int row_off = z_off + (ly0 + ky) * sw + lx0;
                const float vr_zy = vr_z * wy[ky];
                const float vi_zy = vi_z * wy[ky];
                for (int kx = 0; kx < J; ++kx) {
                    const float w = wx[kx];
                    atomicAdd(s_re + row_off + kx, vr_zy * w);
                    atomicAdd(s_im + row_off + kx, vi_zy * w);
                }
            }
        }
    }
    __syncthreads();

    const int64_t plane_stride = static_cast<int64_t>(Hg) * Wg * 2;
    float* g_b = grid_f32 + b * (static_cast<int64_t>(Dg) * plane_stride);
    for (int idx = threadIdx.x; idx < n_tile; idx += blockDim.x) {
        const float sr = s_re[idx];
        const float si = s_im[idx];
        if (sr != 0.0f || si != 0.0f) {
            const int lz = idx / shw;
            const int r2 = idx - lz * shw;
            const int ly = r2 / sw;
            const int lx = r2 - ly * sw;
            const int gz = wrap_coord(z_origin + lz, Dg);
            const int gy = wrap_coord(y_origin + ly, Hg);
            const int gx = wrap_coord(x_origin + lx, Wg);
            float* dst = g_b + static_cast<int64_t>(gz) * plane_stride + (static_cast<int64_t>(gy) * Wg + gx) * 2;
            atomicAdd(dst + 0, sr);
            atomicAdd(dst + 1, si);
        }
    }
}

}  // namespace

extern "C" {

CPLX_API int32_t cplx_nufft2d_es_interp_smem(const cplx_tensor_desc_t* grid,
                                             const cplx_tensor_desc_t* traj_yx,
                                             const cplx_tensor_desc_t* pt_order,
                                             const cplx_tensor_desc_t* bin_offsets,
                                             const cplx_tensor_desc_t* out_vals,
                                             int32_t J,
                                             float beta,
                                             int32_t tile_h,
                                             int32_t tile_w,
                                             void* stream_ptr) {
    int64_t ng = 0, nt = 0, np = 0, nb = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(grid, "grid", ng) ||
        !cplx::internal::validate_contiguous_tensor(traj_yx, "traj_yx", nt) ||
        !cplx::internal::validate_contiguous_tensor(pt_order, "pt_order", np) ||
        !cplx::internal::validate_contiguous_tensor(bin_offsets, "bin_offsets", nb) ||
        !cplx::internal::validate_contiguous_tensor(out_vals, "out_vals", no)) return -1;
    if (grid->ndim != 3 || traj_yx->ndim != 2 || traj_yx->shape[1] != 2 || traj_yx->dtype != CPLX_DTYPE_F32 ||
        pt_order->dtype != CPLX_DTYPE_I32 || bin_offsets->dtype != CPLX_DTYPE_I32 ||
        out_vals->ndim != 2 || out_vals->shape[0] != grid->shape[0] || out_vals->shape[1] != traj_yx->shape[0] ||
        np != traj_yx->shape[0] || grid->dtype != out_vals->dtype || J < 2 || J > 8 || tile_h <= 0 || tile_w <= 0) {
        return cplx::internal::fail("nufft2d_es_interp_smem shape/dtype/J/tile mismatch");
    }
    if (no == 0) return 0;
    const int64_t B = grid->shape[0], M = traj_yx->shape[0];
    const int Hg = static_cast<int>(grid->shape[1]), Wg = static_cast<int>(grid->shape[2]);
    const int nby = (Hg + tile_h - 1) / tile_h;
    const int nbx = (Wg + tile_w - 1) / tile_w;
    const int num_bins = nby * nbx;
    if (nb != num_bins + 1) return cplx::internal::fail("nufft2d_es_interp_smem bin_offsets length mismatch");
    const int halo = (J + 1) >> 1;
    const size_t smem_bytes = static_cast<size_t>(tile_h + 2 * halo) * static_cast<size_t>(tile_w + 2 * halo) * 2 * sizeof(float);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const dim3 grd(static_cast<unsigned int>(num_bins), static_cast<unsigned int>(B));
    return dispatch_cplx(grid->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        nufft2d_es_interp_smem_kernel<Z><<<grd, 256, smem_bytes, stream>>>(
            reinterpret_cast<const Z*>(grid->data), reinterpret_cast<const float*>(traj_yx->data),
            reinterpret_cast<const int32_t*>(pt_order->data), reinterpret_cast<const int32_t*>(bin_offsets->data),
            reinterpret_cast<Z*>(out_vals->data), B, Hg, Wg, M, J, beta, tile_h, tile_w, nbx);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "nufft2d_es_interp_smem_kernel");
    });
}

CPLX_API int32_t cplx_nufft2d_es_spread_smem(const cplx_tensor_desc_t* vals,
                                             const cplx_tensor_desc_t* traj_yx,
                                             const cplx_tensor_desc_t* pt_order,
                                             const cplx_tensor_desc_t* bin_offsets,
                                             const cplx_tensor_desc_t* out_grid,
                                             int32_t J,
                                             float beta,
                                             int32_t tile_h,
                                             int32_t tile_w,
                                             void* stream_ptr) {
    int64_t nv = 0, nt = 0, np = 0, nb = 0, ng = 0;
    if (!cplx::internal::validate_contiguous_tensor(vals, "vals", nv) ||
        !cplx::internal::validate_contiguous_tensor(traj_yx, "traj_yx", nt) ||
        !cplx::internal::validate_contiguous_tensor(pt_order, "pt_order", np) ||
        !cplx::internal::validate_contiguous_tensor(bin_offsets, "bin_offsets", nb) ||
        !cplx::internal::validate_contiguous_tensor(out_grid, "out_grid", ng)) return -1;
    if (vals->ndim != 2 || traj_yx->ndim != 2 || traj_yx->shape[1] != 2 || traj_yx->dtype != CPLX_DTYPE_F32 ||
        pt_order->dtype != CPLX_DTYPE_I32 || bin_offsets->dtype != CPLX_DTYPE_I32 ||
        out_grid->ndim != 3 || out_grid->shape[0] != vals->shape[0] || vals->shape[1] != traj_yx->shape[0] ||
        np != traj_yx->shape[0] || vals->dtype != out_grid->dtype || J < 2 || J > 8 || tile_h <= 0 || tile_w <= 0) {
        return cplx::internal::fail("nufft2d_es_spread_smem shape/dtype/J/tile mismatch");
    }
    if (ng == 0) return 0;
    const int64_t B = vals->shape[0], M = traj_yx->shape[0];
    const int Hg = static_cast<int>(out_grid->shape[1]), Wg = static_cast<int>(out_grid->shape[2]);
    const int nby = (Hg + tile_h - 1) / tile_h;
    const int nbx = (Wg + tile_w - 1) / tile_w;
    const int num_bins = nby * nbx;
    if (nb != num_bins + 1) return cplx::internal::fail("nufft2d_es_spread_smem bin_offsets length mismatch");
    const int halo = (J + 1) >> 1;
    const size_t smem_bytes = static_cast<size_t>(tile_h + 2 * halo) * static_cast<size_t>(tile_w + 2 * halo) * 2 * sizeof(float);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const dim3 grd(static_cast<unsigned int>(num_bins), static_cast<unsigned int>(B));

    float* tmp_grid = nullptr;
    if (out_grid->dtype == CPLX_DTYPE_CFLOAT) {
        tmp_grid = reinterpret_cast<float*>(out_grid->data);
        cudaError_t err = cudaMemsetAsync(tmp_grid, 0, static_cast<size_t>(ng) * 2 * sizeof(float), stream);
        if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "nufft2d_es_spread_memset");
    } else {
        cudaError_t err = cudaMallocAsync(&tmp_grid, static_cast<size_t>(ng) * 2 * sizeof(float), stream);
        if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "nufft2d_es_spread_alloc");
        err = cudaMemsetAsync(tmp_grid, 0, static_cast<size_t>(ng) * 2 * sizeof(float), stream);
        if (err != cudaSuccess) { cudaFreeAsync(tmp_grid, stream); return cplx::internal::fail_cuda(err, "nufft2d_es_spread_memset"); }
    }

    const int32_t rc = dispatch_cplx(vals->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (nv > 0) {
            nufft2d_es_spread_smem_kernel<Z><<<grd, 256, smem_bytes, stream>>>(
                reinterpret_cast<const Z*>(vals->data), reinterpret_cast<const float*>(traj_yx->data),
                reinterpret_cast<const int32_t*>(pt_order->data), reinterpret_cast<const int32_t*>(bin_offsets->data),
                tmp_grid, B, Hg, Wg, M, J, beta, tile_h, tile_w, nbx);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "nufft2d_es_spread_smem_kernel");
        }
        if (out_grid->dtype != CPLX_DTYPE_CFLOAT) {
            copy_f32_pairs_kernel<Z><<<grid_for(ng), 256, 0, stream>>>(
                tmp_grid, reinterpret_cast<Z*>(out_grid->data), ng);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "nufft2d_es_spread_copy");
        }
        return 0;
    });
    if (out_grid->dtype != CPLX_DTYPE_CFLOAT) cudaFreeAsync(tmp_grid, stream);
    return rc;
}

CPLX_API int32_t cplx_nufft3d_es_interp_smem(const cplx_tensor_desc_t* grid,
                                             const cplx_tensor_desc_t* traj_zyx,
                                             const cplx_tensor_desc_t* pt_order,
                                             const cplx_tensor_desc_t* bin_offsets,
                                             const cplx_tensor_desc_t* out_vals,
                                             int32_t J,
                                             float beta,
                                             int32_t tile_d,
                                             int32_t tile_h,
                                             int32_t tile_w,
                                             void* stream_ptr) {
    int64_t ng = 0, nt = 0, np = 0, nb = 0, no = 0;
    if (!cplx::internal::validate_contiguous_tensor(grid, "grid", ng) ||
        !cplx::internal::validate_contiguous_tensor(traj_zyx, "traj_zyx", nt) ||
        !cplx::internal::validate_contiguous_tensor(pt_order, "pt_order", np) ||
        !cplx::internal::validate_contiguous_tensor(bin_offsets, "bin_offsets", nb) ||
        !cplx::internal::validate_contiguous_tensor(out_vals, "out_vals", no)) return -1;
    if (grid->ndim != 4 || traj_zyx->ndim != 2 || traj_zyx->shape[1] != 3 || traj_zyx->dtype != CPLX_DTYPE_F32 ||
        pt_order->dtype != CPLX_DTYPE_I32 || bin_offsets->dtype != CPLX_DTYPE_I32 ||
        out_vals->ndim != 2 || out_vals->shape[0] != grid->shape[0] || out_vals->shape[1] != traj_zyx->shape[0] ||
        np != traj_zyx->shape[0] || grid->dtype != out_vals->dtype || J < 2 || J > 8 ||
        tile_d <= 0 || tile_h <= 0 || tile_w <= 0) {
        return cplx::internal::fail("nufft3d_es_interp_smem shape/dtype/J/tile mismatch");
    }
    if (no == 0) return 0;
    const int64_t B = grid->shape[0], M = traj_zyx->shape[0];
    const int Dg = static_cast<int>(grid->shape[1]), Hg = static_cast<int>(grid->shape[2]), Wg = static_cast<int>(grid->shape[3]);
    const int nbz = (Dg + tile_d - 1) / tile_d;
    const int nby = (Hg + tile_h - 1) / tile_h;
    const int nbx = (Wg + tile_w - 1) / tile_w;
    const int num_bins = nbz * nby * nbx;
    if (nb != num_bins + 1) return cplx::internal::fail("nufft3d_es_interp_smem bin_offsets length mismatch");
    const int halo = (J + 1) >> 1;
    const size_t smem_bytes = static_cast<size_t>(tile_d + 2 * halo) * static_cast<size_t>(tile_h + 2 * halo) *
                              static_cast<size_t>(tile_w + 2 * halo) * 2 * sizeof(float);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const dim3 grd(static_cast<unsigned int>(num_bins), static_cast<unsigned int>(B));
    return dispatch_cplx(grid->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (smem_bytes > 48u * 1024u) {
            cudaFuncSetAttribute(nufft3d_es_interp_smem_kernel<Z>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
        }
        nufft3d_es_interp_smem_kernel<Z><<<grd, 256, smem_bytes, stream>>>(
            reinterpret_cast<const Z*>(grid->data), reinterpret_cast<const float*>(traj_zyx->data),
            reinterpret_cast<const int32_t*>(pt_order->data), reinterpret_cast<const int32_t*>(bin_offsets->data),
            reinterpret_cast<Z*>(out_vals->data), B, Dg, Hg, Wg, M, J, beta, tile_d, tile_h, tile_w, nby, nbx);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : cplx::internal::fail_cuda(err, "nufft3d_es_interp_smem_kernel");
    });
}

CPLX_API int32_t cplx_nufft3d_es_spread_smem(const cplx_tensor_desc_t* vals,
                                             const cplx_tensor_desc_t* traj_zyx,
                                             const cplx_tensor_desc_t* pt_order,
                                             const cplx_tensor_desc_t* bin_offsets,
                                             const cplx_tensor_desc_t* out_grid,
                                             int32_t J,
                                             float beta,
                                             int32_t tile_d,
                                             int32_t tile_h,
                                             int32_t tile_w,
                                             void* stream_ptr) {
    int64_t nv = 0, nt = 0, np = 0, nb = 0, ng = 0;
    if (!cplx::internal::validate_contiguous_tensor(vals, "vals", nv) ||
        !cplx::internal::validate_contiguous_tensor(traj_zyx, "traj_zyx", nt) ||
        !cplx::internal::validate_contiguous_tensor(pt_order, "pt_order", np) ||
        !cplx::internal::validate_contiguous_tensor(bin_offsets, "bin_offsets", nb) ||
        !cplx::internal::validate_contiguous_tensor(out_grid, "out_grid", ng)) return -1;
    if (vals->ndim != 2 || traj_zyx->ndim != 2 || traj_zyx->shape[1] != 3 || traj_zyx->dtype != CPLX_DTYPE_F32 ||
        pt_order->dtype != CPLX_DTYPE_I32 || bin_offsets->dtype != CPLX_DTYPE_I32 ||
        out_grid->ndim != 4 || out_grid->shape[0] != vals->shape[0] || vals->shape[1] != traj_zyx->shape[0] ||
        np != traj_zyx->shape[0] || vals->dtype != out_grid->dtype || J < 2 || J > 8 ||
        tile_d <= 0 || tile_h <= 0 || tile_w <= 0) {
        return cplx::internal::fail("nufft3d_es_spread_smem shape/dtype/J/tile mismatch");
    }
    if (ng == 0) return 0;
    const int64_t B = vals->shape[0], M = traj_zyx->shape[0];
    const int Dg = static_cast<int>(out_grid->shape[1]), Hg = static_cast<int>(out_grid->shape[2]), Wg = static_cast<int>(out_grid->shape[3]);
    const int nbz = (Dg + tile_d - 1) / tile_d;
    const int nby = (Hg + tile_h - 1) / tile_h;
    const int nbx = (Wg + tile_w - 1) / tile_w;
    const int num_bins = nbz * nby * nbx;
    if (nb != num_bins + 1) return cplx::internal::fail("nufft3d_es_spread_smem bin_offsets length mismatch");
    const int halo = (J + 1) >> 1;
    const size_t smem_bytes = static_cast<size_t>(tile_d + 2 * halo) * static_cast<size_t>(tile_h + 2 * halo) *
                              static_cast<size_t>(tile_w + 2 * halo) * 2 * sizeof(float);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const dim3 grd(static_cast<unsigned int>(num_bins), static_cast<unsigned int>(B));

    float* tmp_grid = nullptr;
    if (out_grid->dtype == CPLX_DTYPE_CFLOAT) {
        tmp_grid = reinterpret_cast<float*>(out_grid->data);
        cudaError_t err = cudaMemsetAsync(tmp_grid, 0, static_cast<size_t>(ng) * 2 * sizeof(float), stream);
        if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "nufft3d_es_spread_memset");
    } else {
        cudaError_t err = cudaMallocAsync(&tmp_grid, static_cast<size_t>(ng) * 2 * sizeof(float), stream);
        if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "nufft3d_es_spread_alloc");
        err = cudaMemsetAsync(tmp_grid, 0, static_cast<size_t>(ng) * 2 * sizeof(float), stream);
        if (err != cudaSuccess) { cudaFreeAsync(tmp_grid, stream); return cplx::internal::fail_cuda(err, "nufft3d_es_spread_memset"); }
    }

    const int32_t rc = dispatch_cplx(vals->dtype, [&](auto ztag) {
        using Z = decltype(ztag);
        if (nv > 0) {
            if (smem_bytes > 48u * 1024u) {
                cudaFuncSetAttribute(nufft3d_es_spread_smem_kernel<Z>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(smem_bytes));
            }
            nufft3d_es_spread_smem_kernel<Z><<<grd, 256, smem_bytes, stream>>>(
                reinterpret_cast<const Z*>(vals->data), reinterpret_cast<const float*>(traj_zyx->data),
                reinterpret_cast<const int32_t*>(pt_order->data), reinterpret_cast<const int32_t*>(bin_offsets->data),
                tmp_grid, B, Dg, Hg, Wg, M, J, beta, tile_d, tile_h, tile_w, nby, nbx);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "nufft3d_es_spread_smem_kernel");
        }
        if (out_grid->dtype != CPLX_DTYPE_CFLOAT) {
            copy_f32_pairs_kernel<Z><<<grid_for(ng), 256, 0, stream>>>(
                tmp_grid, reinterpret_cast<Z*>(out_grid->data), ng);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return cplx::internal::fail_cuda(err, "nufft3d_es_spread_copy");
        }
        return 0;
    });
    if (out_grid->dtype != CPLX_DTYPE_CFLOAT) cudaFreeAsync(tmp_grid, stream);
    return rc;
}

}  // extern "C"
