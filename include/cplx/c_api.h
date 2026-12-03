#ifndef CPLX_C_API_H_
#define CPLX_C_API_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(CPLX_OPS_EXPORTS)
#    define CPLX_API __declspec(dllexport)
#  elif defined(CPLX_OPS_SHARED)
#    define CPLX_API __declspec(dllimport)
#  else
#    define CPLX_API
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define CPLX_API __attribute__((visibility("default")))
#  else
#    define CPLX_API
#  endif
#endif

typedef enum cplx_dtype_t {
    CPLX_DTYPE_F16 = 0,
    CPLX_DTYPE_BF16 = 1,
    CPLX_DTYPE_F32 = 2,
    CPLX_DTYPE_F64 = 3,
    CPLX_DTYPE_CHALF = 4,
    CPLX_DTYPE_CBF16 = 5,
    CPLX_DTYPE_CFLOAT = 6,
    CPLX_DTYPE_CDOUBLE = 7,
    CPLX_DTYPE_I32 = 8,
    CPLX_DTYPE_U8 = 9,
    CPLX_DTYPE_I8 = 10,
} cplx_dtype_t;

typedef struct cplx_tensor_desc_t {
    void* data;
    int32_t ndim;
    int32_t dtype;
    const int64_t* shape;
    const int64_t* strides; /* in elements; NULL means contiguous row-major */
    int32_t device_id;
} cplx_tensor_desc_t;

CPLX_API const char* cplx_last_error(void);
CPLX_API void cplx_clear_error(void);

/* Pointwise activations & phase rotation */
CPLX_API int32_t cplx_modrelu_fwd(
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* bias,
    const cplx_tensor_desc_t* out,
    float eps,
    void* stream);

CPLX_API int32_t cplx_modrelu_bwd(
    const cplx_tensor_desc_t* grad_out,
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* bias,
    const cplx_tensor_desc_t* grad_z,
    const cplx_tensor_desc_t* grad_bias, /* nullable */
    float eps,
    void* stream);

CPLX_API int32_t cplx_cardioid_fwd(
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* out,
    float eps,
    void* stream);

CPLX_API int32_t cplx_cardioid_bwd(
    const cplx_tensor_desc_t* grad_out,
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* grad_z,
    float eps,
    void* stream);

CPLX_API int32_t cplx_zrelu_fwd(
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* out,
    void* stream);

CPLX_API int32_t cplx_zrelu_bwd(
    const cplx_tensor_desc_t* grad_out,
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* grad_z,
    void* stream);

CPLX_API int32_t cplx_crelu_fwd(
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* out,
    void* stream);

CPLX_API int32_t cplx_crelu_bwd(
    const cplx_tensor_desc_t* grad_out,
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* grad_z,
    void* stream);

CPLX_API int32_t cplx_rotary_fwd(
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* cos_t,
    const cplx_tensor_desc_t* sin_t,
    const cplx_tensor_desc_t* out,
    void* stream);

CPLX_API int32_t cplx_rotary_bwd(
    const cplx_tensor_desc_t* grad_out,
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* cos_t,
    const cplx_tensor_desc_t* sin_t,
    const cplx_tensor_desc_t* grad_z,
    void* stream);

/* Fused complex whitening LayerNorm and RMSNorm */
CPLX_API int32_t cplx_layernorm_fwd(
    const cplx_tensor_desc_t* x,         /* [M, D] or [..., D] complex */
    const cplx_tensor_desc_t* gamma,     /* nullable: [D, 3] f32 (rr, ii, ri) */
    const cplx_tensor_desc_t* beta,      /* nullable: [D] complex (same dtype or cfloat) */
    const cplx_tensor_desc_t* out,       /* [M, D] complex */
    const cplx_tensor_desc_t* mean_out,  /* nullable: [M] cfloat */
    const cplx_tensor_desc_t* w_out,     /* nullable: [M, 3] f32 (wrr, wii, wri) */
    float eps,
    void* stream);

CPLX_API int32_t cplx_layernorm_bwd(
    const cplx_tensor_desc_t* grad_out,   /* [..., D] complex */
    const cplx_tensor_desc_t* x,          /* [..., D] complex */
    const cplx_tensor_desc_t* mean,       /* [M] cfloat */
    const cplx_tensor_desc_t* w,          /* [M, 3] f32 (wrr, wii, wri) */
    const cplx_tensor_desc_t* gamma,      /* nullable: [D, 3] f32 */
    const cplx_tensor_desc_t* grad_x,     /* [..., D] complex */
    const cplx_tensor_desc_t* grad_gamma, /* nullable: [D, 3] f32 */
    const cplx_tensor_desc_t* grad_beta,  /* nullable: [D] complex (same dtype or cfloat) */
    void* stream);

CPLX_API int32_t cplx_rmsnorm_fwd(
    const cplx_tensor_desc_t* x,           /* [..., D] complex */
    const cplx_tensor_desc_t* gamma,       /* nullable: [D] real f32 or complex same dtype */
    const cplx_tensor_desc_t* out,         /* [..., D] complex */
    const cplx_tensor_desc_t* inv_rms_out, /* nullable: [M] f32 */
    float eps,
    void* stream);

CPLX_API int32_t cplx_rmsnorm_bwd(
    const cplx_tensor_desc_t* grad_out,   /* [..., D] complex */
    const cplx_tensor_desc_t* x,          /* [..., D] complex */
    const cplx_tensor_desc_t* inv_rms,    /* [M] f32 */
    const cplx_tensor_desc_t* gamma,      /* nullable: [D] real f32 or complex same dtype */
    const cplx_tensor_desc_t* grad_x,     /* [..., D] complex */
    const cplx_tensor_desc_t* grad_gamma, /* nullable: same dtype/shape as gamma */
    void* stream);

/* Parallel complex diagonal scan: h[t] = a[t] * h[t-1] + u[t] */
/* layout_t_inner == 0 -> [B, T, D] (D contiguous); layout_t_inner == 1 -> [B, D, T] (T contiguous) */
CPLX_API int32_t cplx_diag_scan_fwd(
    const cplx_tensor_desc_t* a,      /* [B, T, D] or [B, D, T] complex */
    const cplx_tensor_desc_t* u,      /* same shape/dtype */
    const cplx_tensor_desc_t* h0,     /* nullable: [B, D] complex */
    const cplx_tensor_desc_t* out_h,  /* same shape/dtype */
    int32_t layout_t_inner,
    void* stream);

CPLX_API int32_t cplx_diag_scan_bwd(
    const cplx_tensor_desc_t* a,       /* [B, T, D] or [B, D, T] complex */
    const cplx_tensor_desc_t* h_fwd,   /* [B, T, D] or [B, D, T] complex */
    const cplx_tensor_desc_t* h0,      /* nullable: [B, D] complex */
    const cplx_tensor_desc_t* grad_h,  /* [B, T, D] or [B, D, T] complex */
    const cplx_tensor_desc_t* grad_a,  /* [B, T, D] or [B, D, T] complex */
    const cplx_tensor_desc_t* grad_u,  /* [B, T, D] or [B, D, T] complex */
    const cplx_tensor_desc_t* grad_h0, /* nullable: [B, D] complex */
    int32_t layout_t_inner,
    void* stream);

/* Planar <-> Interleaved cast & 4M Tensor-Core combine epilogue */
CPLX_API int32_t cplx_split_to_planar(
    const cplx_tensor_desc_t* z,      /* interleaved complex */
    const cplx_tensor_desc_t* out_re, /* real f16 / bf16 / f32 */
    const cplx_tensor_desc_t* out_im, /* real f16 / bf16 / f32 */
    void* stream);

CPLX_API int32_t cplx_combine_4m(
    const cplx_tensor_desc_t* p_rr,  /* real f16 / bf16 / f32 */
    const cplx_tensor_desc_t* p_ii,  /* real f16 / bf16 / f32 */
    const cplx_tensor_desc_t* p_ri,  /* real f16 / bf16 / f32 */
    const cplx_tensor_desc_t* p_ir,  /* real f16 / bf16 / f32 */
    const cplx_tensor_desc_t* bias,  /* nullable: 1D [D] broadcastable last dim, complex matching out_z */
    const cplx_tensor_desc_t* out_z, /* interleaved complex chalf / cbf16 / cfloat */
    void* stream);

/* Spectral / FNO 2D mode gather & zero-padded scatter */
CPLX_API int32_t cplx_spectral_gather_2d(
    const cplx_tensor_desc_t* x_ft,      /* [B, C, H, W_half] complex */
    const cplx_tensor_desc_t* out_modes, /* [2*m1*m2, B, C] complex */
    int32_t m1,
    int32_t m2,
    void* stream);

CPLX_API int32_t cplx_spectral_scatter_2d(
    const cplx_tensor_desc_t* in_modes, /* [2*m1*m2, B, C] complex */
    const cplx_tensor_desc_t* out_ft,   /* [B, C, H, W_half] complex (zeros rest in 1 pass) */
    int32_t m1,
    int32_t m2,
    void* stream);

/* Fused Complex Modulus Flash-Attention forward: softmax(|Q K^H| * scale) @ V */
CPLX_API int32_t cplx_attn_abs_fwd(
    const cplx_tensor_desc_t* q,   /* [B, H, S, D] complex, D <= 128 */
    const cplx_tensor_desc_t* k,   /* [B, H, S, D] complex */
    const cplx_tensor_desc_t* v,   /* [B, H, S, D] complex */
    const cplx_tensor_desc_t* out, /* [B, H, S, D] complex */
    float scale,
    int32_t causal,
    void* stream);

/* Fused Complex Modulus Flash-Attention forward with optional LSE [B, H, S] f32.
 * flags bitmask:
 *   bit 0 (1): causal
 *   bit 1 (2): WMMA TF32 (16x16x8, sm_80+)
 *   bit 2 (4): WMMA FP16 (16x16x16, sm_75+)
 *   bit 3 (8): WMMA BF16 (16x16x16, sm_80+) */
CPLX_API int32_t cplx_attn_abs_fwd_lse(
    const cplx_tensor_desc_t* q,       /* [B, H, S, D] complex */
    const cplx_tensor_desc_t* k,       /* [B, H, S, D] complex */
    const cplx_tensor_desc_t* v,       /* [B, H, S, D] complex */
    const cplx_tensor_desc_t* out,     /* [B, H, S, D] complex */
    const cplx_tensor_desc_t* out_lse, /* nullable: [B, H, S] f32 */
    float scale,
    int32_t flags,
    void* stream);

/* Tiled O(1)-VRAM WMMA Flash Modulus Attention backward (dQ, dK, dV). */
CPLX_API int32_t cplx_attn_abs_bwd(
    const cplx_tensor_desc_t* q,        /* [B, H, S, D] complex */
    const cplx_tensor_desc_t* k,        /* [B, H, S, D] complex */
    const cplx_tensor_desc_t* v,        /* [B, H, S, D] complex */
    const cplx_tensor_desc_t* out,      /* [B, H, S, D] complex */
    const cplx_tensor_desc_t* lse,      /* [B, H, S] f32 */
    const cplx_tensor_desc_t* grad_out, /* [B, H, S, D] complex */
    const cplx_tensor_desc_t* grad_q,   /* nullable: [B, H, S, D] complex */
    const cplx_tensor_desc_t* grad_k,   /* nullable: [B, H, S, D] complex */
    const cplx_tensor_desc_t* grad_v,   /* nullable: [B, H, S, D] complex */
    float scale,
    int32_t flags,
    void* stream);

/* Wave & Wavenumber k-space propagation */
CPLX_API int32_t cplx_cis(
    const cplx_tensor_desc_t* angles, /* real f16/bf16/f32/f64 */
    const cplx_tensor_desc_t* out_z,  /* complex */
    int32_t cycles_mode,              /* 0: exp(i*theta), 1: exp(2*pi*i*cycles) */
    int32_t fast_approx,              /* 1: __sincos2pif / __sincosf */
    void* stream);

CPLX_API int32_t cplx_angular_spectrum_fwd(
    const cplx_tensor_desc_t* field_in,  /* [..., Ny, Nx] complex */
    const cplx_tensor_desc_t* kx,        /* [Nx] real f32 */
    const cplx_tensor_desc_t* ky,        /* [Ny] real f32 */
    const cplx_tensor_desc_t* field_out, /* [..., Ny, Nx] complex */
    float k_wavenumber,
    float z_dist,
    int32_t conj_prop,
    int32_t fast_phase,
    void* stream);

CPLX_API int32_t cplx_greens_3d_fwd(
    const cplx_tensor_desc_t* targets, /* [M, 3] f32 */
    const cplx_tensor_desc_t* sources, /* [N, 3] f32 */
    const cplx_tensor_desc_t* weights, /* [N] complex */
    const cplx_tensor_desc_t* out,     /* [M] complex */
    float k_wavenumber,
    float eps,
    int32_t fast_phase,
    void* stream);

/* VSA / Hyperdimensional FHRR kernels */
CPLX_API int32_t cplx_fhrr_bundle_norm(
    const cplx_tensor_desc_t* stack, /* [..., K, D] complex */
    const cplx_tensor_desc_t* out,   /* [..., D] complex */
    float eps,
    void* stream);

CPLX_API int32_t cplx_fhrr_multibind(
    const cplx_tensor_desc_t* stack, /* [..., K, D] complex */
    const cplx_tensor_desc_t* out,   /* [..., D] complex */
    void* stream);

CPLX_API int32_t cplx_fhrr_power(
    const cplx_tensor_desc_t* z,     /* [...] complex */
    const cplx_tensor_desc_t* alpha, /* [1] or [D] real */
    const cplx_tensor_desc_t* out,   /* [...] complex */
    void* stream);

CPLX_API int32_t cplx_row_norm(
    const cplx_tensor_desc_t* x,        /* [M, D] complex or real */
    const cplx_tensor_desc_t* out_norm, /* [M] float32 */
    float eps,
    void* stream);

/* Complex Geometry & Hypercomplex batch kernels */
CPLX_API int32_t cplx_mobius_eval(
    const cplx_tensor_desc_t* a,   /* [1] or shape(z) complex */
    const cplx_tensor_desc_t* b,   /* [1] or shape(z) complex */
    const cplx_tensor_desc_t* c,   /* [1] or shape(z) complex */
    const cplx_tensor_desc_t* d,   /* [1] or shape(z) complex */
    const cplx_tensor_desc_t* z,   /* [...] complex */
    const cplx_tensor_desc_t* out, /* [...] complex */
    void* stream);

CPLX_API int32_t cplx_poincare_add(
    const cplx_tensor_desc_t* u,   /* [...] complex */
    const cplx_tensor_desc_t* v,   /* [...] complex */
    const cplx_tensor_desc_t* out, /* [...] complex */
    float curvature,
    void* stream);

CPLX_API int32_t cplx_poincare_dist_matrix(
    const cplx_tensor_desc_t* u,        /* [N] complex */
    const cplx_tensor_desc_t* v,        /* [M] complex */
    const cplx_tensor_desc_t* out_dist, /* [N, M] float32 */
    float curvature,
    void* stream);

CPLX_API int32_t cplx_fubini_study_cp1_matrix(
    const cplx_tensor_desc_t* z1,       /* [N] complex */
    const cplx_tensor_desc_t* z2,       /* [M] complex */
    const cplx_tensor_desc_t* out_dist, /* [N, M] float32 */
    void* stream);

CPLX_API int32_t cplx_quat_mul(
    const cplx_tensor_desc_t* q1,  /* [..., 4] f32/f64 */
    const cplx_tensor_desc_t* q2,  /* [..., 4] f32/f64 */
    const cplx_tensor_desc_t* out, /* [..., 4] f32/f64 */
    void* stream);

CPLX_API int32_t cplx_quat_rotate(
    const cplx_tensor_desc_t* q,   /* [..., 4] f32/f64 */
    const cplx_tensor_desc_t* vec, /* [..., 3] f32/f64 */
    const cplx_tensor_desc_t* out, /* [..., 3] f32/f64 */
    void* stream);

CPLX_API int32_t cplx_quat_slerp(
    const cplx_tensor_desc_t* q0,  /* [..., 4] f32/f64 */
    const cplx_tensor_desc_t* q1,  /* [..., 4] f32/f64 */
    const cplx_tensor_desc_t* t,   /* [1] or [...] real f32/f64 */
    const cplx_tensor_desc_t* out, /* [..., 4] f32/f64 */
    void* stream);

CPLX_API int32_t cplx_split_mul(
    const cplx_tensor_desc_t* a,   /* [..., 2] f32/f64 */
    const cplx_tensor_desc_t* b,   /* [..., 2] f32/f64 */
    const cplx_tensor_desc_t* out, /* [..., 2] f32/f64 */
    void* stream);

CPLX_API int32_t cplx_split_exp(
    const cplx_tensor_desc_t* z,   /* [..., 2] f32/f64 */
    const cplx_tensor_desc_t* out, /* [..., 2] f32/f64 */
    void* stream);

CPLX_API int32_t cplx_dual_complex_exp(
    const cplx_tensor_desc_t* val,     /* [...] complex */
    const cplx_tensor_desc_t* eps,     /* [...] complex */
    const cplx_tensor_desc_t* out_val, /* [...] complex */
    const cplx_tensor_desc_t* out_eps, /* [...] complex */
    void* stream);

/* Additional CVNN activations & gated units */
CPLX_API int32_t cplx_split_gelu_fwd(
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* out,
    void* stream);

CPLX_API int32_t cplx_split_gelu_bwd(
    const cplx_tensor_desc_t* grad_out,
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* grad_z,
    void* stream);

CPLX_API int32_t cplx_mod_silu_fwd(
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* out,
    float eps,
    void* stream);

CPLX_API int32_t cplx_mod_silu_bwd(
    const cplx_tensor_desc_t* grad_out,
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* grad_z,
    float eps,
    void* stream);

CPLX_API int32_t cplx_mod_tanh_fwd(
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* out,
    void* stream);

CPLX_API int32_t cplx_mod_tanh_bwd(
    const cplx_tensor_desc_t* grad_out,
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* grad_z,
    void* stream);

CPLX_API int32_t cplx_mod_swiglu_fwd(
    const cplx_tensor_desc_t* gate,
    const cplx_tensor_desc_t* val,
    const cplx_tensor_desc_t* out,
    float eps,
    void* stream);

CPLX_API int32_t cplx_mod_swiglu_bwd(
    const cplx_tensor_desc_t* grad_out,
    const cplx_tensor_desc_t* gate,
    const cplx_tensor_desc_t* val,
    const cplx_tensor_desc_t* grad_gate, /* nullable */
    const cplx_tensor_desc_t* grad_val,  /* nullable */
    float eps,
    void* stream);

/* Phase-preserving stateless complex dropout (stride == 1 elementwise, H*W for 2D channel drop) */
CPLX_API int32_t cplx_dropout_fwd(
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* out,
    float p,
    uint64_t seed,
    int64_t channel_elem_stride,
    void* stream);

CPLX_API int32_t cplx_dropout_bwd(
    const cplx_tensor_desc_t* grad_out,
    const cplx_tensor_desc_t* grad_z,
    float p,
    uint64_t seed,
    int64_t channel_elem_stride,
    void* stream);

/* Complex modulus softmax (mode=1 outputs phase-preserving complex, mode=0 outputs real f32 probs) */
CPLX_API int32_t cplx_softmax_fwd(
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* out,
    float tau,
    int32_t phase_preserve,
    float eps,
    void* stream);

CPLX_API int32_t cplx_softmax_bwd(
    const cplx_tensor_desc_t* grad_out,
    const cplx_tensor_desc_t* z,
    const cplx_tensor_desc_t* fwd_out,
    const cplx_tensor_desc_t* grad_z,
    float tau,
    int32_t phase_preserve,
    float eps,
    void* stream);

/* Complex 2D pooling */
CPLX_API int32_t cplx_mod_maxpool2d_fwd(
    const cplx_tensor_desc_t* in,          /* [N, C, H, W] complex */
    const cplx_tensor_desc_t* out,         /* [N, C, Ho, Wo] complex */
    const cplx_tensor_desc_t* indices_i32, /* [N, C, Ho, Wo] i32 */
    int32_t kH, int32_t kW,
    int32_t sH, int32_t sW,
    int32_t pH, int32_t pW,
    void* stream);

CPLX_API int32_t cplx_mod_maxpool2d_bwd(
    const cplx_tensor_desc_t* grad_out,    /* [N, C, Ho, Wo] complex */
    const cplx_tensor_desc_t* indices_i32, /* [N, C, Ho, Wo] i32 */
    const cplx_tensor_desc_t* grad_in,     /* [N, C, H, W] complex */
    void* stream);

CPLX_API int32_t cplx_avgpool2d_fwd(
    const cplx_tensor_desc_t* in,  /* [N, C, H, W] complex */
    const cplx_tensor_desc_t* out, /* [N, C, Ho, Wo] complex */
    int32_t kH, int32_t kW,
    int32_t sH, int32_t sW,
    int32_t pH, int32_t pW,
    int32_t count_include_pad,
    void* stream);

CPLX_API int32_t cplx_avgpool2d_bwd(
    const cplx_tensor_desc_t* grad_out, /* [N, C, Ho, Wo] complex */
    const cplx_tensor_desc_t* grad_in,  /* [N, C, H, W] complex */
    int32_t kH, int32_t kW,
    int32_t sH, int32_t sW,
    int32_t pH, int32_t pW,
    int32_t count_include_pad,
    void* stream);

/* Complex 2x2 whitening BatchNorm & GroupNorm */
CPLX_API int32_t cplx_batch_norm_fwd(
    const cplx_tensor_desc_t* x,            /* [N, C, S] complex */
    const cplx_tensor_desc_t* gamma,        /* nullable: [C, 3] f32 */
    const cplx_tensor_desc_t* beta,         /* nullable: [C] complex matching x */
    const cplx_tensor_desc_t* out,          /* [N, C, S] complex */
    const cplx_tensor_desc_t* running_mean, /* nullable: [C] cfloat */
    const cplx_tensor_desc_t* running_cov,  /* nullable: [C, 3] f32 (vrr, vii, vri) */
    const cplx_tensor_desc_t* save_mean,    /* nullable: [C] cfloat */
    const cplx_tensor_desc_t* save_w,       /* nullable: [C, 3] f32 (wrr, wii, wri) */
    int32_t training,
    float momentum,
    float eps,
    void* stream);

CPLX_API int32_t cplx_batch_norm_bwd(
    const cplx_tensor_desc_t* grad_out,   /* [N, C, S] complex */
    const cplx_tensor_desc_t* x,          /* [N, C, S] complex */
    const cplx_tensor_desc_t* mean,       /* [C] cfloat */
    const cplx_tensor_desc_t* w,          /* [C, 3] f32 */
    const cplx_tensor_desc_t* gamma,      /* nullable: [C, 3] f32 */
    const cplx_tensor_desc_t* grad_x,     /* [N, C, S] complex */
    const cplx_tensor_desc_t* grad_gamma, /* nullable: [C, 3] f32 */
    const cplx_tensor_desc_t* grad_beta,  /* nullable: [C] complex matching x */
    void* stream);

CPLX_API int32_t cplx_group_norm_fwd(
    const cplx_tensor_desc_t* x,         /* [N, C, S] complex */
    const cplx_tensor_desc_t* gamma,     /* nullable: [C, 3] f32 */
    const cplx_tensor_desc_t* beta,      /* nullable: [C] complex matching x */
    const cplx_tensor_desc_t* out,       /* [N, C, S] complex */
    const cplx_tensor_desc_t* save_mean, /* nullable: [N*G] cfloat */
    const cplx_tensor_desc_t* save_w,    /* nullable: [N*G, 3] f32 */
    int32_t num_groups,
    float eps,
    void* stream);

CPLX_API int32_t cplx_group_norm_bwd(
    const cplx_tensor_desc_t* grad_out,   /* [N, C, S] complex */
    const cplx_tensor_desc_t* x,          /* [N, C, S] complex */
    const cplx_tensor_desc_t* mean,       /* [N*G] cfloat */
    const cplx_tensor_desc_t* w,          /* [N*G, 3] f32 */
    const cplx_tensor_desc_t* gamma,      /* nullable: [C, 3] f32 */
    const cplx_tensor_desc_t* grad_x,     /* [N, C, S] complex */
    const cplx_tensor_desc_t* grad_gamma, /* nullable: [C, 3] f32 */
    const cplx_tensor_desc_t* grad_beta,  /* nullable: [C] complex matching x */
    int32_t num_groups,
    void* stream);

/* Gauss 3M complex matrix / convolution prep & combine */
CPLX_API int32_t cplx_split_3m(
    const cplx_tensor_desc_t* z,       /* [...] complex */
    const cplx_tensor_desc_t* out_re,  /* [...] real f16/bf16/f32 */
    const cplx_tensor_desc_t* out_im,  /* [...] real f16/bf16/f32 (negated if conj!=0) */
    const cplx_tensor_desc_t* out_sum, /* [...] real f16/bf16/f32 (re+im or re-im) */
    int32_t conj,
    void* stream);

CPLX_API int32_t cplx_combine_3m(
    const cplx_tensor_desc_t* p1,    /* xr * wr */
    const cplx_tensor_desc_t* p2,    /* xi * wi */
    const cplx_tensor_desc_t* p3,    /* (xr + xi) * (wr + wi) */
    const cplx_tensor_desc_t* bias,  /* nullable: 1D complex broadcastable */
    const cplx_tensor_desc_t* out_z, /* [...] complex */
    void* stream);

/* MRI / Non-Cartesian 2D Kaiser-Bessel NUFFT */
CPLX_API int32_t cplx_nufft2d_interp(
    const cplx_tensor_desc_t* grid,     /* [B, Hg, Wg] complex */
    const cplx_tensor_desc_t* traj_yx,  /* [M, 2] f32 in grid coords [0, Hg) x [0, Wg) */
    const cplx_tensor_desc_t* out_vals, /* [B, M] complex */
    int32_t width_j,
    float beta,
    void* stream);

CPLX_API int32_t cplx_nufft2d_spread(
    const cplx_tensor_desc_t* vals,     /* [B, M] complex */
    const cplx_tensor_desc_t* traj_yx,  /* [M, 2] f32 */
    const cplx_tensor_desc_t* out_grid, /* [B, Hg, Wg] complex */
    int32_t width_j,
    float beta,
    void* stream);

/* Radar / Sonar 2D Time-Domain SAR Backprojection */
CPLX_API int32_t cplx_sar_bp_2d(
    const cplx_tensor_desc_t* pixels,         /* [Npix, 3] f32 */
    const cplx_tensor_desc_t* ant_pos,        /* [Npulses, 3] f32 */
    const cplx_tensor_desc_t* range_profiles, /* [Npulses, Nr] complex */
    const cplx_tensor_desc_t* out_img,        /* [Npix] complex */
    float r0,
    float dr,
    float k_two_way,
    int32_t fast_phase,
    void* stream);

/* Wireless MIMO / MVDR Batched Hermitian Gram Solve: (H^H H + alpha I) x = H^H y (K <= 16) */
CPLX_API int32_t cplx_hermitian_gram_solve(
    const cplx_tensor_desc_t* H,     /* [B, R, K] complex */
    const cplx_tensor_desc_t* y,     /* [B, R, M] complex */
    const cplx_tensor_desc_t* out_x, /* [B, K, M] complex */
    float alpha,
    void* stream);

/* RF Digital Predistortion / Power Amplifier Memory Polynomial */
CPLX_API int32_t cplx_rf_memory_poly_fwd(
    const cplx_tensor_desc_t* x,     /* [B, T] complex */
    const cplx_tensor_desc_t* coef,  /* [M_taps, P_orders] complex */
    const cplx_tensor_desc_t* out_y, /* [B, T] complex */
    void* stream);

CPLX_API int32_t cplx_rf_memory_poly_bwd(
    const cplx_tensor_desc_t* grad_out,  /* [B, T] complex */
    const cplx_tensor_desc_t* x,         /* [B, T] complex */
    const cplx_tensor_desc_t* coef,      /* [M_taps, P_orders] complex */
    const cplx_tensor_desc_t* grad_x,    /* nullable: [B, T] complex */
    const cplx_tensor_desc_t* grad_coef, /* nullable: [M_taps, P_orders] complex */
    void* stream);

/* Quantum Statevector Gate & Pauli Expectation Kernels */
CPLX_API int32_t cplx_quantum_gate_1q(
    const cplx_tensor_desc_t* sv_in,  /* [B, 2^n] or [2^n] complex */
    const cplx_tensor_desc_t* sv_out, /* same shape/dtype (may alias sv_in) */
    const cplx_tensor_desc_t* u2x2,   /* [4] or [2, 2] complex */
    int32_t num_qubits,
    int32_t target_qubit,
    void* stream);

CPLX_API int32_t cplx_quantum_gate_2q(
    const cplx_tensor_desc_t* sv_in,  /* [B, 2^n] or [2^n] complex */
    const cplx_tensor_desc_t* sv_out, /* same shape/dtype (may alias sv_in) */
    const cplx_tensor_desc_t* u4x4,   /* [16] or [4, 4] complex */
    int32_t num_qubits,
    int32_t q0,
    int32_t q1,
    void* stream);

CPLX_API int32_t cplx_quantum_pauli_exp(
    const cplx_tensor_desc_t* sv,      /* [B, 2^n] or [2^n] complex */
    const cplx_tensor_desc_t* out_exp, /* [B] or [1] f32 */
    uint64_t z_mask,
    uint64_t x_mask,
    int32_t y_count,
    void* stream);

/* Complex Audio / Speech DeepFilter 2D T-F Filtering */
CPLX_API int32_t cplx_deep_filter_2d_fwd(
    const cplx_tensor_desc_t* x,     /* [B, T, F] complex */
    const cplx_tensor_desc_t* w,     /* [B, T, F, k_time * k_freq] complex */
    const cplx_tensor_desc_t* out_y, /* [B, T, F] complex */
    int32_t k_time,
    int32_t k_freq,
    int32_t center_t,
    void* stream);

CPLX_API int32_t cplx_deep_filter_2d_bwd(
    const cplx_tensor_desc_t* grad_out, /* [B, T, F] complex */
    const cplx_tensor_desc_t* x,        /* [B, T, F] complex */
    const cplx_tensor_desc_t* w,        /* [B, T, F, k_time * k_freq] complex */
    const cplx_tensor_desc_t* grad_x,   /* nullable: [B, T, F] complex */
    const cplx_tensor_desc_t* grad_w,   /* nullable: [B, T, F, k_time * k_freq] complex */
    int32_t k_time,
    int32_t k_freq,
    int32_t center_t,
    void* stream);

/* 3D MRI / Cryo-EM Kaiser-Bessel NUFFT (Interpolation & Adjoint Spreading) */
CPLX_API int32_t cplx_nufft3d_interp(
    const cplx_tensor_desc_t* grid,     /* [B, Dg, Hg, Wg] complex */
    const cplx_tensor_desc_t* traj_zyx, /* [M, 3] f32 in oversampled grid units */
    const cplx_tensor_desc_t* out_vals, /* [B, M] complex */
    int32_t J,
    float beta,
    void* stream);

CPLX_API int32_t cplx_nufft3d_spread(
    const cplx_tensor_desc_t* vals,     /* [B, M] complex */
    const cplx_tensor_desc_t* traj_zyx, /* [M, 3] f32 */
    const cplx_tensor_desc_t* out_grid, /* [B, Dg, Hg, Wg] complex (zeroed internally) */
    int32_t J,
    float beta,
    void* stream);

/* Batched Small-Matrix Hermitian Eigendecomposition: A = V diag(w) V^H (1 <= N <= 16) */
CPLX_API int32_t cplx_hermitian_eigh(
    const cplx_tensor_desc_t* A,         /* [B, N, N] Hermitian complex */
    const cplx_tensor_desc_t* out_evals, /* [B, N] f32/f64 real (ascending) */
    const cplx_tensor_desc_t* out_evecs, /* [B, N, N] complex unitary columns */
    int32_t max_sweeps,
    void* stream);

/* Polar / Phase-Amplitude Complex Quantization & Dequantization */
/* mode: 0 = 8-bit polar (4b mag + 4b phase -> [..., N] u8),
 *       1 = 16-bit polar (8b mag + 8b phase -> [..., N, 2] u8),
 *       2 = 8-bit phase-only unit-circle ([..., N] u8, scale unused/ones) */
CPLX_API int32_t cplx_polar_quantize(
    const cplx_tensor_desc_t* z,          /* [..., G * group_size] complex */
    const cplx_tensor_desc_t* out_codes,  /* u8: [..., N] (mode 0/2) or [..., N, 2] (mode 1) */
    const cplx_tensor_desc_t* out_scales, /* f32: [..., G] */
    int32_t group_size,
    int32_t mode,
    void* stream);

CPLX_API int32_t cplx_polar_dequantize(
    const cplx_tensor_desc_t* codes,  /* u8 */
    const cplx_tensor_desc_t* scales, /* f32: [..., G] */
    const cplx_tensor_desc_t* out_z,  /* [..., G * group_size] complex */
    int32_t group_size,
    int32_t mode,
    void* stream);

/* Fused Shared-Memory Radix-2 1D Spectral Filter: ifft(fft(x) * h_ft), L in {32,64,128,256,512,1024} */
CPLX_API int32_t cplx_spectral_filter_1d_fused(
    const cplx_tensor_desc_t* x,     /* [B, C, L] complex */
    const cplx_tensor_desc_t* h_ft,  /* [1, L] or [C, L] or [B, C, L] complex */
    const cplx_tensor_desc_t* out_y, /* [B, C, L] complex */
    void* stream);

/* Ozaki Scheme II (Chinese Remainder Theorem) INT8 Tensor Core FP64 GEMM codecs */
CPLX_API int32_t cplx_ozaki_mod_encode(
    const cplx_tensor_desc_t* x,       /* [R, C] f64 */
    const cplx_tensor_desc_t* exps,    /* [R] (axis=0) or [C] (axis=1) i32 */
    const cplx_tensor_desc_t* out_mod, /* [16, R, C] i8 centered residues */
    int32_t axis,
    int32_t beta,
    void* stream);

CPLX_API int32_t cplx_ozaki_crt_decode(
    const cplx_tensor_desc_t* prod_mod, /* [16, M, N] i32 INT8 GEMM outputs */
    const cplx_tensor_desc_t* ea,       /* [M] i32 */
    const cplx_tensor_desc_t* eb,       /* [N] i32 */
    const cplx_tensor_desc_t* out,      /* [M, N] f64 */
    int32_t beta,
    void* stream);

/* 2D & 3D Exponential-of-Semicircle (ES) Bin-Sorted Shared-Memory NUFFT */
CPLX_API int32_t cplx_nufft2d_es_interp_smem(
    const cplx_tensor_desc_t* grid,        /* [B, Hg, Wg] complex */
    const cplx_tensor_desc_t* traj_yx,     /* [M, 2] f32 */
    const cplx_tensor_desc_t* pt_order,    /* [M] i32 */
    const cplx_tensor_desc_t* bin_offsets, /* [num_bins + 1] i32 */
    const cplx_tensor_desc_t* out_vals,    /* [B, M] complex */
    int32_t J,
    float beta,
    int32_t tile_h,
    int32_t tile_w,
    void* stream);

CPLX_API int32_t cplx_nufft2d_es_spread_smem(
    const cplx_tensor_desc_t* vals,        /* [B, M] complex */
    const cplx_tensor_desc_t* traj_yx,     /* [M, 2] f32 */
    const cplx_tensor_desc_t* pt_order,    /* [M] i32 */
    const cplx_tensor_desc_t* bin_offsets, /* [num_bins + 1] i32 */
    const cplx_tensor_desc_t* out_grid,    /* [B, Hg, Wg] complex */
    int32_t J,
    float beta,
    int32_t tile_h,
    int32_t tile_w,
    void* stream);

CPLX_API int32_t cplx_nufft3d_es_interp_smem(
    const cplx_tensor_desc_t* grid,        /* [B, Dg, Hg, Wg] complex */
    const cplx_tensor_desc_t* traj_zyx,    /* [M, 3] f32 */
    const cplx_tensor_desc_t* pt_order,    /* [M] i32 */
    const cplx_tensor_desc_t* bin_offsets, /* [num_bins + 1] i32 */
    const cplx_tensor_desc_t* out_vals,    /* [B, M] complex */
    int32_t J,
    float beta,
    int32_t tile_d,
    int32_t tile_h,
    int32_t tile_w,
    void* stream);

CPLX_API int32_t cplx_nufft3d_es_spread_smem(
    const cplx_tensor_desc_t* vals,        /* [B, M] complex */
    const cplx_tensor_desc_t* traj_zyx,    /* [M, 3] f32 */
    const cplx_tensor_desc_t* pt_order,    /* [M] i32 */
    const cplx_tensor_desc_t* bin_offsets, /* [num_bins + 1] i32 */
    const cplx_tensor_desc_t* out_grid,    /* [B, Dg, Hg, Wg] complex */
    int32_t J,
    float beta,
    int32_t tile_d,
    int32_t tile_h,
    int32_t tile_w,
    void* stream);

/* Fused Phase-Equivariant ComplexAdamW Optimizer Step (single & multi-tensor batch) */
CPLX_API int32_t cplx_adamw_step(
    const cplx_tensor_desc_t* param,      /* [...] complex (chalf/cbf16/cfloat/cdouble) */
    const cplx_tensor_desc_t* grad,       /* [...] matching complex */
    const cplx_tensor_desc_t* exp_avg,    /* [..., 2] f32 (2*N elements) */
    const cplx_tensor_desc_t* exp_avg_sq, /* [...] (pe!=0, N) or [..., 2] (pe==0, 2*N) f32 */
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float step_size,
    float inv_bc2,
    int32_t phase_equivariant,
    void* stream);

CPLX_API int32_t cplx_adamw_step_multi(
    int32_t count,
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
    void* stream);

/* Fused Depthwise Complex 1D Convolution (groups == C_in == C_out) */
CPLX_API int32_t cplx_depthwise_conv1d_fwd(
    const cplx_tensor_desc_t* x,      /* [B, C, L_in] complex */
    const cplx_tensor_desc_t* weight, /* [C, 1, K] complex */
    const cplx_tensor_desc_t* bias,   /* nullable: [C] complex */
    const cplx_tensor_desc_t* out,    /* [B, C, L_out] complex */
    int32_t stride,
    int32_t padding,
    int32_t dilation,
    void* stream);

CPLX_API int32_t cplx_depthwise_conv1d_bwd(
    const cplx_tensor_desc_t* grad_out, /* [B, C, L_out] complex */
    const cplx_tensor_desc_t* x,        /* [B, C, L_in] complex */
    const cplx_tensor_desc_t* weight,   /* [C, 1, K] complex */
    const cplx_tensor_desc_t* grad_x,   /* nullable: [B, C, L_in] complex */
    const cplx_tensor_desc_t* grad_w,   /* nullable: [C, 1, K] complex */
    const cplx_tensor_desc_t* grad_b,   /* nullable: [C] complex */
    int32_t stride,
    int32_t padding,
    int32_t dilation,
    void* stream);

/* Fused Selective Complex Wave SSM Scan (gates + polar + norm-scale + diagonal scan) */
CPLX_API int32_t cplx_selective_scan_fwd(
    const cplx_tensor_desc_t* r_raw,      /* [B, T, D] f32 */
    const cplx_tensor_desc_t* dtheta_raw, /* [B, T, D] f32 */
    const cplx_tensor_desc_t* i_raw,      /* [B, T, D] f32 */
    const cplx_tensor_desc_t* base_omega, /* [D] f32 */
    const cplx_tensor_desc_t* v_in,       /* [B, T, D] complex */
    const cplx_tensor_desc_t* h0,         /* nullable: [B, D] complex */
    const cplx_tensor_desc_t* out_h,      /* [B, T, D] complex */
    float r_min,
    float r_max,
    float theta_scale,
    void* stream);

CPLX_API int32_t cplx_selective_scan_bwd(
    const cplx_tensor_desc_t* r_raw,           /* [B, T, D] f32 */
    const cplx_tensor_desc_t* dtheta_raw,      /* [B, T, D] f32 */
    const cplx_tensor_desc_t* i_raw,           /* [B, T, D] f32 */
    const cplx_tensor_desc_t* base_omega,      /* [D] f32 */
    const cplx_tensor_desc_t* v_in,            /* [B, T, D] complex */
    const cplx_tensor_desc_t* h_fwd,           /* [B, T, D] complex */
    const cplx_tensor_desc_t* h0,              /* nullable: [B, D] complex */
    const cplx_tensor_desc_t* grad_h,          /* [B, T, D] complex */
    const cplx_tensor_desc_t* grad_r_raw,      /* [B, T, D] f32 */
    const cplx_tensor_desc_t* grad_dtheta_raw, /* [B, T, D] f32 */
    const cplx_tensor_desc_t* grad_i_raw,      /* [B, T, D] f32 */
    const cplx_tensor_desc_t* grad_base_omega, /* nullable: [D] f32 */
    const cplx_tensor_desc_t* grad_v_in,       /* [B, T, D] complex */
    const cplx_tensor_desc_t* grad_h0,         /* nullable: [B, D] complex */
    float r_min,
    float r_max,
    float theta_scale,
    void* stream);

#ifdef __cplusplus
}
#endif

#endif /* CPLX_C_API_H_ */
