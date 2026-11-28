#pragma once

#include <cplx/c_api.h>
#include <cplx/tensor.hpp>
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace cplx::ops {

namespace detail {

inline void check_status(int32_t rc, const char* fn) {
    if (rc != 0) {
        const char* msg = cplx_last_error();
        throw std::runtime_error(std::string(fn) + " failed (" + std::to_string(rc) + "): " +
                                 (msg ? msg : "unknown error"));
    }
}

template <typename T>
inline const cplx_tensor_desc_t* maybe_desc(const tensor_view<T>* v, cplx_tensor_desc_t& storage) noexcept {
    if (v == nullptr || v->data == nullptr) {
        return nullptr;
    }
    storage = v->to_desc();
    return &storage;
}

}  // namespace detail

template <typename Z, typename B>
inline void modrelu_fwd(const tensor_view<const Z>& z,
                        const tensor_view<const B>& bias,
                        const tensor_view<Z>& out,
                        float eps = 1e-6f,
                        cudaStream_t stream = nullptr) {
    const auto dz = z.to_desc();
    const auto db = bias.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_modrelu_fwd(&dz, &db, &do_, eps, stream), "cplx_modrelu_fwd");
}

template <typename Z, typename B>
inline void modrelu_bwd(const tensor_view<const Z>& grad_out,
                        const tensor_view<const Z>& z,
                        const tensor_view<const B>& bias,
                        const tensor_view<Z>& grad_z,
                        std::type_identity_t<const tensor_view<B>*> grad_bias = nullptr,
                        float eps = 1e-6f,
                        cudaStream_t stream = nullptr) {
    const auto dg = grad_out.to_desc();
    const auto dz = z.to_desc();
    const auto db = bias.to_desc();
    const auto dgz = grad_z.to_desc();
    cplx_tensor_desc_t dgb_s{};
    const auto* dgb = detail::maybe_desc(grad_bias, dgb_s);
    detail::check_status(cplx_modrelu_bwd(&dg, &dz, &db, &dgz, dgb, eps, stream), "cplx_modrelu_bwd");
}

template <typename Z>
inline void cardioid_fwd(const tensor_view<const Z>& z,
                         const tensor_view<Z>& out,
                         float eps = 1e-12f,
                         cudaStream_t stream = nullptr) {
    const auto dz = z.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_cardioid_fwd(&dz, &do_, eps, stream), "cplx_cardioid_fwd");
}

template <typename Z>
inline void cardioid_bwd(const tensor_view<const Z>& grad_out,
                         const tensor_view<const Z>& z,
                         const tensor_view<Z>& grad_z,
                         float eps = 1e-12f,
                         cudaStream_t stream = nullptr) {
    const auto dg = grad_out.to_desc();
    const auto dz = z.to_desc();
    const auto dgz = grad_z.to_desc();
    detail::check_status(cplx_cardioid_bwd(&dg, &dz, &dgz, eps, stream), "cplx_cardioid_bwd");
}

template <typename Z>
inline void zrelu_fwd(const tensor_view<const Z>& z,
                      const tensor_view<Z>& out,
                      cudaStream_t stream = nullptr) {
    const auto dz = z.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_zrelu_fwd(&dz, &do_, stream), "cplx_zrelu_fwd");
}

template <typename Z>
inline void zrelu_bwd(const tensor_view<const Z>& grad_out,
                      const tensor_view<const Z>& z,
                      const tensor_view<Z>& grad_z,
                      cudaStream_t stream = nullptr) {
    const auto dg = grad_out.to_desc();
    const auto dz = z.to_desc();
    const auto dgz = grad_z.to_desc();
    detail::check_status(cplx_zrelu_bwd(&dg, &dz, &dgz, stream), "cplx_zrelu_bwd");
}

template <typename Z>
inline void crelu_fwd(const tensor_view<const Z>& z,
                      const tensor_view<Z>& out,
                      cudaStream_t stream = nullptr) {
    const auto dz = z.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_crelu_fwd(&dz, &do_, stream), "cplx_crelu_fwd");
}

template <typename Z>
inline void crelu_bwd(const tensor_view<const Z>& grad_out,
                      const tensor_view<const Z>& z,
                      const tensor_view<Z>& grad_z,
                      cudaStream_t stream = nullptr) {
    const auto dg = grad_out.to_desc();
    const auto dz = z.to_desc();
    const auto dgz = grad_z.to_desc();
    detail::check_status(cplx_crelu_bwd(&dg, &dz, &dgz, stream), "cplx_crelu_bwd");
}

template <typename Z, typename R>
inline void rotary_fwd(const tensor_view<const Z>& z,
                       const tensor_view<const R>& cos_t,
                       const tensor_view<const R>& sin_t,
                       const tensor_view<Z>& out,
                       cudaStream_t stream = nullptr) {
    const auto dz = z.to_desc();
    const auto dc = cos_t.to_desc();
    const auto ds = sin_t.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_rotary_fwd(&dz, &dc, &ds, &do_, stream), "cplx_rotary_fwd");
}

template <typename Z, typename R>
inline void rotary_bwd(const tensor_view<const Z>& grad_out,
                       const tensor_view<const Z>& z,
                       const tensor_view<const R>& cos_t,
                       const tensor_view<const R>& sin_t,
                       const tensor_view<Z>& grad_z,
                       cudaStream_t stream = nullptr) {
    const auto dg = grad_out.to_desc();
    const auto dz = z.to_desc();
    const auto dc = cos_t.to_desc();
    const auto ds = sin_t.to_desc();
    const auto dgz = grad_z.to_desc();
    detail::check_status(cplx_rotary_bwd(&dg, &dz, &dc, &ds, &dgz, stream), "cplx_rotary_bwd");
}

template <typename Z>
inline void layernorm_fwd(const tensor_view<const Z>& x,
                          const tensor_view<const float>* gamma,
                          std::type_identity_t<const tensor_view<const Z>*> beta,
                          const tensor_view<Z>& out,
                          const tensor_view<cfloat>* mean_out = nullptr,
                          const tensor_view<float>* w_out = nullptr,
                          float eps = 1e-5f,
                          cudaStream_t stream = nullptr) {
    const auto dx = x.to_desc();
    const auto do_ = out.to_desc();
    cplx_tensor_desc_t dg_s{}, db_s{}, dm_s{}, dw_s{};
    detail::check_status(
        cplx_layernorm_fwd(
            &dx,
            detail::maybe_desc(gamma, dg_s),
            detail::maybe_desc(beta, db_s),
            &do_,
            detail::maybe_desc(mean_out, dm_s),
            detail::maybe_desc(w_out, dw_s),
            eps,
            stream),
        "cplx_layernorm_fwd");
}

template <typename Z>
inline void layernorm_bwd(const tensor_view<const Z>& grad_out,
                          const tensor_view<const Z>& x,
                          const tensor_view<const cfloat>& mean,
                          const tensor_view<const float>& w,
                          const tensor_view<const float>* gamma,
                          const tensor_view<Z>& grad_x,
                          const tensor_view<float>* grad_gamma = nullptr,
                          std::type_identity_t<const tensor_view<Z>*> grad_beta = nullptr,
                          cudaStream_t stream = nullptr) {
    const auto dgo = grad_out.to_desc();
    const auto dx = x.to_desc();
    const auto dm = mean.to_desc();
    const auto dw = w.to_desc();
    const auto dgx = grad_x.to_desc();
    cplx_tensor_desc_t dg_s{}, dgg_s{}, dgb_s{};
    detail::check_status(
        cplx_layernorm_bwd(
            &dgo,
            &dx,
            &dm,
            &dw,
            detail::maybe_desc(gamma, dg_s),
            &dgx,
            detail::maybe_desc(grad_gamma, dgg_s),
            detail::maybe_desc(grad_beta, dgb_s),
            stream),
        "cplx_layernorm_bwd");
}

template <typename Z, typename G>
inline void rmsnorm_fwd(const tensor_view<const Z>& x,
                        const tensor_view<const G>* gamma,
                        const tensor_view<Z>& out,
                        const tensor_view<float>* inv_rms_out = nullptr,
                        float eps = 1e-5f,
                        cudaStream_t stream = nullptr) {
    const auto dx = x.to_desc();
    const auto do_ = out.to_desc();
    cplx_tensor_desc_t dg_s{}, dr_s{};
    detail::check_status(
        cplx_rmsnorm_fwd(
            &dx,
            detail::maybe_desc(gamma, dg_s),
            &do_,
            detail::maybe_desc(inv_rms_out, dr_s),
            eps,
            stream),
        "cplx_rmsnorm_fwd");
}

template <typename Z>
inline void rmsnorm_fwd(const tensor_view<const Z>& x,
                        std::nullptr_t,
                        const tensor_view<Z>& out,
                        const tensor_view<float>* inv_rms_out = nullptr,
                        float eps = 1e-5f,
                        cudaStream_t stream = nullptr) {
    rmsnorm_fwd<Z, float>(x, static_cast<const tensor_view<const float>*>(nullptr), out, inv_rms_out, eps, stream);
}

template <typename Z, typename G>
inline void rmsnorm_bwd(const tensor_view<const Z>& grad_out,
                        const tensor_view<const Z>& x,
                        const tensor_view<const float>& inv_rms,
                        const tensor_view<const G>* gamma,
                        const tensor_view<Z>& grad_x,
                        const tensor_view<G>* grad_gamma = nullptr,
                        cudaStream_t stream = nullptr) {
    const auto dgo = grad_out.to_desc();
    const auto dx = x.to_desc();
    const auto dir = inv_rms.to_desc();
    const auto dgx = grad_x.to_desc();
    cplx_tensor_desc_t dg_s{}, dgg_s{};
    detail::check_status(
        cplx_rmsnorm_bwd(
            &dgo,
            &dx,
            &dir,
            detail::maybe_desc(gamma, dg_s),
            &dgx,
            detail::maybe_desc(grad_gamma, dgg_s),
            stream),
        "cplx_rmsnorm_bwd");
}

template <typename Z>
inline void rmsnorm_bwd(const tensor_view<const Z>& grad_out,
                        const tensor_view<const Z>& x,
                        const tensor_view<const float>& inv_rms,
                        std::nullptr_t,
                        const tensor_view<Z>& grad_x,
                        std::nullptr_t = nullptr,
                        cudaStream_t stream = nullptr) {
    rmsnorm_bwd<Z, float>(
        grad_out, x, inv_rms, static_cast<const tensor_view<const float>*>(nullptr), grad_x, nullptr, stream);
}

template <typename Z>
inline void diag_scan_fwd(const tensor_view<const Z>& a,
                          const tensor_view<const Z>& u,
                          std::type_identity_t<const tensor_view<const Z>*> h0,
                          const tensor_view<Z>& out_h,
                          bool t_inner = false,
                          cudaStream_t stream = nullptr) {
    const auto da = a.to_desc();
    const auto du = u.to_desc();
    const auto doh = out_h.to_desc();
    cplx_tensor_desc_t dh0_s{};
    detail::check_status(
        cplx_diag_scan_fwd(&da, &du, detail::maybe_desc(h0, dh0_s), &doh, t_inner ? 1 : 0, stream),
        "cplx_diag_scan_fwd");
}

template <typename Z>
inline void diag_scan_bwd(const tensor_view<const Z>& a,
                          const tensor_view<const Z>& h_fwd,
                          std::type_identity_t<const tensor_view<const Z>*> h0,
                          const tensor_view<const Z>& grad_h,
                          const tensor_view<Z>& grad_a,
                          const tensor_view<Z>& grad_u,
                          std::type_identity_t<const tensor_view<Z>*> grad_h0 = nullptr,
                          bool t_inner = false,
                          cudaStream_t stream = nullptr) {
    const auto da = a.to_desc();
    const auto dh = h_fwd.to_desc();
    const auto dgh = grad_h.to_desc();
    const auto dga = grad_a.to_desc();
    const auto dgu = grad_u.to_desc();
    cplx_tensor_desc_t dh0_s{}, dgh0_s{};
    detail::check_status(
        cplx_diag_scan_bwd(
            &da,
            &dh,
            detail::maybe_desc(h0, dh0_s),
            &dgh,
            &dga,
            &dgu,
            detail::maybe_desc(grad_h0, dgh0_s),
            t_inner ? 1 : 0,
            stream),
        "cplx_diag_scan_bwd");
}

template <typename Z, typename R>
inline void split_to_planar(const tensor_view<const Z>& z,
                            const tensor_view<R>& out_re,
                            const tensor_view<R>& out_im,
                            cudaStream_t stream = nullptr) {
    const auto dz = z.to_desc();
    const auto dr = out_re.to_desc();
    const auto di = out_im.to_desc();
    detail::check_status(cplx_split_to_planar(&dz, &dr, &di, stream), "cplx_split_to_planar");
}

template <typename R, typename Z>
inline void combine_4m(const tensor_view<const R>& p_rr,
                       const tensor_view<const R>& p_ii,
                       const tensor_view<const R>& p_ri,
                       const tensor_view<const R>& p_ir,
                       std::type_identity_t<const tensor_view<const Z>*> bias,
                       const tensor_view<Z>& out_z,
                       cudaStream_t stream = nullptr) {
    const auto drr = p_rr.to_desc();
    const auto dii = p_ii.to_desc();
    const auto dri = p_ri.to_desc();
    const auto dir = p_ir.to_desc();
    const auto doz = out_z.to_desc();
    cplx_tensor_desc_t db_s{};
    detail::check_status(
        cplx_combine_4m(&drr, &dii, &dri, &dir, detail::maybe_desc(bias, db_s), &doz, stream),
        "cplx_combine_4m");
}

template <typename Z>
inline void spectral_gather_2d(const tensor_view<const Z>& x_ft,
                               const tensor_view<Z>& out_modes,
                               int32_t m1,
                               int32_t m2,
                               cudaStream_t stream = nullptr) {
    const auto dx = x_ft.to_desc();
    const auto do_ = out_modes.to_desc();
    detail::check_status(cplx_spectral_gather_2d(&dx, &do_, m1, m2, stream), "cplx_spectral_gather_2d");
}

template <typename Z>
inline void spectral_scatter_2d(const tensor_view<const Z>& in_modes,
                                const tensor_view<Z>& out_ft,
                                int32_t m1,
                                int32_t m2,
                                cudaStream_t stream = nullptr) {
    const auto di = in_modes.to_desc();
    const auto do_ = out_ft.to_desc();
    detail::check_status(cplx_spectral_scatter_2d(&di, &do_, m1, m2, stream), "cplx_spectral_scatter_2d");
}

template <typename Z>
inline void attn_abs_fwd(const tensor_view<const Z>& q,
                         const tensor_view<const Z>& k,
                         const tensor_view<const Z>& v,
                         const tensor_view<Z>& out,
                         float scale,
                         bool causal = false,
                         cudaStream_t stream = nullptr) {
    const auto dq = q.to_desc();
    const auto dk = k.to_desc();
    const auto dv = v.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(
        cplx_attn_abs_fwd(&dq, &dk, &dv, &do_, scale, causal ? 1 : 0, stream),
        "cplx_attn_abs_fwd");
}

template <typename R, typename Z>
inline void cis(const tensor_view<const R>& angles,
                const tensor_view<Z>& out_z,
                bool cycles_mode = false,
                bool fast_approx = false,
                cudaStream_t stream = nullptr) {
    const auto da = angles.to_desc();
    const auto do_ = out_z.to_desc();
    detail::check_status(cplx_cis(&da, &do_, cycles_mode ? 1 : 0, fast_approx ? 1 : 0, stream), "cplx_cis");
}

template <typename Z>
inline void angular_spectrum_fwd(const tensor_view<const Z>& field_in,
                                 const tensor_view<const float>& kx,
                                 const tensor_view<const float>& ky,
                                 const tensor_view<Z>& field_out,
                                 float k_wavenumber,
                                 float z_dist,
                                 bool conj_prop = false,
                                 bool fast_phase = false,
                                 cudaStream_t stream = nullptr) {
    const auto dfi = field_in.to_desc();
    const auto dkx = kx.to_desc();
    const auto dky = ky.to_desc();
    const auto dfo = field_out.to_desc();
    detail::check_status(
        cplx_angular_spectrum_fwd(
            &dfi, &dkx, &dky, &dfo, k_wavenumber, z_dist, conj_prop ? 1 : 0, fast_phase ? 1 : 0, stream),
        "cplx_angular_spectrum_fwd");
}

template <typename Z>
inline void greens_3d_fwd(const tensor_view<const float>& targets,
                          const tensor_view<const float>& sources,
                          const tensor_view<const Z>& weights,
                          const tensor_view<Z>& out,
                          float k_wavenumber,
                          float eps = 1e-6f,
                          bool fast_phase = false,
                          cudaStream_t stream = nullptr) {
    const auto dt = targets.to_desc();
    const auto ds = sources.to_desc();
    const auto dw = weights.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(
        cplx_greens_3d_fwd(&dt, &ds, &dw, &do_, k_wavenumber, eps, fast_phase ? 1 : 0, stream),
        "cplx_greens_3d_fwd");
}

template <typename Z>
inline void fhrr_bundle_norm(const tensor_view<const Z>& stack,
                             const tensor_view<Z>& out,
                             float eps = 1e-8f,
                             cudaStream_t stream = nullptr) {
    const auto ds = stack.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_fhrr_bundle_norm(&ds, &do_, eps, stream), "cplx_fhrr_bundle_norm");
}

template <typename Z>
inline void fhrr_multibind(const tensor_view<const Z>& stack,
                           const tensor_view<Z>& out,
                           cudaStream_t stream = nullptr) {
    const auto ds = stack.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_fhrr_multibind(&ds, &do_, stream), "cplx_fhrr_multibind");
}

template <typename Z, typename R>
inline void fhrr_power(const tensor_view<const Z>& z,
                       const tensor_view<const R>& alpha,
                       const tensor_view<Z>& out,
                       cudaStream_t stream = nullptr) {
    const auto dz = z.to_desc();
    const auto da = alpha.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_fhrr_power(&dz, &da, &do_, stream), "cplx_fhrr_power");
}

template <typename Z>
inline void mobius_eval(const tensor_view<const Z>& a,
                        const tensor_view<const Z>& b,
                        const tensor_view<const Z>& c,
                        const tensor_view<const Z>& d,
                        const tensor_view<const Z>& z,
                        const tensor_view<Z>& out,
                        cudaStream_t stream = nullptr) {
    const auto da = a.to_desc();
    const auto db = b.to_desc();
    const auto dc = c.to_desc();
    const auto dd = d.to_desc();
    const auto dz = z.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_mobius_eval(&da, &db, &dc, &dd, &dz, &do_, stream), "cplx_mobius_eval");
}

template <typename Z>
inline void poincare_dist_matrix(const tensor_view<const Z>& u,
                                 const tensor_view<const Z>& v,
                                 const tensor_view<float>& out_dist,
                                 float curvature = 1.0f,
                                 cudaStream_t stream = nullptr) {
    const auto du = u.to_desc();
    const auto dv = v.to_desc();
    const auto do_ = out_dist.to_desc();
    detail::check_status(cplx_poincare_dist_matrix(&du, &dv, &do_, curvature, stream), "cplx_poincare_dist_matrix");
}

template <typename Z>
inline void fubini_study_cp1_matrix(const tensor_view<const Z>& z1,
                                    const tensor_view<const Z>& z2,
                                    const tensor_view<float>& out_dist,
                                    cudaStream_t stream = nullptr) {
    const auto d1 = z1.to_desc();
    const auto d2 = z2.to_desc();
    const auto do_ = out_dist.to_desc();
    detail::check_status(cplx_fubini_study_cp1_matrix(&d1, &d2, &do_, stream), "cplx_fubini_study_cp1_matrix");
}

template <typename R>
inline void quat_mul(const tensor_view<const R>& q1,
                     const tensor_view<const R>& q2,
                     const tensor_view<R>& out,
                     cudaStream_t stream = nullptr) {
    const auto d1 = q1.to_desc();
    const auto d2 = q2.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_quat_mul(&d1, &d2, &do_, stream), "cplx_quat_mul");
}

template <typename R>
inline void quat_rotate(const tensor_view<const R>& q,
                        const tensor_view<const R>& vec,
                        const tensor_view<R>& out,
                        cudaStream_t stream = nullptr) {
    const auto dq = q.to_desc();
    const auto dv = vec.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_quat_rotate(&dq, &dv, &do_, stream), "cplx_quat_rotate");
}

template <typename Z>
inline void split_gelu_fwd(const tensor_view<const Z>& z,
                           const tensor_view<Z>& out,
                           cudaStream_t stream = nullptr) {
    const auto dz = z.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_split_gelu_fwd(&dz, &do_, stream), "cplx_split_gelu_fwd");
}

template <typename Z>
inline void split_gelu_bwd(const tensor_view<const Z>& grad_out,
                           const tensor_view<const Z>& z,
                           const tensor_view<Z>& grad_z,
                           cudaStream_t stream = nullptr) {
    const auto dg = grad_out.to_desc();
    const auto dz = z.to_desc();
    const auto dgz = grad_z.to_desc();
    detail::check_status(cplx_split_gelu_bwd(&dg, &dz, &dgz, stream), "cplx_split_gelu_bwd");
}

template <typename Z>
inline void mod_silu_fwd(const tensor_view<const Z>& z,
                         const tensor_view<Z>& out,
                         float eps = 1e-12f,
                         cudaStream_t stream = nullptr) {
    const auto dz = z.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_mod_silu_fwd(&dz, &do_, eps, stream), "cplx_mod_silu_fwd");
}

template <typename Z>
inline void mod_silu_bwd(const tensor_view<const Z>& grad_out,
                         const tensor_view<const Z>& z,
                         const tensor_view<Z>& grad_z,
                         float eps = 1e-12f,
                         cudaStream_t stream = nullptr) {
    const auto dg = grad_out.to_desc();
    const auto dz = z.to_desc();
    const auto dgz = grad_z.to_desc();
    detail::check_status(cplx_mod_silu_bwd(&dg, &dz, &dgz, eps, stream), "cplx_mod_silu_bwd");
}

template <typename Z>
inline void mod_tanh_fwd(const tensor_view<const Z>& z,
                         const tensor_view<Z>& out,
                         cudaStream_t stream = nullptr) {
    const auto dz = z.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_mod_tanh_fwd(&dz, &do_, stream), "cplx_mod_tanh_fwd");
}

template <typename Z>
inline void mod_tanh_bwd(const tensor_view<const Z>& grad_out,
                         const tensor_view<const Z>& z,
                         const tensor_view<Z>& grad_z,
                         cudaStream_t stream = nullptr) {
    const auto dg = grad_out.to_desc();
    const auto dz = z.to_desc();
    const auto dgz = grad_z.to_desc();
    detail::check_status(cplx_mod_tanh_bwd(&dg, &dz, &dgz, stream), "cplx_mod_tanh_bwd");
}

template <typename Z>
inline void mod_swiglu_fwd(const tensor_view<const Z>& gate,
                           const tensor_view<const Z>& val,
                           const tensor_view<Z>& out,
                           float eps = 1e-12f,
                           cudaStream_t stream = nullptr) {
    const auto dg = gate.to_desc();
    const auto dv = val.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_mod_swiglu_fwd(&dg, &dv, &do_, eps, stream), "cplx_mod_swiglu_fwd");
}

template <typename Z>
inline void dropout_fwd(const tensor_view<const Z>& z,
                        const tensor_view<Z>& out,
                        float p,
                        uint64_t seed,
                        int64_t channel_elem_stride = 1,
                        cudaStream_t stream = nullptr) {
    const auto dz = z.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(cplx_dropout_fwd(&dz, &do_, p, seed, channel_elem_stride, stream), "cplx_dropout_fwd");
}

template <typename Z>
inline void dropout_bwd(const tensor_view<const Z>& grad_out,
                        const tensor_view<Z>& grad_z,
                        float p,
                        uint64_t seed,
                        int64_t channel_elem_stride = 1,
                        cudaStream_t stream = nullptr) {
    const auto dg = grad_out.to_desc();
    const auto dgz = grad_z.to_desc();
    detail::check_status(cplx_dropout_bwd(&dg, &dgz, p, seed, channel_elem_stride, stream), "cplx_dropout_bwd");
}

template <typename Z, typename O>
inline void softmax_fwd(const tensor_view<const Z>& z,
                        const tensor_view<O>& out,
                        float tau = 1.0f,
                        bool phase_preserve = true,
                        float eps = 1e-12f,
                        cudaStream_t stream = nullptr) {
    const auto dz = z.to_desc();
    const auto do_ = out.to_desc();
    detail::check_status(
        cplx_softmax_fwd(&dz, &do_, tau, phase_preserve ? 1 : 0, eps, stream), "cplx_softmax_fwd");
}

template <typename Z, typename R>
inline void split_3m(const tensor_view<const Z>& z,
                     const tensor_view<R>& out_re,
                     const tensor_view<R>& out_im,
                     const tensor_view<R>& out_sum,
                     bool conj = false,
                     cudaStream_t stream = nullptr) {
    const auto dz = z.to_desc();
    const auto dr = out_re.to_desc();
    const auto di = out_im.to_desc();
    const auto ds = out_sum.to_desc();
    detail::check_status(cplx_split_3m(&dz, &dr, &di, &ds, conj ? 1 : 0, stream), "cplx_split_3m");
}

template <typename R, typename Z>
inline void combine_3m(const tensor_view<const R>& p1,
                       const tensor_view<const R>& p2,
                       const tensor_view<const R>& p3,
                       std::type_identity_t<const tensor_view<const Z>*> bias,
                       const tensor_view<Z>& out_z,
                       cudaStream_t stream = nullptr) {
    const auto d1 = p1.to_desc();
    const auto d2 = p2.to_desc();
    const auto d3 = p3.to_desc();
    const auto doz = out_z.to_desc();
    cplx_tensor_desc_t db_s{};
    detail::check_status(
        cplx_combine_3m(&d1, &d2, &d3, detail::maybe_desc(bias, db_s), &doz, stream),
        "cplx_combine_3m");
}

template <typename Z>
inline void nufft2d_interp(const tensor_view<const Z>& grid,
                           const tensor_view<const float>& traj_yx,
                           const tensor_view<Z>& out_vals,
                           int32_t width_j = 4,
                           float beta = 11.4f,
                           cudaStream_t stream = nullptr) {
    const auto dg = grid.to_desc();
    const auto dt = traj_yx.to_desc();
    const auto do_ = out_vals.to_desc();
    detail::check_status(cplx_nufft2d_interp(&dg, &dt, &do_, width_j, beta, stream), "cplx_nufft2d_interp");
}

template <typename Z>
inline void nufft2d_spread(const tensor_view<const Z>& vals,
                           const tensor_view<const float>& traj_yx,
                           const tensor_view<Z>& out_grid,
                           int32_t width_j = 4,
                           float beta = 11.4f,
                           cudaStream_t stream = nullptr) {
    const auto dv = vals.to_desc();
    const auto dt = traj_yx.to_desc();
    const auto do_ = out_grid.to_desc();
    detail::check_status(cplx_nufft2d_spread(&dv, &dt, &do_, width_j, beta, stream), "cplx_nufft2d_spread");
}

template <typename Z>
inline void sar_bp_2d(const tensor_view<const float>& pixels,
                      const tensor_view<const float>& ant_pos,
                      const tensor_view<const Z>& range_profiles,
                      const tensor_view<Z>& out_img,
                      float r0,
                      float dr,
                      float k_two_way,
                      bool fast_phase = false,
                      cudaStream_t stream = nullptr) {
    const auto dp = pixels.to_desc();
    const auto da = ant_pos.to_desc();
    const auto drp = range_profiles.to_desc();
    const auto do_ = out_img.to_desc();
    detail::check_status(
        cplx_sar_bp_2d(&dp, &da, &drp, &do_, r0, dr, k_two_way, fast_phase ? 1 : 0, stream),
        "cplx_sar_bp_2d");
}

template <typename Z>
inline void hermitian_gram_solve(const tensor_view<const Z>& H,
                                 const tensor_view<const Z>& y,
                                 const tensor_view<Z>& out_x,
                                 float alpha = 1e-4f,
                                 cudaStream_t stream = nullptr) {
    const auto dh = H.to_desc();
    const auto dy = y.to_desc();
    const auto dx = out_x.to_desc();
    detail::check_status(cplx_hermitian_gram_solve(&dh, &dy, &dx, alpha, stream), "cplx_hermitian_gram_solve");
}

template <typename Z>
inline void quantum_gate_1q(const tensor_view<const Z>& sv_in,
                            const tensor_view<Z>& sv_out,
                            const tensor_view<const Z>& u2x2,
                            int32_t num_qubits,
                            int32_t target_qubit,
                            cudaStream_t stream = nullptr) {
    const auto di = sv_in.to_desc();
    const auto do_ = sv_out.to_desc();
    const auto du = u2x2.to_desc();
    detail::check_status(
        cplx_quantum_gate_1q(&di, &do_, &du, num_qubits, target_qubit, stream),
        "cplx_quantum_gate_1q");
}

template <typename Z>
inline void quantum_gate_2q(const tensor_view<const Z>& sv_in,
                            const tensor_view<Z>& sv_out,
                            const tensor_view<const Z>& u4x4,
                            int32_t num_qubits,
                            int32_t q0,
                            int32_t q1,
                            cudaStream_t stream = nullptr) {
    const auto di = sv_in.to_desc();
    const auto do_ = sv_out.to_desc();
    const auto du = u4x4.to_desc();
    detail::check_status(
        cplx_quantum_gate_2q(&di, &do_, &du, num_qubits, q0, q1, stream),
        "cplx_quantum_gate_2q");
}

template <typename Z>
inline void quantum_pauli_exp(const tensor_view<const Z>& sv,
                              const tensor_view<float>& out_exp,
                              uint64_t z_mask,
                              uint64_t x_mask,
                              int32_t y_count,
                              cudaStream_t stream = nullptr) {
    const auto ds = sv.to_desc();
    const auto do_ = out_exp.to_desc();
    detail::check_status(
        cplx_quantum_pauli_exp(&ds, &do_, z_mask, x_mask, y_count, stream),
        "cplx_quantum_pauli_exp");
}

}  // namespace cplx::ops
