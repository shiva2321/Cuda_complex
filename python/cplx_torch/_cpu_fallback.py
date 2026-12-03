"""Verified pure-PyTorch CPU / non-CUDA fallback implementations for cplx_torch.

Every function preserves exact mathematical definitions, autograd support, and
dtype conventions (complex32, complex64, complex128, and bfloat16 (..., 2) cbf16).
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def _is_cbf16(z: torch.Tensor) -> bool:
    return z.dtype == torch.bfloat16 and z.ndim >= 1 and z.shape[-1] == 2


def _to_c(z: torch.Tensor) -> tuple[torch.Tensor, torch.dtype, bool]:
    if _is_cbf16(z):
        zf = z.float()
        return torch.complex(zf[..., 0], zf[..., 1]), torch.bfloat16, True
    if z.dtype == torch.complex32:
        zf = torch.view_as_real(z).float()
        return torch.complex(zf[..., 0], zf[..., 1]), torch.complex32, False
    return z, z.dtype, False


def _from_c(c: torch.Tensor, orig_dtype: torch.dtype, was_cbf16: bool) -> torch.Tensor:
    if was_cbf16:
        return torch.stack((c.real, c.imag), dim=-1).to(torch.bfloat16)
    if orig_dtype == torch.complex32:
        return torch.complex(c.real.half(), c.imag.half())
    return c.to(orig_dtype)


def modrelu(z: torch.Tensor, bias: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    zc, od, bf = _to_c(z)
    r = torch.hypot(zc.real, zc.imag)
    b = bias.to(r.dtype)
    if b.numel() > 1 and b.ndim == 1:
        b = b.view(*([1] * (r.ndim - 1)), -1)
    scale = torch.where((r + b) > 0, (r + b) / (r + eps), torch.zeros_like(r))
    return _from_c(zc * scale, od, bf)


def cardioid(z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    zc, od, bf = _to_c(z)
    r = torch.hypot(zc.real, zc.imag) + eps
    c = 0.5 * (1.0 + zc.real / r)
    return _from_c(zc * c, od, bf)


def zrelu(z: torch.Tensor) -> torch.Tensor:
    zc, od, bf = _to_c(z)
    mask = (zc.real > 0) & (zc.imag > 0)
    return _from_c(torch.where(mask, zc, torch.zeros_like(zc)), od, bf)


def crelu(z: torch.Tensor) -> torch.Tensor:
    zc, od, bf = _to_c(z)
    return _from_c(torch.complex(F.relu(zc.real), F.relu(zc.imag)), od, bf)


def rotary(z: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
    zc, od, bf = _to_c(z)
    c = cos_t.to(zc.real.dtype)
    s = sin_t.to(zc.real.dtype)
    re = zc.real * c - zc.imag * s
    im = zc.real * s + zc.imag * c
    return _from_c(torch.complex(re, im), od, bf)


def split_gelu(z: torch.Tensor) -> torch.Tensor:
    zc, od, bf = _to_c(z)
    return _from_c(torch.complex(F.gelu(zc.real, approximate="none"), F.gelu(zc.imag, approximate="none")), od, bf)


def mod_silu(z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    zc, od, bf = _to_c(z)
    r = torch.hypot(zc.real, zc.imag)
    sig = torch.sigmoid(r)
    return _from_c(zc * sig, od, bf)


def mod_tanh(z: torch.Tensor) -> torch.Tensor:
    zc, od, bf = _to_c(z)
    r = torch.hypot(zc.real, zc.imag)
    scale = torch.where(r > 1e-12, torch.tanh(r) / r.clamp_min(1e-12), torch.ones_like(r))
    return _from_c(zc * scale, od, bf)


def mod_swiglu(gate: torch.Tensor, val: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    gc, od, bf = _to_c(gate)
    vc, _, _ = _to_c(val)
    r = torch.hypot(gc.real, gc.imag)
    g_act = gc * torch.sigmoid(r)
    return _from_c(g_act * vc, od, bf)


def complex_dropout(z: torch.Tensor, p: float = 0.5, training: bool = True, seed: int | None = None, channel_2d: bool = False) -> torch.Tensor:
    if not training or p == 0.0:
        return z
    zc, od, bf = _to_c(z)
    gen = None
    if seed is not None:
        gen = torch.Generator(device=zc.device).manual_seed(int(seed))
    mask_shape = (*zc.shape[:2], *([1] * (zc.ndim - 2))) if channel_2d else zc.shape
    keep = (torch.rand(mask_shape, device=zc.device, generator=gen) >= p).to(zc.real.dtype)
    scale = 1.0 / (1.0 - p)
    return _from_c(zc * (keep * scale), od, bf)


def complex_softmax(z: torch.Tensor, dim: int = -1, tau: float = 1.0, phase_preserve: bool = True, eps: float = 1e-12) -> torch.Tensor:
    zc, od, bf = _to_c(z)
    r = torch.hypot(zc.real, zc.imag)
    probs = F.softmax(r / float(tau), dim=dim)
    if not phase_preserve:
        return probs.float()
    unit = zc / (r + eps)
    return _from_c(unit * probs, od, bf)


def _whiten_2x2(xr: torch.Tensor, xi: torch.Tensor, reduce_dims: tuple[int, ...], eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    mr = xr.mean(dim=reduce_dims, keepdim=True)
    mi = xi.mean(dim=reduce_dims, keepdim=True)
    dr = xr - mr
    di = xi - mi
    vrr = (dr * dr).mean(dim=reduce_dims, keepdim=True) + eps
    vii = (di * di).mean(dim=reduce_dims, keepdim=True) + eps
    vri = (dr * di).mean(dim=reduce_dims, keepdim=True)
    det = (vrr * vii - vri * vri).clamp_min(eps * eps)
    s = torch.sqrt(det)
    t = torch.sqrt((vrr + vii + 2.0 * s).clamp_min(eps))
    inv_st = 1.0 / (s * t)
    wrr = (vii + s) * inv_st
    wii = (vrr + s) * inv_st
    wri = -vri * inv_st
    return wrr * dr + wri * di, wri * dr + wii * di


def _apply_2x2_affine(yr: torch.Tensor, yi: torch.Tensor, gamma: torch.Tensor | None, beta: torch.Tensor | None, shape_view: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    rt = yr.dtype
    if gamma is not None:
        g = gamma.to(rt).view(*shape_view, 3)
        grr, gii, gri = g[..., 0], g[..., 1], g[..., 2]
        yr, yi = grr * yr + gri * yi, gri * yr + gii * yi
    if beta is not None:
        bc, _, _ = _to_c(beta)
        yr = yr + bc.real.to(rt).view(*shape_view)
        yi = yi + bc.imag.to(rt).view(*shape_view)
    return yr, yi


def complex_layernorm(x: torch.Tensor, gamma: torch.Tensor | None = None, beta: torch.Tensor | None = None, eps: float = 1e-5) -> torch.Tensor:
    xc, od, bf = _to_c(x)
    rt = torch.float64 if xc.dtype == torch.cdouble else torch.float32
    xr, xi = xc.real.to(rt), xc.imag.to(rt)
    yr, yi = _whiten_2x2(xr, xi, (-1,), eps)
    view = (*([1] * (xr.ndim - 1)), xr.shape[-1])
    yr, yi = _apply_2x2_affine(yr, yi, gamma, beta, view)
    return _from_c(torch.complex(yr, yi), od, bf)


def complex_rmsnorm(x: torch.Tensor, gamma: torch.Tensor | None = None, eps: float = 1e-5) -> torch.Tensor:
    xc, od, bf = _to_c(x)
    rt = torch.float64 if xc.dtype == torch.cdouble else torch.float32
    xr, xi = xc.real.to(rt), xc.imag.to(rt)
    ms = (xr * xr + xi * xi).mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(ms + eps)
    y = torch.complex(xr * inv_rms, xi * inv_rms)
    if gamma is not None:
        if _is_cbf16(gamma) or gamma.is_complex():
            gc, _, _ = _to_c(gamma)
            y = y * gc.to(y.dtype)
        else:
            y = y * gamma.to(rt)
    return _from_c(y, od, bf)


def complex_batch_norm(
    x: torch.Tensor,
    running_mean: torch.Tensor | None = None,
    running_cov: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> torch.Tensor:
    xc, od, bf = _to_c(x)
    rt = torch.float64 if xc.dtype == torch.cdouble else torch.float32
    xr, xi = xc.real.to(rt), xc.imag.to(rt)
    C = xr.shape[1]
    red = (0,) + tuple(range(2, xr.ndim))
    view = (1, C) + (1,) * (xr.ndim - 2)
    if training or running_mean is None or running_cov is None:
        mr = xr.mean(dim=red)
        mi = xi.mean(dim=red)
        dr = xr - mr.view(view)
        di = xi - mi.view(view)
        vrr = (dr * dr).mean(dim=red) + eps
        vii = (di * di).mean(dim=red) + eps
        vri = (dr * di).mean(dim=red)
        if training and running_mean is not None and running_cov is not None:
            with torch.no_grad():
                new_m = torch.complex(mr, mi).to(running_mean.dtype)
                running_mean.mul_(1.0 - momentum).add_(new_m, alpha=momentum)
                cov = torch.stack((vrr - eps, vii - eps, vri), dim=-1).to(running_cov.dtype)
                running_cov.mul_(1.0 - momentum).add_(cov, alpha=momentum)
    else:
        mr = running_mean.real.to(rt)
        mi = running_mean.imag.to(rt)
        dr = xr - mr.view(view)
        di = xi - mi.view(view)
        vrr = running_cov[:, 0].to(rt) + eps
        vii = running_cov[:, 1].to(rt) + eps
        vri = running_cov[:, 2].to(rt)
    det = (vrr * vii - vri * vri).clamp_min(eps * eps)
    s = torch.sqrt(det)
    t = torch.sqrt((vrr + vii + 2.0 * s).clamp_min(eps))
    inv_st = (1.0 / (s * t)).view(view)
    wrr = (vii + s).view(view) * inv_st
    wii = (vrr + s).view(view) * inv_st
    wri = (-vri).view(view) * inv_st
    yr = wrr * dr + wri * di
    yi = wri * dr + wii * di
    yr, yi = _apply_2x2_affine(yr, yi, weight, bias, view)
    return _from_c(torch.complex(yr, yi), od, bf)


def complex_group_norm(
    x: torch.Tensor,
    num_groups: int,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    xc, od, bf = _to_c(x)
    rt = torch.float64 if xc.dtype == torch.cdouble else torch.float32
    xr, xi = xc.real.to(rt), xc.imag.to(rt)
    N, C = xr.shape[0], xr.shape[1]
    spatial = xr.shape[2:]
    G = int(num_groups)
    xr_g = xr.reshape(N, G, C // G, *spatial)
    xi_g = xi.reshape(N, G, C // G, *spatial)
    red = tuple(range(2, xr_g.ndim))
    yr_g, yi_g = _whiten_2x2(xr_g, xi_g, red, eps)
    yr = yr_g.reshape(N, C, *spatial)
    yi = yi_g.reshape(N, C, *spatial)
    view = (1, C) + (1,) * len(spatial)
    yr, yi = _apply_2x2_affine(yr, yi, weight, bias, view)
    return _from_c(torch.complex(yr, yi), od, bf)


def complex_diag_scan(a: torch.Tensor, u: torch.Tensor, h0: torch.Tensor | None = None, t_inner: bool = False) -> torch.Tensor:
    ac, od, bf = _to_c(a)
    uc, _, _ = _to_c(u)
    if t_inner:
        ac = ac.transpose(-2, -1)
        uc = uc.transpose(-2, -1)
    B, T, D = ac.shape
    cur = torch.zeros((B, D), dtype=ac.dtype, device=ac.device) if h0 is None else _to_c(h0)[0]
    outs = []
    for t in range(T):
        cur = ac[:, t, :] * cur + uc[:, t, :]
        outs.append(cur)
    res = torch.stack(outs, dim=1) if T > 0 else torch.empty_like(ac)
    if t_inner:
        res = res.transpose(-2, -1)
    return _from_c(res, od, bf)


def selective_complex_scan(
    r_raw: torch.Tensor,
    dtheta_raw: torch.Tensor,
    i_raw: torch.Tensor,
    base_omega: torch.Tensor,
    v_in: torch.Tensor,
    h0: torch.Tensor | None = None,
    r_min: float = 0.05,
    r_max: float = 0.995,
    theta_scale: float = 1.5707963267948966,
) -> torch.Tensor:
    vc, od, bf = _to_c(v_in)
    r_t = float(r_min) + (float(r_max) - float(r_min)) * torch.sigmoid(r_raw.float())
    theta_t = base_omega.float().view(*([1] * (r_raw.ndim - 1)), -1) + float(theta_scale) * torch.tanh(dtheta_raw.float())
    i_t = torch.sigmoid(i_raw.float())
    a_t = torch.polar(r_t, theta_t).to(vc.dtype)
    norm_scale = torch.sqrt((1.0 - r_t * r_t).clamp_min(1e-4)) * i_t
    u_t = vc * norm_scale.to(vc.real.dtype)
    h0_c = None if h0 is None else _to_c(h0)[0]
    lead = vc.shape[:-2]
    T, D = vc.shape[-2], vc.shape[-1]
    out = complex_diag_scan(a_t.reshape(-1, T, D), u_t.reshape(-1, T, D), h0_c.reshape(-1, D) if h0_c is not None else None)
    return _from_c(out.reshape(*lead, T, D), od, bf)


def mod_max_pool2d(x: torch.Tensor, kH: int, kW: int, sH: int, sW: int, pH: int, pW: int) -> torch.Tensor:
    xc, od, bf = _to_c(x)
    mag = torch.hypot(xc.real.float(), xc.imag.float())
    _, indices = F.max_pool2d(mag, (kH, kW), stride=(sH, sW), padding=(pH, pW), return_indices=True)
    N, C, H, W = xc.shape
    Ho, Wo = indices.shape[-2], indices.shape[-1]
    flat_r = xc.real.reshape(N, C, H * W)
    flat_i = xc.imag.reshape(N, C, H * W)
    flat_idx = indices.reshape(N, C, Ho * Wo)
    out_r = torch.gather(flat_r, -1, flat_idx).reshape(N, C, Ho, Wo)
    out_i = torch.gather(flat_i, -1, flat_idx).reshape(N, C, Ho, Wo)
    return _from_c(torch.complex(out_r, out_i), od, bf)


def complex_avg_pool2d(x: torch.Tensor, kH: int, kW: int, sH: int, sW: int, pH: int, pW: int, count_include_pad: bool) -> torch.Tensor:
    xc, od, bf = _to_c(x)
    yr = F.avg_pool2d(xc.real.float(), (kH, kW), stride=(sH, sW), padding=(pH, pW), count_include_pad=count_include_pad)
    yi = F.avg_pool2d(xc.imag.float(), (kH, kW), stride=(sH, sW), padding=(pH, pW), count_include_pad=count_include_pad)
    return _from_c(torch.complex(yr, yi), od, bf)


def split_to_planar(z: torch.Tensor, real_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    zc, _, _ = _to_c(z)
    return zc.real.to(real_dtype).contiguous(), zc.imag.to(real_dtype).contiguous()


def split_3m(z: torch.Tensor, real_dtype: torch.dtype, conj: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r, i = split_to_planar(z, real_dtype)
    if conj:
        i = -i
    return r, i, r + i


def combine_4m(
    p_rr: torch.Tensor, p_ii: torch.Tensor, p_ri: torch.Tensor, p_ir: torch.Tensor,
    out_dtype: torch.dtype, bias: torch.Tensor | None = None, cbf16_out: bool = False,
) -> torch.Tensor:
    re = p_rr.float() - p_ii.float()
    im = p_ri.float() + p_ir.float()
    if bias is not None:
        bc, _, _ = _to_c(bias)
        re = re + bc.real.float()
        im = im + bc.imag.float()
    return _from_c(torch.complex(re, im), torch.bfloat16 if cbf16_out else out_dtype, cbf16_out)


def combine_3m(
    p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor,
    out_dtype: torch.dtype, bias: torch.Tensor | None = None, cbf16_out: bool = False,
) -> torch.Tensor:
    f1, f2, f3 = p1.float(), p2.float(), p3.float()
    re = f1 - f2
    im = f3 - f1 - f2
    if bias is not None:
        bc, _, _ = _to_c(bias)
        re = re + bc.real.float()
        im = im + bc.imag.float()
    return _from_c(torch.complex(re, im), torch.bfloat16 if cbf16_out else out_dtype, cbf16_out)


def spectral_gather_2d(x_ft: torch.Tensor, m1: int, m2: int) -> torch.Tensor:
    top = x_ft[:, :, :m1, :m2]
    bot = x_ft[:, :, -m1:, :m2]
    stacked = torch.cat((top.reshape(x_ft.shape[0], x_ft.shape[1], m1 * m2),
                         bot.reshape(x_ft.shape[0], x_ft.shape[1], m1 * m2)), dim=-1)
    return stacked.permute(2, 0, 1).contiguous()


def spectral_scatter_2d(modes: torch.Tensor, height: int, width_half: int, m1: int, m2: int) -> torch.Tensor:
    _, B, C = modes.shape
    out = torch.zeros((B, C, height, width_half), dtype=modes.dtype, device=modes.device)
    m_bc = modes.permute(1, 2, 0)
    out[:, :, :m1, :m2] = m_bc[:, :, : m1 * m2].reshape(B, C, m1, m2)
    out[:, :, -m1:, :m2] = m_bc[:, :, m1 * m2 :].reshape(B, C, m1, m2)
    return out


def cis(angles: torch.Tensor, cycles: bool = False, dtype: torch.dtype = torch.complex64) -> torch.Tensor:
    a = angles.double() if dtype == torch.complex128 else angles.float()
    if cycles:
        a = a * (2.0 * math.pi)
    c = torch.complex(torch.cos(a), torch.sin(a))
    if dtype == torch.bfloat16:
        return torch.stack((c.real, c.imag), dim=-1).to(torch.bfloat16)
    return c.to(dtype)


def angular_spectrum_fwd(field: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor, k_wavenumber: float, z_dist: float) -> torch.Tensor:
    fc, od, bf = _to_c(field)
    k_sq = float(k_wavenumber) ** 2
    diff = k_sq - (ky.float()[:, None] ** 2 + kx.float()[None, :] ** 2)
    prop_mask = diff >= 0.0
    kz = torch.sqrt(diff.clamp_min(0.0))
    alpha = torch.sqrt((-diff).clamp_min(0.0))
    H_prop = torch.complex(torch.cos(kz * z_dist), torch.sin(kz * z_dist))
    H_evan = torch.exp(-alpha * z_dist).to(H_prop.dtype)
    H = torch.where(prop_mask, H_prop, H_evan)
    return _from_c(fc * H, od, bf)


def helmholtz_greens_3d(targets: torch.Tensor, sources: torch.Tensor, weights: torch.Tensor, k_wavenumber: float, eps: float = 1e-6) -> torch.Tensor:
    wc, od, bf = _to_c(weights)
    diff = targets.float()[:, None, :] - sources.float()[None, :, :]
    r = torch.linalg.vector_norm(diff, dim=-1).clamp_min(eps)
    kr = float(k_wavenumber) * r
    G = torch.complex(torch.cos(kr) / r, torch.sin(kr) / r)
    return _from_c(torch.matmul(G, wc.to(G.dtype)), od, bf)


def fhrr_bundle_norm(stack: torch.Tensor, dim: int = -2, eps: float = 1e-8) -> torch.Tensor:
    sc, od, bf = _to_c(stack)
    s = sc.sum(dim=dim)
    r = torch.hypot(s.real, s.imag)
    inv = torch.where(r > eps, 1.0 / r.clamp_min(eps), torch.where(r > 0, 1.0 / (r + eps), torch.zeros_like(r)))
    return _from_c(s * inv, od, bf)


def fhrr_multibind(stack: torch.Tensor, dim: int = -2) -> torch.Tensor:
    sc, od, bf = _to_c(stack)
    return _from_c(torch.prod(sc, dim=dim), od, bf)


def fhrr_power(z: torch.Tensor, alpha: torch.Tensor | float) -> torch.Tensor:
    zc, od, bf = _to_c(z)
    a = alpha.float() if isinstance(alpha, torch.Tensor) else float(alpha)
    theta = torch.atan2(zc.imag, zc.real) * a
    zero_mask = (zc.real == 0) & (zc.imag == 0)
    res = torch.complex(torch.cos(theta), torch.sin(theta))
    res = torch.where(zero_mask, torch.zeros_like(res), res)
    return _from_c(res, od, bf)


def row_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if x.is_complex() or _is_cbf16(x):
        xc, _, _ = _to_c(x)
        return torch.sqrt((xc.real.float().pow(2) + xc.imag.float().pow(2)).sum(dim=-1) + eps)
    return torch.sqrt(x.float().pow(2).sum(dim=-1) + eps)


def mobius(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    zc, od, bf = _to_c(z)
    ac, _, _ = _to_c(a)
    bc, _, _ = _to_c(b)
    cc, _, _ = _to_c(c)
    dc, _, _ = _to_c(d)
    return _from_c((ac * zc + bc) / (cc * zc + dc), od, bf)


def poincare_add(u: torch.Tensor, v: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    uc, od, bf = _to_c(u)
    vc, _, _ = _to_c(v)
    return _from_c((uc + vc) / (1.0 + float(curvature) * uc.conj() * vc), od, bf)


def poincare_dist_matrix(u: torch.Tensor, v: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    uc, _, _ = _to_c(u.reshape(-1))
    vc, _, _ = _to_c(v.reshape(-1))
    c = float(curvature)
    sc = math.sqrt(c)
    diff = (uc[:, None] - vc[None, :]).abs()
    denom = (1.0 - c * uc[:, None].conj() * vc[None, :]).abs().clamp_min(1e-12)
    arg = (sc * diff / denom).clamp(0.0, 1.0 - 1e-6)
    return ((2.0 / sc) * torch.atanh(arg)).float()


def fubini_study_cp1_matrix(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    u1, _, _ = _to_c(z1.reshape(-1))
    u2, _, _ = _to_c(z2.reshape(-1))
    num = (u1[:, None] - u2[None, :]).abs()
    den = (1.0 + u1[:, None].conj() * u2[None, :]).abs()
    return torch.atan2(num, den).float()


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack((
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ), dim=-1)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, qx, qy, qz = q.unbind(-1)
    vx, vy, vz = v.unbind(-1)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return torch.stack((
        vx + w * tx + (qy * tz - qz * ty),
        vy + w * ty + (qz * tx - qx * tz),
        vz + w * tz + (qx * ty - qy * tx),
    ), dim=-1)


def quat_slerp(q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
    a = q0 / torch.linalg.vector_norm(q0, dim=-1, keepdim=True).clamp_min(1e-12)
    b = q1 / torch.linalg.vector_norm(q1, dim=-1, keepdim=True).clamp_min(1e-12)
    dot = (a * b).sum(dim=-1, keepdim=True)
    b = torch.where(dot < 0, -b, b)
    dot = dot.abs().clamp_max(1.0)
    tv = t.to(a.dtype).unsqueeze(-1) if isinstance(t, torch.Tensor) else float(t)
    theta = torch.acos(dot)
    sin_t = torch.sin(theta)
    use_lin = sin_t < 1e-5
    s0 = torch.where(use_lin, 1.0 - tv, torch.sin((1.0 - tv) * theta) / sin_t.clamp_min(1e-6))
    s1 = torch.where(use_lin, tv, torch.sin(tv * theta) / sin_t.clamp_min(1e-6))
    out = s0 * a + s1 * b
    return out / torch.linalg.vector_norm(out, dim=-1, keepdim=True).clamp_min(1e-12)


def split_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ax, ay = a.unbind(-1)
    bx, by = b.unbind(-1)
    return torch.stack((ax * bx + ay * by, ax * by + ay * bx), dim=-1)


def split_exp(z: torch.Tensor) -> torch.Tensor:
    x, y = z.unbind(-1)
    ex = torch.exp(x)
    return torch.stack((ex * torch.cosh(y), ex * torch.sinh(y)), dim=-1)


def dual_complex_exp(val: torch.Tensor, eps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    vc, od, bf = _to_c(val)
    ec, _, _ = _to_c(eps)
    ev = torch.exp(vc)
    return _from_c(ev, od, bf), _from_c(ev * ec, od, bf)


def deep_filter_2d(x: torch.Tensor, w: torch.Tensor, k_time: int, k_freq: int, center_t: int) -> torch.Tensor:
    xc, od, bf = _to_c(x)
    wc, _, _ = _to_c(w)
    B, T, Fbins = xc.shape
    half_f = k_freq // 2
    out = torch.zeros_like(xc)
    for dt in range(k_time):
        t_off = dt - center_t
        for df in range(k_freq):
            f_off = df - half_f
            k_idx = dt * k_freq + df
            t_src = torch.arange(T, device=xc.device) + t_off
            f_src = torch.arange(Fbins, device=xc.device) + f_off
            t_ok = (t_src >= 0) & (t_src < T)
            f_ok = (f_src >= 0) & (f_src < Fbins)
            t_cl = t_src.clamp(0, T - 1)
            f_cl = f_src.clamp(0, Fbins - 1)
            shifted = xc[:, t_cl, :][:, :, f_cl]
            mask = (t_ok[:, None] & f_ok[None, :]).unsqueeze(0)
            out = out + torch.where(mask, shifted * wc[..., k_idx], torch.zeros_like(out))
    return _from_c(out, od, bf)


def rf_memory_polynomial(x: torch.Tensor, coef: torch.Tensor) -> torch.Tensor:
    xc, od, bf = _to_c(x)
    cc, _, _ = _to_c(coef)
    M, P = cc.shape
    T = xc.shape[-1]
    out = torch.zeros_like(xc)
    for m in range(M):
        if m == 0:
            xm = xc
        elif m < T:
            xm = F.pad(xc[..., : T - m], (m, 0))
        else:
            continue
        mag2 = xm.real.pow(2) + xm.imag.pow(2)
        pow_m = torch.ones_like(mag2)
        poly = torch.zeros_like(xm)
        for p in range(P):
            poly = poly + cc[m, p] * pow_m
            pow_m = pow_m * mag2
        out = out + xm * poly
    return _from_c(out, od, bf)


def _kb_val(d: torch.Tensor, half_j: float, beta: float, inv_i0: float) -> torch.Tensor:
    u = d / half_j
    inside = u.abs() <= 1.0
    arg = beta * torch.sqrt((1.0 - u * u).clamp_min(0.0))
    return torch.where(inside, torch.special.i0(arg) * inv_i0, torch.zeros_like(d))


def nufft2d_interp(grid: torch.Tensor, traj_yx: torch.Tensor, width_j: int, beta: float) -> torch.Tensor:
    gc, od, bf = _to_c(grid)
    Hg, Wg = gc.shape[-2], gc.shape[-1]
    g3 = gc.reshape(-1, Hg, Wg)
    B = g3.shape[0]
    ty, tx = traj_yx[:, 0].float(), traj_yx[:, 1].float()
    half_j = 0.5 * float(width_j)
    inv_i0 = 1.0 / float(torch.special.i0(torch.tensor(float(beta), dtype=torch.float64)).item())
    y0 = torch.ceil(ty - half_j).long()
    x0 = torch.ceil(tx - half_j).long()
    out = torch.zeros((B, traj_yx.shape[0]), dtype=gc.dtype, device=gc.device)
    for dy in range(width_j):
        yi = y0 + dy
        wy = _kb_val(yi.float() - ty, half_j, beta, inv_i0)
        ym = torch.remainder(yi, Hg)
        for dx in range(width_j):
            xi = x0 + dx
            wx = _kb_val(xi.float() - tx, half_j, beta, inv_i0)
            xm = torch.remainder(xi, Wg)
            out = out + g3[:, ym, xm] * (wy * wx).unsqueeze(0)
    return _from_c(out.reshape(*gc.shape[:-2], traj_yx.shape[0]), od, bf)


def nufft2d_spread(vals: torch.Tensor, traj_yx: torch.Tensor, grid_size: tuple[int, int], width_j: int, beta: float) -> torch.Tensor:
    vc, od, bf = _to_c(vals)
    Hg, Wg = int(grid_size[0]), int(grid_size[1])
    M = traj_yx.shape[0]
    v2 = vc.reshape(-1, M)
    B = v2.shape[0]
    ty, tx = traj_yx[:, 0].float(), traj_yx[:, 1].float()
    half_j = 0.5 * float(width_j)
    inv_i0 = 1.0 / float(torch.special.i0(torch.tensor(float(beta), dtype=torch.float64)).item())
    y0 = torch.ceil(ty - half_j).long()
    x0 = torch.ceil(tx - half_j).long()
    out_r = torch.zeros((B, Hg * Wg), dtype=v2.real.dtype, device=v2.device)
    out_i = torch.zeros((B, Hg * Wg), dtype=v2.imag.dtype, device=v2.device)
    for dy in range(width_j):
        yi = y0 + dy
        wy = _kb_val(yi.float() - ty, half_j, beta, inv_i0)
        ym = torch.remainder(yi, Hg)
        for dx in range(width_j):
            xi = x0 + dx
            wx = _kb_val(xi.float() - tx, half_j, beta, inv_i0)
            xm = torch.remainder(xi, Wg)
            flat = (ym * Wg + xm).unsqueeze(0).expand(B, M)
            w = (wy * wx).unsqueeze(0)
            out_r.scatter_add_(1, flat, v2.real * w)
            out_i.scatter_add_(1, flat, v2.imag * w)
    out = torch.complex(out_r, out_i).reshape(*vc.shape[:-1], Hg, Wg)
    return _from_c(out, od, bf)


def nufft3d_interp(grid: torch.Tensor, traj_zyx: torch.Tensor, width_j: int, beta: float) -> torch.Tensor:
    gc, od, bf = _to_c(grid)
    Dg, Hg, Wg = gc.shape[-3], gc.shape[-2], gc.shape[-1]
    g4 = gc.reshape(-1, Dg, Hg, Wg)
    B = g4.shape[0]
    tz, ty, tx = traj_zyx[:, 0].float(), traj_zyx[:, 1].float(), traj_zyx[:, 2].float()
    half_j = 0.5 * float(width_j)
    inv_i0 = 1.0 / float(torch.special.i0(torch.tensor(float(beta), dtype=torch.float64)).item())
    z0 = torch.ceil(tz - half_j).long()
    y0 = torch.ceil(ty - half_j).long()
    x0 = torch.ceil(tx - half_j).long()
    acc = torch.zeros((B, traj_zyx.shape[0]), dtype=g4.dtype, device=g4.device)
    for dz in range(width_j):
        zi = z0 + dz
        wz = _kb_val(zi.float() - tz, half_j, beta, inv_i0)
        zm = torch.remainder(zi, Dg)
        for dy in range(width_j):
            yi = y0 + dy
            wzy = wz * _kb_val(yi.float() - ty, half_j, beta, inv_i0)
            ym = torch.remainder(yi, Hg)
            for dx in range(width_j):
                xi = x0 + dx
                w = wzy * _kb_val(xi.float() - tx, half_j, beta, inv_i0)
                xm = torch.remainder(xi, Wg)
                acc = acc + g4[:, zm, ym, xm] * w.unsqueeze(0)
    return _from_c(acc.reshape(*gc.shape[:-3], traj_zyx.shape[0]), od, bf)


def nufft3d_spread(vals: torch.Tensor, traj_zyx: torch.Tensor, grid_size: tuple[int, int, int], width_j: int, beta: float) -> torch.Tensor:
    vc, od, bf = _to_c(vals)
    Dg, Hg, Wg = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])
    M = traj_zyx.shape[0]
    v2 = vc.reshape(-1, M)
    B = v2.shape[0]
    tz, ty, tx = traj_zyx[:, 0].float(), traj_zyx[:, 1].float(), traj_zyx[:, 2].float()
    half_j = 0.5 * float(width_j)
    inv_i0 = 1.0 / float(torch.special.i0(torch.tensor(float(beta), dtype=torch.float64)).item())
    z0 = torch.ceil(tz - half_j).long()
    y0 = torch.ceil(ty - half_j).long()
    x0 = torch.ceil(tx - half_j).long()
    out_r = torch.zeros((B, Dg * Hg * Wg), dtype=v2.real.dtype, device=v2.device)
    out_i = torch.zeros((B, Dg * Hg * Wg), dtype=v2.imag.dtype, device=v2.device)
    for dz in range(width_j):
        zi = z0 + dz
        wz = _kb_val(zi.float() - tz, half_j, beta, inv_i0)
        zm = torch.remainder(zi, Dg)
        for dy in range(width_j):
            yi = y0 + dy
            wzy = wz * _kb_val(yi.float() - ty, half_j, beta, inv_i0)
            ym = torch.remainder(yi, Hg)
            for dx in range(width_j):
                xi = x0 + dx
                w = (wzy * _kb_val(xi.float() - tx, half_j, beta, inv_i0)).unsqueeze(0)
                xm = torch.remainder(xi, Wg)
                flat = ((zm * Hg + ym) * Wg + xm).unsqueeze(0).expand(B, M)
                out_r.scatter_add_(1, flat, v2.real * w)
                out_i.scatter_add_(1, flat, v2.imag * w)
    out = torch.complex(out_r, out_i).reshape(*vc.shape[:-1], Dg, Hg, Wg)
    return _from_c(out, od, bf)


def sar_backprojection_2d(
    pixels: torch.Tensor, ant_pos: torch.Tensor, range_profiles: torch.Tensor,
    r0: float, dr: float, center_freq_hz: float, c: float = 299792458.0,
) -> torch.Tensor:
    orig_shape = pixels.shape[:-1]
    pix = pixels.float().reshape(-1, 3)
    ant = ant_pos.float()
    rc, od, bf = _to_c(range_profiles)
    Nr = rc.shape[-1]
    k_two_way = 4.0 * math.pi * float(center_freq_hz) / float(c)
    diff = pix[:, None, :] - ant[None, :, :]  # [Npix, Npulses, 3]
    dist = torch.linalg.vector_norm(diff, dim=-1)
    bin_f = (dist - float(r0)) / float(dr)
    valid = (bin_f >= 0.0) & (bin_f < float(Nr - 1))
    b0 = bin_f.floor().long().clamp(0, max(Nr - 2, 0))
    frac = (bin_f - b0.float()).clamp(0.0, 1.0)
    p_idx = torch.arange(ant.shape[0], device=rc.device)[None, :]
    val = (1.0 - frac) * rc[p_idx, b0] + frac * rc[p_idx, (b0 + 1).clamp_max(Nr - 1)]
    phase = k_two_way * dist
    comp = torch.complex(torch.cos(phase), torch.sin(phase))
    acc = torch.where(valid, val * comp, torch.zeros_like(val)).sum(dim=-1)
    return _from_c(acc.reshape(orig_shape), od, bf)


def quantum_gate_1q(sv: torch.Tensor, u2x2: torch.Tensor, target_qubit: int) -> torch.Tensor:
    sc, od, bf = _to_c(sv)
    uc, _, _ = _to_c(u2x2)
    dim_n = sc.shape[-1]
    n_q = int(round(math.log2(dim_n)))
    pre = 1 << (n_q - 1 - target_qubit)
    post = 1 << target_qubit
    v = sc.reshape(-1, pre, 2, post)
    out = torch.einsum("ij,bpjd->bpid", uc.to(v.dtype), v).reshape(sc.shape)
    return _from_c(out, od, bf)


def quantum_gate_2q(sv: torch.Tensor, u4x4: torch.Tensor, q0: int, q1: int) -> torch.Tensor:
    sc, od, bf = _to_c(sv)
    uc, _, _ = _to_c(u4x4)
    dim_n = sc.shape[-1]
    n_q = int(round(math.log2(dim_n)))
    b_shape = sc.shape[:-1]
    # Little-endian bit index q corresponds to tensor axis (n_q - 1 - q)
    v = sc.reshape(-1, *([2] * n_q))
    ax0 = 1 + (n_q - 1 - q0)
    ax1 = 1 + (n_q - 1 - q1)
    other = [i for i in range(1, n_q + 1) if i != ax0 and i != ax1]
    perm = [0, *other, ax0, ax1]
    vp = v.permute(perm).contiguous()
    p_shape = vp.shape
    out_p = torch.matmul(vp.reshape(-1, 4), uc.to(vp.dtype).t()).reshape(p_shape)
    inv_perm = [0] * len(perm)
    for idx, p in enumerate(perm):
        inv_perm[p] = idx
    out = out_p.permute(inv_perm).contiguous().reshape(*b_shape, dim_n)
    return _from_c(out, od, bf)


def quantum_pauli_exp(sv: torch.Tensor, z_mask: int, x_mask: int, y_count: int) -> torch.Tensor:
    sc, _, _ = _to_c(sv)
    dim_n = sc.shape[-1]
    n_q = int(round(math.log2(dim_n)))
    idx = torch.arange(dim_n, device=sc.device, dtype=torch.int64)
    partner = idx ^ x_mask
    masked = partner & z_mask
    par = torch.zeros_like(idx)
    for bit in range(n_q):
        par ^= (masked >> bit) & 1
    sgn = torch.where(par == 0, 1.0, -1.0).to(torch.float32)
    phase = [1.0 + 0j, 1j, -1.0 + 0j, -1j][y_count % 4]
    p_sv = sc[..., partner] * (sgn * phase)
    return (sc.conj() * p_sv).real.sum(dim=-1).float()
