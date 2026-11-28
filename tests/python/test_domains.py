"""Tests for Spectral/FNO, Complex Attention, Wave/Green's, VSA (torchhd parity), and Complex Geometry."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import torchhd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import cplx_torch as ct  # noqa: E402
from cplx_torch import geometry as CG  # noqa: E402
from cplx_torch import spectral as CS  # noqa: E402
from cplx_torch import vsa as CV  # noqa: E402
from cplx_torch import wave as CW  # noqa: E402


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_spectral_conv_and_complex_attention_parity() -> None:
    torch.manual_seed(10)
    # SpectralConv2d gather/scatter parity vs reference slice einsum + gradient check
    B, C_in, C_out, H, W, M1, M2 = 2, 4, 3, 16, 16, 4, 4
    x = torch.randn(B, C_in, H, W, dtype=torch.float32, device="cuda", requires_grad=True)
    conv = CS.ComplexSpectralConv2d(C_in, C_out, M1, M2).cuda()
    y = conv(x)
    assert y.shape == (B, C_out, H, W) and y.dtype == torch.float32

    with torch.no_grad():
        x_ft = torch.fft.rfft2(x.detach(), dim=(-2, -1))
        out_ft = torch.zeros(B, C_out, H, W // 2 + 1, dtype=torch.cfloat, device="cuda")
        w1 = conv.weight[: M1 * M2].view(M1, M2, C_in, C_out).permute(2, 3, 0, 1)
        w2 = conv.weight[M1 * M2 :].view(M1, M2, C_in, C_out).permute(2, 3, 0, 1)
        out_ft[:, :, :M1, :M2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :M1, :M2], w1)
        out_ft[:, :, -M1:, :M2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -M1:, :M2], w2)
        y_ref = torch.fft.irfft2(out_ft, s=(H, W), dim=(-2, -1))
    torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)
    y.pow(2).sum().backward()
    assert x.grad is not None and conv.weight.grad is not None

    conv_bf = CS.ComplexSpectralConv2d(C_in, C_out, M1, M2, precision="bf16").cuda()
    conv_bf.weight.data.copy_(conv.weight.data)
    xb = x.detach().clone().requires_grad_(True)
    yb = conv_bf(xb)
    torch.testing.assert_close(yb, y_ref, atol=2e-2, rtol=2e-2)
    yb.pow(2).sum().backward()
    assert xb.grad is not None and conv_bf.weight.grad is not None

    # ComplexAttention: both 'real' (Flash SDPA) and 'abs' (custom tiled CUDA) + causal backward
    q = torch.randn(2, 3, 35, 64, dtype=torch.cfloat, device="cuda", requires_grad=True)
    k = torch.randn(2, 3, 35, 64, dtype=torch.cfloat, device="cuda", requires_grad=True)
    v = torch.randn(2, 3, 35, 64, dtype=torch.cfloat, device="cuda", requires_grad=True)
    scale = 1.0 / math.sqrt(64)

    for mode, causal in (("real", False), ("real", True), ("abs", False), ("abs", True), ("abs_simt", False), ("abs_simt", True)):
        out = CS.complex_attention(q, k, v, score_mode=mode, causal=causal)
        scores = torch.matmul(q, k.transpose(-2, -1).conj())
        sc_real = (scores.real if mode == "real" else scores.abs()) * scale
        if causal:
            mask = torch.triu(torch.ones(35, 35, dtype=torch.bool, device="cuda"), diagonal=1)
            sc_real = sc_real.masked_fill(mask, float("-inf"))
        probs = F.softmax(sc_real, dim=-1).to(torch.cfloat)
        ref = torch.matmul(probs, v)
        torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-4)

    loss = CS.complex_attention(q, k, v, score_mode="abs_simt", causal=True).abs().pow(2).sum()
    loss.backward()
    loss2 = CS.complex_attention(q, k, v, score_mode="abs", causal=True).abs().pow(2).sum()
    loss2.backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None


def test_wave_and_vsa_parity() -> None:
    torch.manual_seed(11)
    # 1. cis (cycles + radians) + angular spectrum propagator + 3D Green's sum + gradients
    ang = torch.randn(1024, dtype=torch.float32, device="cuda", requires_grad=True)
    z_c = CW.cis(ang, cycles=True, fast=True)
    torch.testing.assert_close(
        z_c, torch.complex(torch.cos(2 * math.pi * ang), torch.sin(2 * math.pi * ang)), atol=1e-4, rtol=1e-4
    )
    z_c.real.sum().backward()
    assert ang.grad is not None

    ky, kx = CW.wavenumber_grid_2d(32, 32, 0.1, 0.1, device="cuda")
    field = torch.randn(2, 32, 32, dtype=torch.cfloat, device="cuda", requires_grad=True)
    prop = CW.angular_spectrum_propagate(field, kx, ky, k_wavenumber=20.0, z_dist=0.5, fast_phase=False)
    kr2 = ky[:, None] ** 2 + kx[None, :] ** 2
    diff = 400.0 - kr2
    is_prop = diff >= 0.0
    kz = torch.sqrt(diff.abs())
    H_ref = torch.where(is_prop, torch.complex(torch.cos(kz * 0.5), torch.sin(kz * 0.5)), torch.complex(torch.exp(-kz * 0.5), torch.zeros_like(kz)))
    ref_prop = torch.fft.ifft2(torch.fft.fft2(field.detach(), dim=(-2, -1)) * H_ref, dim=(-2, -1))
    torch.testing.assert_close(prop, ref_prop, atol=1e-4, rtol=1e-4)
    gw = torch.randn_like(prop)
    (prop * gw.conj()).real.sum().backward()
    gf_fast = field.grad.clone()
    field.grad = None
    prop_ref_g = torch.fft.ifft2(torch.fft.fft2(field, dim=(-2, -1)) * H_ref, dim=(-2, -1))
    (prop_ref_g * gw.conj()).real.sum().backward()
    torch.testing.assert_close(gf_fast, field.grad, atol=1e-4, rtol=1e-4)

    # Helmholtz 3D Green's tiled sum + backward
    trg = torch.randn(40, 3, dtype=torch.float32, device="cuda")
    src = torch.randn(75, 3, dtype=torch.float32, device="cuda")
    w = torch.randn(75, dtype=torch.cfloat, device="cuda", requires_grad=True)
    u = CW.helmholtz_greens_3d(trg, src, w, k_wavenumber=8.0, eps=1e-6)
    r = torch.cdist(trg, src).clamp_min(1e-6)
    G_ref = torch.complex(torch.cos(8.0 * r) / r, torch.sin(8.0 * r) / r)
    u_ref = G_ref @ w.detach()
    torch.testing.assert_close(u, u_ref, atol=1e-4, rtol=1e-4)
    g_u = torch.randn_like(u)
    (u * g_u.conj()).real.sum().backward()
    torch.testing.assert_close(w.grad, (g_u.conj() @ G_ref).conj(), atol=1e-4, rtol=1e-4)

    # 2. VSA parity against torchhd FHRR and HRR
    q_fhrr = torchhd.FHRRTensor.random(12, 512, device="cuda")
    k_fhrr = torchhd.FHRRTensor.random(20, 512, device="cuda")
    sim_fast = CV.fhrr_cosine_similarity(q_fhrr, k_fhrr)
    sim_bf16 = CV.fhrr_cosine_similarity(q_fhrr, k_fhrr, use_bf16=True)
    sim_ref = q_fhrr.cosine_similarity(k_fhrr)
    torch.testing.assert_close(sim_fast, sim_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(sim_bf16, sim_ref, atol=1e-2, rtol=1e-2)

    stack = torchhd.FHRRTensor.random(5, 512, device="cuda").unsqueeze(0).expand(4, 5, 512).contiguous()
    mb_fast = CV.fhrr_multibind(stack, dim=1)
    mb_ref = stack.as_subclass(torchhd.FHRRTensor).multibind()
    torch.testing.assert_close(mb_fast, mb_ref, atol=1e-4, rtol=1e-4)

    bnd = CV.fhrr_bundle(stack, dim=1, normalize=True)
    bnd_ref = stack.sum(dim=1) / (stack.sum(dim=1).abs() + 1e-8)
    torch.testing.assert_close(bnd, bnd_ref, atol=1e-5, rtol=1e-5)

    p_fast = CV.fhrr_fractional_power(q_fhrr, 0.35)
    p_ref = torch.polar(torch.ones_like(q_fhrr.real), q_fhrr.angle() * 0.35)
    torch.testing.assert_close(p_fast, p_ref, atol=1e-5, rtol=1e-5)

    ha, hb = torchhd.HRRTensor.random(8, 512, device="cuda"), torchhd.HRRTensor.random(8, 512, device="cuda")
    torch.testing.assert_close(CV.hrr_bind(ha, hb), ha.bind(hb), atol=1e-4, rtol=1e-4)


def test_geometry_and_hypercomplex_parity() -> None:
    torch.manual_seed(12)
    # Mobius overflow resilience + parity
    N = 128
    a = torch.randn(N, dtype=torch.cfloat, device="cuda")
    b = torch.randn(N, dtype=torch.cfloat, device="cuda")
    c = torch.randn(N, dtype=torch.cfloat, device="cuda")
    d = torch.randn(N, dtype=torch.cfloat, device="cuda")
    z = torch.randn(N, dtype=torch.cfloat, device="cuda")
    torch.testing.assert_close(CG.mobius(a, b, c, d, z), (a * z + b) / (c * z + d), atol=1e-4, rtol=1e-4)
    # Extreme-scale Mobius overflow test (PyTorch produces NaN; cplx stays finite!)
    big = torch.tensor([1e30 + 1e30j], dtype=torch.cfloat, device="cuda")
    m_safe = CG.mobius(big, torch.zeros_like(big), big, torch.ones_like(big), big)
    assert torch.isfinite(m_safe).all()

    # Tiled Poincare distance & Fubini-Study matrix
    u = torch.randn(37, dtype=torch.cfloat, device="cuda") * 0.4
    v = torch.randn(53, dtype=torch.cfloat, device="cuda") * 0.4
    d_mat = CG.poincare_dist_matrix(u, v, curvature=1.0)
    d_ref = 2.0 * torch.atanh(((u[:, None] - v[None, :]) / (1.0 - u.conj()[:, None] * v[None, :])).abs())
    torch.testing.assert_close(d_mat, d_ref, atol=1e-4, rtol=1e-4)

    fs_mat = CG.fubini_study_cp1_matrix(u, v)
    fs_ref = torch.atan2((u[:, None] - v[None, :]).abs(), (1.0 + u.conj()[:, None] * v[None, :]).abs())
    torch.testing.assert_close(fs_mat, fs_ref, atol=1e-5, rtol=1e-5)

    # Quaternion multiply, rotate, SLERP
    q1 = F.normalize(torch.randn(64, 4, dtype=torch.float32, device="cuda"), dim=-1)
    q2 = F.normalize(torch.randn(64, 4, dtype=torch.float32, device="cuda"), dim=-1)
    qm = CG.quat_mul(q1, q2)
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    q_ref = torch.stack((
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ), dim=-1)
    torch.testing.assert_close(qm, q_ref, atol=1e-5, rtol=1e-5)

    # Split-complex exp & Dual-complex exp
    sc = torch.randn(64, 2, dtype=torch.float32, device="cuda") * 0.5
    se = CG.split_exp(sc)
    ex = torch.exp(sc[..., 0])
    torch.testing.assert_close(se, torch.stack((ex * torch.cosh(sc[..., 1]), ex * torch.sinh(sc[..., 1])), dim=-1), atol=1e-5, rtol=1e-5)

    dv, de = CG.dual_complex_exp(z, c)
    torch.testing.assert_close(dv, torch.exp(z), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(de, torch.exp(z) * c, atol=1e-4, rtol=1e-4)
