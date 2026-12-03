"""Parity, autograd, and safety regression tests for v0.5.0 fused kernels and hardening."""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn.functional as F

import cplx_torch as ct
import cplx_torch.functional as CF
from cplx_torch.mri import EsNufft2d, EsNufft2dAdjoint, EsNufft3d, EsNufft3dAdjoint

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and ct.is_native_available()),
    reason="CUDA + native cplx_ops required",
)


def _eager_complex_adamw_step(params, grads, states, lr, betas, eps, wd, pe):
    """Independent pure-PyTorch reference matching ComplexAdamW math."""
    b1, b2 = betas
    for p, g, st in zip(params, grads, states):
        st["step"] += 1
        step = st["step"]
        bc1 = 1.0 - b1 ** step
        bc2 = 1.0 - b2 ** step
        if p.is_complex():
            if wd != 0.0:
                p.mul_(1.0 - lr * wd)
            g_r = torch.view_as_real(g.resolve_conj()).float()
            m, v = st["exp_avg"], st["exp_avg_sq"]
            m.mul_(b1).add_(g_r, alpha=1.0 - b1)
            if pe:
                g_sq = g_r[..., 0].pow(2) + g_r[..., 1].pow(2)
                v.mul_(b2).add_(g_sq, alpha=1.0 - b2)
                denom = (v / bc2).sqrt().add_(eps).unsqueeze(-1)
            else:
                v.mul_(b2).addcmul_(g_r, g_r, value=1.0 - b2)
                denom = (v / bc2).sqrt().add_(eps)
            delta = (m / denom) * (lr / bc1)
            p.sub_(torch.view_as_complex(delta.contiguous()).to(p.dtype))
        else:
            is_bf16_pair = pe and p.dtype == torch.bfloat16 and p.ndim >= 2 and p.shape[-1] == 2
            pf = p.float()
            if wd != 0.0:
                pf.mul_(1.0 - lr * wd)
            gf = g.float()
            m, v = st["exp_avg"], st["exp_avg_sq"]
            m.mul_(b1).add_(gf, alpha=1.0 - b1)
            if is_bf16_pair:
                g_sq = gf[..., 0].pow(2) + gf[..., 1].pow(2)
                v.mul_(b2).add_(g_sq, alpha=1.0 - b2)
                denom = (v / bc2).sqrt().add_(eps).unsqueeze(-1)
            else:
                v.mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
                denom = (v / bc2).sqrt().add_(eps)
            pf.addcdiv_(m, denom, value=-lr / bc1)
            p.copy_(pf.to(p.dtype))


@pytest.mark.parametrize("pe", [True, False])
def test_complex_adamw_fused_multi_parity(pe: bool) -> None:
    torch.manual_seed(123)
    device = torch.device("cuda")
    # 38 complex64 tensors (>32 to exercise multi-chunk batching), plus complex128, cbf16, and real f32
    p_fused = [torch.nn.Parameter(torch.randn(16, 12, dtype=torch.complex64, device=device)) for _ in range(38)]
    p_fused.append(torch.nn.Parameter(torch.randn(8, 8, dtype=torch.complex128, device=device)))
    p_fused.append(torch.nn.Parameter(torch.randn(12, 6, 2, dtype=torch.bfloat16, device=device)))
    for _ in range(10):
        p_fused.append(torch.nn.Parameter(torch.randn(20, 10, dtype=torch.float32, device=device)))

    p_ref = [p.detach().clone() for p in p_fused]
    states_ref = []
    for p in p_ref:
        is_bf16_pair = pe and p.dtype == torch.bfloat16 and p.ndim >= 2 and p.shape[-1] == 2
        if p.is_complex():
            m = torch.zeros((*p.shape, 2), dtype=torch.float32, device=device)
            v = torch.zeros(p.shape if pe else (*p.shape, 2), dtype=torch.float32, device=device)
        else:
            m = torch.zeros_like(p, dtype=torch.float32)
            v = torch.zeros(p.shape[:-1] if is_bf16_pair else p.shape, dtype=torch.float32, device=device)
        states_ref.append({"step": 0, "exp_avg": m, "exp_avg_sq": v})

    opt = ct.ComplexAdamW(p_fused, lr=3e-3, betas=(0.9, 0.99), eps=1e-8, weight_decay=1e-2, phase_equivariant=pe)

    for _ in range(5):
        grads = [torch.randn_like(p) for p in p_fused]
        for p, g in zip(p_fused, grads):
            p.grad = g.clone()
        opt.step()
        _eager_complex_adamw_step(p_ref, grads, states_ref, 3e-3, (0.9, 0.99), 1e-8, 1e-2, pe)

    for pf, pr in zip(p_fused, p_ref):
        tol = 2e-2 if pf.dtype == torch.bfloat16 else 1e-5
        torch.testing.assert_close(pf.detach(), pr, atol=tol, rtol=tol)


def test_complex_adamw_exact_phase_equivariance() -> None:
    torch.manual_seed(7)
    p1 = torch.nn.Parameter(torch.randn(32, 16, dtype=torch.complex64, device="cuda"))
    g1 = torch.randn_like(p1)
    phi = 1.2345
    rot = complex(math.cos(phi), math.sin(phi))
    p2 = torch.nn.Parameter((p1.detach() * rot).contiguous())
    g2 = (g1 * rot).contiguous()

    o1 = ct.ComplexAdamW([p1], lr=5e-3, weight_decay=1e-2, phase_equivariant=True)
    o2 = ct.ComplexAdamW([p2], lr=5e-3, weight_decay=1e-2, phase_equivariant=True)
    for _ in range(3):
        p1.grad = g1.clone()
        p2.grad = g2.clone()
        o1.step()
        o2.step()
    torch.testing.assert_close(p2.detach(), p1.detach() * rot, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("stride,padding,dilation,K", [(1, 0, 1, 1), (1, 3, 1, 4), (2, 2, 1, 5), (1, 4, 2, 3)])
@pytest.mark.parametrize("use_bias", [True, False])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_depthwise_complex_conv1d_parity(stride: int, padding: int, dilation: int, K: int, use_bias: bool, dtype: torch.dtype) -> None:
    torch.manual_seed(99)
    B, C, L = 4, 17, 29
    x = torch.randn(B, C, L, dtype=dtype, device="cuda", requires_grad=True)
    w = torch.randn(C, 1, K, dtype=dtype, device="cuda", requires_grad=True)
    b = torch.randn(C, dtype=dtype, device="cuda", requires_grad=True) if use_bias else None

    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True) if use_bias else None

    y = CF.complex_conv1d(x, w, b, stride=stride, padding=padding, dilation=dilation, groups=C)
    y_ref = F.conv1d(x_ref, w_ref, b_ref, stride=stride, padding=padding, dilation=dilation, groups=C)

    tol = 1e-11 if dtype == torch.complex128 else 1e-4
    torch.testing.assert_close(y, y_ref, atol=tol, rtol=tol)

    go = torch.randn_like(y)
    y.backward(go)
    y_ref.backward(go)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(w.grad, w_ref.grad, atol=tol, rtol=tol)
    if use_bias:
        torch.testing.assert_close(b.grad, b_ref.grad, atol=tol, rtol=tol)


def _eager_selective_scan(r_raw, dtheta_raw, i_raw, base_omega, v_in, h0, r_min, r_max, theta_scale):
    r_t = r_min + (r_max - r_min) * torch.sigmoid(r_raw)
    theta_t = base_omega.view(1, 1, -1) + theta_scale * torch.tanh(dtheta_raw)
    i_t = torch.sigmoid(i_raw)
    a_t = torch.polar(r_t, theta_t)
    norm_scale = torch.sqrt((1.0 - r_t * r_t).clamp_min(1e-4)) * i_t
    u_t = v_in * norm_scale
    return CF.complex_diag_scan(a_t.contiguous(), u_t.contiguous(), h0=h0)


@pytest.mark.parametrize("B,T,D", [(32, 48, 40), (2, 300, 16)])  # BD=1280 (coalesced) and BD=32, T>256 (block CUB)
@pytest.mark.parametrize("use_h0", [False, True])
def test_selective_complex_scan_fwd_bwd_parity(B: int, T: int, D: int, use_h0: bool) -> None:
    torch.manual_seed(2026)
    r_raw = torch.randn(B, T, D, dtype=torch.float32, device="cuda", requires_grad=True)
    dt_raw = torch.randn(B, T, D, dtype=torch.float32, device="cuda", requires_grad=True)
    i_raw = torch.randn(B, T, D, dtype=torch.float32, device="cuda", requires_grad=True)
    bo = torch.linspace(-math.pi, math.pi, D, dtype=torch.float32, device="cuda").requires_grad_(True)
    v_in = torch.randn(B, T, D, dtype=torch.complex64, device="cuda", requires_grad=True)
    h0 = torch.randn(B, D, dtype=torch.complex64, device="cuda", requires_grad=True) if use_h0 else None

    r_ref = r_raw.detach().clone().requires_grad_(True)
    dt_ref = dt_raw.detach().clone().requires_grad_(True)
    i_ref = i_raw.detach().clone().requires_grad_(True)
    bo_ref = bo.detach().clone().requires_grad_(True)
    v_ref = v_in.detach().clone().requires_grad_(True)
    h0_ref = h0.detach().clone().requires_grad_(True) if use_h0 else None

    y = CF.selective_complex_scan(r_raw, dt_raw, i_raw, bo, v_in, h0=h0, r_min=0.05, r_max=0.995, theta_scale=0.5 * math.pi)
    y_ref = _eager_selective_scan(r_ref, dt_ref, i_ref, bo_ref, v_ref, h0_ref, 0.05, 0.995, 0.5 * math.pi)

    torch.testing.assert_close(y, y_ref, atol=2e-4, rtol=2e-4)

    go = torch.randn_like(y)
    y.backward(go)
    y_ref.backward(go)
    torch.testing.assert_close(r_raw.grad, r_ref.grad, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(dt_raw.grad, dt_ref.grad, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(i_raw.grad, i_ref.grad, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(bo.grad, bo_ref.grad, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(v_in.grad, v_ref.grad, atol=5e-4, rtol=5e-4)
    if use_h0:
        torch.testing.assert_close(h0.grad, h0_ref.grad, atol=5e-4, rtol=5e-4)


def test_selective_complex_scan_cpu_fallback_parity() -> None:
    torch.manual_seed(11)
    B, T, D = 2, 12, 8
    r_raw = torch.randn(B, T, D, dtype=torch.float32)
    dt_raw = torch.randn(B, T, D, dtype=torch.float32)
    i_raw = torch.randn(B, T, D, dtype=torch.float32)
    bo = torch.linspace(-1.0, 1.0, D, dtype=torch.float32)
    v_in = torch.randn(B, T, D, dtype=torch.complex64)
    y_cpu = CF.selective_complex_scan(r_raw, dt_raw, i_raw, bo, v_in)
    y_gpu = CF.selective_complex_scan(r_raw.cuda(), dt_raw.cuda(), i_raw.cuda(), bo.cuda(), v_in.cuda()).cpu()
    torch.testing.assert_close(y_cpu, y_gpu, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("D", [1, 17, 32, 58, 64, 128, 192])
@pytest.mark.parametrize("complex_gamma", [False, True])
def test_rmsnorm_warp_and_block_parity(D: int, complex_gamma: bool) -> None:
    torch.manual_seed(55)
    x = torch.randn(19, D, dtype=torch.complex64, device="cuda", requires_grad=True)
    gamma = torch.randn(D, dtype=torch.complex64 if complex_gamma else torch.float32, device="cuda", requires_grad=True)

    x_ref = x.detach().clone().requires_grad_(True)
    g_ref = gamma.detach().clone().requires_grad_(True)

    y = CF.complex_rmsnorm(x, gamma, eps=1e-5)
    rms = torch.sqrt((x_ref.real.pow(2) + x_ref.imag.pow(2)).mean(dim=-1, keepdim=True) + 1e-5)
    y_ref = (x_ref / rms) * g_ref

    torch.testing.assert_close(y, y_ref, atol=1e-4, rtol=1e-4)
    go = torch.randn_like(y)
    y.backward(go)
    y_ref.backward(go)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(gamma.grad, g_ref.grad, atol=2e-4, rtol=2e-4)


def test_safety_nufft_nan_and_maxpool_oob_indices() -> None:
    # 1. Adversarial NaN/Inf coordinates in 2D and 3D ES NUFFT must not corrupt CUDA context
    n2 = EsNufft2d((16, 16), width_j=4).cuda()
    n2a = EsNufft2dAdjoint((16, 16), width_j=4).cuda()
    traj2 = (torch.rand(64, 2, device="cuda") * 2.0 - 1.0) * math.pi
    traj2[0, 0] = float("nan")
    traj2[1, 1] = float("inf")
    im2 = torch.randn(1, 16, 16, dtype=torch.complex64, device="cuda")
    y2 = n2(im2, traj2)
    g2 = n2a(torch.randn(1, 64, dtype=torch.complex64, device="cuda"), traj2)
    torch.cuda.synchronize()
    assert y2.shape == (1, 64) and g2.shape == (1, 16, 16)

    n3 = EsNufft3d((8, 8, 8), width_j=4).cuda()
    n3a = EsNufft3dAdjoint((8, 8, 8), width_j=4).cuda()
    traj3 = (torch.rand(64, 3, device="cuda") * 2.0 - 1.0) * math.pi
    traj3[0, 0] = float("nan")
    traj3[2, 2] = float("-inf")
    im3 = torch.randn(1, 8, 8, 8, dtype=torch.complex64, device="cuda")
    y3 = n3(im3, traj3)
    g3 = n3a(torch.randn(1, 64, dtype=torch.complex64, device="cuda"), traj3)
    torch.cuda.synchronize()
    assert y3.shape == (1, 64) and g3.shape == (1, 8, 8, 8)

    # 2. Corrupted out-of-range indices passed to mod_maxpool2d_bwd must not OOB-write
    go = torch.randn(1, 2, 2, 2, dtype=torch.complex64, device="cuda")
    bad_idx = torch.tensor([[[[-1, 99999], [0, -500]], [[100000, 1], [2, 3]]]], dtype=torch.int32, device="cuda")
    gi = torch.zeros(1, 2, 4, 4, dtype=torch.complex64, device="cuda")
    sp, ds = CF._current_stream_info(go.device)
    ct.load_native().mod_maxpool2d_bwd(CF._cap(go, ds), CF._cap(bad_idx, ds), CF._cap(gi, ds), sp)
    torch.cuda.synchronize()
    # Valid indices (0, 1, 2, 3) wrote cleanly; CUDA context remains completely healthy
    assert torch.isfinite(gi).all()


def test_complex_swiglu_fused_and_legacy_checkpoint() -> None:
    torch.manual_seed(31)
    d_model, hidden = 16, 24
    ffn = ct.ComplexSwiGLU(d_model, hidden_dim=hidden).cuda()
    x = torch.randn(3, 10, d_model, dtype=torch.complex64, device="cuda", requires_grad=True)
    y = ffn(x)
    assert y.shape == (3, 10, d_model)
    y.abs().pow(2).sum().backward()
    assert x.grad is not None and ffn.w_gate_val.weight.grad is not None

    # Verify legacy v0.4.x checkpoint with separate w_gate/w_val loads identically
    w_g = torch.randn(hidden, d_model, dtype=torch.complex64, device="cuda")
    b_g = torch.randn(hidden, dtype=torch.complex64, device="cuda")
    w_v = torch.randn(hidden, d_model, dtype=torch.complex64, device="cuda")
    b_v = torch.randn(hidden, dtype=torch.complex64, device="cuda")
    legacy_sd = {
        "w_gate.weight": w_g,
        "w_gate.bias": b_g,
        "w_val.weight": w_v,
        "w_val.bias": b_v,
        "w_out.weight": ffn.w_out.weight.detach().clone(),
        "w_out.bias": ffn.w_out.bias.detach().clone(),
    }
    ffn2 = ct.ComplexSwiGLU(d_model, hidden_dim=hidden).cuda()
    ffn2.load_state_dict(legacy_sd)
    x0 = x.detach()
    ref = F.linear(CF.mod_swiglu(F.linear(x0, w_g, b_g), F.linear(x0, w_v, b_v)), ffn2.w_out.weight, ffn2.w_out.bias)
    torch.testing.assert_close(ffn2(x0), ref, atol=1e-4, rtol=1e-4)

