"""Fast correctness and gradient tests for cplx_torch on CUDA."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import cplx_torch as ct  # noqa: E402


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _to_cfloat(t: torch.Tensor) -> torch.Tensor:
    if ct.functional.is_cbf16(t):
        f = t.float()
        return torch.complex(f[..., 0], f[..., 1])
    return t.to(torch.complex64)


def _eager_complex_layernorm(
    x: torch.Tensor,
    gamma: torch.Tensor | None,
    beta: torch.Tensor | None,
    eps: float = 1e-5,
) -> torch.Tensor:
    xr = x.real.double()
    xi = x.imag.double()
    mr = xr.mean(dim=-1, keepdim=True)
    mi = xi.mean(dim=-1, keepdim=True)
    cr = xr - mr
    ci = xi - mi
    vrr = (cr * cr).mean(dim=-1, keepdim=True) + eps
    vii = (ci * ci).mean(dim=-1, keepdim=True) + eps
    vri = (cr * ci).mean(dim=-1, keepdim=True)
    tr = vrr + vii
    det = (vrr * vii - vri * vri).clamp_min(1e-30)
    s = torch.sqrt(det)
    denom = torch.sqrt((tr + 2.0 * s).clamp_min(1e-30)) * s
    inv_s = 1.0 / denom
    wrr = (vii + s) * inv_s
    wii = (vrr + s) * inv_s
    wri = -vri * inv_s
    nr = wrr * cr + wri * ci
    ni = wri * cr + wii * ci
    if gamma is not None:
        g = gamma.double()
        yr = g[:, 0] * nr + g[:, 2] * ni
        yi = g[:, 2] * nr + g[:, 1] * ni
    else:
        yr, yi = nr, ni
    out = torch.complex(yr, yi).to(torch.complex64)
    if beta is not None:
        out = out + beta.to(torch.complex64)
    return out


def _eager_diag_scan(a: torch.Tensor, u: torch.Tensor, h0: torch.Tensor | None, t_inner: bool) -> torch.Tensor:
    if t_inner:
        a = a.transpose(-1, -2)
        u = u.transpose(-1, -2)
    T = a.shape[-2]
    h = torch.zeros_like(u[..., 0, :]) if h0 is None else h0.clone()
    ys = []
    for t in range(T):
        h = a[..., t, :] * h + u[..., t, :]
        ys.append(h)
    out = torch.stack(ys, dim=-2)
    return out.transpose(-1, -2).contiguous() if t_inner else out


def _grad_fd_check(fn_scalar_loss, inputs: list[torch.Tensor], delta: float = 1e-3, atol: float = 2e-2, rtol: float = 2e-2) -> None:
    clones = [t.detach().clone().requires_grad_(True) for t in inputs]
    loss = fn_scalar_loss(*clones)
    loss.backward()
    grads = [c.grad.detach().clone() for c in clones]

    for idx, t in enumerate(inputs):
        grad_analytic = grads[idx]
        flat = t.detach().reshape(-1)
        is_c = t.is_complex()
        n_check = min(flat.numel(), 12)
        for j in range(n_check):
            # Test real direction (and imag direction if complex)
            dirs = [1.0 + 0.0j, 0.0 + 1.0j] if is_c else [1.0]
            for d_idx, direction in enumerate(dirs):
                tp = t.detach().clone()
                tm = t.detach().clone()
                tp.reshape(-1)[j] += delta * direction
                tm.reshape(-1)[j] -= delta * direction
                args_p = [tp if k == idx else inputs[k].detach() for k in range(len(inputs))]
                args_m = [tm if k == idx else inputs[k].detach() for k in range(len(inputs))]
                with torch.no_grad():
                    fd = (fn_scalar_loss(*args_p) - fn_scalar_loss(*args_m)).item() / (2.0 * delta)
                ag_val = grad_analytic.reshape(-1)[j]
                ag = (ag_val.real if d_idx == 0 else ag_val.imag).item() if is_c else ag_val.item()
                torch.testing.assert_close(
                    torch.tensor(ag, dtype=torch.float64),
                    torch.tensor(fd, dtype=torch.float64),
                    atol=atol,
                    rtol=rtol,
                )


def test_activations_parity_and_grads() -> None:
    torch.manual_seed(0)
    z = torch.randn(32, 64, dtype=torch.complex64, device="cuda", requires_grad=True)
    b = torch.randn(64, dtype=torch.float32, device="cuda", requires_grad=True)
    eps = 1e-6

    # modReLU fwd + exact gradient match vs eager PyTorch
    y = ct.modrelu(z, b, eps=eps)
    r = z.abs()
    y_ref = F.relu(r + b) / (r + eps) * z
    torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)

    w = torch.randn_like(y)
    (y * w.conj()).real.sum().backward()
    gz, gb = z.grad.clone(), b.grad.clone()
    z.grad = None
    b.grad = None
    (y_ref * w.conj()).real.sum().backward()
    torch.testing.assert_close(gz, z.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(gb, b.grad, atol=2e-4, rtol=2e-4)

    # cardioid, zrelu, crelu, rotary forward + gradient parity
    z2 = torch.randn(16, 48, dtype=torch.complex64, device="cuda", requires_grad=True)
    yc = ct.cardioid(z2, eps=1e-12)
    r2 = torch.hypot(z2.real, z2.imag) + 1e-12
    yc_ref = 0.5 * (1.0 + z2.real / r2) * z2
    torch.testing.assert_close(yc, yc_ref, atol=1e-5, rtol=1e-5)
    _grad_fd_check(lambda t: (ct.cardioid(t) * w[:16, :48].conj()).real.sum(), [z2.detach()])

    yz = ct.zrelu(z2)
    mask = (z2.real > 0) & (z2.imag > 0)
    torch.testing.assert_close(yz, torch.where(mask, z2, torch.zeros_like(z2)))

    ycr = ct.crelu(z2)
    torch.testing.assert_close(ycr, torch.complex(F.relu(z2.real), F.relu(z2.imag)))

    cos_t = torch.randn(48, dtype=torch.float32, device="cuda")
    sin_t = torch.randn(48, dtype=torch.float32, device="cuda")
    yr = ct.rotary(z2, cos_t, sin_t)
    yr_ref = z2 * torch.complex(cos_t, sin_t)
    torch.testing.assert_close(yr, yr_ref, atol=1e-5, rtol=1e-5)
    _grad_fd_check(lambda t: (ct.rotary(t, cos_t, sin_t) * w[:16, :48].conj()).real.sum(), [z2.detach()])


def test_layernorm_and_rmsnorm_parity_and_grads() -> None:
    torch.manual_seed(1)
    for D in (1, 17, 256, 1280):  # covers scalar D=1, unaligned D, reg-cached D<=1024, and two-pass D>1024
        x = (torch.randn(8, D, dtype=torch.complex64, device="cuda") * 2.0 + (1.5 - 0.5j)).requires_grad_(True)
        gamma = torch.randn(D, 3, dtype=torch.float32, device="cuda") * 0.5
        gamma[:, 0] += 1.0
        gamma[:, 1] += 1.0
        gamma.requires_grad_(True)
        beta = torch.randn(D, dtype=torch.complex64, device="cuda", requires_grad=True)

        out = ct.complex_layernorm(x, gamma, beta, eps=1e-5)
        ref = _eager_complex_layernorm(x, gamma, beta, eps=1e-5)
        torch.testing.assert_close(out, ref, atol=5e-4, rtol=5e-4)

    # Full finite-diff gradient check on layernorm wrt (x, gamma, beta)
    x_s = torch.randn(3, 12, dtype=torch.complex64, device="cuda")
    g_s = torch.tensor([[1.1, 0.9, 0.2]] * 12, dtype=torch.float32, device="cuda")
    b_s = torch.randn(12, dtype=torch.complex64, device="cuda")
    weight = torch.randn(3, 12, dtype=torch.complex64, device="cuda")
    _grad_fd_check(
        lambda x_, g_, b_: (ct.complex_layernorm(x_, g_, b_, eps=1e-4) * weight.conj()).real.sum(),
        [x_s, g_s, b_s],
        delta=5e-4,
        atol=3e-2,
        rtol=3e-2,
    )

    # RMSNorm both real gamma and complex gamma
    xr = torch.randn(5, 32, dtype=torch.complex64, device="cuda")
    gr = torch.randn(32, dtype=torch.float32, device="cuda")
    gc = torch.randn(32, dtype=torch.complex64, device="cuda")
    wr = torch.randn(5, 32, dtype=torch.complex64, device="cuda")
    _grad_fd_check(
        lambda x_, g_: (ct.complex_rmsnorm(x_, g_, eps=1e-4) * wr.conj()).real.sum(),
        [xr, gr],
        delta=5e-4,
        atol=2e-2,
        rtol=2e-2,
    )
    _grad_fd_check(
        lambda x_, g_: (ct.complex_rmsnorm(x_, g_, eps=1e-4) * wr.conj()).real.sum(),
        [xr, gc],
        delta=5e-4,
        atol=2e-2,
        rtol=2e-2,
    )


def test_diag_scan_all_paths_and_grads() -> None:
    torch.manual_seed(2)
    configs = [
        (2, 300, 16, False),   # small B*D -> block scan path across multiple 256 chunks
        (32, 64, 128, False),  # B*D=4096 -> coalesced warp lane path
        (4, 300, 16, True),    # t_inner=True [B, D, T]
    ]
    for B, T, D, t_inner in configs:
        shape = (B, D, T) if t_inner else (B, T, D)
        a = (torch.randn(shape, dtype=torch.complex64, device="cuda") * 0.5).to(torch.complex64)
        u = torch.randn(shape, dtype=torch.complex64, device="cuda")
        h0 = torch.randn(B, D, dtype=torch.complex64, device="cuda")
        out = ct.complex_diag_scan(a, u, h0=h0, t_inner=t_inner)
        ref = _eager_diag_scan(a, u, h0=h0, t_inner=t_inner)
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)

    # Gradient check wrt (a, u, h0)
    a_g = torch.randn(2, 10, 4, dtype=torch.complex64, device="cuda") * 0.6
    u_g = torch.randn(2, 10, 4, dtype=torch.complex64, device="cuda")
    h0_g = torch.randn(2, 4, dtype=torch.complex64, device="cuda")
    w_g = torch.randn(2, 10, 4, dtype=torch.complex64, device="cuda")
    _grad_fd_check(
        lambda a_, u_, h_: (ct.complex_diag_scan(a_, u_, h0=h_, t_inner=False) * w_g.conj()).real.sum(),
        [a_g, u_g, h0_g],
        delta=1e-3,
        atol=2e-2,
        rtol=2e-2,
    )


def test_reduced_precision_and_4m_linear_and_modules() -> None:
    torch.manual_seed(3)

    # 1. chalf (complex32): native PyTorch matmul crashes; cplx_torch works cleanly!
    x_h = torch.randn(4, 32, dtype=torch.complex32, device="cuda", requires_grad=True)
    w_h = torch.randn(16, 32, dtype=torch.complex32, device="cuda", requires_grad=True)
    b_h = torch.randn(16, dtype=torch.complex32, device="cuda", requires_grad=True)
    y_h = ct.complex_linear(x_h, w_h, b_h, precision="auto")
    assert y_h.dtype == torch.complex32 and y_h.shape == (4, 16)
    ref_h = F.linear(x_h.to(torch.complex64), w_h.to(torch.complex64), b_h.to(torch.complex64))
    torch.testing.assert_close(y_h.to(torch.complex64), ref_h, atol=5e-2, rtol=5e-2)
    y_h.abs().sum().backward()
    assert x_h.grad is not None and w_h.grad is not None and b_h.grad is not None

    # 2. cbf16 ([..., 2] bfloat16): full LayerNorm + ModReLU + 4M Linear!
    xb = torch.randn(4, 64, 2, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    ln = ct.ComplexLayerNorm(64, dtype=torch.bfloat16).cuda()
    act = ct.ComplexModReLU(64, dtype=torch.bfloat16).cuda()
    lin = ct.ComplexLinear(64, 32, dtype=torch.bfloat16).cuda()
    yb = lin(act(ln(xb)))
    assert yb.dtype == torch.bfloat16 and yb.shape == (4, 32, 2)
    yb.float().pow(2).sum().backward()
    assert xb.grad is not None and lin.weight.grad is not None

    # 3. cfloat 4M linear gradient parity vs F.linear
    xc = torch.randn(3, 12, dtype=torch.complex64, device="cuda", requires_grad=True)
    wc = torch.randn(8, 12, dtype=torch.complex64, device="cuda", requires_grad=True)
    bc = torch.randn(8, dtype=torch.complex64, device="cuda", requires_grad=True)
    gw = torch.randn(3, 8, dtype=torch.complex64, device="cuda")
    yc = ct.complex_linear(xc, wc, bc, precision="tf32")
    torch.testing.assert_close(yc, F.linear(xc, wc, bc), atol=5e-3, rtol=5e-3)
    (yc * gw.conj()).real.sum().backward()
    gxc, gwc, gbc = xc.grad.clone(), wc.grad.clone(), bc.grad.clone()
    xc.grad = wc.grad = bc.grad = None
    (F.linear(xc, wc, bc) * gw.conj()).real.sum().backward()
    torch.testing.assert_close(gxc, xc.grad, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(gwc, wc.grad, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(gbc, bc.grad, atol=1e-4, rtol=1e-4)

    # 4. Non-default CUDA stream and zero-element tensor safety
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        z_s = torch.randn(256, dtype=torch.complex64, device="cuda")
        out_s = ct.cardioid(z_s)
        empty = torch.empty(0, 16, dtype=torch.complex64, device="cuda")
        out_empty = ct.complex_layernorm(empty)
        assert out_empty.numel() == 0
    s.synchronize()
    torch.testing.assert_close(out_s, 0.5 * (1.0 + z_s.real / (z_s.abs() + 1e-12)) * z_s, atol=1e-5, rtol=1e-5)
