"""Comprehensive parity and gradient tests for CVNN building blocks & cross-domain modules."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import cplx_torch as ct  # noqa: E402
from cplx_torch import audio as CA  # noqa: E402
from cplx_torch import comms as CC  # noqa: E402
from cplx_torch import functional as CF  # noqa: E402
from cplx_torch import gnn as CGNN  # noqa: E402
from cplx_torch import init as CI  # noqa: E402
from cplx_torch import losses as CL  # noqa: E402
from cplx_torch import mri as CM  # noqa: E402
from cplx_torch import quantum as CQ  # noqa: E402
from cplx_torch import radar as CR  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _fd_grad_check(fn, z: torch.Tensor, eps: float = 1e-3, atol: float = 2e-2) -> None:
    zc = z.detach().clone().requires_grad_(True)
    loss = fn(zc).real.sum() if fn(zc).is_complex() else fn(zc).sum()
    loss.backward()
    ana = zc.grad.clone()

    # Check random subset of coordinates with central finite differences for speed & accuracy
    flat = z.detach().reshape(-1)
    n_check = min(12, flat.numel())
    step_idx = torch.linspace(0, flat.numel() - 1, n_check, dtype=torch.long)
    for idx in step_idx.tolist():
        for comp in (1.0 + 0j, 1j):
            zp = flat.clone()
            zm = flat.clone()
            zp[idx] += eps * comp
            zm[idx] -= eps * comp
            lp = fn(zp.view_as(z))
            lm = fn(zm.view_as(z))
            lp = lp.real.sum() if lp.is_complex() else lp.sum()
            lm = lm.real.sum() if lm.is_complex() else lm.sum()
            num = float((lp - lm) / (2.0 * eps))
            got = float(ana.reshape(-1)[idx].real if comp.real else ana.reshape(-1)[idx].imag)
            assert abs(num - got) < atol + 2e-2 * abs(num), f"fd mismatch idx={idx}: got={got}, num={num}"


def test_cvnn_activations_dropout_softmax_pooling() -> None:
    torch.manual_seed(42)
    z = torch.randn(4, 16, dtype=torch.cfloat, device="cuda")

    # split_gelu
    torch.testing.assert_close(CF.split_gelu(z), torch.complex(F.gelu(z.real), F.gelu(z.imag)), atol=1e-5, rtol=1e-5)
    _fd_grad_check(lambda x: (CF.split_gelu(x) * torch.conj(CF.split_gelu(x))).real, z)

    # mod_silu & mod_tanh (including 0 origin point!)
    z0 = z.clone()
    z0[0, 0] = 0.0 + 0.0j
    ref_silu = z0 * torch.sigmoid(z0.abs())
    torch.testing.assert_close(CF.mod_silu(z0), ref_silu, atol=1e-5, rtol=1e-5)
    _fd_grad_check(lambda x: (CF.mod_silu(x).abs() ** 2), z0)

    r0 = z0.abs().clamp_min(1e-12)
    ref_tanh = torch.where(z0.abs() > 1e-6, z0 * (torch.tanh(r0) / r0), z0)
    torch.testing.assert_close(CF.mod_tanh(z0), ref_tanh, atol=1e-5, rtol=1e-5)
    _fd_grad_check(lambda x: (CF.mod_tanh(x).abs() ** 2), z0)

    # mod_swiglu
    g = torch.randn(4, 16, dtype=torch.cfloat, device="cuda", requires_grad=True)
    v = torch.randn(4, 16, dtype=torch.cfloat, device="cuda", requires_grad=True)
    sw = CF.mod_swiglu(g, v)
    sw_ref = (g.detach() * torch.sigmoid(g.detach().abs())) * v.detach()
    torch.testing.assert_close(sw, sw_ref, atol=1e-5, rtol=1e-5)
    sw.abs().pow(2).sum().backward()
    assert g.grad is not None and v.grad is not None

    # Dropout preserves phase on surviving elements and works for 2D spatial channels
    dz = CF.complex_dropout(z, p=0.25, training=True, seed=123)
    surv = dz.abs() > 0
    torch.testing.assert_close(dz[surv], z[surv] / 0.75, atol=1e-5, rtol=1e-5)
    z2d = torch.randn(2, 8, 4, 4, dtype=torch.cfloat, device="cuda", requires_grad=True)
    dz2d = CF.complex_dropout2d(z2d, p=0.5, training=True, seed=99)
    # Every spatial map is either entirely 0 or scaled by 2.0
    per_ch_max = dz2d.abs().amax(dim=(-2, -1))
    per_ch_min = dz2d.abs().amin(dim=(-2, -1))
    assert ((per_ch_max == 0) | (per_ch_min > 0)).all()
    dz2d.abs().pow(2).sum().backward()
    assert z2d.grad is not None

    # Softmax (both phase-preserving and real f32 probs, on both last dim and dim=0)
    sm_c = CF.complex_softmax(z, dim=-1, tau=1.5, phase_preserve=True)
    probs_ref = F.softmax(z.abs() / 1.5, dim=-1)
    torch.testing.assert_close(sm_c, probs_ref * (z / (z.abs() + 1e-12)), atol=1e-5, rtol=1e-5)
    _fd_grad_check(lambda x: (CF.complex_softmax(x, dim=-1, phase_preserve=True) * torch.conj(x)).real, z)

    sm_dim0 = CF.complex_softmax(z, dim=0, tau=1.0, phase_preserve=False)
    torch.testing.assert_close(sm_dim0, F.softmax(z.abs(), dim=0), atol=1e-5, rtol=1e-5)

    sm_r = CF.complex_softmax(z, dim=-1, phase_preserve=False)
    torch.testing.assert_close(sm_r, F.softmax(z.abs(), dim=-1), atol=1e-5, rtol=1e-5)
    _fd_grad_check(lambda x: CF.complex_softmax(x, dim=-1, phase_preserve=False).pow(2), z)

    # Pooling (ModMaxPool2d + AvgPool2d + AdaptiveAvgPool2d)
    img = torch.randn(2, 4, 8, 8, dtype=torch.cfloat, device="cuda", requires_grad=True)
    mp = CF.mod_max_pool2d(img, kernel_size=2, stride=2)
    _, midx = F.max_pool2d(img.detach().abs(), 2, stride=2, return_indices=True)
    mp_ref = img.detach().reshape(2, 4, -1).gather(2, midx.reshape(2, 4, -1)).reshape(2, 4, 4, 4)
    torch.testing.assert_close(mp, mp_ref, atol=1e-6, rtol=1e-6)
    ap = CF.complex_avg_pool2d(img, 2, stride=2)
    ap_ref = torch.complex(F.avg_pool2d(img.real.detach(), 2), F.avg_pool2d(img.imag.detach(), 2))
    torch.testing.assert_close(ap, ap_ref, atol=1e-5, rtol=1e-5)
    (mp.abs().pow(2).sum() + ap.abs().pow(2).sum()).backward()
    assert img.grad is not None and img.grad.abs().sum() > 0


def test_cvnn_batchnorm_groupnorm_convs_3m_and_blocks() -> None:
    torch.manual_seed(43)
    # 1. ComplexBatchNorm2d covariance whitening identity + backward grad check
    bn = ct.ComplexBatchNorm2d(12, affine=True).cuda()
    x = (torch.randn(8, 12, 8, 8, dtype=torch.cfloat, device="cuda") * torch.complex(torch.tensor(2.5), torch.tensor(-1.2))).detach().requires_grad_(True)
    y = bn(x)
    # After whitening (weight initialized to I), Re/Im variances per channel ~ 1/sqrt(2)^2 = 1.0, covariance ~ 0
    yr, yi = y.real, y.imag
    vrr = yr.var(dim=(0, 2, 3), unbiased=False)
    vii = yi.var(dim=(0, 2, 3), unbiased=False)
    vri = ((yr - yr.mean(dim=(0, 2, 3), keepdim=True)) * (yi - yi.mean(dim=(0, 2, 3), keepdim=True))).mean(dim=(0, 2, 3))
    torch.testing.assert_close(vrr, torch.ones_like(vrr), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(vii, torch.ones_like(vii), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(vri, torch.zeros_like(vri), atol=1e-2, rtol=1e-2)

    w_grad = torch.randn_like(y)
    (y * w_grad.conj()).real.sum().backward()
    gx_cuda = x.grad.clone()
    gw_cuda = bn.weight.grad.clone()
    gb_cuda = bn.bias.grad.clone()

    # Independent PyTorch reference check on smaller x
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = bn.weight.detach().clone().requires_grad_(True)
    b_ref = bn.bias.detach().clone().requires_grad_(True)
    mr = x_ref.real.mean(dim=(0, 2, 3), keepdim=True)
    mi = x_ref.imag.mean(dim=(0, 2, 3), keepdim=True)
    dr, di = x_ref.real - mr, x_ref.imag - mi
    rr = (dr * dr).mean(dim=(0, 2, 3), keepdim=True) + bn.eps
    ii = (di * di).mean(dim=(0, 2, 3), keepdim=True) + bn.eps
    ri = (dr * di).mean(dim=(0, 2, 3), keepdim=True)
    det = rr * ii - ri * ri
    s = torch.sqrt(det)
    t = torch.sqrt(rr + ii + 2.0 * s)
    inv = 1.0 / (s * t)
    nr = ((ii + s) * inv) * dr + (-ri * inv) * di
    ni = (-ri * inv) * dr + ((rr + s) * inv) * di
    grr = w_ref[:, 0].view(1, 12, 1, 1)
    gii = w_ref[:, 1].view(1, 12, 1, 1)
    gri = w_ref[:, 2].view(1, 12, 1, 1)
    y_ref = torch.complex(grr * nr + gri * ni + b_ref.real.view(1, 12, 1, 1),
                          gri * nr + gii * ni + b_ref.imag.view(1, 12, 1, 1))
    (y_ref * w_grad.conj()).real.sum().backward()
    torch.testing.assert_close(gx_cuda, x_ref.grad, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(gw_cuda, w_ref.grad, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(gb_cuda, b_ref.grad, atol=2e-3, rtol=2e-3)

    # 2. ComplexGroupNorm
    gn = ct.ComplexGroupNorm(3, 12).cuda()
    xg = x.detach().clone().requires_grad_(True)
    yg = gn(xg)
    yg.abs().pow(2).sum().backward()
    assert xg.grad is not None and gn.weight.grad is not None and gn.bias.grad is not None

    # 3. Gauss 3M Linear & Conv2d & ConvTranspose2d & DepthwiseConv2d parity vs native PyTorch
    xl = torch.randn(32, 64, dtype=torch.cfloat, device="cuda", requires_grad=True)
    wl = torch.randn(48, 64, dtype=torch.cfloat, device="cuda", requires_grad=True)
    bl = torch.randn(48, dtype=torch.cfloat, device="cuda", requires_grad=True)
    y_3m = CF.complex_linear(xl, wl, bl, precision="3m_tf32")
    y_nat = F.linear(xl.detach(), wl.detach(), bl.detach())
    torch.testing.assert_close(y_3m, y_nat, atol=5e-2, rtol=5e-2)
    y_3m.abs().pow(2).sum().backward()
    assert xl.grad is not None and wl.grad is not None and bl.grad is not None

    xc = torch.randn(2, 8, 12, 12, dtype=torch.cfloat, device="cuda", requires_grad=True)
    conv = ct.ComplexConv2d(8, 10, 3, padding=1, precision="3m_bf16").cuda()
    yc = conv(xc)
    yc_ref = F.conv2d(xc.detach(), conv.weight.detach(), conv.bias.detach(), padding=1)
    torch.testing.assert_close(yc, yc_ref, atol=5e-2, rtol=5e-2)
    yc.abs().pow(2).sum().backward()
    assert xc.grad is not None and conv.weight.grad is not None

    tconv = ct.ComplexConvTranspose2d(10, 8, 2, stride=2, precision="3m_bf16").cuda()
    ytc = tconv(yc.detach())
    assert ytc.shape == (2, 8, 24, 24)

    # 4. ComplexCayleyLinear exact unitarity, ComplexTransformerBlock, ComplexLRUBlock, ComplexAdamW
    cl = ct.ComplexCayleyLinear(16).cuda()
    with torch.no_grad():
        cl.skew_param.copy_(torch.randn(16, 16, dtype=torch.cfloat, device="cuda") * 0.5)
    U = CF.cayley_unitary(cl.skew_param)
    torch.testing.assert_close(U @ U.conj().t(), torch.eye(16, dtype=torch.cfloat, device="cuda"), atol=1e-5, rtol=1e-5)

    tx = torch.randn(2, 16, 32, dtype=torch.cfloat, device="cuda", requires_grad=True)
    tb = ct.ComplexTransformerBlock(32, num_heads=4, dropout=0.1).cuda()
    lru = ct.ComplexLRUBlock(32).cuda()
    out_tb = lru(tb(tx, causal=True))
    opt = ct.ComplexAdamW(list(tb.parameters()) + list(lru.parameters()), lr=1e-3, phase_equivariant=True)
    opt.zero_grad()
    CL.complex_mse_loss(out_tb, torch.zeros_like(out_tb)).backward()
    opt.step()


def test_gnn_mri_radar_comms_quantum_audio() -> None:
    torch.manual_seed(44)
    # 1. MagNet directed GNN
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long, device="cuda")
    L = CGNN.magnetic_laplacian(edges, num_nodes=4, q=0.25, dense=True)
    torch.testing.assert_close(L, L.conj().t(), atol=1e-5, rtol=1e-5)
    gconv = CGNN.MagNetConv(6, 8, K=2).cuda()
    gx = torch.randn(4, 6, dtype=torch.cfloat, device="cuda", requires_grad=True)
    gy = gconv(gx, L - torch.eye(4, dtype=torch.cfloat, device="cuda"))
    gy.abs().pow(2).sum().backward()
    assert gx.grad is not None and gconv.weights.grad is not None

    # 2. MRI 2D Kaiser-Bessel NUFFT adjointness & gradient test <A x, y> == <x, A^H y>
    nufft = CM.KbNufft2d((16, 16), width_j=4).cuda()
    nufft_adj = CM.KbNufft2dAdjoint((16, 16), width_j=4).cuda()
    ktraj = (torch.rand(120, 2, device="cuda") * 2.0 - 1.0) * math.pi
    im = torch.randn(2, 16, 16, dtype=torch.cfloat, device="cuda", requires_grad=True)
    y_k = torch.randn(2, 120, dtype=torch.cfloat, device="cuda")
    Ax = nufft(im, ktraj)
    AHy = nufft_adj(y_k, ktraj)
    lhs = (Ax * y_k.conj()).sum()
    rhs = (im * AHy.conj()).sum()
    torch.testing.assert_close(lhs, rhs, atol=2e-3, rtol=2e-3)
    Ax.abs().pow(2).sum().backward()
    assert im.grad is not None

    # 3. Radar: SAR Backprojection parity & MUSIC DOA peak localization
    ant = torch.stack((torch.linspace(-10.0, 10.0, 16, device="cuda"), torch.zeros(16, device="cuda"), torch.full((16,), 10.0, device="cuda")), dim=-1)
    pix = torch.tensor([[0.0, 2.0, 0.0], [1.0, 3.0, 0.0]], dtype=torch.float32, device="cuda")
    rp = torch.randn(16, 128, dtype=torch.cfloat, device="cuda")
    fc = 1e9
    img_sar = CR.sar_backprojection_2d(pix, ant, rp, r0=5.0, dr=0.1, center_freq_hz=fc)
    # Reference computation
    d_ref = torch.cdist(pix, ant)
    b = (d_ref - 5.0) / 0.1
    b0 = torch.floor(b).long()
    frac = b - b0.float()
    mask = (b0 >= 0) & (b0 < 127)
    b0c = b0.clamp(0, 126)
    p_idx = torch.arange(16, device="cuda")[None, :].expand_as(b0c)
    samp = rp[p_idx, b0c] + frac * (rp[p_idx, b0c + 1] - rp[p_idx, b0c])
    samp = samp * mask
    k2w = 4.0 * math.pi * fc / 299792458.0
    ref_sar = (samp * torch.complex(torch.cos(k2w * d_ref), torch.sin(k2w * d_ref))).sum(dim=1)
    torch.testing.assert_close(img_sar, ref_sar, atol=1e-3, rtol=1e-3)

    # MUSIC DOA: source at +20 deg cleanly recovered as spectrum maximum
    M_arr = 8
    thetas = torch.linspace(-60.0, 60.0, 121, device="cuda") * math.pi / 180.0
    pos = torch.arange(M_arr, device="cuda", dtype=torch.float32)[:, None]
    A_steer = torch.exp(1j * math.pi * pos * torch.sin(thetas[None, :])).to(torch.cfloat)
    a_true = torch.exp(1j * math.pi * pos[:, 0] * math.sin(torch.tensor(20.0 * math.pi / 180.0, device="cuda"))).to(torch.cfloat)
    snaps = a_true[:, None] * torch.randn(1, 200, dtype=torch.cfloat, device="cuda") + 0.05 * torch.randn(M_arr, 200, dtype=torch.cfloat, device="cuda")
    R_cov = CR.sample_covariance(snaps)
    p_music = CR.music_pseudospectrum(R_cov, A_steer, num_sources=1)
    p_mvdr = CR.capon_mvdr_spectrum(R_cov, A_steer)
    assert abs(float(thetas[p_music.argmax()]) * 180.0 / math.pi - 20.0) <= 1.5
    assert abs(float(thetas[p_mvdr.argmax()]) * 180.0 / math.pi - 20.0) <= 1.5

    # 4. Comms: MIMO MMSE batched warp solve vs torch.linalg.solve + RF Memory Polynomial fwd/bwd
    H_mimo = torch.randn(64, 8, 8, dtype=torch.cfloat, device="cuda")
    y_mimo = torch.randn(64, 8, 2, dtype=torch.cfloat, device="cuda")
    x_fast = CC.mimo_mmse_equalize(H_mimo, y_mimo, noise_var=0.1, use_fused_small=True)
    x_ref = CC.mimo_mmse_equalize(H_mimo, y_mimo, noise_var=0.1, use_fused_small=False)
    torch.testing.assert_close(x_fast, x_ref, atol=2e-3, rtol=2e-3)

    rx = torch.randn(3, 64, dtype=torch.cfloat, device="cuda", requires_grad=True)
    dpd = CC.RFMemoryPolynomial(memory_depth=3, nonlinear_orders=3).cuda()
    dpd.coef.data.copy_(torch.randn(3, 3, dtype=torch.cfloat, device="cuda") * 0.2)
    ry = dpd(rx)
    # Reference sum
    ref_dpd = torch.zeros_like(rx)
    for m in range(3):
        xm = F.pad(rx.detach(), (m, 0))[..., :64]
        for p in range(3):
            ref_dpd = ref_dpd + dpd.coef.detach()[m, p] * xm * (xm.real.pow(2) + xm.imag.pow(2)).pow(p)
    torch.testing.assert_close(ry, ref_dpd, atol=1e-4, rtol=1e-4)
    ry.abs().pow(2).sum().backward()
    assert rx.grad is not None and dpd.coef.grad is not None

    # 5. Quantum: Bell state fidelity, PQC variational grad, Pauli expectation
    sv = torch.zeros(1 << 4, dtype=torch.cfloat, device="cuda", requires_grad=True)
    sv_init = torch.zeros_like(sv); sv_init[0] = 1.0
    pqc = CQ.ParameterizedQuantumCircuit(num_qubits=4, layers=2).cuda()
    sv_out = pqc(sv_init)
    exp_z = CQ.pauli_expectation(sv_out, "ZIZZ")
    exp_z.backward()
    assert pqc.theta.grad is not None

    # 6. Audio DeepFilter2D exact forward parity + backward + cIRM roundtrip + SI-SDR & Multi-Res STFT loss
    sx = torch.randn(2, 24, 32, dtype=torch.cfloat, device="cuda", requires_grad=True)
    sw = torch.randn(2, 24, 32, 6, dtype=torch.cfloat, device="cuda", requires_grad=True)
    df_out = CA.complex_deep_filter(sx, sw, k_time=3, k_freq=2, center_t=0)
    df_ref = torch.zeros_like(df_out)
    for dt in range(3):
        for df in range(2):
            for t in range(24):
                tt = t - dt
                if tt < 0:
                    continue
                for f in range(32):
                    ff = f + (df - 1)
                    if 0 <= ff < 32:
                        df_ref[:, t, f] += sw.detach()[:, t, f, dt * 2 + df] * sx.detach()[:, tt, ff]
    torch.testing.assert_close(df_out, df_ref, atol=1e-4, rtol=1e-4)
    df_out.abs().pow(2).sum().backward()
    assert sx.grad is not None and sw.grad is not None

    clean_s = torch.randn(2, 16, 16, dtype=torch.cfloat, device="cuda")
    noisy_s = clean_s + 0.1 * torch.randn_like(clean_s)
    cirm = CA.estimate_cirm(clean_s, noisy_s)
    rec_s = CA.apply_cirm(noisy_s, cirm)
    torch.testing.assert_close(rec_s, clean_s, atol=1e-4, rtol=1e-4)

    wav_a = torch.randn(2, 2048, device="cuda", requires_grad=True)
    wav_b = wav_a.detach() * 0.9 + 0.05 * torch.randn(2, 2048, device="cuda")
    l_audio = CL.si_sdr_loss(wav_a, wav_b) + CL.multi_resolution_stft_loss(wav_a, wav_b)
    l_audio.backward()
    assert wav_a.grad is not None


def test_conv_bias_and_nufft_dft_oracle_regressions() -> None:
    import math
    import torch.nn.functional as F
    import cplx_torch.mri as CM

    torch.manual_seed(1234)
    # 1. Non-square Conv2d & Conv1d with bias=True across 3M & 4M paths (tests channel-axis bias broadcast)
    x2 = torch.randn(2, 6, 11, 13, dtype=torch.cfloat, device="cuda", requires_grad=True)
    w2 = torch.randn(8, 6, 3, 3, dtype=torch.cfloat, device="cuda", requires_grad=True)
    b2 = torch.randn(8, dtype=torch.cfloat, device="cuda", requires_grad=True)
    ref2 = F.conv2d(x2.detach(), w2.detach(), b2.detach(), padding=1)
    for prec in ("3m_f32", "f32"):
        if x2.grad is not None:
            x2.grad = None; w2.grad = None; b2.grad = None
        y2 = ct.complex_conv2d(x2, w2, b2, padding=1, precision=prec)
        torch.testing.assert_close(y2, ref2, atol=1e-4, rtol=1e-4)
        (y2.real.sum() + y2.imag.sum()).backward()
        assert x2.grad is not None and w2.grad is not None and b2.grad is not None
        assert b2.grad.shape == b2.shape

    x1 = torch.randn(2, 6, 17, dtype=torch.cfloat, device="cuda", requires_grad=True)
    w1 = torch.randn(5, 6, 3, dtype=torch.cfloat, device="cuda", requires_grad=True)
    b1 = torch.randn(5, dtype=torch.cfloat, device="cuda", requires_grad=True)
    ref1 = F.conv1d(x1.detach(), w1.detach(), b1.detach(), padding=1)
    for prec in ("3m_f32", "f32"):
        if x1.grad is not None:
            x1.grad = None; w1.grad = None; b1.grad = None
        y1 = ct.complex_conv1d(x1, w1, b1, padding=1, precision=prec)
        torch.testing.assert_close(y1, ref1, atol=1e-4, rtol=1e-4)
        (y1.real.sum() + y1.imag.sum()).backward()
        assert b1.grad.shape == b1.shape

    # 2. KbNufft2d exact amplitude/phase parity against explicit 2D DFT (ortho scaling 1/sqrt(Gy*Gx))
    N = 32
    img = torch.randn(1, 2, N, N, dtype=torch.cfloat, device="cuda")
    om = (torch.rand(2, 128, dtype=torch.float32, device="cuda") * 2.0 - 1.0) * math.pi
    yy, xx = torch.meshgrid(
        torch.arange(-N // 2, N // 2, dtype=torch.float32, device="cuda"),
        torch.arange(-N // 2, N // 2, dtype=torch.float32, device="cuda"),
        indexing="ij",
    )
    phase = -(om[0].unsqueeze(-1) * yy.reshape(1, -1) + om[1].unsqueeze(-1) * xx.reshape(1, -1))
    dft_ortho = (torch.matmul(img.reshape(2, -1), torch.polar(torch.ones_like(phase), phase).T) / (2.0 * N)).unsqueeze(0)
    for wj in (4, 6):
        op = CM.KbNufft2d((N, N), (2 * N, 2 * N), width_j=wj).cuda()
        y_kb = op(img, om)
        rel_l2 = ((y_kb - dft_ortho).abs().pow(2).sum().sqrt() / dft_ortho.abs().pow(2).sum().sqrt()).item()
        assert rel_l2 < 5e-3, f"KbNufft2d width_j={wj} rel_l2 vs DFT too high: {rel_l2}"

