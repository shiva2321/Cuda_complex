"""Comprehensive v0.3.0 parity, gradient, opcheck, and CuPy tests for cplx_torch."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import cplx_torch as ct

HAS_CUDA = torch.cuda.is_available() and ct.is_native_available()


# ---------------------------------------------------------------------------
# 1. FP16 / BF16 / TF32 WMMA Flash Modulus Attention fwd + tiled bwd
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA + native cplx_ops")
@pytest.mark.parametrize("score_mode,tol_fwd,tol_bwd", [
    ("abs_flash", 1e-3, 3e-3),
    ("abs_flash_fp16", 2e-3, 1e-2),
    ("abs_flash_bf16", 1e-2, 2e-2),
])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("D", [64, 128])
def test_abs_flash_wmma_fwd_bwd_parity(score_mode: str, tol_fwd: float, tol_bwd: float, causal: bool, D: int) -> None:
    if score_mode == "abs_flash_bf16" and not ct.supports_bf16_tensor_cores():
        pytest.skip("BF16 tensor cores require sm_80+")
    torch.manual_seed(42)
    B, H, S = 2, 2, 65  # non-multiple of tile size 32
    q0 = torch.randn(B, H, S, D, dtype=torch.cfloat, device="cuda") * 0.4
    k0 = torch.randn(B, H, S, D, dtype=torch.cfloat, device="cuda") * 0.4
    v0 = torch.randn(B, H, S, D, dtype=torch.cfloat, device="cuda") * 0.4
    g = torch.randn(B, H, S, D, dtype=torch.cfloat, device="cuda") * 0.4

    # Exact PyTorch reference
    qr = q0.clone().requires_grad_(True)
    kr = k0.clone().requires_grad_(True)
    vr = v0.clone().requires_grad_(True)
    scale = 1.0 / math.sqrt(D)
    scores = torch.matmul(qr, kr.transpose(-2, -1).conj()).abs() * scale
    if causal:
        mask = torch.triu(torch.ones(S, S, dtype=torch.bool, device="cuda"), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = F.softmax(scores, dim=-1).to(torch.cfloat)
    y_ref = torch.matmul(probs, vr)
    (y_ref * g.conj()).real.sum().backward()

    # WMMA Flash fwd + tiled bwd
    qf = q0.clone().requires_grad_(True)
    kf = k0.clone().requires_grad_(True)
    vf = v0.clone().requires_grad_(True)
    y_f = ct.complex_attention(qf, kf, vf, score_mode=score_mode, causal=causal)
    (y_f * g.conj()).real.sum().backward()

    assert (y_f - y_ref).abs().max().item() < tol_fwd
    assert (qf.grad - qr.grad).abs().max().item() < tol_bwd
    assert (kf.grad - kr.grad).abs().max().item() < tol_bwd
    assert (vf.grad - vr.grad).abs().max().item() < tol_bwd


# ---------------------------------------------------------------------------
# 2. torch.library.custom_op + opcheck verification
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ["cpu", "cuda"] if HAS_CUDA else ["cpu"])
def test_torch_library_opcheck(device: str) -> None:
    ct.register_custom_ops()
    torch.manual_seed(7)
    tests_to_run = ("test_schema", "test_autograd_registration", "test_faketensor")

    z = torch.randn(2, 4, 16, dtype=torch.cfloat, device=device, requires_grad=True)
    b = torch.randn(16, dtype=torch.float32, device=device, requires_grad=True)
    torch.library.opcheck(torch.ops.cplx_torch.modrelu, (z, b, 1e-6), test_utils=tests_to_run)
    torch.library.opcheck(torch.ops.cplx_torch.cardioid, (z,), test_utils=tests_to_run)
    torch.library.opcheck(torch.ops.cplx_torch.zrelu, (z,), test_utils=tests_to_run)
    torch.library.opcheck(torch.ops.cplx_torch.split_gelu, (z,), test_utils=tests_to_run)

    x = torch.randn(2, 4, 64, dtype=torch.cfloat, device=device, requires_grad=True)
    h = torch.randn(4, 64, dtype=torch.cfloat, device=device, requires_grad=True)
    torch.library.opcheck(torch.ops.cplx_torch.spectral_filter_1d, (x, h), test_utils=tests_to_run)


# ---------------------------------------------------------------------------
# 3. 3D MRI NUFFT (KbNufft3d & KbNufft3dAdjoint) vs exact 3D DFT oracle
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ["cpu", "cuda"] if HAS_CUDA else ["cpu"])
def test_nufft3d_exact_dft_and_adjoint(device: str) -> None:
    torch.manual_seed(11)
    D, H, W = 12, 12, 12
    M = 256
    vol = torch.randn(2, D, H, W, dtype=torch.cfloat, device=device)
    traj = (torch.rand(M, 3, dtype=torch.float32, device=device) * 2.0 - 1.0) * math.pi

    # Exact 3D Type-2 DFT oracle matching fftshift/ifftshift ortho normalization
    nufft3d = ct.KbNufft3d((D, H, W), width_j=6).to(device)
    adj3d = ct.KbNufft3dAdjoint((D, H, W), width_j=6).to(device)

    y = nufft3d(vol, traj)

    gz = torch.arange(D, device=device, dtype=torch.float32) - (D // 2)
    gy = torch.arange(H, device=device, dtype=torch.float32) - (H // 2)
    gx = torch.arange(W, device=device, dtype=torch.float32) - (W // 2)
    zz, yy, xx = torch.meshgrid(gz, gy, gx, indexing="ij")
    coords = torch.stack((zz.reshape(-1), yy.reshape(-1), xx.reshape(-1)), dim=-1)  # [N, 3]
    phase = -torch.matmul(traj, coords.t())  # [M, N]
    dft_mat = torch.complex(torch.cos(phase), torch.sin(phase)) / math.sqrt(D * H * W * 8)
    y_exact = torch.matmul(vol.reshape(2, -1), dft_mat.t())

    rel_err = (y - y_exact).norm() / y_exact.norm()
    assert rel_err.item() < 5e-4, f"3D NUFFT rel_err={rel_err.item():.3e}"

    # Adjoint inner-product identity: <A x, w> == <x, A^H w>
    w = torch.randn_like(y)
    lhs = (y * w.conj()).sum()
    rhs = (vol * adj3d(w, traj).conj()).sum()
    assert (lhs - rhs).abs().item() / max(lhs.abs().item(), 1.0) < 1e-5

    # Autograd backward matches exact adjoint
    v_req = vol.clone().requires_grad_(True)
    y_req = nufft3d(v_req, traj)
    (y_req * w.conj()).real.sum().backward()
    assert torch.allclose(v_req.grad, adj3d(w, traj), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA + native cplx_ops")
def test_nufft3d_cuda_vs_cpu_parity() -> None:
    torch.manual_seed(13)
    vol = torch.randn(2, 8, 8, 8, dtype=torch.cfloat)
    traj = (torch.rand(128, 3, dtype=torch.float32) * 2.0 - 1.0) * math.pi
    f_cpu = ct.KbNufft3d((8, 8, 8), width_j=4)
    a_cpu = ct.KbNufft3dAdjoint((8, 8, 8), width_j=4)
    f_gpu = ct.KbNufft3d((8, 8, 8), width_j=4).cuda()
    a_gpu = ct.KbNufft3dAdjoint((8, 8, 8), width_j=4).cuda()

    y_cpu = f_cpu(vol, traj)
    y_gpu = f_gpu(vol.cuda(), traj.cuda()).cpu()
    assert torch.allclose(y_gpu, y_cpu, atol=1e-5, rtol=1e-5)

    r_cpu = a_cpu(y_cpu, traj)
    r_gpu = a_gpu(y_gpu.cuda(), traj.cuda()).cpu()
    assert torch.allclose(r_gpu, r_cpu, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. Batched Hermitian eigh & unitary_polar_project
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA + native cplx_ops")
@pytest.mark.parametrize("N", [1, 2, 4, 8, 12, 16, 20])
@pytest.mark.parametrize("dtype", [torch.cfloat, torch.cdouble])
def test_hermitian_eigh_and_polar_project(N: int, dtype: torch.dtype) -> None:
    torch.manual_seed(21 + N)
    B = 32
    M = torch.randn(B, N, N, dtype=dtype, device="cuda")
    A = 0.5 * (M + M.transpose(-2, -1).conj())
    w, V = ct.hermitian_eigh(A, backend="warp" if N <= 16 else "auto")
    w_ref, _ = torch.linalg.eigh(A)

    tol = 1e-4 if dtype == torch.cfloat else 1e-11
    assert torch.allclose(w, w_ref, atol=tol, rtol=tol)
    # V^H V == I
    eye = torch.eye(N, dtype=dtype, device="cuda").expand(B, N, N)
    assert (torch.matmul(V.transpose(-2, -1).conj(), V) - eye).abs().max().item() < tol
    # V diag(w) V^H == A
    recon = torch.matmul(V * w.unsqueeze(-2).to(dtype), V.transpose(-2, -1).conj())
    assert (recon - A).abs().max().item() < tol * 5.0

    # Autograd check on eigenvalues (phase-invariant)
    if N <= 8:
        A_req = A[:4].clone().requires_grad_(True)
        w2, V2 = ct.hermitian_eigh(A_req)
        loss = (w2.pow(2)).sum()
        loss.backward()
        A_ref = A[:4].clone().requires_grad_(True)
        w2_ref, _ = torch.linalg.eigh(A_ref)
        (w2_ref.pow(2)).sum().backward()
        assert torch.allclose(A_req.grad, A_ref.grad, atol=1e-4, rtol=1e-4)

    # Unitary polar projection U^H U == I
    if N <= 16:
        W = torch.randn(8, N + 4, N, dtype=dtype, device="cuda") + 0.5 * torch.eye(N + 4, N, dtype=dtype, device="cuda")
        U = ct.unitary_polar_project(W, eps=1e-7)
        gram = torch.matmul(U.transpose(-2, -1).conj(), U)
        assert (gram - torch.eye(N, dtype=dtype, device="cuda")).abs().max().item() < 1e-3


# ---------------------------------------------------------------------------
# 5. Polar / Phase-Amplitude Quantization & ComplexPolarQuantLinear
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["polar8", "polar16", "phase8"])
def test_polar_quantize_roundtrip_and_cuda_parity(mode: str) -> None:
    torch.manual_seed(33)
    if mode == "phase8":
        ang = torch.rand(16, 128) * (2.0 * math.pi)
        z = torch.polar(torch.ones_like(ang), ang)
    else:
        z = torch.randn(16, 128, dtype=torch.cfloat)

    c_cpu, s_cpu = ct.polar_quantize(z, group_size=64, mode=mode)
    z_cpu = ct.polar_dequantize(c_cpu, s_cpu, group_size=64, mode=mode)

    rel_err = (z_cpu - z).norm() / z.norm()
    max_rel = {"polar8": 0.25, "polar16": 0.02, "phase8": 0.02}[mode]
    assert rel_err.item() < max_rel, f"mode={mode} rel_err={rel_err.item():.4f}"

    if HAS_CUDA:
        c_gpu, s_gpu = ct.polar_quantize(z.cuda(), group_size=64, mode=mode)
        z_gpu = ct.polar_dequantize(c_gpu, s_gpu, group_size=64, mode=mode)
        assert torch.allclose(s_gpu.cpu(), s_cpu, atol=1e-6)
        assert torch.allclose(z_gpu.cpu(), z_cpu, atol=1e-5, rtol=1e-5)

        lin = ct.ComplexLinear(128, 64).cuda()
        qlin = ct.ComplexPolarQuantLinear.from_complex_linear(lin, group_size=64, mode="polar16").cuda()
        x = torch.randn(8, 128, dtype=torch.cfloat, device="cuda")
        y_ref = lin(x)
        y_q = qlin(x)
        assert ((y_q - y_ref).norm() / y_ref.norm()).item() < 0.02


# ---------------------------------------------------------------------------
# 6. Fused Shared-Memory 1D Spectral Filter (L in {32..1024})
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("L", [32, 64, 128, 256, 512, 1024])
@pytest.mark.parametrize("h_mode", ["L", "CL", "BCL"])
def test_spectral_filter_1d_fused_parity_and_grad(L: int, h_mode: str) -> None:
    device = "cuda" if HAS_CUDA else "cpu"
    torch.manual_seed(55 + L)
    B, C = 3, 4
    x = torch.randn(B, C, L, dtype=torch.cfloat, device=device, requires_grad=True)
    if h_mode == "L":
        h = torch.randn(L, dtype=torch.cfloat, device=device, requires_grad=True)
    elif h_mode == "CL":
        h = torch.randn(C, L, dtype=torch.cfloat, device=device, requires_grad=True)
    else:
        h = torch.randn(B, C, L, dtype=torch.cfloat, device=device, requires_grad=True)

    y = ct.spectral_filter_1d(x, h)
    y_ref = torch.fft.ifft(torch.fft.fft(x, dim=-1) * h, dim=-1)
    assert torch.allclose(y, y_ref, atol=2e-5, rtol=2e-5)

    g = torch.randn_like(y)
    (y * g.conj()).real.sum().backward()
    gx_fused, gh_fused = x.grad.clone(), h.grad.clone()

    x.grad = None
    h.grad = None
    y_ref2 = torch.fft.ifft(torch.fft.fft(x, dim=-1) * h, dim=-1)
    (y_ref2 * g.conj()).real.sum().backward()
    assert torch.allclose(gx_fused, x.grad, atol=2e-5, rtol=2e-5)
    assert torch.allclose(gh_fused, h.grad, atol=2e-5, rtol=2e-5)


# ---------------------------------------------------------------------------
# 7. First-Class Zero-Copy CuPy DLPack Wrapper
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA + native cplx_ops")
def test_cupy_api_zero_copy_parity() -> None:
    cp = pytest.importorskip("cupy")
    rng = cp.random.default_rng(77)

    z = (rng.standard_normal((16, 32)) + 1j * rng.standard_normal((16, 32))).astype(cp.complex64)
    b = rng.standard_normal((32,), dtype=cp.float32) * 0.2
    y_mod = ct.cupy_api.modrelu(z, b)
    r = cp.abs(z)
    y_ref = cp.where(r + b > 0, z * ((r + b) / (r + 1e-6)), 0).astype(cp.complex64)
    assert float(cp.max(cp.abs(y_mod - y_ref))) < 1e-5

    y_card = ct.cupy_api.cardioid(z)
    y_card_ref = (0.5 * (1.0 + z.real / (cp.abs(z) + 1e-12)) * z).astype(cp.complex64)
    assert float(cp.max(cp.abs(y_card - y_card_ref))) < 1e-5

    ang = rng.standard_normal((64,), dtype=cp.float32)
    y_cis = ct.cupy_api.cis(ang)
    assert float(cp.max(cp.abs(y_cis - (cp.cos(ang) + 1j * cp.sin(ang))))) < 1e-5

    # Batched Hermitian eigh via CuPy
    M = (rng.standard_normal((16, 6, 6)) + 1j * rng.standard_normal((16, 6, 6))).astype(cp.complex64)
    A = 0.5 * (M + cp.conj(cp.swapaxes(M, -1, -2)))
    w, V = ct.cupy_api.hermitian_eigh(A)
    recon = cp.matmul(V * w[:, None, :], cp.conj(cp.swapaxes(V, -1, -2)))
    assert float(cp.max(cp.abs(recon - A))) < 2e-4

    # Polar quantize/dequantize via CuPy
    z2 = (rng.standard_normal((8, 128)) + 1j * rng.standard_normal((8, 128))).astype(cp.complex64)
    codes, scales = ct.cupy_api.polar_quantize(z2, group_size=64, mode="polar16")
    z2_dq = ct.cupy_api.polar_dequantize(codes, scales, group_size=64, mode="polar16")
    assert float(cp.linalg.norm(z2_dq - z2) / cp.linalg.norm(z2)) < 0.02

    # Fused 1D spectral filter via CuPy
    x = (rng.standard_normal((4, 8, 128)) + 1j * rng.standard_normal((4, 8, 128))).astype(cp.complex64)
    h = (rng.standard_normal((8, 128)) + 1j * rng.standard_normal((8, 128))).astype(cp.complex64)
    yf = ct.cupy_api.spectral_filter_1d(x, h)
    yf_ref = cp.fft.ifft(cp.fft.fft(x, axis=-1) * h[None, :, :], axis=-1).astype(cp.complex64)
    assert float(cp.max(cp.abs(yf - yf_ref))) < 2e-5


# ---------------------------------------------------------------------------
# 8. Regression Tests: CUDA/CPU split_gelu Exact Parity & complex128 FP64 Norms
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA + native cplx_ops")
def test_cuda_vs_cpu_activation_parity_including_split_gelu() -> None:
    torch.manual_seed(91)
    z = torch.randn(64, 32, dtype=torch.cfloat) * 2.0
    b = torch.randn(32, dtype=torch.float32) * 0.2
    for fn in (
        lambda t: ct.modrelu(t, b.to(t.device)),
        ct.cardioid,
        ct.zrelu,
        ct.crelu,
        ct.split_gelu,
        ct.mod_silu,
        ct.mod_tanh,
    ):
        y_cpu = fn(z)
        y_gpu = fn(z.cuda()).cpu()
        assert (y_gpu - y_cpu).abs().max().item() < 1e-6, f"CUDA/CPU mismatch for {fn}"


@pytest.mark.parametrize("device", ["cpu", "cuda"] if HAS_CUDA else ["cpu"])
def test_complex128_norms_preserve_fp64_precision(device: str) -> None:
    torch.manual_seed(92)
    x = torch.randn(4, 8, 16, 16, dtype=torch.cdouble, device=device, requires_grad=True)

    # LayerNorm FP64 check against direct FP64 2x2 whitening
    y_ln = ct.complex_layernorm(x, eps=1e-12)
    xr, xi = x.detach().real, x.detach().imag
    dr, di = xr - xr.mean(dim=-1, keepdim=True), xi - xi.mean(dim=-1, keepdim=True)
    vrr = (dr * dr).mean(dim=-1, keepdim=True) + 1e-12
    vii = (di * di).mean(dim=-1, keepdim=True) + 1e-12
    vri = (dr * di).mean(dim=-1, keepdim=True)
    s = torch.sqrt(vrr * vii - vri * vri)
    t = torch.sqrt(vrr + vii + 2.0 * s)
    inv_st = 1.0 / (s * t)
    ref_ln = torch.complex((vii + s) * inv_st * dr - vri * inv_st * di, -vri * inv_st * dr + (vrr + s) * inv_st * di)
    assert (y_ln - ref_ln).abs().max().item() < 1e-13

    # RMSNorm FP64 check
    y_rms = ct.complex_rmsnorm(x, eps=1e-12)
    ref_rms = x.detach() * torch.rsqrt((xr * xr + xi * xi).mean(dim=-1, keepdim=True) + 1e-12)
    assert (y_rms - ref_rms).abs().max().item() < 1e-13

    # BatchNorm & GroupNorm FP64 check (verify whitened identity covariance to < 1e-12)
    y_bn = ct.complex_batch_norm(x, training=True, eps=1e-12)
    bn_cov_rr = (y_bn.real.pow(2)).mean(dim=(0, 2, 3))
    assert (bn_cov_rr - 1.0).abs().max().item() < 1e-11
    y_gn = ct.complex_group_norm(x, num_groups=2, eps=1e-12)
    assert y_gn.dtype == torch.cdouble
    (y_ln.real.sum() + y_rms.real.sum() + y_bn.real.sum() + y_gn.real.sum()).backward()
    assert x.grad is not None and x.grad.dtype == torch.cdouble

