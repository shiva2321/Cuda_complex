"""v0.4.0 unit and numerical verification tests.

Independently verifies:
  1. Ozaki Scheme II CRT INT8 Tensor Core FP64 GEMM (`ozaki_fp64_matmul` & `ComplexLinear(precision="ozaki_fp64")`)
     forward & backward against native FP64 `torch.matmul` / `F.linear` (< 1e-13 rel_l2).
  2. Exponential-of-Semicircle (ES) bin-sorted shared-memory 2D & 3D NUFFT (`EsNufft2d`, `EsNufft2dAdjoint`,
     `EsNufft3d`, `EsNufft3dAdjoint`, `NufftPlan2d`, `NufftPlan3d`) against exact DFT oracle, adjoint inner-product
     identity <Ax, y> == <x, A^H y>, autograd backward, and CPU fallback parity.
  3. Brent-Luk parallel warp Jacobi batched `hermitian_eigh` for N in {2, 3, 4, 5, 6, 7, 8} (cfloat & cdouble)
     against `torch.linalg.eigh`, unitarity V^H V = I, and reconstruction V diag(w) V^H = A.
  4. Single-pass multi-block decoupled look-back `complex_diag_scan` for long sequences (T in {1024, 2048, 4096})
     in both [B, T, D] and [B, D, T] layouts (forward & backward) against exact sequential recurrence.
"""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn.functional as F

import cplx_torch as ct

HAS_CUDA = torch.cuda.is_available() and ct.is_native_available()


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA native cplx_ops required")
@pytest.mark.parametrize("shape", [(64, 128, 64), (100, 133, 77), (256, 256, 256)])
def test_ozaki_fp64_matmul_accuracy(shape: tuple[int, int, int]) -> None:
    torch.manual_seed(2026)
    M, K, N = shape
    A = torch.randn(M, K, dtype=torch.float64, device="cuda") * 3.7
    B = torch.randn(K, N, dtype=torch.float64, device="cuda") * 2.1
    ref = torch.matmul(A, B)
    out = ct.ozaki_fp64_matmul(A, B)
    rel_l2 = ((out - ref).norm() / ref.norm()).item()
    assert rel_l2 < 1e-13, f"Ozaki-II CRT FP64 rel_l2={rel_l2:.3e} for {shape}"


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA native cplx_ops required")
def test_ozaki_fp64_complex_linear_fwd_bwd() -> None:
    torch.manual_seed(7)
    x = torch.randn(64, 96, dtype=torch.complex128, device="cuda", requires_grad=True)
    w = torch.randn(80, 96, dtype=torch.complex128, device="cuda", requires_grad=True)
    b = torch.randn(80, dtype=torch.complex128, device="cuda", requires_grad=True)

    y_oz = ct.complex_linear(x, w, b, precision="ozaki_fp64")
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    y_ref = F.linear(x_ref, w_ref, b_ref)

    rel_y = ((y_oz - y_ref).norm() / y_ref.norm()).item()
    assert rel_y < 1e-13, f"complex_linear ozaki_fp64 fwd rel_l2={rel_y:.3e}"

    go = torch.randn_like(y_ref)
    y_oz.backward(go)
    y_ref.backward(go)
    assert ((x.grad - x_ref.grad).norm() / x_ref.grad.norm()).item() < 1e-13
    assert ((w.grad - w_ref.grad).norm() / w_ref.grad.norm()).item() < 1e-13
    assert ((b.grad - b_ref.grad).norm() / b_ref.grad.norm()).item() < 1e-13


def test_ozaki_fp64_cpu_fallback() -> None:
    torch.manual_seed(1)
    x = torch.randn(16, 24, dtype=torch.complex128)
    w = torch.randn(20, 24, dtype=torch.complex128)
    y = ct.complex_linear(x, w, precision="ozaki_fp64")
    ref = F.linear(x, w)
    assert ((y - ref).norm() / ref.norm()).item() < 1e-14


@pytest.mark.parametrize("width_j,tol", [(4, 1.5e-3), (6, 2.5e-5)])
def test_es_nufft2d_vs_exact_dft_and_adjoint(width_j: int, tol: float) -> None:
    device = "cuda" if HAS_CUDA else "cpu"
    torch.manual_seed(42)
    H, W = 32, 32
    M = 256
    img = torch.randn(2, H, W, dtype=torch.cfloat, device=device, requires_grad=True)
    ktraj = (torch.rand(M, 2, device=device) * 2.0 - 1.0) * math.pi

    fwd = ct.EsNufft2d((H, W), width_j=width_j).to(device)
    adj = ct.EsNufft2dAdjoint((H, W), width_j=width_j).to(device)
    plan = fwd.make_plan(ktraj)

    k_es = fwd(img, plan)

    # Exact 2D Type-2 DFT reference (centered coordinates matching fftshift/ifftshift ortho norm)
    gy = torch.arange(H, device=device, dtype=torch.float64) - (H // 2)
    gx = torch.arange(W, device=device, dtype=torch.float64) - (W // 2)
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    phase = -(ktraj[:, 0].double()[:, None, None] * yy[None] + ktraj[:, 1].double()[:, None, None] * xx[None])
    dft_mat = torch.exp(1j * phase) / math.sqrt(float(2 * H * 2 * W))
    k_ref = torch.einsum("mhw,bhw->bm", dft_mat, img.detach().to(torch.cdouble)).to(torch.cfloat)

    rel_l2 = ((k_es - k_ref).norm() / k_ref.norm()).item()
    assert rel_l2 < tol, f"EsNufft2d J={width_j} rel_l2={rel_l2:.3e} >= {tol}"

    # Adjoint dot-product test: <Ax, y> == <x, A^H y>
    y = torch.randn_like(k_es)
    ah_y = adj(y, plan)
    lhs = (k_es * y.conj()).sum()
    rhs = (img * ah_y.conj()).sum()
    assert abs(lhs.item() - rhs.item()) / (abs(lhs.item()) + 1e-8) < 1e-5

    # Autograd backward matches adjoint
    k_es.backward(y)
    assert ((img.grad - ah_y).norm() / ah_y.norm()).item() < 1e-5

    # CUDA vs CPU parity
    if HAS_CUDA:
        k_cpu = ct.EsNufft2d((H, W), width_j=width_j)(img.detach().cpu(), ktraj.cpu())
        assert ((k_es.detach().cpu() - k_cpu).norm() / k_cpu.norm()).item() < 1e-5


@pytest.mark.parametrize("width_j,tol", [(4, 2.5e-3), (6, 4e-5)])
def test_es_nufft3d_vs_exact_dft_and_adjoint(width_j: int, tol: float) -> None:
    device = "cuda" if HAS_CUDA else "cpu"
    torch.manual_seed(99)
    D, H, W = 12, 12, 12
    M = 128
    vol = torch.randn(2, D, H, W, dtype=torch.cfloat, device=device, requires_grad=True)
    ktraj = (torch.rand(M, 3, device=device) * 2.0 - 1.0) * math.pi

    fwd = ct.EsNufft3d((D, H, W), width_j=width_j).to(device)
    adj = ct.EsNufft3dAdjoint((D, H, W), width_j=width_j).to(device)
    plan = fwd.make_plan(ktraj)

    k_es = fwd(vol, plan)

    gz = torch.arange(D, device=device, dtype=torch.float64) - (D // 2)
    gy = torch.arange(H, device=device, dtype=torch.float64) - (H // 2)
    gx = torch.arange(W, device=device, dtype=torch.float64) - (W // 2)
    zz, yy, xx = torch.meshgrid(gz, gy, gx, indexing="ij")
    phase = -(
        ktraj[:, 0].double()[:, None, None, None] * zz[None]
        + ktraj[:, 1].double()[:, None, None, None] * yy[None]
        + ktraj[:, 2].double()[:, None, None, None] * xx[None]
    )
    dft_mat = torch.exp(1j * phase) / math.sqrt(float(2 * D * 2 * H * 2 * W))
    k_ref = torch.einsum("mdhw,bdhw->bm", dft_mat, vol.detach().to(torch.cdouble)).to(torch.cfloat)

    rel_l2 = ((k_es - k_ref).norm() / k_ref.norm()).item()
    assert rel_l2 < tol, f"EsNufft3d J={width_j} rel_l2={rel_l2:.3e} >= {tol}"

    y = torch.randn_like(k_es)
    ah_y = adj(y, plan)
    lhs = (k_es * y.conj()).sum()
    rhs = (vol * ah_y.conj()).sum()
    assert abs(lhs.item() - rhs.item()) / (abs(lhs.item()) + 1e-8) < 1e-5
    k_es.backward(y)
    assert ((vol.grad - ah_y).norm() / ah_y.norm()).item() < 1e-5


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA native cplx_ops required")
@pytest.mark.parametrize("N", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("dtype", [torch.cfloat, torch.cdouble])
def test_hermitian_eigh_brent_luk_parallel(N: int, dtype: torch.dtype) -> None:
    torch.manual_seed(123 + N)
    B = 64
    X = torch.randn(B, N, N, dtype=dtype, device="cuda")
    A = 0.5 * (X + X.transpose(-2, -1).conj())
    w_ref, _ = torch.linalg.eigh(A)
    w, V = ct.hermitian_eigh(A, backend="warp")

    tol = 1e-11 if dtype == torch.cdouble else 2e-5
    assert (w - w_ref).abs().max().item() < tol
    eye = torch.eye(N, dtype=dtype, device="cuda").expand(B, N, N)
    vh_v = torch.matmul(V.transpose(-2, -1).conj(), V)
    assert (vh_v - eye).abs().max().item() < tol
    recon = torch.matmul(V * w.to(dtype).unsqueeze(-2), V.transpose(-2, -1).conj())
    assert (recon - A).abs().max().item() < tol


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA native cplx_ops required")
@pytest.mark.parametrize("T", [1024, 2048, 4096])
@pytest.mark.parametrize("t_inner", [False, True])
def test_diag_scan_decoupled_lookback_fwd_bwd(T: int, t_inner: bool) -> None:
    torch.manual_seed(55 + T)
    B, D = 2, 16
    shape = (B, D, T) if t_inner else (B, T, D)
    # Contractive complex poles |a_t| <= 0.98 for numerical stability over 4096 steps
    mag = torch.empty(shape, device="cuda").uniform_(0.5, 0.98)
    ang = torch.empty(shape, device="cuda").uniform_(-math.pi, math.pi)
    a = torch.polar(mag, ang).to(torch.cfloat).requires_grad_(True)
    u = (torch.randn(shape, dtype=torch.cfloat, device="cuda") * 0.25).requires_grad_(True)
    h0 = (torch.randn(B, D, dtype=torch.cfloat, device="cuda") * 0.25).requires_grad_(True)

    # Exact sequential reference on GPU in float64
    a64 = a.detach().to(torch.cdouble).requires_grad_(True)
    u64 = u.detach().to(torch.cdouble).requires_grad_(True)
    h0_64 = h0.detach().to(torch.cdouble).requires_grad_(True)
    a_seq = a64.transpose(1, 2) if t_inner else a64
    u_seq = u64.transpose(1, 2) if t_inner else u64
    hs = []
    cur = h0_64
    for t in range(T):
        cur = a_seq[:, t, :] * cur + u_seq[:, t, :]
        hs.append(cur)
    h_ref = torch.stack(hs, dim=1)
    if t_inner:
        h_ref = h_ref.transpose(1, 2)

    h_out = ct.complex_diag_scan(a, u, h0=h0, t_inner=t_inner)
    rel_h = ((h_out.to(torch.cdouble) - h_ref).norm() / h_ref.norm()).item()
    assert rel_h < 2e-5, f"decoupled diag_scan T={T} t_inner={t_inner} fwd rel_l2={rel_h:.3e}"

    gh = torch.randn_like(h_out)
    h_out.backward(gh)
    h_ref.backward(gh.to(torch.cdouble))
    assert ((a.grad.to(torch.cdouble) - a64.grad).norm() / a64.grad.norm()).item() < 5e-5
    assert ((u.grad.to(torch.cdouble) - u64.grad).norm() / u64.grad.norm()).item() < 5e-5
    assert ((h0.grad.to(torch.cdouble) - h0_64.grad).norm() / h0_64.grad.norm()).item() < 5e-5
