"""Example 01: 2D and 3D Non-Cartesian MRI Reconstruction via Conjugate Gradient.

Demonstrates differentiable 2D and 3D Kaiser-Bessel NUFFT (`KbNufft2d`, `KbNufft2dAdjoint`,
`KbNufft3d`, `KbNufft3dAdjoint`) solving the normal equations `(A^H A + lambda I) x = A^H y`
on a synthetic complex phantom with golden-angle radial k-space trajectories.
"""

from __future__ import annotations

import math
import time

import torch

import cplx_torch as ct


def _make_2d_phantom(h: int, w: int, device: torch.device) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device),
        torch.linspace(-1.0, 1.0, w, device=device),
        indexing="ij",
    )
    outer = ((xx / 0.72) ** 2 + (yy / 0.85) ** 2) <= 1.0
    inner1 = (((xx + 0.22) / 0.22) ** 2 + ((yy - 0.10) / 0.30) ** 2) <= 1.0
    inner2 = (((xx - 0.20) / 0.18) ** 2 + ((yy + 0.15) / 0.24) ** 2) <= 1.0
    mag = outer.float() * 0.8 + inner1.float() * 0.45 - inner2.float() * 0.35
    phase = 0.6 * xx - 0.4 * yy + 0.25 * (xx * xx - yy * yy)
    return torch.polar(mag.clamp_min(0.0), phase).to(torch.cfloat)


def _radial_traj_2d(num_spokes: int, samples_per_spoke: int, device: torch.device) -> torch.Tensor:
    golden = math.pi * (3.0 - math.sqrt(5.0))
    angles = torch.arange(num_spokes, device=device, dtype=torch.float32) * golden
    r = torch.linspace(-math.pi, math.pi, samples_per_spoke, device=device, dtype=torch.float32)
    ky = torch.sin(angles)[:, None] * r[None, :]
    kx = torch.cos(angles)[:, None] * r[None, :]
    return torch.stack((ky.reshape(-1), kx.reshape(-1)), dim=-1)


def _cg_solve(apply_a, b: torch.Tensor, iters: int = 12) -> torch.Tensor:
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs_old = (r.conj() * r).real.sum()
    for _ in range(iters):
        ap = apply_a(p)
        denom = (p.conj() * ap).real.sum().clamp_min(1e-12)
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = (r.conj() * r).real.sum()
        if rs_new.item() < 1e-12:
            break
        p = r + (rs_new / rs_old.clamp_min(1e-12)) * p
        rs_old = rs_new
    return x


def _psnr_db(recon: torch.Tensor, target: torch.Tensor) -> float:
    mse = (recon - target).abs().pow(2).mean().item()
    peak = target.abs().max().item()
    return 10.0 * math.log10((peak * peak) / max(mse, 1e-12))


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() and ct.is_native_available() else "cpu")
    torch.manual_seed(0)
    print(f"Device: {device}")

    # --- 2D Radial MRI Reconstruction ---
    H, W = 128, 128
    gt2d = _make_2d_phantom(H, W, device).unsqueeze(0)  # [1, H, W]
    traj2d = _radial_traj_2d(num_spokes=140, samples_per_spoke=128, device=device)
    fwd2d = ct.KbNufft2d((H, W), width_j=4).to(device)
    adj2d = ct.KbNufft2dAdjoint((H, W), width_j=4).to(device)

    t0 = time.perf_counter()
    kdata2d = fwd2d(gt2d, traj2d)
    kdata2d = kdata2d + 0.005 * (torch.randn_like(kdata2d))
    rhs2d = adj2d(kdata2d, traj2d)
    recon2d = _cg_solve(lambda x: adj2d(fwd2d(x, traj2d), traj2d) + 1e-4 * x, rhs2d, iters=15)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt2d = (time.perf_counter() - t0) * 1000.0
    rel2d = ((recon2d - gt2d).norm() / gt2d.norm()).item()
    print(
        f"[2D MRI {H}x{W}, M={traj2d.shape[0]}] "
        f"rel_L2={rel2d:.4f} | PSNR={_psnr_db(recon2d, gt2d):.2f} dB | time={dt2d:.1f} ms"
    )

    # --- 3D Stack-of-Stars MRI Reconstruction ---
    D, H3, W3 = 24, 32, 32
    zz, yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, D, device=device),
        torch.linspace(-1.0, 1.0, H3, device=device),
        torch.linspace(-1.0, 1.0, W3, device=device),
        indexing="ij",
    )
    ellip = ((xx / 0.7) ** 2 + (yy / 0.75) ** 2 + (zz / 0.65) ** 2) <= 1.0
    core = ((xx / 0.25) ** 2 + (yy / 0.25) ** 2 + (zz / 0.25) ** 2) <= 1.0
    gt3d = torch.polar((ellip.float() * 0.75 + core.float() * 0.35), 0.5 * zz - 0.3 * xx).to(torch.cfloat).unsqueeze(0)

    # Stack-of-stars 3D trajectory (kz planes x 2D radial spokes)
    kz_vals = torch.linspace(-math.pi, math.pi, D, device=device)
    spokes2d = _radial_traj_2d(num_spokes=40, samples_per_spoke=32, device=device)
    traj3d = torch.cat(
        [torch.cat((torch.full((spokes2d.shape[0], 1), float(kz), device=device), spokes2d), dim=-1) for kz in kz_vals],
        dim=0,
    )
    fwd3d = ct.KbNufft3d((D, H3, W3), width_j=4).to(device)
    adj3d = ct.KbNufft3dAdjoint((D, H3, W3), width_j=4).to(device)

    t0 = time.perf_counter()
    kdata3d = fwd3d(gt3d, traj3d)
    rhs3d = adj3d(kdata3d, traj3d)
    recon3d = _cg_solve(lambda x: adj3d(fwd3d(x, traj3d), traj3d) + 1e-4 * x, rhs3d, iters=12)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt3d = (time.perf_counter() - t0) * 1000.0
    rel3d = ((recon3d - gt3d).norm() / gt3d.norm()).item()
    print(
        f"[3D MRI {D}x{H3}x{W3}, M={traj3d.shape[0]}] "
        f"rel_L2={rel3d:.4f} | PSNR={_psnr_db(recon3d, gt3d):.2f} dB | time={dt3d:.1f} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
