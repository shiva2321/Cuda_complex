"""Differentiable GPU 2D Non-Uniform FFT (Kaiser-Bessel NUFFT) & MRI SENSE reconstruction."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from . import _cpu_fallback as _cpu
from ._loader import load_native
from .device import use_cuda_native
from .functional import _cap, _current_stream_info, _ensure_complex_contiguous


def default_kb_beta(width_j: int = 4, oversamp: float = 2.0) -> float:
    return math.pi * math.sqrt((width_j * width_j / (oversamp * oversamp)) * (oversamp - 0.5) ** 2 - 0.8)


def kb_apodization_2d(
    im_size: tuple[int, int],
    grid_size: tuple[int, int],
    width_j: int = 4,
    beta: float | None = None,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Compute separable 2D Kaiser-Bessel deconvolution window matching `I_0(beta * sqrt(1-(2t/J)^2)) / I_0(beta)`."""
    if beta is None:
        beta = default_kb_beta(width_j)
    hy, wx = im_size
    gy, gx = grid_size
    i0_beta = float(torch.special.i0(torch.tensor(float(beta), dtype=torch.float64)).item())
    scale_1d = float(width_j) / i0_beta

    def _win_1d(n: int, g: int) -> torch.Tensor:
        u = (torch.arange(n, device=device, dtype=torch.float32) - (n // 2)) / float(g)
        arg = (math.pi * width_j * u) ** 2 - beta * beta
        val = torch.where(
            arg >= 0.0,
            torch.sin(torch.sqrt(arg.clamp_min(0.0))) / torch.sqrt(arg.clamp_min(1e-12)),
            torch.sinh(torch.sqrt((-arg).clamp_min(0.0))) / torch.sqrt((-arg).clamp_min(1e-12)),
        )
        # arg == 0 limit is 1.0, scaled by continuous FT amplitude J / I_0(beta)
        base = torch.where(arg.abs() < 1e-7, torch.ones_like(val), val)
        return (base * scale_1d).clamp_min(1e-12)

    wy = _win_1d(hy, gy)
    wx_t = _win_1d(wx, gx)
    return (wy[:, None] * wx_t[None, :])


class _Nufft2dInterpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, grid: torch.Tensor, traj_yx: torch.Tensor, width_j: int, beta: float) -> torch.Tensor:
        gc = _ensure_complex_contiguous(grid, "grid")
        tc = traj_yx.to(torch.float32).contiguous()
        B, Hg, Wg = gc.shape[-3], gc.shape[-2], gc.shape[-1]
        g3 = gc.reshape(-1, Hg, Wg)
        B_tot = g3.shape[0]
        M = tc.shape[0]
        out = torch.empty((B_tot, M), dtype=gc.dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().nufft2d_interp(_cap(g3, ds), _cap(tc, ds), _cap(out, ds), int(width_j), float(beta), sp)
        ctx.save_for_backward(tc)
        ctx.grid_shape = gc.shape
        ctx.g3_shape = (B_tot, Hg, Wg)
        ctx.width_j = int(width_j)
        ctx.beta = float(beta)
        return out.reshape(*gc.shape[:-2], M)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        (tc,) = ctx.saved_tensors
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        B_tot, Hg, Wg = ctx.g3_shape
        g2 = gc.reshape(B_tot, -1)
        out_grid = torch.empty(ctx.g3_shape, dtype=gc.dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().nufft2d_spread(_cap(g2, ds), _cap(tc, ds), _cap(out_grid, ds), ctx.width_j, ctx.beta, sp)
        return out_grid.reshape(ctx.grid_shape), None, None, None


class _Nufft2dSpreadFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, vals: torch.Tensor, traj_yx: torch.Tensor, grid_size: tuple[int, int], width_j: int, beta: float
    ) -> torch.Tensor:
        vc = _ensure_complex_contiguous(vals, "vals")
        tc = traj_yx.to(torch.float32).contiguous()
        Hg, Wg = int(grid_size[0]), int(grid_size[1])
        M = tc.shape[0]
        v2 = vc.reshape(-1, M)
        B_tot = v2.shape[0]
        out_grid = torch.empty((B_tot, Hg, Wg), dtype=vc.dtype, device=vc.device)
        sp, ds = _current_stream_info(vc.device)
        load_native().nufft2d_spread(_cap(v2, ds), _cap(tc, ds), _cap(out_grid, ds), int(width_j), float(beta), sp)
        ctx.save_for_backward(tc)
        ctx.vals_shape = vc.shape
        ctx.width_j = int(width_j)
        ctx.beta = float(beta)
        return out_grid.reshape(*vc.shape[:-1], Hg, Wg)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        (tc,) = ctx.saved_tensors
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        Hg, Wg = gc.shape[-2], gc.shape[-1]
        g3 = gc.reshape(-1, Hg, Wg)
        M = tc.shape[0]
        out_vals = torch.empty((g3.shape[0], M), dtype=gc.dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().nufft2d_interp(_cap(g3, ds), _cap(tc, ds), _cap(out_vals, ds), ctx.width_j, ctx.beta, sp)
        return out_vals.reshape(ctx.vals_shape), None, None, None, None


def kb_nufft_2d_interp(grid: torch.Tensor, traj_yx: torch.Tensor, width_j: int = 4, beta: float | None = None) -> torch.Tensor:
    """Interpolate uniform oversampled k-space grid onto arbitrary 2D points (y, x) in [0, Hg) x [0, Wg)."""
    b = default_kb_beta(width_j) if beta is None else float(beta)
    if not use_cuda_native(grid):
        return _cpu.nufft2d_interp(grid, traj_yx, int(width_j), b)
    return _Nufft2dInterpFn.apply(grid, traj_yx, int(width_j), b)


def kb_nufft_2d_spread(
    vals: torch.Tensor, traj_yx: torch.Tensor, grid_size: tuple[int, int], width_j: int = 4, beta: float | None = None
) -> torch.Tensor:
    """Spread non-Cartesian k-space values onto a uniform 2D grid via Kaiser-Bessel kernel."""
    b = default_kb_beta(width_j) if beta is None else float(beta)
    if not use_cuda_native(vals):
        return _cpu.nufft2d_spread(vals, traj_yx, grid_size, int(width_j), b)
    return _Nufft2dSpreadFn.apply(vals, traj_yx, grid_size, int(width_j), b)


class KbNufft2d(nn.Module):
    """Differentiable 2D Forward Non-Uniform FFT (Image -> Non-Cartesian k-space)."""

    def __init__(self, im_size: tuple[int, int], grid_size: tuple[int, int] | None = None, width_j: int = 4) -> None:
        super().__init__()
        self.im_size = (int(im_size[0]), int(im_size[1]))
        self.grid_size = (2 * self.im_size[0], 2 * self.im_size[1]) if grid_size is None else (int(grid_size[0]), int(grid_size[1]))
        self.width_j = int(width_j)
        oversamp = self.grid_size[0] / max(self.im_size[0], 1)
        self.beta = default_kb_beta(self.width_j, oversamp)
        apo = 1.0 / kb_apodization_2d(self.im_size, self.grid_size, self.width_j, self.beta, device="cpu")
        self.register_buffer("deapo", apo)

    def forward(self, image: torch.Tensor, ktraj_rad: torch.Tensor) -> torch.Tensor:
        """image: [..., H, W], ktraj_rad: [2, M] or [M, 2] in [-pi, pi]."""
        hy, wx = self.im_size
        gy, gx = self.grid_size
        x = image * self.deapo.to(device=image.device, dtype=torch.float32)
        pad = torch.zeros((*x.shape[:-2], gy, gx), dtype=x.dtype, device=x.device)
        y0, x0 = (gy - hy) // 2, (gx - wx) // 2
        pad[..., y0 : y0 + hy, x0 : x0 + wx] = x
        kgrid = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(pad, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))
        traj = ktraj_rad.t() if (ktraj_rad.ndim == 2 and ktraj_rad.shape[0] == 2 and ktraj_rad.shape[1] != 2) else ktraj_rad
        traj_grid = torch.empty_like(traj, dtype=torch.float32)
        traj_grid[:, 0] = (traj[:, 0] / (2.0 * math.pi) + 0.5) * gy
        traj_grid[:, 1] = (traj[:, 1] / (2.0 * math.pi) + 0.5) * gx
        return kb_nufft_2d_interp(kgrid, traj_grid, self.width_j, self.beta)


class KbNufft2dAdjoint(nn.Module):
    """Differentiable 2D Adjoint NUFFT (Non-Cartesian k-space -> Complex MRI Image)."""

    def __init__(self, im_size: tuple[int, int], grid_size: tuple[int, int] | None = None, width_j: int = 4) -> None:
        super().__init__()
        self.im_size = (int(im_size[0]), int(im_size[1]))
        self.grid_size = (2 * self.im_size[0], 2 * self.im_size[1]) if grid_size is None else (int(grid_size[0]), int(grid_size[1]))
        self.width_j = int(width_j)
        oversamp = self.grid_size[0] / max(self.im_size[0], 1)
        self.beta = default_kb_beta(self.width_j, oversamp)
        apo = 1.0 / kb_apodization_2d(self.im_size, self.grid_size, self.width_j, self.beta, device="cpu")
        self.register_buffer("deapo", apo)

    def forward(self, kvals: torch.Tensor, ktraj_rad: torch.Tensor) -> torch.Tensor:
        hy, wx = self.im_size
        gy, gx = self.grid_size
        traj = ktraj_rad.t() if (ktraj_rad.ndim == 2 and ktraj_rad.shape[0] == 2 and ktraj_rad.shape[1] != 2) else ktraj_rad
        traj_grid = torch.empty_like(traj, dtype=torch.float32)
        traj_grid[:, 0] = (traj[:, 0] / (2.0 * math.pi) + 0.5) * gy
        traj_grid[:, 1] = (traj[:, 1] / (2.0 * math.pi) + 0.5) * gx
        kgrid = kb_nufft_2d_spread(kvals, traj_grid, self.grid_size, self.width_j, self.beta)
        img_pad = torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(kgrid, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))
        y0, x0 = (gy - hy) // 2, (gx - wx) // 2
        return img_pad[..., y0 : y0 + hy, x0 : x0 + wx] * self.deapo.to(device=kvals.device, dtype=torch.float32)


def sense_combine(coil_imgs: torch.Tensor, sens_maps: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """SENSE multi-coil MRI combination across channel dim -3."""
    denom = (sens_maps.real.pow(2) + sens_maps.imag.pow(2)).sum(dim=-3) + eps
    return (coil_imgs * sens_maps.conj()).sum(dim=-3) / denom


def kb_apodization_3d(
    im_size: tuple[int, int, int],
    grid_size: tuple[int, int, int],
    width_j: int = 4,
    beta: float | None = None,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Compute separable 3D Kaiser-Bessel deconvolution window matching `I_0(beta * sqrt(1-(2t/J)^2)) / I_0(beta)`."""
    if beta is None:
        beta = default_kb_beta(width_j)
    dz, hy, wx = im_size
    gz, gy, gx = grid_size
    i0_beta = float(torch.special.i0(torch.tensor(float(beta), dtype=torch.float64)).item())
    scale_1d = float(width_j) / i0_beta

    def _win_1d(n: int, g: int) -> torch.Tensor:
        u = (torch.arange(n, device=device, dtype=torch.float32) - (n // 2)) / float(g)
        arg = (math.pi * width_j * u) ** 2 - beta * beta
        val = torch.where(
            arg >= 0.0,
            torch.sin(torch.sqrt(arg.clamp_min(0.0))) / torch.sqrt(arg.clamp_min(1e-12)),
            torch.sinh(torch.sqrt((-arg).clamp_min(0.0))) / torch.sqrt((-arg).clamp_min(1e-12)),
        )
        base = torch.where(arg.abs() < 1e-7, torch.ones_like(val), val)
        return (base * scale_1d).clamp_min(1e-12)

    wz = _win_1d(dz, gz)
    wy = _win_1d(hy, gy)
    wx_t = _win_1d(wx, gx)
    return wz[:, None, None] * wy[None, :, None] * wx_t[None, None, :]


class _Nufft3dInterpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, grid: torch.Tensor, traj_zyx: torch.Tensor, width_j: int, beta: float) -> torch.Tensor:
        gc = _ensure_complex_contiguous(grid, "grid")
        tc = traj_zyx.to(torch.float32).contiguous()
        Dg, Hg, Wg = gc.shape[-3], gc.shape[-2], gc.shape[-1]
        g4 = gc.reshape(-1, Dg, Hg, Wg)
        B_tot = g4.shape[0]
        M = tc.shape[0]
        out = torch.empty((B_tot, M), dtype=gc.dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().nufft3d_interp(_cap(g4, ds), _cap(tc, ds), _cap(out, ds), int(width_j), float(beta), sp)
        ctx.save_for_backward(tc)
        ctx.grid_shape = gc.shape
        ctx.g4_shape = (B_tot, Dg, Hg, Wg)
        ctx.width_j = int(width_j)
        ctx.beta = float(beta)
        return out.reshape(*gc.shape[:-3], M)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        (tc,) = ctx.saved_tensors
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        B_tot, Dg, Hg, Wg = ctx.g4_shape
        g2 = gc.reshape(B_tot, -1)
        out_grid = torch.empty(ctx.g4_shape, dtype=gc.dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().nufft3d_spread(_cap(g2, ds), _cap(tc, ds), _cap(out_grid, ds), ctx.width_j, ctx.beta, sp)
        return out_grid.reshape(ctx.grid_shape), None, None, None


class _Nufft3dSpreadFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, vals: torch.Tensor, traj_zyx: torch.Tensor, grid_size: tuple[int, int, int], width_j: int, beta: float
    ) -> torch.Tensor:
        vc = _ensure_complex_contiguous(vals, "vals")
        tc = traj_zyx.to(torch.float32).contiguous()
        Dg, Hg, Wg = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])
        M = tc.shape[0]
        v2 = vc.reshape(-1, M)
        B_tot = v2.shape[0]
        out_grid = torch.empty((B_tot, Dg, Hg, Wg), dtype=vc.dtype, device=vc.device)
        sp, ds = _current_stream_info(vc.device)
        load_native().nufft3d_spread(_cap(v2, ds), _cap(tc, ds), _cap(out_grid, ds), int(width_j), float(beta), sp)
        ctx.save_for_backward(tc)
        ctx.vals_shape = vc.shape
        ctx.width_j = int(width_j)
        ctx.beta = float(beta)
        return out_grid.reshape(*vc.shape[:-1], Dg, Hg, Wg)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        (tc,) = ctx.saved_tensors
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        Dg, Hg, Wg = gc.shape[-3], gc.shape[-2], gc.shape[-1]
        g4 = gc.reshape(-1, Dg, Hg, Wg)
        M = tc.shape[0]
        out_vals = torch.empty((g4.shape[0], M), dtype=gc.dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().nufft3d_interp(_cap(g4, ds), _cap(tc, ds), _cap(out_vals, ds), ctx.width_j, ctx.beta, sp)
        return out_vals.reshape(ctx.vals_shape), None, None, None, None


def kb_nufft_3d_interp(grid: torch.Tensor, traj_zyx: torch.Tensor, width_j: int = 4, beta: float | None = None) -> torch.Tensor:
    """Interpolate uniform oversampled 3D k-space grid onto arbitrary 3D points (z, y, x) in [0, Dg) x [0, Hg) x [0, Wg)."""
    b = default_kb_beta(width_j) if beta is None else float(beta)
    if not use_cuda_native(grid):
        return _cpu.nufft3d_interp(grid, traj_zyx, int(width_j), b)
    return _Nufft3dInterpFn.apply(grid, traj_zyx, int(width_j), b)


def kb_nufft_3d_spread(
    vals: torch.Tensor, traj_zyx: torch.Tensor, grid_size: tuple[int, int, int], width_j: int = 4, beta: float | None = None
) -> torch.Tensor:
    """Spread non-Cartesian 3D k-space values onto a uniform 3D grid via Kaiser-Bessel kernel."""
    b = default_kb_beta(width_j) if beta is None else float(beta)
    if not use_cuda_native(vals):
        return _cpu.nufft3d_spread(vals, traj_zyx, grid_size, int(width_j), b)
    return _Nufft3dSpreadFn.apply(vals, traj_zyx, grid_size, int(width_j), b)


class KbNufft3d(nn.Module):
    """Differentiable 3D Forward Non-Uniform FFT (3D MRI Volume -> Non-Cartesian k-space)."""

    def __init__(
        self,
        im_size: tuple[int, int, int],
        grid_size: tuple[int, int, int] | None = None,
        width_j: int = 4,
    ) -> None:
        super().__init__()
        self.im_size = (int(im_size[0]), int(im_size[1]), int(im_size[2]))
        self.grid_size = (
            (2 * self.im_size[0], 2 * self.im_size[1], 2 * self.im_size[2])
            if grid_size is None
            else (int(grid_size[0]), int(grid_size[1]), int(grid_size[2]))
        )
        self.width_j = int(width_j)
        oversamp = self.grid_size[0] / max(self.im_size[0], 1)
        self.beta = default_kb_beta(self.width_j, oversamp)
        apo = 1.0 / kb_apodization_3d(self.im_size, self.grid_size, self.width_j, self.beta, device="cpu")
        self.register_buffer("deapo", apo)

    def forward(self, volume: torch.Tensor, ktraj_rad: torch.Tensor) -> torch.Tensor:
        """volume: [..., D, H, W], ktraj_rad: [3, M] or [M, 3] in [-pi, pi]."""
        dz, hy, wx = self.im_size
        gz, gy, gx = self.grid_size
        x = volume * self.deapo.to(device=volume.device, dtype=torch.float32)
        pad = torch.zeros((*x.shape[:-3], gz, gy, gx), dtype=x.dtype, device=x.device)
        z0, y0, x0 = (gz - dz) // 2, (gy - hy) // 2, (gx - wx) // 2
        pad[..., z0 : z0 + dz, y0 : y0 + hy, x0 : x0 + wx] = x
        kgrid = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(pad, dim=(-3, -2, -1)), dim=(-3, -2, -1), norm="ortho"), dim=(-3, -2, -1))
        traj = ktraj_rad.t() if (ktraj_rad.ndim == 2 and ktraj_rad.shape[0] == 3 and ktraj_rad.shape[1] != 3) else ktraj_rad
        traj_grid = torch.empty_like(traj, dtype=torch.float32)
        traj_grid[:, 0] = (traj[:, 0] / (2.0 * math.pi) + 0.5) * gz
        traj_grid[:, 1] = (traj[:, 1] / (2.0 * math.pi) + 0.5) * gy
        traj_grid[:, 2] = (traj[:, 2] / (2.0 * math.pi) + 0.5) * gx
        return kb_nufft_3d_interp(kgrid, traj_grid, self.width_j, self.beta)


class KbNufft3dAdjoint(nn.Module):
    """Differentiable 3D Adjoint NUFFT (Non-Cartesian k-space -> 3D Complex MRI Volume)."""

    def __init__(
        self,
        im_size: tuple[int, int, int],
        grid_size: tuple[int, int, int] | None = None,
        width_j: int = 4,
    ) -> None:
        super().__init__()
        self.im_size = (int(im_size[0]), int(im_size[1]), int(im_size[2]))
        self.grid_size = (
            (2 * self.im_size[0], 2 * self.im_size[1], 2 * self.im_size[2])
            if grid_size is None
            else (int(grid_size[0]), int(grid_size[1]), int(grid_size[2]))
        )
        self.width_j = int(width_j)
        oversamp = self.grid_size[0] / max(self.im_size[0], 1)
        self.beta = default_kb_beta(self.width_j, oversamp)
        apo = 1.0 / kb_apodization_3d(self.im_size, self.grid_size, self.width_j, self.beta, device="cpu")
        self.register_buffer("deapo", apo)

    def forward(self, kvals: torch.Tensor, ktraj_rad: torch.Tensor) -> torch.Tensor:
        dz, hy, wx = self.im_size
        gz, gy, gx = self.grid_size
        traj = ktraj_rad.t() if (ktraj_rad.ndim == 2 and ktraj_rad.shape[0] == 3 and ktraj_rad.shape[1] != 3) else ktraj_rad
        traj_grid = torch.empty_like(traj, dtype=torch.float32)
        traj_grid[:, 0] = (traj[:, 0] / (2.0 * math.pi) + 0.5) * gz
        traj_grid[:, 1] = (traj[:, 1] / (2.0 * math.pi) + 0.5) * gy
        traj_grid[:, 2] = (traj[:, 2] / (2.0 * math.pi) + 0.5) * gx
        kgrid = kb_nufft_3d_spread(kvals, traj_grid, self.grid_size, self.width_j, self.beta)
        vol_pad = torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(kgrid, dim=(-3, -2, -1)), dim=(-3, -2, -1), norm="ortho"), dim=(-3, -2, -1))
        z0, y0, x0 = (gz - dz) // 2, (gy - hy) // 2, (gx - wx) // 2
        return vol_pad[..., z0 : z0 + dz, y0 : y0 + hy, x0 : x0 + wx] * self.deapo.to(device=kvals.device, dtype=torch.float32)


# =========================================================================
# v0.4.0: Exponential-of-Semicircle (ES) Window + Bin-Sorted SMEM 2D/3D NUFFT
# =========================================================================

def default_es_beta(width_j: int = 4, oversamp: float = 2.0) -> float:
    """Barnett/cuFINUFFT Exponential-of-Semicircle shape parameter beta."""
    # Standard cuFINUFFT formula for upsampfac=2: beta ~= 2.30 * J
    return float(2.30 * width_j) if abs(oversamp - 2.0) < 0.1 else float(math.pi * width_j * (1.0 - 0.5 / oversamp))


def _es_win_1d_ft(n: int, g: int, width_j: int, beta: float, device: torch.device | str) -> torch.Tensor:
    """Exact 1D continuous FT of psi(t) = exp(beta*(sqrt(1-(2t/J)^2)-1)) via 32-pt Gauss-Legendre."""
    # Integral_{-J/2}^{J/2} exp(beta*(sqrt(1-(2t/J)^2)-1)) cos(2*pi*u*t) dt
    # Substituting s = 2t/J in [-1, 1]: (J/2) * Integral_{-1}^{1} exp(beta*(sqrt(1-s^2)-1)) cos(pi*J*u*s) ds
    # Use symmetry on [0, 1] with 32-point Gauss-Legendre nodes/weights via numpy/torch eigvalsh of Golub-Welsch
    n_q = 32
    idx = torch.arange(1, n_q, dtype=torch.float64)
    off = idx / torch.sqrt(4.0 * idx * idx - 1.0)
    jac = torch.diag(off, 1) + torch.diag(off, -1)
    nodes, vecs = torch.linalg.eigh(jac)
    weights = 2.0 * (vecs[0, :] ** 2)
    # psi(nodes)
    psi_val = torch.exp(beta * (torch.sqrt((1.0 - nodes * nodes).clamp_min(0.0)) - 1.0))  # [n_q]
    u = (torch.arange(n, dtype=torch.float64) - (n // 2)) / float(g)  # [n]
    cos_mat = torch.cos(math.pi * width_j * u[:, None] * nodes[None, :])  # [n, n_q]
    ft = (0.5 * width_j) * (cos_mat @ (weights * psi_val))
    return ft.clamp_min(1e-12).to(device=device, dtype=torch.float32)


def es_apodization_2d(
    im_size: tuple[int, int],
    grid_size: tuple[int, int],
    width_j: int = 4,
    beta: float | None = None,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    b = default_es_beta(width_j, grid_size[0] / max(im_size[0], 1)) if beta is None else float(beta)
    wy = _es_win_1d_ft(im_size[0], grid_size[0], width_j, b, device)
    wx = _es_win_1d_ft(im_size[1], grid_size[1], width_j, b, device)
    return wy[:, None] * wx[None, :]


def es_apodization_3d(
    im_size: tuple[int, int, int],
    grid_size: tuple[int, int, int],
    width_j: int = 4,
    beta: float | None = None,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    b = default_es_beta(width_j, grid_size[0] / max(im_size[0], 1)) if beta is None else float(beta)
    wz = _es_win_1d_ft(im_size[0], grid_size[0], width_j, b, device)
    wy = _es_win_1d_ft(im_size[1], grid_size[1], width_j, b, device)
    wx = _es_win_1d_ft(im_size[2], grid_size[2], width_j, b, device)
    return wz[:, None, None] * wy[None, :, None] * wx[None, None, :]


class NufftPlan2d:
    """Reusable spatial-binning plan for 2D shared-memory ES NUFFT (amortizes sorting across CG iters)."""

    def __init__(
        self,
        ktraj_rad: torch.Tensor,
        grid_size: tuple[int, int],
        tile_size: tuple[int, int] = (16, 16),
    ) -> None:
        gy, gx = int(grid_size[0]), int(grid_size[1])
        th, tw = int(tile_size[0]), int(tile_size[1])
        self.grid_size = (gy, gx)
        self.tile_size = (th, tw)
        traj = ktraj_rad.t() if (ktraj_rad.ndim == 2 and ktraj_rad.shape[0] == 2 and ktraj_rad.shape[1] != 2) else ktraj_rad
        traj_f = traj.to(torch.float32)
        tg = torch.empty_like(traj_f)
        # Wrap cleanly into [0, gy) x [0, gx)
        tg[:, 0] = torch.remainder((traj_f[:, 0] / (2.0 * math.pi) + 0.5) * gy, float(gy))
        tg[:, 1] = torch.remainder((traj_f[:, 1] / (2.0 * math.pi) + 0.5) * gx, float(gx))
        self.traj_grid = tg.contiguous()
        nby = (gy + th - 1) // th
        nbx = (gx + tw - 1) // tw
        num_bins = nby * nbx
        by = torch.clamp((tg[:, 0].floor().to(torch.int64)) // th, 0, nby - 1)
        bx = torch.clamp((tg[:, 1].floor().to(torch.int64)) // tw, 0, nbx - 1)
        bin_id = by * nbx + bx
        order = torch.argsort(bin_id)
        self.pt_order = order.to(torch.int32).contiguous()
        counts = torch.bincount(bin_id, minlength=num_bins)
        offsets = torch.zeros(num_bins + 1, dtype=torch.int32, device=tg.device)
        offsets[1:] = torch.cumsum(counts, dim=0).to(torch.int32)
        self.bin_offsets = offsets.contiguous()


class NufftPlan3d:
    """Reusable spatial-binning plan for 3D shared-memory ES NUFFT."""

    def __init__(
        self,
        ktraj_rad: torch.Tensor,
        grid_size: tuple[int, int, int],
        tile_size: tuple[int, int, int] = (8, 8, 8),
    ) -> None:
        gz, gy, gx = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])
        td, th, tw = int(tile_size[0]), int(tile_size[1]), int(tile_size[2])
        self.grid_size = (gz, gy, gx)
        self.tile_size = (td, th, tw)
        traj = ktraj_rad.t() if (ktraj_rad.ndim == 2 and ktraj_rad.shape[0] == 3 and ktraj_rad.shape[1] != 3) else ktraj_rad
        traj_f = traj.to(torch.float32)
        tg = torch.empty_like(traj_f)
        tg[:, 0] = torch.remainder((traj_f[:, 0] / (2.0 * math.pi) + 0.5) * gz, float(gz))
        tg[:, 1] = torch.remainder((traj_f[:, 1] / (2.0 * math.pi) + 0.5) * gy, float(gy))
        tg[:, 2] = torch.remainder((traj_f[:, 2] / (2.0 * math.pi) + 0.5) * gx, float(gx))
        self.traj_grid = tg.contiguous()
        nbz = (gz + td - 1) // td
        nby = (gy + th - 1) // th
        nbx = (gx + tw - 1) // tw
        num_bins = nbz * nby * nbx
        bz = torch.clamp((tg[:, 0].floor().to(torch.int64)) // td, 0, nbz - 1)
        by = torch.clamp((tg[:, 1].floor().to(torch.int64)) // th, 0, nby - 1)
        bx = torch.clamp((tg[:, 2].floor().to(torch.int64)) // tw, 0, nbx - 1)
        bin_id = (bz * nby + by) * nbx + bx
        order = torch.argsort(bin_id)
        self.pt_order = order.to(torch.int32).contiguous()
        counts = torch.bincount(bin_id, minlength=num_bins)
        offsets = torch.zeros(num_bins + 1, dtype=torch.int32, device=tg.device)
        offsets[1:] = torch.cumsum(counts, dim=0).to(torch.int32)
        self.bin_offsets = offsets.contiguous()


def _cpu_es_weight(d: torch.Tensor, half_j: float, beta: float) -> torch.Tensor:
    u = d / half_j
    a = 1.0 - u * u
    return torch.where(a > 0.0, torch.exp(beta * (torch.sqrt(a.clamp_min(0.0)) - 1.0)), torch.zeros_like(a))


def _cpu_es_nufft2d_interp(grid: torch.Tensor, traj_yx: torch.Tensor, J: int, beta: float) -> torch.Tensor:
    orig_shape = grid.shape
    Hg, Wg = orig_shape[-2], orig_shape[-1]
    g3 = grid.reshape(-1, Hg, Wg)
    M = traj_yx.shape[0]
    half_j = 0.5 * J
    py, px = traj_yx[:, 0].float(), traj_yx[:, 1].float()
    cy0 = torch.ceil(py - half_j).to(torch.long)
    cx0 = torch.ceil(px - half_j).to(torch.long)
    ks = torch.arange(J, device=grid.device, dtype=torch.long)
    iy = cy0[:, None] + ks[None, :]
    ix = cx0[:, None] + ks[None, :]
    wy = _cpu_es_weight(iy.float() - py[:, None], half_j, beta)
    wx = _cpu_es_weight(ix.float() - px[:, None], half_j, beta)
    iy_w = torch.remainder(iy, Hg)
    ix_w = torch.remainder(ix, Wg)
    vals = g3[:, iy_w[:, :, None], ix_w[:, None, :]]  # [B, M, J, J]
    w2d = (wy[:, :, None] * wx[:, None, :]).to(vals.real.dtype)
    out = (vals * w2d[None, :, :, :]).sum(dim=(-2, -1))
    return out.reshape(*orig_shape[:-2], M)


def _cpu_es_nufft2d_spread(vals: torch.Tensor, traj_yx: torch.Tensor, grid_size: tuple[int, int], J: int, beta: float) -> torch.Tensor:
    orig_shape = vals.shape
    Hg, Wg = grid_size
    M = traj_yx.shape[0]
    v2 = vals.reshape(-1, M)
    B = v2.shape[0]
    half_j = 0.5 * J
    py, px = traj_yx[:, 0].float(), traj_yx[:, 1].float()
    cy0 = torch.ceil(py - half_j).to(torch.long)
    cx0 = torch.ceil(px - half_j).to(torch.long)
    ks = torch.arange(J, device=vals.device, dtype=torch.long)
    iy = cy0[:, None] + ks[None, :]
    ix = cx0[:, None] + ks[None, :]
    wy = _cpu_es_weight(iy.float() - py[:, None], half_j, beta)
    wx = _cpu_es_weight(ix.float() - px[:, None], half_j, beta)
    iy_w = torch.remainder(iy, Hg)
    ix_w = torch.remainder(ix, Wg)
    flat_idx = (iy_w[:, :, None] * Wg + ix_w[:, None, :]).reshape(-1)
    w2d = (wy[:, :, None] * wx[:, None, :]).reshape(M, J * J).to(v2.real.dtype)
    out = torch.zeros((B, Hg * Wg), dtype=v2.dtype, device=vals.device)
    contrib = (v2[:, :, None] * w2d[None, :, :]).reshape(B, -1)
    out.index_add_(1, flat_idx, contrib)
    return out.reshape(*orig_shape[:-1], Hg, Wg)


def _cpu_es_nufft3d_interp(grid: torch.Tensor, traj_zyx: torch.Tensor, J: int, beta: float) -> torch.Tensor:
    orig_shape = grid.shape
    Dg, Hg, Wg = orig_shape[-3], orig_shape[-2], orig_shape[-1]
    g4 = grid.reshape(-1, Dg, Hg, Wg)
    M = traj_zyx.shape[0]
    half_j = 0.5 * J
    pz, py, px = traj_zyx[:, 0].float(), traj_zyx[:, 1].float(), traj_zyx[:, 2].float()
    cz0, cy0, cx0 = torch.ceil(pz - half_j).to(torch.long), torch.ceil(py - half_j).to(torch.long), torch.ceil(px - half_j).to(torch.long)
    ks = torch.arange(J, device=grid.device, dtype=torch.long)
    iz, iy, ix = cz0[:, None] + ks[None, :], cy0[:, None] + ks[None, :], cx0[:, None] + ks[None, :]
    wz = _cpu_es_weight(iz.float() - pz[:, None], half_j, beta)
    wy = _cpu_es_weight(iy.float() - py[:, None], half_j, beta)
    wx = _cpu_es_weight(ix.float() - px[:, None], half_j, beta)
    iz_w, iy_w, ix_w = torch.remainder(iz, Dg), torch.remainder(iy, Hg), torch.remainder(ix, Wg)
    vals = g4[:, iz_w[:, :, None, None], iy_w[:, None, :, None], ix_w[:, None, None, :]]
    w3d = (wz[:, :, None, None] * wy[:, None, :, None] * wx[:, None, None, :]).to(vals.real.dtype)
    out = (vals * w3d[None]).sum(dim=(-3, -2, -1))
    return out.reshape(*orig_shape[:-3], M)


def _cpu_es_nufft3d_spread(vals: torch.Tensor, traj_zyx: torch.Tensor, grid_size: tuple[int, int, int], J: int, beta: float) -> torch.Tensor:
    orig_shape = vals.shape
    Dg, Hg, Wg = grid_size
    M = traj_zyx.shape[0]
    v2 = vals.reshape(-1, M)
    B = v2.shape[0]
    half_j = 0.5 * J
    pz, py, px = traj_zyx[:, 0].float(), traj_zyx[:, 1].float(), traj_zyx[:, 2].float()
    cz0, cy0, cx0 = torch.ceil(pz - half_j).to(torch.long), torch.ceil(py - half_j).to(torch.long), torch.ceil(px - half_j).to(torch.long)
    ks = torch.arange(J, device=vals.device, dtype=torch.long)
    iz, iy, ix = cz0[:, None] + ks[None, :], cy0[:, None] + ks[None, :], cx0[:, None] + ks[None, :]
    wz = _cpu_es_weight(iz.float() - pz[:, None], half_j, beta)
    wy = _cpu_es_weight(iy.float() - py[:, None], half_j, beta)
    wx = _cpu_es_weight(ix.float() - px[:, None], half_j, beta)
    iz_w, iy_w, ix_w = torch.remainder(iz, Dg), torch.remainder(iy, Hg), torch.remainder(ix, Wg)
    flat_idx = ((iz_w[:, :, None, None] * Hg + iy_w[:, None, :, None]) * Wg + ix_w[:, None, None, :]).reshape(-1)
    w3d = (wz[:, :, None, None] * wy[:, None, :, None] * wx[:, None, None, :]).reshape(M, J * J * J).to(v2.real.dtype)
    out = torch.zeros((B, Dg * Hg * Wg), dtype=v2.dtype, device=vals.device)
    contrib = (v2[:, :, None] * w3d[None, :, :]).reshape(B, -1)
    out.index_add_(1, flat_idx, contrib)
    return out.reshape(*orig_shape[:-1], Dg, Hg, Wg)


class _EsNufft2dInterpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, grid: torch.Tensor, plan: NufftPlan2d, width_j: int, beta: float) -> torch.Tensor:
        gc = _ensure_complex_contiguous(grid, "grid")
        Hg, Wg = gc.shape[-2], gc.shape[-1]
        g3 = gc.reshape(-1, Hg, Wg)
        M = plan.traj_grid.shape[0]
        out = torch.empty((g3.shape[0], M), dtype=gc.dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().nufft2d_es_interp_smem(
            _cap(g3, ds), _cap(plan.traj_grid, ds), _cap(plan.pt_order, ds), _cap(plan.bin_offsets, ds),
            _cap(out, ds), int(width_j), float(beta), plan.tile_size[0], plan.tile_size[1], sp
        )
        ctx.plan = plan
        ctx.grid_shape = gc.shape
        ctx.g3_shape = g3.shape
        ctx.width_j = int(width_j)
        ctx.beta = float(beta)
        return out.reshape(*gc.shape[:-2], M)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        g2 = gc.reshape(ctx.g3_shape[0], -1)
        out_grid = torch.empty(ctx.g3_shape, dtype=gc.dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().nufft2d_es_spread_smem(
            _cap(g2, ds), _cap(ctx.plan.traj_grid, ds), _cap(ctx.plan.pt_order, ds), _cap(ctx.plan.bin_offsets, ds),
            _cap(out_grid, ds), ctx.width_j, ctx.beta, ctx.plan.tile_size[0], ctx.plan.tile_size[1], sp
        )
        return out_grid.reshape(ctx.grid_shape), None, None, None


class _EsNufft2dSpreadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, vals: torch.Tensor, plan: NufftPlan2d, width_j: int, beta: float) -> torch.Tensor:
        vc = _ensure_complex_contiguous(vals, "vals")
        Hg, Wg = plan.grid_size
        M = plan.traj_grid.shape[0]
        v2 = vc.reshape(-1, M)
        out_grid = torch.empty((v2.shape[0], Hg, Wg), dtype=vc.dtype, device=vc.device)
        sp, ds = _current_stream_info(vc.device)
        load_native().nufft2d_es_spread_smem(
            _cap(v2, ds), _cap(plan.traj_grid, ds), _cap(plan.pt_order, ds), _cap(plan.bin_offsets, ds),
            _cap(out_grid, ds), int(width_j), float(beta), plan.tile_size[0], plan.tile_size[1], sp
        )
        ctx.plan = plan
        ctx.vals_shape = vc.shape
        ctx.width_j = int(width_j)
        ctx.beta = float(beta)
        return out_grid.reshape(*vc.shape[:-1], Hg, Wg)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        Hg, Wg = ctx.plan.grid_size
        g3 = gc.reshape(-1, Hg, Wg)
        M = ctx.plan.traj_grid.shape[0]
        out_vals = torch.empty((g3.shape[0], M), dtype=gc.dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().nufft2d_es_interp_smem(
            _cap(g3, ds), _cap(ctx.plan.traj_grid, ds), _cap(ctx.plan.pt_order, ds), _cap(ctx.plan.bin_offsets, ds),
            _cap(out_vals, ds), ctx.width_j, ctx.beta, ctx.plan.tile_size[0], ctx.plan.tile_size[1], sp
        )
        return out_vals.reshape(ctx.vals_shape), None, None, None


class _EsNufft3dInterpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, grid: torch.Tensor, plan: NufftPlan3d, width_j: int, beta: float) -> torch.Tensor:
        gc = _ensure_complex_contiguous(grid, "grid")
        Dg, Hg, Wg = gc.shape[-3], gc.shape[-2], gc.shape[-1]
        g4 = gc.reshape(-1, Dg, Hg, Wg)
        M = plan.traj_grid.shape[0]
        out = torch.empty((g4.shape[0], M), dtype=gc.dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().nufft3d_es_interp_smem(
            _cap(g4, ds), _cap(plan.traj_grid, ds), _cap(plan.pt_order, ds), _cap(plan.bin_offsets, ds),
            _cap(out, ds), int(width_j), float(beta), plan.tile_size[0], plan.tile_size[1], plan.tile_size[2], sp
        )
        ctx.plan = plan
        ctx.grid_shape = gc.shape
        ctx.g4_shape = g4.shape
        ctx.width_j = int(width_j)
        ctx.beta = float(beta)
        return out.reshape(*gc.shape[:-3], M)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        g2 = gc.reshape(ctx.g4_shape[0], -1)
        out_grid = torch.empty(ctx.g4_shape, dtype=gc.dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().nufft3d_es_spread_smem(
            _cap(g2, ds), _cap(ctx.plan.traj_grid, ds), _cap(ctx.plan.pt_order, ds), _cap(ctx.plan.bin_offsets, ds),
            _cap(out_grid, ds), ctx.width_j, ctx.beta, ctx.plan.tile_size[0], ctx.plan.tile_size[1], ctx.plan.tile_size[2], sp
        )
        return out_grid.reshape(ctx.grid_shape), None, None, None


class _EsNufft3dSpreadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, vals: torch.Tensor, plan: NufftPlan3d, width_j: int, beta: float) -> torch.Tensor:
        vc = _ensure_complex_contiguous(vals, "vals")
        Dg, Hg, Wg = plan.grid_size
        M = plan.traj_grid.shape[0]
        v2 = vc.reshape(-1, M)
        out_grid = torch.empty((v2.shape[0], Dg, Hg, Wg), dtype=vc.dtype, device=vc.device)
        sp, ds = _current_stream_info(vc.device)
        load_native().nufft3d_es_spread_smem(
            _cap(v2, ds), _cap(plan.traj_grid, ds), _cap(plan.pt_order, ds), _cap(plan.bin_offsets, ds),
            _cap(out_grid, ds), int(width_j), float(beta), plan.tile_size[0], plan.tile_size[1], plan.tile_size[2], sp
        )
        ctx.plan = plan
        ctx.vals_shape = vc.shape
        ctx.width_j = int(width_j)
        ctx.beta = float(beta)
        return out_grid.reshape(*vc.shape[:-1], Dg, Hg, Wg)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        Dg, Hg, Wg = ctx.plan.grid_size
        g4 = gc.reshape(-1, Dg, Hg, Wg)
        M = ctx.plan.traj_grid.shape[0]
        out_vals = torch.empty((g4.shape[0], M), dtype=gc.dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().nufft3d_es_interp_smem(
            _cap(g4, ds), _cap(ctx.plan.traj_grid, ds), _cap(ctx.plan.pt_order, ds), _cap(ctx.plan.bin_offsets, ds),
            _cap(out_vals, ds), ctx.width_j, ctx.beta, ctx.plan.tile_size[0], ctx.plan.tile_size[1], ctx.plan.tile_size[2], sp
        )
        return out_vals.reshape(ctx.vals_shape), None, None, None


class EsNufft2d(nn.Module):
    """Differentiable 2D Forward NUFFT using Exponential-of-Semicircle window + bin-sorted SMEM tiling."""

    def __init__(
        self,
        im_size: tuple[int, int],
        grid_size: tuple[int, int] | None = None,
        width_j: int = 4,
        tile_size: tuple[int, int] = (16, 16),
    ) -> None:
        super().__init__()
        self.im_size = (int(im_size[0]), int(im_size[1]))
        self.grid_size = (2 * self.im_size[0], 2 * self.im_size[1]) if grid_size is None else (int(grid_size[0]), int(grid_size[1]))
        self.width_j = int(width_j)
        self.tile_size = (int(tile_size[0]), int(tile_size[1]))
        oversamp = self.grid_size[0] / max(self.im_size[0], 1)
        self.beta = default_es_beta(self.width_j, oversamp)
        apo = 1.0 / es_apodization_2d(self.im_size, self.grid_size, self.width_j, self.beta, device="cpu")
        self.register_buffer("deapo", apo)

    def make_plan(self, ktraj_rad: torch.Tensor) -> NufftPlan2d:
        return NufftPlan2d(ktraj_rad, self.grid_size, self.tile_size)

    def forward(self, image: torch.Tensor, ktraj_or_plan: torch.Tensor | NufftPlan2d) -> torch.Tensor:
        hy, wx = self.im_size
        gy, gx = self.grid_size
        plan = ktraj_or_plan if isinstance(ktraj_or_plan, NufftPlan2d) else self.make_plan(ktraj_or_plan)
        x = image * self.deapo.to(device=image.device, dtype=torch.float32)
        pad = torch.zeros((*x.shape[:-2], gy, gx), dtype=x.dtype, device=x.device)
        y0, x0 = (gy - hy) // 2, (gx - wx) // 2
        pad[..., y0 : y0 + hy, x0 : x0 + wx] = x
        kgrid = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(pad, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))
        if not use_cuda_native(kgrid):
            return _cpu_es_nufft2d_interp(kgrid, plan.traj_grid, self.width_j, self.beta)
        return _EsNufft2dInterpFn.apply(kgrid, plan, self.width_j, self.beta)


class EsNufft2dAdjoint(nn.Module):
    """Differentiable 2D Adjoint NUFFT using Exponential-of-Semicircle window + bin-sorted SMEM spreading."""

    def __init__(
        self,
        im_size: tuple[int, int],
        grid_size: tuple[int, int] | None = None,
        width_j: int = 4,
        tile_size: tuple[int, int] = (16, 16),
    ) -> None:
        super().__init__()
        self.im_size = (int(im_size[0]), int(im_size[1]))
        self.grid_size = (2 * self.im_size[0], 2 * self.im_size[1]) if grid_size is None else (int(grid_size[0]), int(grid_size[1]))
        self.width_j = int(width_j)
        self.tile_size = (int(tile_size[0]), int(tile_size[1]))
        oversamp = self.grid_size[0] / max(self.im_size[0], 1)
        self.beta = default_es_beta(self.width_j, oversamp)
        apo = 1.0 / es_apodization_2d(self.im_size, self.grid_size, self.width_j, self.beta, device="cpu")
        self.register_buffer("deapo", apo)

    def make_plan(self, ktraj_rad: torch.Tensor) -> NufftPlan2d:
        return NufftPlan2d(ktraj_rad, self.grid_size, self.tile_size)

    def forward(self, kvals: torch.Tensor, ktraj_or_plan: torch.Tensor | NufftPlan2d) -> torch.Tensor:
        hy, wx = self.im_size
        gy, gx = self.grid_size
        plan = ktraj_or_plan if isinstance(ktraj_or_plan, NufftPlan2d) else self.make_plan(ktraj_or_plan)
        if not use_cuda_native(kvals):
            kgrid = _cpu_es_nufft2d_spread(kvals, plan.traj_grid, self.grid_size, self.width_j, self.beta)
        else:
            kgrid = _EsNufft2dSpreadFn.apply(kvals, plan, self.width_j, self.beta)
        img_pad = torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(kgrid, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))
        y0, x0 = (gy - hy) // 2, (gx - wx) // 2
        return img_pad[..., y0 : y0 + hy, x0 : x0 + wx] * self.deapo.to(device=kvals.device, dtype=torch.float32)


class EsNufft3d(nn.Module):
    """Differentiable 3D Forward NUFFT using Exponential-of-Semicircle window + bin-sorted SMEM bricks."""

    def __init__(
        self,
        im_size: tuple[int, int, int],
        grid_size: tuple[int, int, int] | None = None,
        width_j: int = 4,
        tile_size: tuple[int, int, int] = (8, 8, 8),
    ) -> None:
        super().__init__()
        self.im_size = (int(im_size[0]), int(im_size[1]), int(im_size[2]))
        self.grid_size = (
            (2 * self.im_size[0], 2 * self.im_size[1], 2 * self.im_size[2])
            if grid_size is None
            else (int(grid_size[0]), int(grid_size[1]), int(grid_size[2]))
        )
        self.width_j = int(width_j)
        self.tile_size = (int(tile_size[0]), int(tile_size[1]), int(tile_size[2]))
        oversamp = self.grid_size[0] / max(self.im_size[0], 1)
        self.beta = default_es_beta(self.width_j, oversamp)
        apo = 1.0 / es_apodization_3d(self.im_size, self.grid_size, self.width_j, self.beta, device="cpu")
        self.register_buffer("deapo", apo)

    def make_plan(self, ktraj_rad: torch.Tensor) -> NufftPlan3d:
        return NufftPlan3d(ktraj_rad, self.grid_size, self.tile_size)

    def forward(self, volume: torch.Tensor, ktraj_or_plan: torch.Tensor | NufftPlan3d) -> torch.Tensor:
        dz, hy, wx = self.im_size
        gz, gy, gx = self.grid_size
        plan = ktraj_or_plan if isinstance(ktraj_or_plan, NufftPlan3d) else self.make_plan(ktraj_or_plan)
        x = volume * self.deapo.to(device=volume.device, dtype=torch.float32)
        pad = torch.zeros((*x.shape[:-3], gz, gy, gx), dtype=x.dtype, device=x.device)
        z0, y0, x0 = (gz - dz) // 2, (gy - hy) // 2, (gx - wx) // 2
        pad[..., z0 : z0 + dz, y0 : y0 + hy, x0 : x0 + wx] = x
        kgrid = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(pad, dim=(-3, -2, -1)), dim=(-3, -2, -1), norm="ortho"), dim=(-3, -2, -1))
        if not use_cuda_native(kgrid):
            return _cpu_es_nufft3d_interp(kgrid, plan.traj_grid, self.width_j, self.beta)
        return _EsNufft3dInterpFn.apply(kgrid, plan, self.width_j, self.beta)


class EsNufft3dAdjoint(nn.Module):
    """Differentiable 3D Adjoint NUFFT using Exponential-of-Semicircle window + bin-sorted SMEM spreading."""

    def __init__(
        self,
        im_size: tuple[int, int, int],
        grid_size: tuple[int, int, int] | None = None,
        width_j: int = 4,
        tile_size: tuple[int, int, int] = (8, 8, 8),
    ) -> None:
        super().__init__()
        self.im_size = (int(im_size[0]), int(im_size[1]), int(im_size[2]))
        self.grid_size = (
            (2 * self.im_size[0], 2 * self.im_size[1], 2 * self.im_size[2])
            if grid_size is None
            else (int(grid_size[0]), int(grid_size[1]), int(grid_size[2]))
        )
        self.width_j = int(width_j)
        self.tile_size = (int(tile_size[0]), int(tile_size[1]), int(tile_size[2]))
        oversamp = self.grid_size[0] / max(self.im_size[0], 1)
        self.beta = default_es_beta(self.width_j, oversamp)
        apo = 1.0 / es_apodization_3d(self.im_size, self.grid_size, self.width_j, self.beta, device="cpu")
        self.register_buffer("deapo", apo)

    def make_plan(self, ktraj_rad: torch.Tensor) -> NufftPlan3d:
        return NufftPlan3d(ktraj_rad, self.grid_size, self.tile_size)

    def forward(self, kvals: torch.Tensor, ktraj_or_plan: torch.Tensor | NufftPlan3d) -> torch.Tensor:
        dz, hy, wx = self.im_size
        gz, gy, gx = self.grid_size
        plan = ktraj_or_plan if isinstance(ktraj_or_plan, NufftPlan3d) else self.make_plan(ktraj_or_plan)
        if not use_cuda_native(kvals):
            kgrid = _cpu_es_nufft3d_spread(kvals, plan.traj_grid, self.grid_size, self.width_j, self.beta)
        else:
            kgrid = _EsNufft3dSpreadFn.apply(kvals, plan, self.width_j, self.beta)
        vol_pad = torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(kgrid, dim=(-3, -2, -1)), dim=(-3, -2, -1), norm="ortho"), dim=(-3, -2, -1))
        z0, y0, x0 = (gz - dz) // 2, (gy - hy) // 2, (gx - wx) // 2
        return vol_pad[..., z0 : z0 + dz, y0 : y0 + hy, x0 : x0 + wx] * self.deapo.to(device=kvals.device, dtype=torch.float32)
