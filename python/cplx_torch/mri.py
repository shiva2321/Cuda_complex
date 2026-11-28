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
