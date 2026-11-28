"""Wave optics, wavenumber k-space processing, Helmholtz propagators, and Green's sums."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from . import _cpu_fallback as _cpu
from ._loader import load_native
from .device import use_cuda_native
from .functional import _cap, _current_stream_info, _ensure_complex_contiguous, _logical_shape, is_cbf16


class _CisFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, angles: torch.Tensor, cycles: bool, fast: bool, out_dtype: torch.dtype) -> torch.Tensor:
        ac = angles.contiguous()
        out = torch.empty((*ac.shape, 2), dtype=torch.bfloat16, device=ac.device) if out_dtype == torch.bfloat16 else torch.empty(ac.shape, dtype=out_dtype, device=ac.device)
        sp, ds = _current_stream_info(ac.device)
        load_native().cis(_cap(ac, ds), _cap(out, ds), int(bool(cycles)), int(bool(fast)), sp)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(out)
        ctx.scale = (2.0 * math.pi) if cycles else 1.0
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        (out,) = ctx.saved_tensors
        def _as_cfloat(t: torch.Tensor) -> torch.Tensor:
            if is_cbf16(t):
                f = t.float()
                return torch.complex(f[..., 0], f[..., 1])
            return t.to(torch.complex64)
        g_c = _as_cfloat(grad_out)
        o_c = _as_cfloat(out)
        g_ang = ctx.scale * (g_c.imag * o_c.real - g_c.real * o_c.imag)
        return g_ang, None, None, None


class _AngularSpectrumFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        field: torch.Tensor,
        kx: torch.Tensor,
        ky: torch.Tensor,
        k_wavenumber: float,
        z_dist: float,
        fast_phase: bool,
    ) -> torch.Tensor:
        fc = _ensure_complex_contiguous(field, "field")
        kxc = kx.to(torch.float32).contiguous()
        kyc = ky.to(torch.float32).contiguous()
        out = torch.empty_like(fc)
        sp, ds = _current_stream_info(fc.device)
        load_native().angular_spectrum_fwd(
            _cap(fc, ds), _cap(kxc, ds), _cap(kyc, ds), _cap(out, ds),
            float(k_wavenumber), float(z_dist), 0, int(bool(fast_phase)), sp,
        )
        ctx.save_for_backward(kxc, kyc)
        ctx.k = float(k_wavenumber)
        ctx.z = float(z_dist)
        ctx.fast_phase = bool(fast_phase)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None, None]:
        kxc, kyc = ctx.saved_tensors
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        gf = torch.empty_like(gc)
        sp, ds = _current_stream_info(gc.device)
        load_native().angular_spectrum_fwd(
            _cap(gc, ds), _cap(kxc, ds), _cap(kyc, ds), _cap(gf, ds),
            ctx.k, ctx.z, 1, int(ctx.fast_phase), sp,
        )
        return gf, None, None, None, None, None


class _Greens3dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        targets: torch.Tensor,
        sources: torch.Tensor,
        weights: torch.Tensor,
        k_wavenumber: float,
        eps: float,
        fast_phase: bool,
    ) -> torch.Tensor:
        tc = targets.to(torch.float32).contiguous()
        sc = sources.to(torch.float32).contiguous()
        wc = _ensure_complex_contiguous(weights, "weights")
        out = torch.empty((tc.shape[0],), dtype=wc.dtype, device=wc.device)
        sp, ds = _current_stream_info(wc.device)
        load_native().greens_3d_fwd(
            _cap(tc, ds), _cap(sc, ds), _cap(wc, ds), _cap(out, ds),
            float(k_wavenumber), float(eps), int(bool(fast_phase)), sp,
        )
        if ctx.needs_input_grad[2]:
            ctx.save_for_backward(tc, sc)
        ctx.k = float(k_wavenumber)
        ctx.eps = float(eps)
        ctx.fast_phase = bool(fast_phase)
        ctx.w_dtype = wc.dtype
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[None, None, torch.Tensor, None, None, None]:
        tc, sc = ctx.saved_tensors
        # G_mn^* -> call tiled Green's kernel with -k and conjugated grad_out! Wait: H(sources<-targets) = conj(sum_m g_m * e^{-ikr}/r)
        # Re(grad^* * (G @ w)) => dw = G^H @ grad = conj(G^T @ conj(grad))? Let's use exact: G_{mn} = e^{ikr}/r => G^*_{mn} = e^{-ikr}/r.
        # Calling greens_3d_fwd(targets=sources, sources=targets, weights=grad_out.conj(), k=-k).conj()? No:
        # conj( sum_m conj(grad_m) * e^{i(-k)r}/r ) = sum_m grad_m * e^{+ikr}/r ... WRONG sign!
        # Careful: we want sum_m grad_m * conj(G_{mn}) = sum_m grad_m * e^{-ikr}/r!
        # greens_3d_fwd(targets=sources, sources=targets, weights=grad_out, k=-k) computes sum_m grad_m * e^{i(-k)r}/r = sum_m grad_m * e^{-ikr}/r! EXACT!!
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        gw = torch.empty((sc.shape[0],), dtype=ctx.w_dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().greens_3d_fwd(
            _cap(sc, ds), _cap(tc, ds), _cap(gc, ds), _cap(gw, ds),
            -ctx.k, ctx.eps, int(ctx.fast_phase), sp,
        )
        return None, None, gw, None, None, None


def cis(
    angles: torch.Tensor,
    cycles: bool = False,
    fast: bool = False,
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    """Fused unit-circle phasor: exp(i*angles) or exp(2*pi*i*angles) using __sincos2pif."""
    if not use_cuda_native(angles):
        return _cpu.cis(angles, cycles=cycles, dtype=dtype)
    return _CisFn.apply(angles, cycles, fast, dtype)


def wavenumber_grid_2d(
    ny: int, nx: int, dy: float, dx: float, device: torch.device | str | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return angular spatial frequency axes (ky, kx) matching torch.fft.fft2 conventions."""
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device is None else device
    ky = (2.0 * math.pi) * torch.fft.fftfreq(ny, d=dy, device=dev, dtype=torch.float32)
    kx = (2.0 * math.pi) * torch.fft.fftfreq(nx, d=dx, device=dev, dtype=torch.float32)
    return ky, kx


def angular_spectrum_propagate(
    field: torch.Tensor,
    kx: torch.Tensor,
    ky: torch.Tensor,
    k_wavenumber: float,
    z_dist: float,
    in_kspace: bool = False,
    fast_phase: bool = False,
) -> torch.Tensor:
    """Propagate a 2D complex wavefield [..., Ny, Nx] by distance z via Angular Spectrum Method."""
    fk = field if in_kspace else torch.fft.fft2(field, dim=(-2, -1))
    if not use_cuda_native(fk):
        prop_k = _cpu.angular_spectrum_fwd(fk, kx, ky, float(k_wavenumber), float(z_dist))
    else:
        prop_k = _AngularSpectrumFn.apply(fk, kx, ky, float(k_wavenumber), float(z_dist), bool(fast_phase))
    return prop_k if in_kspace else torch.fft.ifft2(prop_k, dim=(-2, -1))


def helmholtz_greens_3d(
    targets: torch.Tensor,
    sources: torch.Tensor,
    weights: torch.Tensor,
    k_wavenumber: float,
    eps: float = 1e-6,
    fast_phase: bool = False,
) -> torch.Tensor:
    """Tiled shared-memory 3D Helmholtz Green's sum: sum_n w_n exp(i k r_mn) / r_mn."""
    if not use_cuda_native(weights):
        return _cpu.helmholtz_greens_3d(targets, sources, weights, float(k_wavenumber), eps=eps)
    return _Greens3dFn.apply(targets, sources, weights, k_wavenumber, eps, fast_phase)


class AngularSpectrumLayer(nn.Module):
    """2D Fourier optics / Helmholtz propagator layer with cached k-space grids."""

    def __init__(
        self,
        ny: int,
        nx: int,
        dy: float,
        dx: float,
        wavelength: float,
        z_dist: float,
        fast_phase: bool = False,
    ) -> None:
        super().__init__()
        self.k_wavenumber = 2.0 * math.pi / float(wavelength)
        self.z_dist = float(z_dist)
        self.fast_phase = bool(fast_phase)
        ky, kx = wavenumber_grid_2d(ny, nx, dy, dx, device="cpu")
        self.register_buffer("ky", ky)
        self.register_buffer("kx", kx)

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        return angular_spectrum_propagate(
            field, self.kx, self.ky, self.k_wavenumber, self.z_dist, fast_phase=self.fast_phase
        )
