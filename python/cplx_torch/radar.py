"""GPU Radar, SAR Imaging, Matched Filtering, and Array DOA (Capon/MVDR & MUSIC)."""

from __future__ import annotations

import math
import torch

from . import _cpu_fallback as _cpu
from ._loader import load_native
from .device import use_cuda_native
from .functional import _cap, _current_stream_info, _ensure_complex_contiguous


def sar_backprojection_2d(
    pixels: torch.Tensor,
    ant_pos: torch.Tensor,
    range_profiles: torch.Tensor,
    r0: float,
    dr: float,
    center_freq_hz: float,
    c: float = 299792458.0,
    fast_phase: bool = False,
) -> torch.Tensor:
    """Shared-memory tiled 2D Time-Domain SAR Backprojection with zero distance matrix allocation.

    pixels: [Npix, 3] f32 (or [H, W, 3] reshaped automatically)
    ant_pos: [Npulses, 3] f32
    range_profiles: [Npulses, Nr] complex
    """
    if not use_cuda_native(range_profiles):
        return _cpu.sar_backprojection_2d(pixels, ant_pos, range_profiles, r0, dr, center_freq_hz, c=c)
    orig_shape = pixels.shape[:-1]
    pix = pixels.to(torch.float32).contiguous().view(-1, 3)
    ant = ant_pos.to(torch.float32).contiguous()
    rc = _ensure_complex_contiguous(range_profiles, "range_profiles")
    out = torch.empty((pix.shape[0],), dtype=rc.dtype, device=rc.device)
    k_two_way = 4.0 * math.pi * float(center_freq_hz) / float(c)
    sp, ds = _current_stream_info(rc.device)
    load_native().sar_bp_2d(
        _cap(pix, ds), _cap(ant, ds), _cap(rc, ds), _cap(out, ds),
        float(r0), float(dr), float(k_two_way), int(bool(fast_phase)), sp,
    )
    return out.view(orig_shape)


def range_doppler_compress(
    raw_pulses: torch.Tensor,
    ref_chirp: torch.Tensor,
    doppler_fft: bool = True,
    fft_shift_doppler: bool = True,
) -> torch.Tensor:
    """Pulse-compress raw IQ radar data [..., Npulses, Nsamples] via FFT matched filtering."""
    n = raw_pulses.shape[-1]
    nfft = 1 << (2 * n - 1).bit_length()
    rf_ft = torch.fft.fft(ref_chirp, n=nfft, dim=-1).conj()
    rc = torch.fft.ifft(torch.fft.fft(raw_pulses, n=nfft, dim=-1) * rf_ft, dim=-1)[..., :n]
    if doppler_fft:
        rd = torch.fft.fft(rc, dim=-2)
        return torch.fft.fftshift(rd, dim=-2) if fft_shift_doppler else rd
    return rc


def sample_covariance(snapshots: torch.Tensor, diag_load: float = 0.0) -> torch.Tensor:
    """Compute [..., M, M] sample spatial covariance R = (1/K) X X^H + diag_load * I for X [..., M, K]."""
    k = max(snapshots.shape[-1], 1)
    R = torch.matmul(snapshots, snapshots.conj().transpose(-2, -1)) / float(k)
    if diag_load > 0.0:
        m = snapshots.shape[-2]
        eye = torch.eye(m, dtype=R.dtype, device=R.device)
        R = R + float(diag_load) * eye
    return R


def capon_mvdr_spectrum(
    R: torch.Tensor, steering_vectors: torch.Tensor, reg: float = 1e-4
) -> torch.Tensor:
    """MVDR / Capon spatial power spectrum P(theta) = 1 / Re(a(theta)^H R^{-1} a(theta)).

    R: [..., M, M] Hermitian positive-definite covariance
    steering_vectors: [M, Nangles] complex manifold vectors
    """
    m = R.shape[-1]
    eye = torch.eye(m, dtype=R.dtype, device=R.device)
    R_reg = R + float(reg) * eye
    A = steering_vectors.expand(*R.shape[:-2], m, steering_vectors.shape[-1])
    X = torch.linalg.solve(R_reg, A)
    denom = (A.conj() * X).real.sum(dim=-2).clamp_min(1e-12)
    return 1.0 / denom


def music_pseudospectrum(
    R: torch.Tensor, steering_vectors: torch.Tensor, num_sources: int
) -> torch.Tensor:
    """MUSIC DOA pseudo-spectrum 1 / ||U_n^H a(theta)||^2 from noise subspace of Hermitian R."""
    _, vecs = torch.linalg.eigh(R)
    # eigh returns eigenvalues in ascending order; first (M - num_sources) are noise subspace
    m = R.shape[-1]
    noise_dim = max(m - int(num_sources), 1)
    U_n = vecs[..., :, :noise_dim]
    proj = torch.matmul(U_n.conj().transpose(-2, -1), steering_vectors)
    denom = (proj.real.pow(2) + proj.imag.pow(2)).sum(dim=-2).clamp_min(1e-12)
    return 1.0 / denom
