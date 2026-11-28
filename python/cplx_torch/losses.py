"""Phase-aware, spectral, and signal losses for complex neural networks & DSP."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .functional import is_cbf16


def _to_cfloat(z: torch.Tensor) -> torch.Tensor:
    if is_cbf16(z):
        f = z.float()
        return torch.complex(f[..., 0], f[..., 1])
    if z.is_complex():
        return z.to(torch.complex64) if z.dtype != torch.complex128 else z
    return z.float()


def complex_mse_loss(pred: torch.Tensor, target: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Mean squared complex modulus error E[|pred - target|^2]."""
    p = _to_cfloat(pred)
    t = _to_cfloat(target)
    diff = p - t
    sq = (diff.real * diff.real) + (diff.imag * diff.imag)
    if reduction == "none":
        return sq
    if reduction == "sum":
        return sq.sum()
    return sq.mean()


def phase_aware_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mag_weight: float = 0.5,
    cart_weight: float = 0.5,
    phase_cos_weight: float = 0.1,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Combined magnitude L1 + Cartesian complex L2 + cosine phase alignment loss."""
    p = _to_cfloat(pred)
    t = _to_cfloat(target)
    p_mag = p.abs()
    t_mag = t.abs()
    loss = mag_weight * F.l1_loss(p_mag, t_mag)
    if cart_weight > 0.0:
        diff = p - t
        loss = loss + cart_weight * ((diff.real.abs() + diff.imag.abs()).mean())
    if phase_cos_weight > 0.0:
        dot = p.real * t.real + p.imag * t.imag
        cos_sim = dot / (p_mag * t_mag + eps)
        # Weight phase error by target magnitude so silent bins don't dominate
        loss = loss + phase_cos_weight * (((1.0 - cos_sim) * t_mag).sum() / (t_mag.sum() + eps))
    return loss


def si_sdr_loss(est: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Negative Scale-Invariant Signal-to-Distortion Ratio (dB) over last dim."""
    e = _to_cfloat(est)
    t = _to_cfloat(target)
    e = e - e.mean(dim=-1, keepdim=True)
    t = t - t.mean(dim=-1, keepdim=True)
    if e.is_complex():
        inner = (e * t.conj()).sum(dim=-1, keepdim=True)
        t_pow = (t.real.pow(2) + t.imag.pow(2)).sum(dim=-1, keepdim=True) + eps
        s_target = (inner / t_pow) * t
        noise = e - s_target
        s_pow = (s_target.real.pow(2) + s_target.imag.pow(2)).sum(dim=-1)
        n_pow = (noise.real.pow(2) + noise.imag.pow(2)).sum(dim=-1) + eps
    else:
        inner = (e * t).sum(dim=-1, keepdim=True)
        t_pow = (t * t).sum(dim=-1, keepdim=True) + eps
        s_target = (inner / t_pow) * t
        noise = e - s_target
        s_pow = (s_target * s_target).sum(dim=-1)
        n_pow = (noise * noise).sum(dim=-1) + eps
    sdr = 10.0 * torch.log10((s_pow + eps) / n_pow)
    return -sdr.mean()


def multi_resolution_stft_loss(
    est_wav: torch.Tensor,
    target_wav: torch.Tensor,
    fft_sizes: tuple[int, ...] = (256, 512, 1024),
    hop_sizes: tuple[int, ...] = (64, 128, 256),
    win_lengths: tuple[int, ...] = (256, 512, 1024),
    phase_weight: float = 0.25,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Multi-resolution STFT loss combining spectral convergence, log-magnitude, and complex phase error."""
    e = est_wav.reshape(-1, est_wav.shape[-1]).float()
    t = target_wav.reshape(-1, target_wav.shape[-1]).float()
    total = e.new_tensor(0.0)
    for n_fft, hop, win_len in zip(fft_sizes, hop_sizes, win_lengths):
        win = torch.hann_window(win_len, device=e.device, dtype=torch.float32)
        se = torch.stft(e, n_fft=n_fft, hop_length=hop, win_length=win_len, window=win, return_complex=True)
        st = torch.stft(t, n_fft=n_fft, hop_length=hop, win_length=win_len, window=win, return_complex=True)
        me = torch.sqrt(se.real.pow(2) + se.imag.pow(2) + eps)
        mt = torch.sqrt(st.real.pow(2) + st.imag.pow(2) + eps)
        sc = torch.linalg.vector_norm(mt - me, dim=(-2, -1)) / (torch.linalg.vector_norm(mt, dim=(-2, -1)) + eps)
        log_l1 = F.l1_loss(torch.log(me), torch.log(mt))
        loss_res = sc.mean() + log_l1
        if phase_weight > 0.0:
            diff = se - st
            loss_res = loss_res + phase_weight * (diff.real.abs().mean() + diff.imag.abs().mean())
        total = total + loss_res
    return total / len(fft_sizes)
