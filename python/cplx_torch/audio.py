"""Complex Audio / Speech STFT, Complex Ideal Ratio Mask (cIRM) & DeepFilter2D."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from . import _cpu_fallback as _cpu
from ._loader import load_native
from .device import use_cuda_native
from .functional import _cap, _current_stream_info, _ensure_complex_contiguous


class _DeepFilter2dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, w: torch.Tensor, k_time: int, k_freq: int, center_t: int
    ) -> torch.Tensor:
        xc = _ensure_complex_contiguous(x, "x")
        wc = _ensure_complex_contiguous(w, "w")
        out = torch.empty_like(xc)
        sp, ds = _current_stream_info(xc.device)
        load_native().deep_filter_2d_fwd(
            _cap(xc, ds), _cap(wc, ds), _cap(out, ds), int(k_time), int(k_freq), int(center_t), sp
        )
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(xc, wc)
        ctx.k_time = int(k_time)
        ctx.k_freq = int(k_freq)
        ctx.center_t = int(center_t)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
        xc, wc = ctx.saved_tensors
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        gx = torch.empty_like(xc) if ctx.needs_input_grad[0] else None
        gw = torch.empty_like(wc) if ctx.needs_input_grad[1] else None
        sp, ds = _current_stream_info(gc.device)
        load_native().deep_filter_2d_bwd(
            _cap(gc, ds), _cap(xc, ds), _cap(wc, ds), _cap(gx, ds), _cap(gw, ds),
            ctx.k_time, ctx.k_freq, ctx.center_t, sp,
        )
        return gx, gw, None, None, None


def complex_deep_filter(
    x: torch.Tensor, w: torch.Tensor, k_time: int, k_freq: int, center_t: int | None = None
) -> torch.Tensor:
    """DeepFilterNet-style multi-frame multi-bin complex T-F linear filtering with zero unfold allocation.

    x: [B, T, F] complex spectrogram
    w: [B, T, F, k_time * k_freq] complex filter weights
    """
    ct = (k_time // 2) if center_t is None else int(center_t)
    if not use_cuda_native(x):
        return _cpu.deep_filter_2d(x, w, int(k_time), int(k_freq), ct)
    return _DeepFilter2dFn.apply(x, w, int(k_time), int(k_freq), ct)


class ComplexDeepFilter(nn.Module):
    """Complex 2D T-F Deep Filtering layer for speech enhancement."""

    def __init__(self, k_time: int = 5, k_freq: int = 3, causal: bool = True) -> None:
        super().__init__()
        self.k_time = int(k_time)
        self.k_freq = int(k_freq)
        self.center_t = 0 if causal else (self.k_time // 2)

    def forward(self, noisy_spec: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return complex_deep_filter(noisy_spec, weights, self.k_time, self.k_freq, center_t=self.center_t)


def estimate_cirm(
    clean_stft: torch.Tensor, noisy_stft: torch.Tensor, k: float = 10.0, c: float = 0.1, eps: float = 1e-8
) -> torch.Tensor:
    """Compute compressed Complex Ideal Ratio Mask target (Williamson et al.)."""
    denom = (noisy_stft.real.pow(2) + noisy_stft.imag.pow(2)) + eps
    ratio = (clean_stft * noisy_stft.conj()) / denom
    # Hyperbolic tangent compression [-k, k]
    mr = k * (1.0 - torch.exp(-c * ratio.real)) / (1.0 + torch.exp(-c * ratio.real))
    mi = k * (1.0 - torch.exp(-c * ratio.imag)) / (1.0 + torch.exp(-c * ratio.imag))
    return torch.complex(mr, mi)


def apply_cirm(
    noisy_stft: torch.Tensor, mask: torch.Tensor, k: float = 10.0, c: float = 0.1, eps: float = 1e-6
) -> torch.Tensor:
    """Invert cIRM tanh compression and apply complex mask to noisy STFT."""
    lim = k * (1.0 - eps)
    mr = mask.real.clamp(-lim, lim)
    mi = mask.imag.clamp(-lim, lim)
    inv_r = (-1.0 / c) * torch.log(((k - mr) / (k + mr)).clamp_min(eps))
    inv_i = (-1.0 / c) * torch.log(((k - mi) / (k + mi)).clamp_min(eps))
    return noisy_stft * torch.complex(inv_r, inv_i)


def stft_complex(
    wav: torch.Tensor, n_fft: int = 512, hop_length: int = 128, win_length: int = 512
) -> torch.Tensor:
    """STFT returning complex spectrogram [B, F, T] -> [B, T, F] or [B, F, T]."""
    win = torch.hann_window(win_length, device=wav.device, dtype=torch.float32)
    return torch.stft(wav.float(), n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=win, return_complex=True)


def istft_complex(
    spec: torch.Tensor, n_fft: int = 512, hop_length: int = 128, win_length: int = 512, length: int | None = None
) -> torch.Tensor:
    win = torch.hann_window(win_length, device=spec.device, dtype=torch.float32)
    return torch.istft(spec, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=win, length=length)
