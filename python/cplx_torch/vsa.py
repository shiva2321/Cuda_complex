"""GPU-accelerated VSA / Hyperdimensional Computing ops (FHRR & HRR)."""

from __future__ import annotations

from typing import Any

import torch

from . import _cpu_fallback as _cpu
from ._loader import load_native
from .device import use_cuda_native
from .functional import _cap, _current_stream_info, _ensure_complex_contiguous


def fhrr_bind(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a * b


def fhrr_unbind(bound: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    return bound * key.conj()


class _FHRRStackOpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, stack: torch.Tensor, dim: int, normalize: bool, eps: float) -> torch.Tensor:
        dim_pos = dim if dim >= 0 else stack.ndim + dim
        moved = stack.movedim(dim_pos, -2).contiguous()
        out = torch.empty((*moved.shape[:-2], moved.shape[-1]), dtype=moved.dtype, device=moved.device)
        sp, ds = _current_stream_info(moved.device)
        if normalize:
            load_native().fhrr_bundle_norm(_cap(moved, ds), _cap(out, ds), float(eps), sp)
        else:
            load_native().fhrr_multibind(_cap(moved, ds), _cap(out, ds), sp)
        return out


def fhrr_bundle(stack: torch.Tensor, dim: int = -2, normalize: bool = True, eps: float = 1e-8) -> torch.Tensor:
    """Bundle multiple FHRR hypervectors along `dim` cleanly with fused unit-circle normalization."""
    if not normalize:
        return stack.sum(dim=dim)
    if not use_cuda_native(stack):
        return _cpu.fhrr_bundle_norm(stack, dim=dim, eps=eps)
    return _FHRRStackOpFn.apply(stack, dim, True, eps)


def fhrr_multibind(stack: torch.Tensor, dim: int = -2) -> torch.Tensor:
    """Bind K FHRR hypervectors along `dim` in a single fused kernel."""
    if not use_cuda_native(stack):
        return _cpu.fhrr_multibind(stack, dim=dim)
    return _FHRRStackOpFn.apply(stack, dim, False, 0.0)


def fhrr_fractional_power(z: torch.Tensor, alpha: torch.Tensor | float) -> torch.Tensor:
    """Fractional power encoding z^alpha = exp(i * alpha * angle(z)) in one fused kernel."""
    if not use_cuda_native(z):
        return _cpu.fhrr_power(z, alpha)
    zc = _ensure_complex_contiguous(z, "z")
    a_t = (
        alpha.to(torch.float32).contiguous()
        if isinstance(alpha, torch.Tensor)
        else torch.tensor([float(alpha)], dtype=torch.float32, device=zc.device)
    )
    out = torch.empty_like(zc)
    sp, ds = _current_stream_info(zc.device)
    load_native().fhrr_power(_cap(zc, ds), _cap(a_t, ds), _cap(out, ds), sp)
    return out


def fhrr_row_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if not use_cuda_native(x):
        return _cpu.row_norm(x, eps=eps)
    xc = _ensure_complex_contiguous(x, "x")
    out = torch.empty(xc.shape[:-1], dtype=torch.float32, device=xc.device)
    sp, ds = _current_stream_info(xc.device)
    load_native().row_norm(_cap(xc.view(-1, xc.shape[-1]), ds), _cap(out.view(-1), ds), float(eps), sp)
    return out


def fhrr_dot_similarity(queries: torch.Tensor, keys: torch.Tensor, use_bf16: bool = False) -> torch.Tensor:
    """Exact Re(queries @ keys^H) computed as single zero-copy real matmul (half FLOPs of complex GEMM)."""
    q2 = torch.view_as_real(queries.resolve_conj().contiguous()).reshape(-1, queries.shape[-1] * 2)
    k2 = torch.view_as_real(keys.resolve_conj().contiguous()).reshape(-1, keys.shape[-1] * 2)
    if use_bf16:
        out = torch.matmul(q2.to(torch.bfloat16), k2.to(torch.bfloat16).t()).float()
    else:
        out = torch.matmul(q2, k2.t())
    out_shape = (*queries.shape[:-1], *keys.shape[:-1])
    return out.reshape(out_shape)


def fhrr_cosine_similarity(
    queries: torch.Tensor, keys: torch.Tensor, eps: float = 1e-8, use_bf16: bool = False
) -> torch.Tensor:
    """Fast GPU cosine similarity avoiding torchhd's 4M wasted half-GEMM and GPU-CPU stalls."""
    dots = fhrr_dot_similarity(queries, keys, use_bf16=use_bf16)
    qn = fhrr_row_norm(queries, eps=eps).unsqueeze(-1)
    kn = fhrr_row_norm(keys, eps=eps).reshape(1, *keys.shape[:-1])
    return dots / (qn * kn)


def fhrr_cleanup(
    query: torch.Tensor, codebook: torch.Tensor, eps: float = 1e-8, use_bf16: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nearest-neighbor associative memory cleanup against unit-circle FHRR codebook."""
    sims = fhrr_cosine_similarity(query, codebook, eps=eps, use_bf16=use_bf16)
    best_sim, best_idx = sims.max(dim=-1)
    return best_idx, best_sim, codebook[best_idx]


def hrr_bind(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Real HRR circular convolution via rfft/irfft (~half FFT work vs full complex fft)."""
    return torch.fft.irfft(torch.fft.rfft(a, dim=-1) * torch.fft.rfft(b, dim=-1), n=a.shape[-1], dim=-1)


def hrr_unbind(bound: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """Real HRR circular correlation unbinding via rfft * conj(rfft) -> irfft."""
    return torch.fft.irfft(torch.fft.rfft(bound, dim=-1) * torch.fft.rfft(key, dim=-1).conj(), n=bound.shape[-1], dim=-1)
