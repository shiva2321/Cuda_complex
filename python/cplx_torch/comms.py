"""5G/6G MIMO Equalization, OFDM Channel Estimation & RF Power Amplifier Digital Predistortion."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from . import _cpu_fallback as _cpu
from ._loader import load_native
from .device import use_cuda_native
from .functional import _cap, _current_stream_info, _ensure_complex_contiguous


def mimo_mmse_equalize(
    H: torch.Tensor,
    y: torch.Tensor,
    noise_var: float = 1e-2,
    use_fused_small: bool = True,
) -> torch.Tensor:
    """Solve batched MIMO MMSE equalization: (H^H H + noise_var * I)^{-1} H^H y.

    H: [..., R, K] channel matrices, y: [..., R, M] (or [..., R]) received vectors.
    Dispatches 1 <= K <= 16 to our single-pass warp-parallel shared-memory Cholesky CUDA kernel.
    """
    squeeze_last = (y.ndim == H.ndim - 1)
    y_mat = y.unsqueeze(-1) if squeeze_last else y
    if not use_cuda_native(H):
        Hc = H.resolve_conj().contiguous()
        yc = y_mat.resolve_conj().contiguous()
        K = Hc.shape[-1]
        Hh = Hc.conj().transpose(-2, -1)
        G = torch.matmul(Hh, Hc)
        eye = torch.eye(K, dtype=G.dtype, device=G.device)
        rhs = torch.matmul(Hh, yc)
        res = torch.linalg.solve(G + float(noise_var) * eye, rhs)
        return res.squeeze(-1) if squeeze_last else res
    Hc = _ensure_complex_contiguous(H, "H")
    yc = _ensure_complex_contiguous(y_mat, "y")
    batch_shape = Hc.shape[:-2]
    R, K = Hc.shape[-2], Hc.shape[-1]
    M = yc.shape[-1]

    if use_fused_small and 1 <= K <= 16 and Hc.dtype in (torch.complex32, torch.complex64, torch.complex128):
        H3 = Hc.reshape(-1, R, K)
        y3 = yc.reshape(-1, R, M)
        out = torch.empty((H3.shape[0], K, M), dtype=Hc.dtype, device=Hc.device)
        sp, ds = _current_stream_info(Hc.device)
        load_native().hermitian_gram_solve(_cap(H3, ds), _cap(y3, ds), _cap(out, ds), float(noise_var), sp)
        res = out.reshape(*batch_shape, K, M)
    else:
        Hh = Hc.conj().transpose(-2, -1)
        G = torch.matmul(Hh, Hc)
        eye = torch.eye(K, dtype=G.dtype, device=G.device)
        rhs = torch.matmul(Hh, yc)
        res = torch.linalg.solve(G + float(noise_var) * eye, rhs)
    return res.squeeze(-1) if squeeze_last else res


def ofdm_channel_ls(rx_pilots: torch.Tensor, tx_pilots: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Zero-forcing / Least-Squares OFDM pilot channel estimate H = Y * conj(X) / (|X|^2 + eps)."""
    denom = (tx_pilots.real.pow(2) + tx_pilots.imag.pow(2)) + eps
    return (rx_pilots * tx_pilots.conj()) / denom


class _RFMemoryPolyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, coef: torch.Tensor) -> torch.Tensor:
        xc = _ensure_complex_contiguous(x, "x")
        cc = _ensure_complex_contiguous(coef, "coef")
        x2 = xc.reshape(-1, xc.shape[-1])
        out = torch.empty_like(x2)
        sp, ds = _current_stream_info(xc.device)
        load_native().rf_memory_poly_fwd(_cap(x2, ds), _cap(cc, ds), _cap(out, ds), sp)
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(x2, cc)
        ctx.orig_shape = xc.shape
        return out.reshape(xc.shape)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        x2, cc = ctx.saved_tensors
        gc = _ensure_complex_contiguous(grad_out, "grad_out").reshape(x2.shape)
        gx = torch.empty_like(x2) if ctx.needs_input_grad[0] else None
        gcoef = torch.empty_like(cc) if ctx.needs_input_grad[1] else None
        sp, ds = _current_stream_info(gc.device)
        load_native().rf_memory_poly_bwd(_cap(gc, ds), _cap(x2, ds), _cap(cc, ds), _cap(gx, ds), _cap(gcoef, ds), sp)
        return (gx.reshape(ctx.orig_shape) if gx is not None else None), gcoef


def rf_memory_polynomial(x: torch.Tensor, coef: torch.Tensor) -> torch.Tensor:
    """Fused RF DPD Memory Polynomial: sum_m x[t-m] * sum_p coef[m, p] * |x[t-m]|^{2p}."""
    if not use_cuda_native(x):
        return _cpu.rf_memory_polynomial(x, coef)
    return _RFMemoryPolyFn.apply(x, coef)


class RFMemoryPolynomial(nn.Module):
    """Differentiable Digital Predistortion (DPD) / RF Power Amplifier nonlinearity layer."""

    def __init__(self, memory_depth: int = 5, nonlinear_orders: int = 4, dtype: torch.dtype = torch.complex64) -> None:
        super().__init__()
        self.memory_depth = int(memory_depth)
        self.nonlinear_orders = int(nonlinear_orders)
        c = torch.zeros((self.memory_depth, self.nonlinear_orders), dtype=dtype)
        c[0, 0] = 1.0 + 0.0j
        self.coef = nn.Parameter(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rf_memory_polynomial(x, self.coef)
