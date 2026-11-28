"""Spectral / FNO layers and Hermitian Complex Attention (Flash + Modulus)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _cpu_fallback as _cpu
from ._loader import load_native
from .device import supports_bf16_tensor_cores, use_cuda_native
from .functional import (
    _cap,
    _current_stream_info,
    _ensure_complex_contiguous,
    _matmul_precision_scope,
    combine_3m,
    combine_4m,
    split_3m,
    split_to_planar,
)


class _SpectralGather2dFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x_ft: torch.Tensor, m1: int, m2: int) -> torch.Tensor:
        xc = _ensure_complex_contiguous(x_ft, "x_ft")
        B, C, H, W_half = xc.shape
        out = torch.empty((2 * m1 * m2, B, C), dtype=xc.dtype, device=xc.device)
        sp, ds = _current_stream_info(xc.device)
        load_native().spectral_gather_2d(_cap(xc, ds), _cap(out, ds), int(m1), int(m2), sp)
        ctx.in_shape = (B, C, H, W_half)
        ctx.m1 = int(m1)
        ctx.m2 = int(m2)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        B, C, H, W_half = ctx.in_shape
        gx = torch.empty((B, C, H, W_half), dtype=gc.dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().spectral_scatter_2d(_cap(gc, ds), _cap(gx, ds), ctx.m1, ctx.m2, sp)
        return gx, None, None


class _SpectralScatter2dFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, modes: torch.Tensor, height: int, width_half: int, m1: int, m2: int) -> torch.Tensor:
        mc = _ensure_complex_contiguous(modes, "modes")
        _, B, C = mc.shape
        out = torch.empty((B, C, int(height), int(width_half)), dtype=mc.dtype, device=mc.device)
        sp, ds = _current_stream_info(mc.device)
        load_native().spectral_scatter_2d(_cap(mc, ds), _cap(out, ds), int(m1), int(m2), sp)
        ctx.m1 = int(m1)
        ctx.m2 = int(m2)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        B, C, _, _ = gc.shape
        gm = torch.empty((2 * ctx.m1 * ctx.m2, B, C), dtype=gc.dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().spectral_gather_2d(_cap(gc, ds), _cap(gm, ds), ctx.m1, ctx.m2, sp)
        return gm, None, None, None, None


def spectral_gather_2d(x_ft: torch.Tensor, m1: int, m2: int) -> torch.Tensor:
    if not use_cuda_native(x_ft):
        return _cpu.spectral_gather_2d(x_ft, m1, m2)
    return _SpectralGather2dFn.apply(x_ft, m1, m2)


def spectral_scatter_2d(modes: torch.Tensor, height: int, width_half: int, m1: int, m2: int) -> torch.Tensor:
    if not use_cuda_native(modes):
        return _cpu.spectral_scatter_2d(modes, height, width_half, m1, m2)
    return _SpectralScatter2dFn.apply(modes, height, width_half, m1, m2)


class _Batched4MBmmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, modes: torch.Tensor, weight: torch.Tensor, real_dtype: torch.dtype) -> torch.Tensor:
        mr, mi = split_to_planar(modes, real_dtype)
        wr, wi = split_to_planar(weight, real_dtype)
        p_rr = torch.bmm(mr, wr)
        p_ii = torch.bmm(mi, wi)
        p_ri = torch.bmm(mr, wi)
        p_ir = torch.bmm(mi, wr)
        out = combine_4m(p_rr, p_ii, p_ri, p_ir, modes.dtype)
        ctx.save_for_backward(mr, mi, wr, wi)
        ctx.real_dtype = real_dtype
        ctx.m_dtype = modes.dtype
        ctx.w_dtype = weight.dtype
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        mr, mi, wr, wi = ctx.saved_tensors
        gr, gi = split_to_planar(grad_out, ctx.real_dtype)
        gm = gw = None
        if ctx.needs_input_grad[0]:
            wrt, neg_wit = wr.transpose(-2, -1), -wi.transpose(-2, -1)
            gm = combine_4m(
                torch.bmm(gr, wrt), torch.bmm(gi, neg_wit),
                torch.bmm(gr, neg_wit), torch.bmm(gi, wrt),
                ctx.m_dtype,
            )
        if ctx.needs_input_grad[1]:
            mrt, neg_mit = mr.transpose(-2, -1), -mi.transpose(-2, -1)
            gw = combine_4m(
                torch.bmm(mrt, gr), torch.bmm(neg_mit, gi),
                torch.bmm(mrt, gi), torch.bmm(neg_mit, gr),
                ctx.w_dtype,
            )
        return gm, gw, None


class _Batched3MBmmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, modes: torch.Tensor, weight: torch.Tensor, real_dtype: torch.dtype) -> torch.Tensor:
        mr, mi, ms = split_3m(modes, real_dtype, conj=False)
        wr, wi, ws = split_3m(weight, real_dtype, conj=False)
        p1 = torch.bmm(mr, wr)
        p2 = torch.bmm(mi, wi)
        p3 = torch.bmm(ms, ws)
        out = combine_3m(p1, p2, p3, modes.dtype)
        ctx.save_for_backward(mr, mi, wr, wi)
        ctx.real_dtype = real_dtype
        ctx.m_dtype = modes.dtype
        ctx.w_dtype = weight.dtype
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        mr, mi, wr, wi = ctx.saved_tensors
        gr, gi = split_to_planar(grad_out, ctx.real_dtype)
        gm = gw = None
        if ctx.needs_input_grad[0]:
            wrt, neg_wit = wr.transpose(-2, -1), -wi.transpose(-2, -1)
            gm = combine_3m(
                torch.bmm(gr, wrt), torch.bmm(gi, neg_wit),
                torch.bmm(gr + gi, wrt + neg_wit),
                ctx.m_dtype,
            )
        if ctx.needs_input_grad[1]:
            mrt, neg_mit = mr.transpose(-2, -1), -mi.transpose(-2, -1)
            gw = combine_3m(
                torch.bmm(mrt, gr), torch.bmm(neg_mit, gi),
                torch.bmm(mrt + neg_mit, gr + gi),
                ctx.w_dtype,
            )
        return gm, gw, None


class ComplexSpectralConv2d(nn.Module):
    """2D Fourier Neural Operator spectral convolution accelerated with fused mode gather/scatter."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int,
        modes2: int,
        precision: str = "cfloat",
        fft_fp16: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)
        self.precision = precision
        self.fft_fp16 = bool(fft_fp16)
        scale = 1.0 / (self.in_channels * self.out_channels)
        self.weight = nn.Parameter(
            torch.complex(
                scale * torch.randn(2 * self.modes1 * self.modes2, self.in_channels, self.out_channels),
                scale * torch.randn(2 * self.modes1 * self.modes2, self.in_channels, self.out_channels),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2], x.shape[-1]
        is_c = x.is_complex()
        can_fp16_fft = (
            self.fft_fp16 and x.is_cuda and (H & (H - 1) == 0) and (W & (W - 1) == 0) and not is_c
        )
        x_in = x.half() if can_fp16_fft else x
        x_ft = torch.fft.fft2(x_in, dim=(-2, -1)) if is_c else torch.fft.rfft2(x_in, dim=(-2, -1))
        modes = spectral_gather_2d(x_ft, self.modes1, self.modes2)
        p = self.precision.lower()
        if p in ("bf16", "fp16", "fp16_fast", "3m_bf16", "3m_fp16", "3m_fp16_fast", "3m_tf32", "3m_f32"):
            mode_3m = p.startswith("3m_")
            sub = p[3:] if mode_3m else p
            rd_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp16_fast": torch.float16, "tf32": torch.float32, "f32": torch.float32}
            rd = rd_map[sub]
            if rd == torch.bfloat16 and x.is_cuda and not supports_bf16_tensor_cores(x.device):
                rd = torch.float16
            allow_tf32 = True if sub == "tf32" else (False if sub == "f32" else None)
            fp16_red = True if sub == "fp16_fast" else (False if sub == "fp16" else None)
            with _matmul_precision_scope(allow_tf32=allow_tf32, fp16_reduced=fp16_red):
                if mode_3m:
                    out_modes = _Batched3MBmmFn.apply(modes, self.weight, rd)
                else:
                    out_modes = _Batched4MBmmFn.apply(modes, self.weight, rd)
        elif modes.dtype == torch.complex32:
            out_modes = _Batched3MBmmFn.apply(modes, self.weight, torch.float16)
        else:
            out_modes = torch.bmm(modes, self.weight)
        out_ft = spectral_scatter_2d(out_modes, H, x_ft.shape[-1], self.modes1, self.modes2)
        if is_c:
            return torch.fft.ifft2(out_ft, s=(H, W), dim=(-2, -1))
        y = torch.fft.irfft2(out_ft, s=(H, W), dim=(-2, -1))
        return y.to(x.dtype) if can_fp16_fft else y


class ComplexSpectralConv1d(nn.Module):
    """1D FNO spectral convolution over low Fourier modes."""

    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes = int(modes)
        scale = 1.0 / (self.in_channels * self.out_channels)
        self.weight = nn.Parameter(
            torch.complex(
                scale * torch.randn(self.modes, self.in_channels, self.out_channels),
                scale * torch.randn(self.modes, self.in_channels, self.out_channels),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[-1]
        is_c = x.is_complex()
        x_ft = torch.fft.fft(x, dim=-1) if is_c else torch.fft.rfft(x, dim=-1)
        m_low = x_ft[..., : self.modes].permute(2, 0, 1).contiguous()  # [M, B, Cin]
        out_low = torch.bmm(m_low, self.weight).permute(1, 2, 0)       # [B, Cout, M]
        out_ft = torch.zeros(x.shape[0], self.out_channels, x_ft.shape[-1], dtype=torch.cfloat, device=x.device)
        out_ft[..., : self.modes] = out_low
        return torch.fft.ifft(out_ft, n=L, dim=-1) if is_c else torch.fft.irfft(out_ft, n=L, dim=-1)


class _ComplexAttnAbsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, causal: bool, wmma_bits: int) -> torch.Tensor:
        qc = _ensure_complex_contiguous(q, "q")
        kc = _ensure_complex_contiguous(k, "k")
        vc = _ensure_complex_contiguous(v, "v")
        out = torch.empty_like(qc)
        need_grad = any(ctx.needs_input_grad[:3])
        lse = torch.empty(qc.shape[0], qc.shape[1], qc.shape[2], dtype=torch.float32, device=qc.device) if need_grad else None
        sp, ds = _current_stream_info(qc.device)
        flags = (1 if causal else 0) | int(wmma_bits)
        load_native().attn_abs_fwd_lse(
            _cap(qc, ds), _cap(kc, ds), _cap(vc, ds), _cap(out, ds),
            _cap(lse, ds) if lse is not None else None,
            float(scale), flags, sp,
        )
        if need_grad:
            ctx.save_for_backward(qc, kc, vc, out, lse)
        ctx.scale = float(scale)
        ctx.causal = bool(causal)
        ctx.flags = flags
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None, None]:
        qc, kc, vc, out, lse = ctx.saved_tensors
        goc = _ensure_complex_contiguous(grad_out, "grad_out")
        B, H, S, D = qc.shape
        gq = torch.empty_like(qc) if ctx.needs_input_grad[0] else None
        gk = torch.empty_like(kc) if ctx.needs_input_grad[1] else None
        gv = torch.empty_like(vc) if ctx.needs_input_grad[2] else None

        # Use O(1)-VRAM tiled WMMA FlashAttention-2 backward when WMMA mode is requested and eligible
        use_wmma_bwd = (
            (ctx.flags & (2 | 4 | 8)) != 0
            and qc.dtype != torch.cdouble
            and (D % 16 == 0)
            and 16 <= D <= 128
        )
        if use_wmma_bwd:
            sp, ds = _current_stream_info(qc.device)
            load_native().attn_abs_bwd(
                _cap(qc, ds), _cap(kc, ds), _cap(vc, ds), _cap(out, ds), _cap(lse, ds), _cap(goc, ds),
                _cap(gq, ds) if gq is not None else None,
                _cap(gk, ds) if gk is not None else None,
                _cap(gv, ds) if gv is not None else None,
                ctx.scale, ctx.flags, sp,
            )
            return gq, gk, gv, None, None, None

        # Chunked exact recompute fallback for abs_simt, cdouble, or non-multiple D
        if gq is not None:
            gq.zero_()
        if gk is not None:
            gk.zero_()
        if gv is not None:
            gv.zero_()
        chunk = min(S, 128)
        for q0 in range(0, S, chunk):
            q1 = min(q0 + chunk, S)
            with torch.enable_grad():
                qi = qc[:, :, q0:q1, :].detach().requires_grad_(True)
                kt_req = kc.detach().requires_grad_(ctx.needs_input_grad[1])
                vt_req = vc.detach().requires_grad_(ctx.needs_input_grad[2])
                scores = torch.matmul(qi, kt_req.transpose(-2, -1).conj()).abs() * ctx.scale
                if ctx.causal:
                    q_idx = torch.arange(q0, q1, device=qc.device)[:, None]
                    k_idx = torch.arange(S, device=qc.device)[None, :]
                    scores = scores.masked_fill(k_idx > q_idx, float("-inf"))
                probs = F.softmax(scores, dim=-1).to(vc.dtype)
                oi = torch.matmul(probs, vt_req)
                loss = (oi * goc[:, :, q0:q1, :].conj()).real.sum()
                grads = torch.autograd.grad(
                    loss,
                    [t for t, need in zip((qi, kt_req, vt_req), ctx.needs_input_grad[:3]) if need],
                )
            g_iter = iter(grads)
            if ctx.needs_input_grad[0]:
                gq[:, :, q0:q1, :] = next(g_iter)
            if ctx.needs_input_grad[1]:
                gk += next(g_iter)
            if ctx.needs_input_grad[2]:
                gv += next(g_iter)
        return gq, gk, gv, None, None, None


def complex_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    score_mode: str = "real",
    causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """Complex Scaled Dot-Product Attention ([B, H, S, D]).

    score_mode:
      - 'real':           softmax(Re(Q K^H) * scale) @ V, zero-copy packed through Flash SDPA
      - 'abs':            softmax(|Q K^H| * scale) @ V via chunked Hermitian scores + real-packed P @ V
      - 'abs_flash':      O(1)-VRAM TF32 WMMA Flash Modulus Attention fwd + tiled WMMA bwd (sm_80+)
      - 'abs_flash_fp16': O(1)-VRAM FP16 16x16x16 WMMA Flash Modulus Attention fwd + bwd (sm_75+)
      - 'abs_flash_bf16': O(1)-VRAM BF16 16x16x16 WMMA Flash Modulus Attention fwd + bwd (sm_80+)
      - 'abs_simt':       O(1)-VRAM exact FP32 SIMT tiled CUDA kernel
    """
    D = q.shape[-1]
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    if score_mode == "real":
        q2 = torch.view_as_real(q.resolve_conj().contiguous()).reshape(*q.shape[:-1], 2 * D)
        k2 = torch.view_as_real(k.resolve_conj().contiguous()).reshape(*k.shape[:-1], 2 * D)
        v2 = torch.view_as_real(v.resolve_conj().contiguous()).reshape(*v.shape[:-1], 2 * D)
        out2 = F.scaled_dot_product_attention(q2, k2, v2, is_causal=causal, scale=sc)
        return torch.view_as_complex(out2.reshape(*q.shape[:-1], D, 2).contiguous())
    if score_mode == "abs":
        # Uses cuBLAS for Q @ K^H in query chunks and avoids casting real P to complex before P @ V (2x fewer V FLOPs).
        S = q.shape[-2]
        chunk_q = S if S <= 512 else 256
        k_t_conj = k.transpose(-2, -1).conj()
        v2 = torch.view_as_real(v.resolve_conj().contiguous()).reshape(*v.shape[:-1], 2 * D)
        if S <= chunk_q:
            scores = torch.matmul(q, k_t_conj).abs() * sc
            if causal:
                mask = torch.triu(torch.ones(S, S, dtype=torch.bool, device=q.device), diagonal=1)
                scores = scores.masked_fill(mask, float("-inf"))
            probs = F.softmax(scores, dim=-1)
            out2 = torch.matmul(probs, v2)
            return torch.view_as_complex(out2.reshape(*q.shape[:-1], D, 2).contiguous())
        out_chunks = []
        for q0 in range(0, S, chunk_q):
            q1 = min(q0 + chunk_q, S)
            sc_i = torch.matmul(q[..., q0:q1, :], k_t_conj).abs() * sc
            if causal:
                q_idx = torch.arange(q0, q1, device=q.device)[:, None]
                k_idx = torch.arange(S, device=q.device)[None, :]
                sc_i = sc_i.masked_fill(k_idx > q_idx, float("-inf"))
            probs_i = F.softmax(sc_i, dim=-1)
            out2_i = torch.matmul(probs_i, v2)
            out_chunks.append(torch.view_as_complex(out2_i.reshape(*q.shape[:-2], q1 - q0, D, 2).contiguous()))
        return torch.cat(out_chunks, dim=-2)
    if score_mode in ("abs_flash", "abs_flash_fp16", "abs_flash_bf16", "abs_simt"):
        if not use_cuda_native(q):
            return complex_attention(q, k, v, score_mode="abs", causal=causal, scale=sc)
        wmma_bits = {
            "abs_simt": 0,
            "abs_flash": 2,
            "abs_flash_fp16": 4,
            "abs_flash_bf16": 8,
        }[score_mode]
        return _ComplexAttnAbsFn.apply(q, k, v, sc, causal, wmma_bits)
    raise ValueError(
        f"Unknown score_mode={score_mode!r}; expected 'real', 'abs', 'abs_flash', "
        f"'abs_flash_fp16', 'abs_flash_bf16', or 'abs_simt'"
    )


class ComplexAttention(nn.Module):
    """Multi-head complex attention block combining Hermitian attention + complex projections."""

    def __init__(self, d_model: int, num_heads: int, score_mode: str = "real", bias: bool = True) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.score_mode = score_mode
        self.q_proj = nn.Linear(d_model, d_model, bias=bias, dtype=torch.cfloat)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias, dtype=torch.cfloat)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias, dtype=torch.cfloat)
        self.o_proj = nn.Linear(d_model, d_model, bias=bias, dtype=torch.cfloat)

    def forward(self, x: torch.Tensor, causal: bool = False) -> torch.Tensor:
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        k = self.k_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        v = self.v_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        ctx = complex_attention(q, k, v, score_mode=self.score_mode, causal=causal)
        return self.o_proj(ctx.transpose(1, 2).reshape(B, S, self.d_model))


def spectral_filter_1d(x: torch.Tensor, h_ft: torch.Tensor) -> torch.Tensor:
    """Fused 1D circular spectral convolution ``IFFT(FFT(x) * h_ft)`` along the last axis.

    For CUDA ``[B, C, L]`` inputs with ``L in {32, 64, 128, 256, 512, 1024}``, executes a
    single-pass shared-memory Radix-2 FFT -> pointwise complex multiply -> IFFT kernel
    with zero intermediate global-memory round-trips and full autograd support.
    Falls back to ``torch.fft.ifft(torch.fft.fft(x, dim=-1) * h_ft, dim=-1)`` for other
    lengths or CPU tensors.
    """
    from ._custom_ops import register_custom_ops

    register_custom_ops()
    if hasattr(torch.ops, "cplx_torch") and hasattr(torch.ops.cplx_torch, "spectral_filter_1d"):
        if x.ndim == 3:
            return torch.ops.cplx_torch.spectral_filter_1d(x, h_ft)
        if x.ndim == 2 and h_ft.ndim <= 2:
            return torch.ops.cplx_torch.spectral_filter_1d(x.unsqueeze(0), h_ft).squeeze(0)
    return torch.fft.ifft(torch.fft.fft(x, dim=-1) * h_ft.to(device=x.device, dtype=x.dtype), dim=-1)


class ComplexSpectralFilter1d(nn.Module):
    """Learnable per-channel 1D complex spectral filter ``y = IFFT(FFT(x) * H)``.

    Uses the fused shared-memory Radix-2 kernel on CUDA for ``L in {32..1024}``.
    """

    def __init__(self, channels: int, length: int) -> None:
        super().__init__()
        self.channels = int(channels)
        self.length = int(length)
        self.weight = nn.Parameter(
            torch.complex(
                torch.ones(self.channels, self.length, dtype=torch.float32),
                torch.zeros(self.channels, self.length, dtype=torch.float32),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return spectral_filter_1d(x, self.weight)
