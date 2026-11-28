"""Polar (phase-amplitude) complex quantization & low-bit linear layers.

Modes:
  - ``"polar8"`` (mode=0): 4-bit magnitude + 4-bit uniform phase packed into 1 ``uint8`` byte/element
    (8x compression vs ``complex64``) with per-group float32 max-magnitude scale.
  - ``"polar16"`` (mode=1): 8-bit magnitude + 8-bit uniform phase packed into 2 ``uint8`` bytes/element
    (4x compression vs ``complex64``).
  - ``"phase8"`` (mode=2): 8-bit uniform phase on the unit circle packed into 1 ``uint8`` byte/element
    (ideal for FHRR VSA hypervectors; 8x compression vs ``complex64``).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ._loader import load_native
from .device import use_cuda_native
from .functional import _cap, _current_stream_info, _ensure_complex_contiguous, complex_linear

_MODE_MAP = {"polar8": 0, "polar16": 1, "phase8": 2}


def _polar_quantize_cpu(z: torch.Tensor, group_size: int, mode_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    zf = z.to(torch.cfloat).contiguous()
    flat = zf.reshape(-1, group_size)
    ang = (torch.angle(flat) / (2.0 * math.pi)) % 1.0
    if mode_id == 2:
        scales = torch.ones(flat.shape[0], dtype=torch.float32, device=z.device)
        codes = (torch.round(ang * 256.0).to(torch.int64) & 255).to(torch.uint8)
        return codes.reshape(*z.shape), scales.reshape(*z.shape[:-1], z.shape[-1] // group_size)
    mag = flat.abs()
    scales = mag.amax(dim=-1)
    inv_s = torch.where(scales > 1e-12, 1.0 / scales.clamp_min(1e-12), torch.zeros_like(scales))
    mag_n = (mag * inv_s.unsqueeze(-1)).clamp(0.0, 1.0)
    if mode_id == 0:
        mq = torch.round(mag_n * 15.0).to(torch.int64).clamp(0, 15)
        pq = torch.round(ang * 16.0).to(torch.int64) & 15
        codes = ((mq << 4) | pq).to(torch.uint8).reshape(*z.shape)
    else:
        mq = torch.round(mag_n * 255.0).to(torch.int64).clamp(0, 255).to(torch.uint8)
        pq = (torch.round(ang * 256.0).to(torch.int64) & 255).to(torch.uint8)
        codes = torch.stack((mq, pq), dim=-1).reshape(*z.shape, 2)
    return codes, scales.reshape(*z.shape[:-1], z.shape[-1] // group_size)


def _polar_dequantize_cpu(codes: torch.Tensor, scales: torch.Tensor, group_size: int, mode_id: int, dtype: torch.dtype) -> torch.Tensor:
    out_shape = (*scales.shape[:-1], scales.shape[-1] * group_size)
    sc = scales.reshape(-1, 1)
    if mode_id == 0:
        c = codes.reshape(-1, group_size).to(torch.int32)
        mag = ((c >> 4).to(torch.float32) / 15.0) * sc
        ang = ((c & 15).to(torch.float32) / 16.0) * (2.0 * math.pi)
    elif mode_id == 1:
        c = codes.reshape(-1, group_size, 2).to(torch.float32)
        mag = (c[..., 0] / 255.0) * sc
        ang = (c[..., 1] / 256.0) * (2.0 * math.pi)
    else:
        c = codes.reshape(-1, group_size).to(torch.float32)
        mag = torch.ones_like(c)
        ang = (c / 256.0) * (2.0 * math.pi)
    return torch.polar(mag, ang).reshape(*out_shape).to(dtype)


def polar_quantize(
    z: torch.Tensor,
    group_size: int = 64,
    mode: str = "polar8",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a complex tensor in polar (phase-amplitude) coordinates.

    Returns ``(codes_uint8, scales_f32)``.
    """
    if mode not in _MODE_MAP:
        raise ValueError(f"mode must be one of {tuple(_MODE_MAP)}, got {mode!r}")
    if z.ndim < 1 or (z.shape[-1] % group_size) != 0:
        raise ValueError(f"Last dim ({z.shape[-1] if z.ndim else 0}) must be divisible by group_size={group_size}")
    mode_id = _MODE_MAP[mode]
    if not use_cuda_native(z):
        return _polar_quantize_cpu(z, group_size, mode_id)
    zc = _ensure_complex_contiguous(z, "z")
    scales_shape = (*zc.shape[:-1], zc.shape[-1] // group_size)
    codes_shape = (*zc.shape, 2) if mode_id == 1 else tuple(zc.shape)
    codes = torch.empty(codes_shape, dtype=torch.uint8, device=zc.device)
    scales = torch.empty(scales_shape, dtype=torch.float32, device=zc.device)
    sp, ds = _current_stream_info(zc.device)
    load_native().polar_quantize(_cap(zc, ds), _cap(codes, ds), _cap(scales, ds), int(group_size), mode_id, sp)
    return codes, scales


def polar_dequantize(
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 64,
    mode: str = "polar8",
    dtype: torch.dtype = torch.cfloat,
) -> torch.Tensor:
    """Dequantize polar ``(codes_uint8, scales_f32)`` back to a complex tensor."""
    if mode not in _MODE_MAP:
        raise ValueError(f"mode must be one of {tuple(_MODE_MAP)}, got {mode!r}")
    mode_id = _MODE_MAP[mode]
    if not use_cuda_native(codes):
        return _polar_dequantize_cpu(codes, scales, group_size, mode_id, dtype)
    cc = codes.contiguous()
    sc = scales.to(torch.float32).contiguous()
    out_shape = (*sc.shape[:-1], sc.shape[-1] * group_size)
    out = torch.empty(out_shape, dtype=dtype, device=cc.device)
    sp, ds = _current_stream_info(cc.device)
    load_native().polar_dequantize(_cap(cc, ds), _cap(sc, ds), _cap(out, ds), int(group_size), mode_id, sp)
    return out


class ComplexPolarQuantLinear(nn.Module):
    """Weight-only polar-quantized ComplexLinear (stores uint8 polar codes + float32 group scales).

    Reduces weight memory by ~4x (``polar16``) or ~7.5x (``polar8``) vs ``complex64``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        group_size: int = 64,
        mode: str = "polar8",
        precision: str = "auto",
    ) -> None:
        super().__init__()
        if in_features % group_size != 0:
            raise ValueError(f"in_features={in_features} must be divisible by group_size={group_size}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.mode = mode
        self.precision = precision
        w_init = torch.randn(out_features, in_features, dtype=torch.cfloat) * math.sqrt(1.0 / in_features)
        codes, scales = polar_quantize(w_init, group_size=self.group_size, mode=self.mode)
        self.register_buffer("weight_codes", codes)
        self.register_buffer("weight_scales", scales)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.cfloat))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_complex_linear(
        cls,
        linear: nn.Module,
        group_size: int = 64,
        mode: str = "polar8",
        precision: str = "auto",
    ) -> "ComplexPolarQuantLinear":
        w = linear.weight.detach()
        mod = cls(w.shape[1], w.shape[0], bias=(linear.bias is not None), group_size=group_size, mode=mode, precision=precision)
        codes, scales = polar_quantize(w, group_size=group_size, mode=mode)
        mod.weight_codes = codes
        mod.weight_scales = scales
        if linear.bias is not None:
            mod.bias = nn.Parameter(linear.bias.detach().clone())
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = polar_dequantize(
            self.weight_codes,
            self.weight_scales,
            group_size=self.group_size,
            mode=self.mode,
            dtype=x.dtype if x.is_complex() else torch.cfloat,
        )
        return complex_linear(x, w, self.bias, precision=self.precision)


__all__ = ["polar_quantize", "polar_dequantize", "ComplexPolarQuantLinear"]
