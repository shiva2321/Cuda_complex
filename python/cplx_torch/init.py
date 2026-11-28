"""Complex weight initialization schemes (Trabelsi et al. 2018 & Unitary Haar)."""

from __future__ import annotations

import math
import torch


def _is_cbf16_tensor(t: torch.Tensor) -> bool:
    return t.dtype == torch.bfloat16 and t.ndim >= 1 and t.shape[-1] == 2


def _compute_fans(t: torch.Tensor) -> tuple[int, int]:
    shape = t.shape[:-1] if _is_cbf16_tensor(t) else t.shape
    if len(shape) < 2:
        fan = shape[0] if len(shape) == 1 else 1
        return fan, fan
    fan_in = shape[1]
    fan_out = shape[0]
    receptive = 1
    if len(shape) > 2:
        for s in shape[2:]:
            receptive *= s
    return fan_in * receptive, fan_out * receptive


def _write_complex_data(target: torch.Tensor, re: torch.Tensor, im: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        if _is_cbf16_tensor(target):
            target[..., 0].copy_(re.to(torch.bfloat16))
            target[..., 1].copy_(im.to(torch.bfloat16))
        else:
            target.copy_(torch.complex(re, im).to(target.dtype))
    return target


def _rayleigh_sample(shape: tuple[int, ...], sigma: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    # |W| ~ Rayleigh(sigma) = sigma * sqrt(-2 * log(U)), U in (0, 1]
    u = torch.rand(shape, device=device, dtype=torch.float32).clamp_min(1e-7)
    mag = sigma * torch.sqrt(-2.0 * torch.log(u))
    phase = torch.empty(shape, device=device, dtype=torch.float32).uniform_(-math.pi, math.pi)
    return mag * torch.cos(phase), mag * torch.sin(phase)


def complex_kaiming_normal_(tensor: torch.Tensor, mode: str = "fan_in", nonlinearity: str = "relu") -> torch.Tensor:
    """Trabelsi et al. complex Rayleigh-magnitude Kaiming initialization preserving phase isotropy."""
    fan_in, fan_out = _compute_fans(tensor)
    fan = fan_in if mode == "fan_in" else fan_out
    # E[|W|^2] = 2 * sigma^2 = gain^2 / fan -> for linear/modrelu Trabelsi uses sigma = 1 / sqrt(fan)
    gain_sq = 2.0 if nonlinearity == "relu" else 1.0
    sigma = math.sqrt(gain_sq / (2.0 * max(fan, 1)))
    lshape = tuple(tensor.shape[:-1]) if _is_cbf16_tensor(tensor) else tuple(tensor.shape)
    re, im = _rayleigh_sample(lshape, sigma, tensor.device)
    return _write_complex_data(tensor, re, im)


def complex_xavier_normal_(tensor: torch.Tensor, gain: float = 1.0) -> torch.Tensor:
    """Complex Rayleigh Glorot/Xavier initialization: 2 * sigma^2 = 2 * gain^2 / (fan_in + fan_out)."""
    fan_in, fan_out = _compute_fans(tensor)
    sigma = gain / math.sqrt(max(fan_in + fan_out, 1))
    lshape = tuple(tensor.shape[:-1]) if _is_cbf16_tensor(tensor) else tuple(tensor.shape)
    re, im = _rayleigh_sample(lshape, sigma, tensor.device)
    return _write_complex_data(tensor, re, im)


def complex_xavier_uniform_(tensor: torch.Tensor, gain: float = 1.0) -> torch.Tensor:
    """Uniform phase, Rayleigh-matched variance Glorot initialization."""
    fan_in, fan_out = _compute_fans(tensor)
    bound = gain * math.sqrt(3.0 / max(fan_in + fan_out, 1))
    lshape = tuple(tensor.shape[:-1]) if _is_cbf16_tensor(tensor) else tuple(tensor.shape)
    re = torch.empty(lshape, device=tensor.device, dtype=torch.float32).uniform_(-bound, bound)
    im = torch.empty(lshape, device=tensor.device, dtype=torch.float32).uniform_(-bound, bound)
    return _write_complex_data(tensor, re, im)


def complex_unitary_(tensor: torch.Tensor) -> torch.Tensor:
    """Haar-distributed complex unitary initialization via QR factorization (norm-preserving)."""
    is_bf16 = _is_cbf16_tensor(tensor)
    lshape = tuple(tensor.shape[:-1]) if is_bf16 else tuple(tensor.shape)
    if len(lshape) < 2:
        raise ValueError("complex_unitary_ requires at least 2D matrix")
    rows = lshape[0]
    cols = int(math.prod(lshape[1:]))
    flat_r = torch.randn((max(rows, cols), min(rows, cols)), device=tensor.device, dtype=torch.float32)
    flat_i = torch.randn((max(rows, cols), min(rows, cols)), device=tensor.device, dtype=torch.float32)
    z = torch.complex(flat_r, flat_i) * (1.0 / math.sqrt(2.0))
    q, r = torch.linalg.qr(z, mode="reduced")
    d = torch.diagonal(r, 0)
    ph = d / d.abs().clamp_min(1e-12)
    q = q * ph.unsqueeze(0)
    if rows < cols:
        q = q.mH
    q = q[:rows, :cols].reshape(lshape)
    return _write_complex_data(tensor, q.real, q.imag)
