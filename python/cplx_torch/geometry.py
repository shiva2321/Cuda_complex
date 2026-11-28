"""Complex, Hyperbolic, Conformal, Projective, and Hypercomplex GPU Geometry."""

from __future__ import annotations

import torch

from . import _cpu_fallback as _cpu
from ._loader import load_native
from .device import use_cuda_native
from .functional import _cap, _current_stream_info, _ensure_complex_contiguous


def mobius(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Overflow-safe Mobius / fractional linear transformation (az + b) / (cz + d) on GPU."""
    if not use_cuda_native(z):
        return _cpu.mobius(a, b, c, d, z)
    zc = _ensure_complex_contiguous(z, "z")
    ac = _ensure_complex_contiguous(a, "a")
    bc = _ensure_complex_contiguous(b, "b")
    cc = _ensure_complex_contiguous(c, "c")
    dc = _ensure_complex_contiguous(d, "d")
    out = torch.empty_like(zc)
    sp, ds = _current_stream_info(zc.device)
    load_native().mobius_eval(_cap(ac, ds), _cap(bc, ds), _cap(cc, ds), _cap(dc, ds), _cap(zc, ds), _cap(out, ds), sp)
    return out


def poincare_add(u: torch.Tensor, v: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    """Poincare disk Mobius addition u (+)_c v = (u + v) / (1 + c conj(u) v)."""
    if not use_cuda_native(u):
        return _cpu.poincare_add(u, v, curvature=curvature)
    uc = _ensure_complex_contiguous(u, "u")
    vc = _ensure_complex_contiguous(v, "v")
    out = torch.empty_like(uc)
    sp, ds = _current_stream_info(uc.device)
    load_native().poincare_add(_cap(uc, ds), _cap(vc, ds), _cap(out, ds), float(curvature), sp)
    return out


def poincare_dist_matrix(u: torch.Tensor, v: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    """Tiled zero-intermediate pairwise Poincare disk geodesic distance matrix [N, M]."""
    if not use_cuda_native(u):
        return _cpu.poincare_dist_matrix(u, v, curvature=curvature)
    uc = _ensure_complex_contiguous(u, "u").view(-1)
    vc = _ensure_complex_contiguous(v, "v").view(-1)
    out = torch.empty((uc.shape[0], vc.shape[0]), dtype=torch.float32, device=uc.device)
    sp, ds = _current_stream_info(uc.device)
    load_native().poincare_dist_matrix(_cap(uc, ds), _cap(vc, ds), _cap(out, ds), float(curvature), sp)
    return out


def fubini_study_cp1_matrix(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """Tiled pairwise Fubini-Study metric atan2(|z1 - z2|, |1 + conj(z1) * z2|) on CP^1."""
    if not use_cuda_native(z1):
        return _cpu.fubini_study_cp1_matrix(z1, z2)
    u1 = _ensure_complex_contiguous(z1, "z1").view(-1)
    u2 = _ensure_complex_contiguous(z2, "z2").view(-1)
    out = torch.empty((u1.shape[0], u2.shape[0]), dtype=torch.float32, device=u1.device)
    sp, ds = _current_stream_info(u1.device)
    load_native().fubini_study_cp1_matrix(_cap(u1, ds), _cap(u2, ds), _cap(out, ds), sp)
    return out


def fubini_study_cpn_matrix(u: torch.Tensor, v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Pairwise Fubini-Study distance acos(|<u, v>| / (||u|| ||v||)) in CP^n using 4M/GEMM."""
    un = u / (torch.linalg.vector_norm(u, dim=-1, keepdim=True) + eps)
    vn = v / (torch.linalg.vector_norm(v, dim=-1, keepdim=True) + eps)
    overlap = torch.matmul(un, vn.conj().transpose(-2, -1)).abs().clamp_max(1.0)
    return torch.acos(overlap)


def cayley_to_uhp(z: torch.Tensor) -> torch.Tensor:
    """Conformal Cayley map from unit disk D to upper half-plane H."""
    one = torch.ones((1,), dtype=z.dtype, device=z.device)
    i_u = torch.tensor([1.0j], dtype=z.dtype, device=z.device)
    return mobius(i_u, i_u, -one, one, z)


def cayley_to_disk(w: torch.Tensor) -> torch.Tensor:
    """Conformal inverse Cayley map from upper half-plane H to unit disk D."""
    one = torch.ones((1,), dtype=w.dtype, device=w.device)
    i_u = torch.tensor([1.0j], dtype=w.dtype, device=w.device)
    return mobius(one, -i_u, one, i_u, w)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Fused GPU Hamilton product for batches of quaternions [..., 4] (w, x, y, z)."""
    if not use_cuda_native(q1):
        return _cpu.quat_mul(q1, q2)
    a = q1.contiguous()
    b = q2.contiguous()
    out = torch.empty_like(a)
    sp, ds = _current_stream_info(a.device)
    load_native().quat_mul(_cap(a, ds), _cap(b, ds), _cap(out, ds), sp)
    return out


def quat_rotate(q: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Fused GPU quaternion 3D rotation [..., 4] x [..., 3] -> [..., 3]."""
    if not use_cuda_native(q):
        return _cpu.quat_rotate(q, vec)
    qc = q.contiguous()
    vc = vec.contiguous()
    out = torch.empty_like(vc)
    sp, ds = _current_stream_info(qc.device)
    load_native().quat_rotate(_cap(qc, ds), _cap(vc, ds), _cap(out, ds), sp)
    return out


def quat_slerp(q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
    """Fused GPU Spherical Linear Interpolation (SLERP) for unit quaternions [..., 4]."""
    if not use_cuda_native(q0):
        return _cpu.quat_slerp(q0, q1, t)
    a = q0.contiguous()
    b = q1.contiguous()
    t_t = (
        t.to(a.dtype).contiguous()
        if isinstance(t, torch.Tensor)
        else torch.tensor([float(t)], dtype=a.dtype, device=a.device)
    )
    out = torch.empty_like(a)
    sp, ds = _current_stream_info(a.device)
    load_native().quat_slerp(_cap(a, ds), _cap(b, ds), _cap(t_t, ds), _cap(out, ds), sp)
    return out


def split_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Split-complex (hyperbolic j^2 = +1) multiplication for [..., 2] tensors."""
    if not use_cuda_native(a):
        return _cpu.split_mul(a, b)
    ac = a.contiguous()
    bc = b.contiguous()
    out = torch.empty_like(ac)
    sp, ds = _current_stream_info(ac.device)
    load_native().split_mul(_cap(ac, ds), _cap(bc, ds), _cap(out, ds), sp)
    return out


def split_exp(z: torch.Tensor) -> torch.Tensor:
    """Split-complex exponential exp(x + jy) = exp(x) * (cosh y + j sinh y) for Lorentz boosts."""
    if not use_cuda_native(z):
        return _cpu.split_exp(z)
    zc = z.contiguous()
    out = torch.empty_like(zc)
    sp, ds = _current_stream_info(zc.device)
    load_native().split_exp(_cap(zc, ds), _cap(out, ds), sp)
    return out


def dual_complex_exp(val: torch.Tensor, eps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate exact holomorphic complex exponential and derivative (exp(z), exp(z) * eps)."""
    if not use_cuda_native(val):
        return _cpu.dual_complex_exp(val, eps)
    vc = _ensure_complex_contiguous(val, "val")
    ec = _ensure_complex_contiguous(eps, "eps")
    ov = torch.empty_like(vc)
    oe = torch.empty_like(ec)
    sp, ds = _current_stream_info(vc.device)
    load_native().dual_complex_exp(_cap(vc, ds), _cap(ec, ds), _cap(ov, ds), _cap(oe, ds), sp)
    return ov, oe
