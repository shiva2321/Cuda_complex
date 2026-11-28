"""Batched complex linear algebra primitives backed by warp-cooperative CUDA kernels.

Includes batched Hermitian eigendecomposition (``hermitian_eigh``, 1 <= N <= 16 fused
Cyclic Jacobi kernel on CUDA with automatic fallback to ``torch.linalg.eigh`` for
larger matrices or CPU) and unitary polar projection (``unitary_polar_project``).
"""

from __future__ import annotations

from typing import Any

import torch

from ._loader import load_native
from .device import use_cuda_native
from .functional import _cap, _current_stream_info, _ensure_complex_contiguous


class _HermitianEighFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, A: torch.Tensor, max_sweeps: int) -> tuple[torch.Tensor, torch.Tensor]:
        Ac = _ensure_complex_contiguous(A, "A")
        orig_shape = Ac.shape
        N = orig_shape[-1]
        A3 = Ac.reshape(-1, N, N).contiguous()
        real_dtype = torch.float64 if Ac.dtype == torch.cdouble else torch.float32
        evals = torch.empty(A3.shape[0], N, dtype=real_dtype, device=Ac.device)
        evecs = torch.empty_like(A3)
        sp, ds = _current_stream_info(Ac.device)
        load_native().hermitian_eigh(_cap(A3, ds), _cap(evals, ds), _cap(evecs, ds), int(max_sweeps), sp)
        evals_out = evals.reshape(*orig_shape[:-1])
        evecs_out = evecs.reshape(*orig_shape)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(evals_out, evecs_out)
        return evals_out, evecs_out

    @staticmethod
    def backward(ctx: Any, grad_w: torch.Tensor | None, grad_v: torch.Tensor | None) -> tuple[torch.Tensor | None, None]:
        evals, V = ctx.saved_tensors
        # Standard Hermitian eigendecomposition Wirtinger backward:
        # dA = V @ (diag(dw) + (F * (V^H @ dV))) @ V^H, symmetrized to Hermitian
        N = V.shape[-1]
        Vh = V.transpose(-2, -1).conj()
        M = torch.zeros_like(V)
        if grad_w is not None:
            M = M + torch.diag_embed(grad_w.to(V.dtype))
        if grad_v is not None:
            vh_dv = torch.matmul(Vh, grad_v)
            # F_ij = 1 / (w_j - w_i) for i != j, 0 on diagonal (and masked for degenerate eigenvalues)
            diff = evals.unsqueeze(-2) - evals.unsqueeze(-1)  # [..., N, N]: w_j - w_i
            eye = torch.eye(N, dtype=torch.bool, device=V.device)
            deg = eye | (diff.abs() < 1e-7)
            F_mat = torch.where(deg, torch.zeros_like(diff), 1.0 / torch.where(deg, torch.ones_like(diff), diff))
            M = M + F_mat.to(V.dtype) * vh_dv
        grad_A = torch.matmul(torch.matmul(V, M), Vh)
        grad_A = 0.5 * (grad_A + grad_A.transpose(-2, -1).conj())
        return grad_A, None


def hermitian_eigh(
    A: torch.Tensor,
    max_sweeps: int = 15,
    backend: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched Hermitian eigendecomposition ``A = V diag(w) V^H``.

    Args:
        A: Hermitian complex tensor of shape ``[..., N, N]``.
        max_sweeps: Maximum Cyclic Jacobi sweeps for the warp-cooperative CUDA kernel (``1 <= N <= 16``).
        backend: ``"auto"`` (warp kernel for ``1 <= N <= 8`` on CUDA where parallel Brent-Luk
            Jacobi beats cuSOLVER, ``torch.linalg.eigh`` otherwise), ``"warp"`` (force warp kernel
            for ``1 <= N <= 16``), or ``"cusolver"`` (always use ``torch.linalg.eigh``).

    Returns:
        ``(evals, evecs)`` where ``evals`` has shape ``[..., N]`` (ascending real) and
        ``evecs`` has shape ``[..., N, N]`` (unitary columns).
    """
    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError(f"hermitian_eigh expects [..., N, N] square matrices, got {tuple(A.shape)}")
    N = A.shape[-1]
    if backend not in ("auto", "warp", "cusolver"):
        raise ValueError(f"backend must be 'auto', 'warp', or 'cusolver', got {backend!r}")
    use_warp = (
        use_cuda_native(A)
        and A.dtype in (torch.cfloat, torch.cdouble)
        and (
            (backend == "auto" and 1 <= N <= 8)
            or (backend == "warp" and 1 <= N <= 16)
        )
    )
    if use_warp:
        return _HermitianEighFn.apply(A, int(max_sweeps))
    return torch.linalg.eigh(A)


def unitary_polar_project(W: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Project batched complex matrices ``W [..., M, N]`` (M >= N) onto the Stiefel/unitary manifold.

    Computes ``U = W (W^H W + eps I)^{-1/2}`` via ``hermitian_eigh`` (uses the warp-cooperative
    CUDA kernel automatically when ``N <= 16``).
    """
    N = W.shape[-1]
    gram = torch.matmul(W.transpose(-2, -1).conj(), W)
    eye = torch.eye(N, dtype=W.dtype, device=W.device)
    evals, evecs = hermitian_eigh(gram + eps * eye)
    inv_sqrt = torch.rsqrt(evals.clamp_min(eps)).to(W.dtype)
    gram_inv_sqrt = torch.matmul(evecs * inv_sqrt.unsqueeze(-2), evecs.transpose(-2, -1).conj())
    return torch.matmul(W, gram_inv_sqrt)


__all__ = ["hermitian_eigh", "unitary_polar_project"]
