"""Directed Graph Neural Networks via the Complex Hermitian Magnetic Laplacian (MagNet)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn

from .init import complex_xavier_normal_


def magnetic_laplacian(
    edge_index: torch.Tensor,
    num_nodes: int,
    edge_weight: torch.Tensor | None = None,
    q: float = 0.25,
    norm: bool = True,
    dense: bool = False,
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    """Construct the complex Hermitian Magnetic Laplacian L^(q) for a directed graph.

    Encodes undirected structure in amplitude and directed edge asymmetry in phase:
      A_s(u,v) = 0.5 * (A(u,v) + A(v,u))
      Theta(u,v) = 2 * pi * q * (A(u,v) - A(v,u))
      L_norm = I - D_s^{-1/2} (A_s * exp(i * Theta)) D_s^{-1/2}
    """
    dev = edge_index.device
    src, dst = edge_index[0].long(), edge_index[1].long()
    w = torch.ones(src.shape[0], device=dev, dtype=torch.float32) if edge_weight is None else edge_weight.float()

    # Build sparse A and A^T cleanly on device via dense [N, N] for small graphs or sparse COO
    A = torch.zeros((num_nodes, num_nodes), dtype=torch.float32, device=dev)
    A.index_put_((src, dst), w, accumulate=True)
    As = 0.5 * (A + A.t())
    Theta = (2.0 * math.pi * float(q)) * (A - A.t())
    H = torch.complex(As * torch.cos(Theta), As * torch.sin(Theta)).to(dtype)

    if norm:
        deg = As.sum(dim=-1)
        deg_inv_sqrt = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
        H = H * (deg_inv_sqrt[:, None] * deg_inv_sqrt[None, :]).to(dtype)
        L = torch.eye(num_nodes, dtype=dtype, device=dev) - H
    else:
        deg = As.sum(dim=-1)
        L = torch.diag(deg).to(dtype) - H

    return L if dense else L.to_sparse_coo().coalesce()


class MagNetConv(nn.Module):
    """Chebyshev spectral convolution over a directed graph's Hermitian Magnetic Laplacian."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        K: int = 2,
        bias: bool = True,
        dtype: torch.dtype = torch.complex64,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.K = int(K)
        self.weights = nn.Parameter(torch.empty((self.K + 1, self.in_channels, self.out_channels), dtype=dtype))
        for k in range(self.K + 1):
            complex_xavier_normal_(self.weights[k])
        self.bias = nn.Parameter(torch.zeros(self.out_channels, dtype=dtype)) if bias else None

    def forward(self, x: torch.Tensor, L_scaled: torch.Tensor) -> torch.Tensor:
        """Apply Chebyshev spectral filter: sum_{k=0}^K T_k(L_scaled) @ X @ W_k + bias.

        Expects L_scaled ~= L_norm - I (eigenvalues in [-1, 1]) as dense or sparse complex [N, N].
        """
        t0 = x
        out = torch.matmul(t0, self.weights[0])
        if self.K >= 1:
            t1 = torch.sparse.mm(L_scaled, t0) if L_scaled.is_sparse else torch.matmul(L_scaled, t0)
            out = out + torch.matmul(t1, self.weights[1])
            for k in range(2, self.K + 1):
                lt1 = torch.sparse.mm(L_scaled, t1) if L_scaled.is_sparse else torch.matmul(L_scaled, t1)
                t2 = 2.0 * lt1 - t0
                out = out + torch.matmul(t2, self.weights[k])
                t0, t1 = t1, t2
        if self.bias is not None:
            out = out + self.bias
        return out
