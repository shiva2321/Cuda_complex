"""Example 04: Directed Graph Node Classification with MagNetConv & Magnetic Laplacian.

Builds a synthetic directed 3-cluster cyclic graph (where edge direction encodes cluster
ordering — a task invisible to undirected GNNs) and trains a 2-layer complex `MagNetConv`
classifier using `magnetic_laplacian` and `ComplexAdamW`.
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import cplx_torch as ct


def _build_directed_flow_graph(nodes_per_cluster: int = 40, device: torch.device = torch.device("cpu")) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """3-cluster directed flow graph (source 0 -> relay 1 -> sink 2) with identical undirected degree."""
    n = 3 * nodes_per_cluster
    labels = torch.arange(3, device=device).repeat_interleave(nodes_per_cluster)
    src_list: list[int] = []
    dst_list: list[int] = []
    g = torch.Generator().manual_seed(7)
    for u in range(n):
        cu = u // nodes_per_cluster
        # Every node has identical undirected degree, but directed edges flow 0 -> 1 -> 2
        if cu == 0:
            # Source: outgoing edges to cluster 1 + intra-cluster
            targets = torch.randint(nodes_per_cluster, 2 * nodes_per_cluster, (8,), generator=g).tolist()
            for v in targets:
                src_list.append(u); dst_list.append(v)
        elif cu == 1:
            # Relay: receives from 0, sends to 2
            targets = torch.randint(2 * nodes_per_cluster, 3 * nodes_per_cluster, (8,), generator=g).tolist()
            for v in targets:
                src_list.append(u); dst_list.append(v)
        else:
            # Sink: intra-cluster bidirectional edges to match total degree
            targets = torch.randint(2 * nodes_per_cluster, 3 * nodes_per_cluster, (8,), generator=g).tolist()
            for v in targets:
                if v != u:
                    src_list.append(u); dst_list.append(v)
        intra = torch.randint(cu * nodes_per_cluster, (cu + 1) * nodes_per_cluster, (4,), generator=g).tolist()
        for v in intra:
            if v != u:
                src_list.append(u); dst_list.append(v)
    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long, device=device)
    # Identical constant + tiny noise features so edge direction (phase of L_q) carries the class signal
    x = torch.complex(
        torch.ones(n, 8, device=device) + 0.05 * torch.randn(n, 8, device=device),
        0.05 * torch.randn(n, 8, device=device),
    )
    return x, edge_index, labels


class MagNetClassifier(nn.Module):
    def __init__(self, in_ch: int = 8, hid_ch: int = 32, num_classes: int = 3, K: int = 2) -> None:
        super().__init__()
        self.conv1 = ct.gnn.MagNetConv(in_ch, hid_ch, K=K)
        self.act1 = ct.ComplexModReLU(hid_ch)
        self.conv2 = ct.gnn.MagNetConv(hid_ch, hid_ch, K=K)
        self.act2 = ct.ComplexCardioid()
        self.head = nn.Linear(2 * hid_ch, num_classes)

    def forward(self, x: torch.Tensor, L_scaled: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.conv1(x, L_scaled))
        h = self.act2(self.conv2(h, L_scaled))
        feat = torch.cat((h.real, h.imag), dim=-1)
        return self.head(feat)


def main() -> int:
    has_cuda = torch.cuda.is_available() and ct.is_native_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    torch.manual_seed(9)

    x, edge_index, labels = _build_directed_flow_graph(nodes_per_cluster=40, device=device)
    n = x.shape[0]
    perm = torch.randperm(n, device=device)
    train_mask = torch.zeros(n, dtype=torch.bool, device=device)
    train_mask[perm[: int(0.6 * n)]] = True
    test_mask = ~train_mask

    # Verify Hermitian magnetic Laplacian explicitly and scale eigenvalues into [-1, 1]
    L_mag = ct.gnn.magnetic_laplacian(edge_index, num_nodes=n, q=0.25, dense=True)
    herm_err = (L_mag - L_mag.conj().t()).abs().max().item()
    L_scaled = L_mag - torch.eye(n, dtype=L_mag.dtype, device=device)
    print(f"Device: {device} | Nodes={n}, Directed Edges={edge_index.shape[1]} | ||L_q - L_q^H||_inf={herm_err:.2e}")

    model = MagNetClassifier().to(device)
    opt = ct.ComplexAdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)

    t0 = time.perf_counter()
    for epoch in range(1, 61):
        opt.zero_grad(set_to_none=True)
        logits = model(x, L_scaled)
        loss = F.cross_entropy(logits[train_mask], labels[train_mask])
        loss.backward()
        opt.step()
        if epoch in (1, 20, 40, 60):
            with torch.no_grad():
                acc = (logits[test_mask].argmax(dim=-1) == labels[test_mask]).float().mean().item()
            print(f"  epoch {epoch:2d}/60 | train_ce={loss.item():.4f} | held-out test_acc={100.0 * acc:.1f}%")

    if has_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    print(f"Finished 60 epochs in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
