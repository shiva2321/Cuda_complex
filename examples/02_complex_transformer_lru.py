"""Example 02: End-to-End Complex Sequence Model (LRU + Flash Modulus Transformer + Spectral Filter).

Trains a hybrid complex-valued sequence architecture combining:
  - `ComplexLRUBlock` (fused prefix scan over complex diagonal recurrence)
  - `ComplexSpectralFilter1d` (fused shared-memory 1D FFT-mul-IFFT)
  - `ComplexTransformerBlock` with `score_mode="abs_flash_fp16"` (O(1)-VRAM FP16 WMMA Flash fwd+bwd)
  - `ComplexAdamW` (Wirtinger-correct complex optimizer)
on a synthetic phase-tracking sequence regression task.
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn as nn

import cplx_torch as ct


class HybridComplexSequenceNet(nn.Module):
    def __init__(self, d_model: int = 128, num_heads: int = 4, seq_len: int = 128, score_mode: str = "abs_flash_fp16") -> None:
        super().__init__()
        self.in_proj = ct.ComplexLinear(1, d_model, precision="3m_tf32")
        self.lru = ct.ComplexLRUBlock(d_model)
        self.spec = ct.ComplexSpectralFilter1d(d_model, seq_len)
        self.block = ct.ComplexTransformerBlock(d_model=d_model, num_heads=num_heads, score_mode=score_mode)
        self.out_proj = ct.ComplexLinear(d_model, 1, precision="3m_tf32")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + 0.5 * self.lru(h)
        h = h + 0.5 * self.spec(h.transpose(1, 2)).transpose(1, 2)
        h = self.block(h, causal=True)
        return self.out_proj(h)


def _make_batch(batch_size: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.linspace(0.0, 4.0 * math.pi, seq_len, device=device)[None, :, None]
    freq = torch.empty(batch_size, 1, 1, device=device).uniform_(0.5, 2.0)
    phi = torch.empty(batch_size, 1, 1, device=device).uniform_(-math.pi, math.pi)
    clean = torch.polar(torch.ones_like(t * freq), freq * t + phi).to(torch.cfloat)
    noisy = clean + 0.25 * torch.randn_like(clean)
    # Target: phase-shifted denoised signal (e^{i*0.5} * clean)
    shift = torch.tensor(math.cos(0.5) + 1j * math.sin(0.5), dtype=torch.cfloat, device=device)
    target = clean * shift
    return noisy, target


def main() -> int:
    has_cuda = torch.cuda.is_available() and ct.is_native_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    score_mode = "abs_flash_fp16" if has_cuda else "abs"
    torch.manual_seed(42)

    B, S, D = 16, 128, 128
    model = HybridComplexSequenceNet(d_model=D, num_heads=4, seq_len=S, score_mode=score_mode).to(device)
    opt = ct.ComplexAdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    print(f"Device: {device} | score_mode={score_mode} | params={sum(p.numel() for p in model.parameters()):,}")

    losses: list[float] = []
    t0 = time.perf_counter()
    steps = 30
    for step in range(1, steps + 1):
        x, y_tgt = _make_batch(B, S, device)
        opt.zero_grad(set_to_none=True)
        y_pred = model(x)
        loss = ct.losses.complex_mse_loss(y_pred, y_tgt)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        if step in (1, 10, 20, steps):
            print(f"  step {step:2d}/{steps} | complex_mse={losses[-1]:.5f}")

    if has_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    tok_per_s = (steps * B * S) / max(elapsed, 1e-6)
    print(f"Loss: {losses[0]:.5f} -> {losses[-1]:.5f} | {tok_per_s:,.0f} complex tokens/s ({elapsed:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
