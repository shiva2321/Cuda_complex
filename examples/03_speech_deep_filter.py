"""Example 03: Complex STFT Speech Denoising with ComplexDeepFilter & SI-SDR Loss.

Trains a lightweight complex time-frequency denoiser (`ComplexDeepFilter` + `ComplexConv2d`
mask predictor) on synthetic noisy multi-harmonic waveforms using `si_sdr_loss` and
`multi_resolution_stft_loss`.
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn as nn

import cplx_torch as ct


class ComplexStftDenoiser(nn.Module):
    def __init__(self, n_fft: int = 256, hop: int = 64, k_time: int = 5, k_freq: int = 3) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.k_total = k_time * k_freq
        self.register_buffer("window", torch.hann_window(n_fft))
        self.enc1 = ct.ComplexConv2d(1, 16, kernel_size=3, padding=1)
        self.act1 = ct.ComplexCardioid()
        self.enc2 = ct.ComplexConv2d(16, self.k_total, kernel_size=3, padding=1)
        with torch.no_grad():
            self.enc2.weight.mul_(0.1)
        self.df = ct.audio.ComplexDeepFilter(k_time=k_time, k_freq=k_freq, causal=False)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: [B, T] real -> STFT [B, F, Tf]
        spec = torch.stft(wav, self.n_fft, self.hop, window=self.window, return_complex=True)
        feat = self.act1(self.enc1(spec.unsqueeze(1)))  # [B, 16, F, Tf]
        # ComplexDeepFilter expects [B, Tf, F] and [B, Tf, F, k_time * k_freq]
        coeffs = self.enc2(feat).permute(0, 3, 2, 1).contiguous()
        spec_tf = spec.transpose(1, 2).contiguous()
        filt_tf = self.df(spec_tf, coeffs)
        out_spec = spec + 0.5 * filt_tf.transpose(1, 2)
        return torch.istft(out_spec, self.n_fft, self.hop, window=self.window, length=wav.shape[-1])


def _make_waveforms(batch_size: int, length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.linspace(0.0, 1.0, length, device=device)[None, :]
    f0 = torch.empty(batch_size, 1, device=device).uniform_(160.0, 320.0)
    clean = (
        0.55 * torch.sin(2.0 * math.pi * f0 * t)
        + 0.30 * torch.sin(2.0 * math.pi * 2.0 * f0 * t + 0.7)
        + 0.15 * torch.sin(2.0 * math.pi * 3.0 * f0 * t + 1.4)
    )
    noise = 0.45 * torch.randn_like(clean)
    return clean + noise, clean


def main() -> int:
    has_cuda = torch.cuda.is_available() and ct.is_native_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    torch.manual_seed(123)

    model = ComplexStftDenoiser().to(device)
    opt = ct.ComplexAdamW(model.parameters(), lr=1.5e-3)

    eval_noisy, eval_clean = _make_waveforms(8, 4096, device)
    init_sisdr = -float(ct.losses.si_sdr_loss(eval_noisy, eval_clean).item())
    print(f"Device: {device} | Input noisy SI-SDR = {init_sisdr:.2f} dB")

    t0 = time.perf_counter()
    for step in range(1, 61):
        noisy, clean = _make_waveforms(8, 4096, device)
        opt.zero_grad(set_to_none=True)
        est = model(noisy)
        loss = ct.losses.si_sdr_loss(est, clean) + 0.25 * ct.losses.multi_resolution_stft_loss(est, clean)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in (1, 20, 40, 60):
            with torch.no_grad():
                val_sisdr = -float(ct.losses.si_sdr_loss(model(eval_noisy), eval_clean).item())
            print(f"  step {step:2d}/60 | loss={loss.item():.3f} | eval SI-SDR={val_sisdr:.2f} dB")

    if has_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    with torch.no_grad():
        final_sisdr = -float(ct.losses.si_sdr_loss(model(eval_noisy), eval_clean).item())
    print(f"SI-SDR improvement: {init_sisdr:.2f} dB -> {final_sisdr:.2f} dB (+{final_sisdr - init_sisdr:.2f} dB) in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
