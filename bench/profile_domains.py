"""Fast baseline profiler across Spectral/FNO, Complex Attention, Wave/k-space, VSA, and Complex Geometry."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
import torchhd

WARMUP = 5
REPS = 20
SEED = 20261127


def bench(name: str, fn: Callable[[], Any]) -> dict[str, Any]:
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    ts: list[float] = []
    for _ in range(REPS):
        st = torch.cuda.Event(enable_timing=True)
        en = torch.cuda.Event(enable_timing=True)
        st.record()
        fn()
        en.record()
        torch.cuda.synchronize()
        ts.append(float(st.elapsed_time(en)))
    mean_ms = statistics.mean(ts)
    sd_ms = statistics.stdev(ts)
    return {
        "name": name,
        "mean_ms": mean_ms,
        "sd_ms": sd_ms,
        "ci95_ms": 1.96 * sd_ms / math.sqrt(len(ts)),
        "min_ms": min(ts),
    }


def main() -> int:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    rows: list[dict[str, Any]] = []

    # 1. Spectral / FNO 2D: (B=16, C_in=64, H=256, W=256), modes=(32, 32)
    B_f, C_f, H_f, W_f, M1, M2 = 16, 64, 256, 256, 32, 32
    x_fno = torch.randn(B_f, C_f, H_f, W_f, dtype=torch.float32, device="cuda")
    w1_fno = torch.randn(C_f, C_f, M1, M2, dtype=torch.cfloat, device="cuda") * 0.01
    w2_fno = torch.randn(C_f, C_f, M1, M2, dtype=torch.cfloat, device="cuda") * 0.01

    def eager_fno2d() -> torch.Tensor:
        xf = torch.fft.rfft2(x_fno, dim=(-2, -1))
        out = torch.zeros(B_f, C_f, H_f, W_f // 2 + 1, dtype=torch.cfloat, device="cuda")
        out[:, :, :M1, :M2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :M1, :M2], w1_fno)
        out[:, :, -M1:, :M2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -M1:, :M2], w2_fno)
        return torch.fft.irfft2(out, s=(H_f, W_f), dim=(-2, -1))

    rows.append(bench("fno2d_rfft2_only_16x64x256x256", lambda: torch.fft.rfft2(x_fno, dim=(-2, -1))))
    rows.append(bench("fno2d_full_eager_16x64x256x256", eager_fno2d))
    del x_fno, w1_fno, w2_fno

    # 2. Complex Attention: (B=8, H=8, S=512, D=64)
    q_a = torch.randn(8, 8, 512, 64, dtype=torch.cfloat, device="cuda")
    k_a = torch.randn(8, 8, 512, 64, dtype=torch.cfloat, device="cuda")
    v_a = torch.randn(8, 8, 512, 64, dtype=torch.cfloat, device="cuda")
    inv_sqrt_d = 1.0 / math.sqrt(64.0)

    def eager_cplx_attn_abs() -> torch.Tensor:
        scores = torch.matmul(q_a, k_a.transpose(-2, -1).conj()) * inv_sqrt_d
        probs = F.softmax(scores.abs(), dim=-1)
        return torch.matmul(probs.to(torch.cfloat), v_a)

    def eager_cplx_attn_real() -> torch.Tensor:
        scores = torch.matmul(q_a, k_a.transpose(-2, -1).conj()).real * inv_sqrt_d
        probs = F.softmax(scores, dim=-1)
        return torch.matmul(probs.to(torch.cfloat), v_a)

    rows.append(bench("attn_complex_abs_8x8x512x64", eager_cplx_attn_abs))
    rows.append(bench("attn_complex_real_8x8x512x64", eager_cplx_attn_real))
    del q_a, k_a, v_a

    # 3. Wave / k-space propagation (Angular Spectrum on 16 x 512 x 512) & Green's summation
    field = torch.randn(16, 512, 512, dtype=torch.cfloat, device="cuda")
    kx = torch.linspace(-20.0, 20.0, 512, device="cuda")
    ky = torch.linspace(-20.0, 20.0, 512, device="cuda")
    k_sq = 15.0 * 15.0
    z_dist = 2.5

    def eager_angular_spectrum_mul() -> torch.Tensor:
        kr2 = ky[:, None] ** 2 + kx[None, :] ** 2
        diff = k_sq - kr2
        prop = diff >= 0.0
        kz = torch.sqrt(torch.where(prop, diff, -diff))
        phase = kz * z_dist
        h = torch.where(
            prop,
            torch.complex(torch.cos(phase), torch.sin(phase)),
            torch.complex(torch.exp(-kz * z_dist), torch.zeros_like(kz)),
        )
        return field * h

    rows.append(bench("wave_asm_propagator_eager_16x512x512", eager_angular_spectrum_mul))
    del field, kx, ky

    # Batched 2D/3D Helmholtz Green's sum: (M=1024 targets, N=2048 sources)
    trg = torch.randn(1024, 3, dtype=torch.float32, device="cuda")
    src = torch.randn(2048, 3, dtype=torch.float32, device="cuda")
    w_src = torch.randn(2048, dtype=torch.cfloat, device="cuda")

    def eager_greens_3d() -> torch.Tensor:
        r = torch.cdist(trg, src).clamp_min(1e-6)
        kr = 10.0 * r
        g = torch.complex(torch.cos(kr) / r, torch.sin(kr) / r)
        return g @ w_src

    rows.append(bench("wave_greens_3d_eager_1024x2048", eager_greens_3d))
    del trg, src, w_src

    # 4. VSA: torchhd FHRR & HRR (B=256 queries vs N=1024 codebook, D=10000)
    a_v = torchhd.FHRRTensor.random(256, 10000, device="cuda")
    b_v = torchhd.FHRRTensor.random(1024, 10000, device="cuda")
    rows.append(bench("vsa_torchhd_fhrr_cos_sim_256x1024x10k", lambda: a_v.cosine_similarity(b_v)))
    rows.append(bench("vsa_torchhd_fhrr_bind_256x10k", lambda: a_v.bind(b_v[:256])))
    rows.append(bench("vsa_torchhd_fhrr_bundle_norm_256x10k", lambda: a_v.bundle(b_v[:256]) / (a_v.bundle(b_v[:256]).abs() + 1e-8)))

    stack_v = torchhd.FHRRTensor.random(16, 10000, device="cuda").unsqueeze(0).expand(128, 16, 10000).contiguous()
    rows.append(bench("vsa_torchhd_fhrr_multibind_128x16x10k", lambda: stack_v.as_subclass(torchhd.FHRRTensor).multibind()))

    h_a = torchhd.HRRTensor.random(256, 10000, device="cuda")
    h_b = torchhd.HRRTensor.random(256, 10000, device="cuda")
    rows.append(bench("vsa_torchhd_hrr_bind_256x10k", lambda: h_a.bind(h_b)))
    rows.append(bench("vsa_rfft_hrr_bind_256x10k", lambda: torch.fft.irfft(torch.fft.rfft(h_a) * torch.fft.rfft(h_b), n=10000)))
    del a_v, b_v, stack_v, h_a, h_b

    # 5. Complex Geometry: Mobius, Pairwise Poincare disk dist, Pairwise CP^n Fubini-Study, Quaternions
    N_g = 4_194_304
    z_g = torch.randn(N_g, dtype=torch.cfloat, device="cuda")
    ma = torch.randn(N_g, dtype=torch.cfloat, device="cuda")
    mb = torch.randn(N_g, dtype=torch.cfloat, device="cuda")
    mc = torch.randn(N_g, dtype=torch.cfloat, device="cuda")
    md = torch.randn(N_g, dtype=torch.cfloat, device="cuda")
    rows.append(bench("geom_mobius_eager_4M", lambda: (ma * z_g + mb) / (mc * z_g + md)))
    del z_g, ma, mb, mc, md

    u_d = torch.randn(1024, dtype=torch.cfloat, device="cuda") * 0.4
    v_d = torch.randn(1024, dtype=torch.cfloat, device="cuda") * 0.4
    rows.append(
        bench(
            "geom_poincare_pairwise_dist_1024x1024",
            lambda: 2.0 * torch.atanh(((u_d[:, None] - v_d[None, :]) / (1.0 - u_d.conj()[:, None] * v_d[None, :])).abs().clamp_max(1.0 - 1e-6)),
        )
    )
    del u_d, v_d

    q_cp = torch.randn(512, 64, dtype=torch.cfloat, device="cuda")
    k_cp = torch.randn(512, 64, dtype=torch.cfloat, device="cuda")

    def eager_fubini_study() -> torch.Tensor:
        qn = q_cp / q_cp.norm(dim=-1, keepdim=True)
        kn = k_cp / k_cp.norm(dim=-1, keepdim=True)
        return torch.acos((qn @ kn.conj().T).abs().clamp_max(1.0))

    rows.append(bench("geom_fubini_study_pairwise_512x512x64", eager_fubini_study))
    del q_cp, k_cp

    q1 = torch.randn(4_194_304, 4, dtype=torch.float32, device="cuda")
    q2 = torch.randn(4_194_304, 4, dtype=torch.float32, device="cuda")

    def eager_quat_mul() -> torch.Tensor:
        w1, x1, y1, z1 = q1.unbind(-1)
        w2, x2, y2, z2 = q2.unbind(-1)
        return torch.stack((
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ), dim=-1)

    rows.append(bench("geom_quat_mul_eager_4M", eager_quat_mul))
    del q1, q2

    out_path = Path("reports/bench/domains_baseline.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    print(f"{'Domain Benchmark':<44} {'mean_ms':>9} {'sd_ms':>8} {'min_ms':>8}")
    print("-" * 74)
    for r in rows:
        print(f"{r['name']:<44} {r['mean_ms']:9.3f} {r['sd_ms']:8.3f} {r['min_ms']:8.3f}")
    print("Wrote:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
