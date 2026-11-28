"""20-rep speedup comparison across Spectral/FNO, Attention, Wave/Green's, VSA (vs torchhd), and Geometry."""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
import torchhd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from cplx_torch import geometry as CG  # noqa: E402
from cplx_torch import spectral as CS  # noqa: E402
from cplx_torch import vsa as CV  # noqa: E402
from cplx_torch import wave as CW  # noqa: E402

WARMUP = 5
REPS = 20
SEED = 20261127


def time_op(fn: Callable[[], Any]) -> dict[str, float]:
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
        "n": len(ts),
        "mean_ms": mean_ms,
        "median_ms": statistics.median(ts),
        "sd_ms": sd_ms,
        "ci95_ms": 1.96 * sd_ms / math.sqrt(len(ts)),
        "min_ms": min(ts),
        "max_ms": max(ts),
    }


def main() -> int:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    rows: list[dict[str, Any]] = []

    def rec(name: str, baseline_fn: Callable[[], Any] | None, fast_fn: Callable[[], Any]) -> None:
        b = time_op(baseline_fn) if baseline_fn is not None else None
        f = time_op(fast_fn)
        sp = (b["mean_ms"] / f["mean_ms"]) if b is not None else None
        rows.append({"name": name, "baseline": b, "cplx_torch": f, "speedup": sp})

    # 1. FNO SpectralConv2d (16 x 64 x 256 x 256, modes 32x32)
    B_f, C_f, H_f, W_f, M1, M2 = 16, 64, 256, 256, 32, 32
    x_fno = torch.randn(B_f, C_f, H_f, W_f, dtype=torch.float32, device="cuda")
    w1 = torch.randn(C_f, C_f, M1, M2, dtype=torch.cfloat, device="cuda") * 0.01
    w2 = torch.randn(C_f, C_f, M1, M2, dtype=torch.cfloat, device="cuda") * 0.01
    conv = CS.ComplexSpectralConv2d(C_f, C_f, M1, M2, precision="cfloat").cuda()
    conv_bf16 = CS.ComplexSpectralConv2d(C_f, C_f, M1, M2, precision="3m_bf16").cuda()
    conv_fp16_fft16 = CS.ComplexSpectralConv2d(C_f, C_f, M1, M2, precision="3m_fp16", fft_fp16=True).cuda()

    def eager_fno2d() -> torch.Tensor:
        xf = torch.fft.rfft2(x_fno, dim=(-2, -1))
        out = torch.zeros(B_f, C_f, H_f, W_f // 2 + 1, dtype=torch.cfloat, device="cuda")
        out[:, :, :M1, :M2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :M1, :M2], w1)
        out[:, :, -M1:, :M2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -M1:, :M2], w2)
        return torch.fft.irfft2(out, s=(H_f, W_f), dim=(-2, -1))

    with torch.no_grad():
        rec("spectral_conv2d_16x64x256x256_cfloat", eager_fno2d, lambda: conv(x_fno))
        rec("spectral_conv2d_16x64x256x256_3m_bf16", eager_fno2d, lambda: conv_bf16(x_fno))
        rec("spectral_conv2d_16x64x256x256_3m_fp16_fft16", eager_fno2d, lambda: conv_fp16_fft16(x_fno))
    del x_fno, w1, w2, conv, conv_bf16, conv_fp16_fft16

    # 2. Complex Attention (8 x 8 x 512 x 64) — both real Flash SDPA & tiled modulus |QK^H|
    qa = torch.randn(8, 8, 512, 64, dtype=torch.cfloat, device="cuda")
    ka = torch.randn(8, 8, 512, 64, dtype=torch.cfloat, device="cuda")
    va = torch.randn(8, 8, 512, 64, dtype=torch.cfloat, device="cuda")
    inv_sd = 1.0 / math.sqrt(64.0)

    def eager_attn_real() -> torch.Tensor:
        p = F.softmax(torch.matmul(qa, ka.transpose(-2, -1).conj()).real * inv_sd, dim=-1)
        return torch.matmul(p.to(torch.cfloat), va)

    def eager_attn_abs() -> torch.Tensor:
        p = F.softmax(torch.matmul(qa, ka.transpose(-2, -1).conj()).abs() * inv_sd, dim=-1)
        return torch.matmul(p.to(torch.cfloat), va)

    rec("attn_complex_real_8x8x512x64", eager_attn_real, lambda: CS.complex_attention(qa, ka, va, score_mode="real"))
    rec("attn_complex_abs_8x8x512x64", eager_attn_abs, lambda: CS.complex_attention(qa, ka, va, score_mode="abs"))
    rec("attn_complex_abs_flash_8x8x512x64", eager_attn_abs, lambda: CS.complex_attention(qa, ka, va, score_mode="abs_flash"))
    rec("attn_complex_abs_flash_causal_8x8x512x64", eager_attn_abs, lambda: CS.complex_attention(qa, ka, va, score_mode="abs_flash", causal=True))
    del qa, ka, va

    # 3. Wave k-space Angular Spectrum (16 x 512 x 512 in k-space) + 3D Helmholtz Green's (2048 x 4096)
    field_k = torch.randn(16, 512, 512, dtype=torch.cfloat, device="cuda")
    ky, kx = CW.wavenumber_grid_2d(512, 512, 0.05, 0.05, device="cuda")
    k_sq = 20.0 * 20.0

    def eager_asm_full() -> torch.Tensor:
        kr2 = ky[:, None] ** 2 + kx[None, :] ** 2
        diff = k_sq - kr2
        prop = diff >= 0.0
        kz = torch.sqrt(diff.abs())
        ph = kz * 1.5
        h = torch.where(prop, torch.complex(torch.cos(ph), torch.sin(ph)), torch.complex(torch.exp(-kz * 1.5), torch.zeros_like(kz)))
        return field_k * h

    rec("wave_asm_kspace_16x512x512", eager_asm_full, lambda: CW.angular_spectrum_propagate(field_k, kx, ky, 20.0, 1.5, in_kspace=True, fast_phase=True))
    del field_k, kx, ky

    trg = torch.randn(2048, 3, dtype=torch.float32, device="cuda")
    src = torch.randn(4096, 3, dtype=torch.float32, device="cuda")
    w_s = torch.randn(4096, dtype=torch.cfloat, device="cuda")

    def eager_greens() -> torch.Tensor:
        r = torch.cdist(trg, src).clamp_min(1e-6)
        kr = 10.0 * r
        return torch.complex(torch.cos(kr) / r, torch.sin(kr) / r) @ w_s

    rec("wave_greens_3d_2048x4096", eager_greens, lambda: CW.helmholtz_greens_3d(trg, src, w_s, 10.0, fast_phase=True))
    del trg, src, w_s

    # 4. VSA vs torchhd: cosine_similarity, multibind, bundle+norm, fractional power, HRR bind
    q_v = torchhd.FHRRTensor.random(256, 10000, device="cuda")
    k_v = torchhd.FHRRTensor.random(1024, 10000, device="cuda")
    rec("vsa_fhrr_cos_sim_256x1024x10k", lambda: q_v.cosine_similarity(k_v), lambda: CV.fhrr_cosine_similarity(q_v, k_v))
    rec("vsa_fhrr_cos_sim_bf16_256x1024x10k", lambda: q_v.cosine_similarity(k_v), lambda: CV.fhrr_cosine_similarity(q_v, k_v, use_bf16=True))

    st_v = torchhd.FHRRTensor.random(16, 10000, device="cuda").unsqueeze(0).expand(128, 16, 10000).contiguous()
    rec("vsa_fhrr_multibind_128x16x10k", lambda: st_v.as_subclass(torchhd.FHRRTensor).multibind(), lambda: CV.fhrr_multibind(st_v, dim=1))
    rec("vsa_fhrr_bundle_norm_128x16x10k", lambda: (lambda s: s / (s.abs() + 1e-8))(st_v.sum(dim=1)), lambda: CV.fhrr_bundle(st_v, dim=1, normalize=True))
    rec("vsa_fhrr_frac_power_256x10k", lambda: torch.polar(torch.ones_like(q_v.real), q_v.angle() * 0.4), lambda: CV.fhrr_fractional_power(q_v, 0.4))

    ha = torchhd.HRRTensor.random(256, 10000, device="cuda")
    hb = torchhd.HRRTensor.random(256, 10000, device="cuda")
    rec("vsa_hrr_bind_256x10k", lambda: ha.bind(hb), lambda: CV.hrr_bind(ha, hb))
    del q_v, k_v, st_v, ha, hb

    # 5. Geometry: Mobius, Pairwise Poincare dist, Quaternion mul
    N_g = 4_194_304
    zg = torch.randn(N_g, dtype=torch.cfloat, device="cuda")
    ma = torch.randn(N_g, dtype=torch.cfloat, device="cuda")
    mb = torch.randn(N_g, dtype=torch.cfloat, device="cuda")
    mc = torch.randn(N_g, dtype=torch.cfloat, device="cuda")
    md = torch.randn(N_g, dtype=torch.cfloat, device="cuda")
    rec("geom_mobius_4M", lambda: (ma * zg + mb) / (mc * zg + md), lambda: CG.mobius(ma, mb, mc, md, zg))
    del zg, ma, mb, mc, md

    ud = torch.randn(2048, dtype=torch.cfloat, device="cuda") * 0.4
    vd = torch.randn(2048, dtype=torch.cfloat, device="cuda") * 0.4
    rec(
        "geom_poincare_dist_matrix_2048x2048",
        lambda: 2.0 * torch.atanh(((ud[:, None] - vd[None, :]) / (1.0 - ud.conj()[:, None] * vd[None, :])).abs().clamp_max(1.0 - 1e-6)),
        lambda: CG.poincare_dist_matrix(ud, vd, 1.0),
    )
    del ud, vd

    q1 = torch.randn(4_194_304, 4, dtype=torch.float32, device="cuda")
    q2 = torch.randn(4_194_304, 4, dtype=torch.float32, device="cuda")

    def eager_qmul() -> torch.Tensor:
        w1, x1, y1, z1 = q1.unbind(-1)
        w2, x2, y2, z2 = q2.unbind(-1)
        return torch.stack((
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ), dim=-1)

    rec("geom_quat_mul_4M", eager_qmul, lambda: CG.quat_mul(q1, q2))
    del q1, q2

    out_path = Path("reports/bench/domains_speedups.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"device": torch.cuda.get_device_name(0), "results": rows}, indent=2) + "\n", encoding="utf-8")

    print(f"{'Benchmark':<40} {'Baseline (ms)':>14} {'cplx_torch (ms)':>16} {'Speedup':>9}")
    print("-" * 83)
    for r in rows:
        b = f"{r['baseline']['mean_ms']:.3f}" if r["baseline"] else "-"
        f = f"{r['cplx_torch']['mean_ms']:.3f}"
        sp = f"{r['speedup']:.2f}x" if r["speedup"] else "-"
        print(f"{r['name']:<40} {b:>14} {f:>16} {sp:>9}")
    print("Wrote:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
