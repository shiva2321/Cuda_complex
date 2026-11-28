"""20-rep speedup benchmarks for CVNN building blocks, 3M TensorCore GEMM/Conv, MRI, Radar, MIMO, Quantum, and Audio."""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import cplx_torch as ct  # noqa: E402
from cplx_torch import audio as CA  # noqa: E402
from cplx_torch import comms as CC  # noqa: E402
from cplx_torch import functional as CF  # noqa: E402
from cplx_torch import mri as CM  # noqa: E402
from cplx_torch import quantum as CQ  # noqa: E402
from cplx_torch import radar as CR  # noqa: E402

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

    with torch.no_grad():
        # 1. ComplexBatchNorm2d (16x64x128x128)
        x_bn = torch.randn(16, 64, 128, 128, dtype=torch.cfloat, device="cuda")
        bn = ct.ComplexBatchNorm2d(64).cuda()

        def eager_bn2d() -> torch.Tensor:
            xr, xi = x_bn.real, x_bn.imag
            mr = xr.mean(dim=(0, 2, 3), keepdim=True)
            mi = xi.mean(dim=(0, 2, 3), keepdim=True)
            dr, di = xr - mr, xi - mi
            vrr = (dr * dr).mean(dim=(0, 2, 3), keepdim=True) + 1e-5
            vii = (di * di).mean(dim=(0, 2, 3), keepdim=True) + 1e-5
            vri = (dr * di).mean(dim=(0, 2, 3), keepdim=True)
            s = torch.sqrt((vrr * vii - vri * vri).clamp_min(1e-12))
            t = torch.sqrt((vrr + vii + 2.0 * s).clamp_min(1e-12))
            inv = 1.0 / (s * t + 1e-12)
            return torch.complex((vii + s) * inv * dr + (-vri * inv) * di, (-vri * inv) * dr + (vrr + s) * inv * di)

        rec("cvnn_batchnorm2d_16x64x128x128", eager_bn2d, lambda: bn(x_bn))

        # 2. ComplexModMaxPool2d (16x64x128x128)
        def eager_maxpool() -> torch.Tensor:
            _, idx = F.max_pool2d(x_bn.abs(), 2, return_indices=True)
            b, c, h, w = idx.shape
            return x_bn.reshape(b, c, -1).gather(2, idx.reshape(b, c, -1)).reshape(b, c, h, w)

        rec("cvnn_mod_maxpool2d_16x64x128x128", eager_maxpool, lambda: CF.mod_max_pool2d(x_bn, 2))
        del x_bn, bn

        # 3. 3M Gauss Linear (2048x2048) & Conv2d (16x64x128x128) vs Native ComplexFloat & 4M BF16
        xl = torch.randn(2048, 2048, dtype=torch.cfloat, device="cuda")
        wl = torch.randn(2048, 2048, dtype=torch.cfloat, device="cuda")
        rec("cvnn_linear_2048_3m_bf16_vs_cfloat", lambda: F.linear(xl, wl), lambda: CF.complex_linear(xl, wl, precision="3m_bf16"))
        rec("cvnn_linear_2048_3m_bf16_vs_4m_bf16", lambda: CF.complex_linear(xl, wl, precision="bf16"), lambda: CF.complex_linear(xl, wl, precision="3m_bf16"))
        del xl, wl

        xc = torch.randn(16, 64, 128, 128, dtype=torch.cfloat, device="cuda")
        wc = torch.randn(64, 64, 3, 3, dtype=torch.cfloat, device="cuda")
        rec("cvnn_conv2d_3m_bf16_vs_cfloat", lambda: F.conv2d(xc, wc, padding=1), lambda: CF.complex_conv2d(xc, wc, padding=1, precision="3m_bf16"))
        del xc, wc

        # 4. Complex Softmax & ModSwiGLU & ModSiLU
        xs = torch.randn(2048, 2048, dtype=torch.cfloat, device="cuda")
        vg = torch.randn(2048, 2048, dtype=torch.cfloat, device="cuda")
        rec("cvnn_softmax_2048x2048", lambda: F.softmax(xs.abs(), dim=-1) * (xs / (xs.abs() + 1e-12)), lambda: CF.complex_softmax(xs))
        rec("cvnn_mod_swiglu_4M", lambda: (xs * torch.sigmoid(xs.abs())) * vg, lambda: CF.mod_swiglu(xs, vg))
        del xs, vg

        # 5. MRI 2D Kaiser-Bessel NUFFT (4 coils x 65536 pts on 512x512 grid, width J=4)
        grid = torch.randn(4, 512, 512, dtype=torch.cfloat, device="cuda")
        pts = torch.rand(65536, 2, device="cuda") * (512.0 - 8.0) + 4.0

        def eager_kb_bilinear_proxy() -> torch.Tensor:
            out = torch.zeros(4, 65536, dtype=torch.cfloat, device="cuda")
            iy0 = torch.floor(pts[:, 0]).long() - 1
            ix0 = torch.floor(pts[:, 1]).long() - 1
            for dy in range(4):
                for dx in range(4):
                    wy = 1.0 - (pts[:, 0] - (iy0 + dy)).abs() * 0.25
                    wx = 1.0 - (pts[:, 1] - (ix0 + dx)).abs() * 0.25
                    out = out + grid[:, iy0 + dy, ix0 + dx] * (wy * wx)
            return out

        rec("mri_nufft2d_interp_4x65536_J4", eager_kb_bilinear_proxy, lambda: CM.kb_nufft_2d_interp(grid, pts, width_j=4))
        del grid, pts

        # 6. Radar 2D SAR Backprojection (256x256 pixels, 512 pulses)
        ant = torch.randn(512, 3, device="cuda")
        pix = torch.randn(256 * 256, 3, device="cuda")
        rc = torch.randn(512, 512, dtype=torch.cfloat, device="cuda")

        def eager_sar_bp() -> torch.Tensor:
            d = torch.cdist(pix, ant)
            idx = (d * 10.0).long().clamp(0, 511)
            p_idx = torch.arange(512, device="cuda")[None, :].expand_as(idx)
            samp = rc[p_idx, idx]
            phase = torch.exp(1j * 6.2831853 * d)
            return (samp * phase).sum(dim=1)

        rec("radar_sar_bp_256x256_512p", eager_sar_bp, lambda: CR.sar_backprojection_2d(pix, ant, rc, 0.0, 0.1, 1.5e8))
        del ant, pix, rc

        # 7. MIMO MMSE solve (4096 x 8 x 8)
        Hm = torch.randn(4096, 8, 8, dtype=torch.cfloat, device="cuda")
        ym = torch.randn(4096, 8, 1, dtype=torch.cfloat, device="cuda")
        rec("comms_mimo_mmse_4096x8x8", lambda: CC.mimo_mmse_equalize(Hm, ym, 0.1, use_fused_small=False), lambda: CC.mimo_mmse_equalize(Hm, ym, 0.1, use_fused_small=True))
        del Hm, ym

        # 8. RF Memory Polynomial (32 x 32768, M=5, P=4)
        xr = torch.randn(32, 32768, dtype=torch.cfloat, device="cuda")
        cf = torch.randn(5, 4, dtype=torch.cfloat, device="cuda")

        def eager_rf_mp() -> torch.Tensor:
            out = torch.zeros_like(xr)
            for m in range(5):
                xm = F.pad(xr, (m, 0))[..., :32768]
                r2 = xm.real.pow(2) + xm.imag.pow(2)
                for p in range(4):
                    out = out + cf[m, p] * xm * r2.pow(p)
            return out

        rec("comms_rf_mem_poly_32x32k_5x4", eager_rf_mp, lambda: CC.rf_memory_polynomial(xr, cf))
        del xr, cf

        # 9. Quantum 20-qubit 1Q gate & zero-copy Pauli ZIXY expectation
        sv = torch.randn(1 << 20, dtype=torch.cfloat, device="cuda")
        u2 = CQ.hadamard(device="cuda")

        def eager_qgate() -> torch.Tensor:
            v = sv.view(1 << 12, 2, 1 << 7)
            return torch.einsum("ij,ajb->aib", u2, v).reshape(-1)

        def eager_pauli() -> torch.Tensor:
            idx = torch.arange(1 << 20, device="cuda")
            partner = idx ^ 0b101
            par = ((partner & 0b11) == 1) | ((partner & 0b11) == 2)
            sgn = torch.where(par, -1.0, 1.0)
            return (sv.conj() * sgn * sv[partner]).real.sum()

        rec("quantum_gate_1q_20q", eager_qgate, lambda: CQ.apply_gate_1q(sv, u2, 7))
        rec("quantum_pauli_exp_20q", eager_pauli, lambda: CQ.pauli_expectation(sv, "ZIXI"))
        del sv, u2

        # 10. Audio DeepFilter2D (8 x 256 x 257, 5x3 = 15 taps)
        ax = torch.randn(8, 256, 257, dtype=torch.cfloat, device="cuda")
        aw = torch.randn(8, 256, 257, 15, dtype=torch.cfloat, device="cuda")

        def eager_df2d() -> torch.Tensor:
            pad_x = F.pad(ax, (1, 1, 2, 2))
            unfolded = pad_x.unfold(1, 5, 1).unfold(2, 3, 1).reshape(8, 256, 257, 15)
            return (unfolded * aw).sum(dim=-1)

        rec("audio_deep_filter_8x256x257_5x3", eager_df2d, lambda: CA.complex_deep_filter(ax, aw, 5, 3, center_t=2))
        del ax, aw

    out_path = Path("reports/bench/ai_and_domains_speedups.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"device": torch.cuda.get_device_name(0), "results": rows}, indent=2) + "\n", encoding="utf-8")

    print(f"{'Benchmark':<42} {'Baseline (ms)':>14} {'cplx_torch (ms)':>16} {'Speedup':>9}")
    print("-" * 85)
    for r in rows:
        b = f"{r['baseline']['mean_ms']:.3f}" if r["baseline"] else "-"
        f = f"{r['cplx_torch']['mean_ms']:.3f}"
        sp = f"{r['speedup']:.2f}x" if r["speedup"] else "-"
        print(f"{r['name']:<42} {b:>14} {f:>16} {sp:>9}")
    print("Wrote:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
