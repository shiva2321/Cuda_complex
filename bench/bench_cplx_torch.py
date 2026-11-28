"""Fast 20-rep comparison: PyTorch eager complex vs cplx_torch CUDA 13.5 kernels."""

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

WARMUP = 5
REPS = 20
SEED = 20261127


def time_cuda_op(fn: Callable[[], Any], warmup: int = WARMUP, reps: int = REPS) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(reps):
        st = torch.cuda.Event(enable_timing=True)
        en = torch.cuda.Event(enable_timing=True)
        st.record()
        fn()
        en.record()
        torch.cuda.synchronize()
        times_ms.append(float(st.elapsed_time(en)))
    mean_ms = statistics.mean(times_ms)
    sd_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    ci95 = 1.96 * sd_ms / math.sqrt(len(times_ms))
    return {
        "n": len(times_ms),
        "mean_ms": mean_ms,
        "median_ms": statistics.median(times_ms),
        "sd_ms": sd_ms,
        "ci95_ms": ci95,
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
    }


def main() -> int:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    pairs: list[dict[str, Any]] = []

    def record(name: str, eager_fn: Callable[[], Any] | None, fused_fn: Callable[[], Any]) -> None:
        eager_s = time_cuda_op(eager_fn) if eager_fn is not None else None
        fused_s = time_cuda_op(fused_fn)
        speedup = (eager_s["mean_ms"] / fused_s["mean_ms"]) if eager_s is not None else None
        pairs.append({"name": name, "eager": eager_s, "cplx_torch": fused_s, "speedup": speedup})

    # 1. modReLU (8M cfloat & 8M chalf)
    n_pw = 8_388_608
    z_pw = torch.randn(n_pw, dtype=torch.cfloat, device="cuda")
    b_pw = torch.tensor([-0.1], dtype=torch.float32, device="cuda")
    record(
        "modrelu_cfloat_8M",
        lambda: F.relu(z_pw.abs() + b_pw) / (z_pw.abs() + 1e-6) * z_pw,
        lambda: ct.modrelu(z_pw, b_pw, 1e-6),
    )

    z_h = z_pw.to(torch.complex32)
    b_h = torch.tensor([-0.1], dtype=torch.float16, device="cuda")
    record(
        "modrelu_chalf_8M",
        lambda: F.relu(z_h.abs() + b_h) / (z_h.abs() + 1e-3) * z_h,
        lambda: ct.modrelu(z_h, b_h, 1e-3),
    )
    del z_pw, b_pw, z_h, b_h

    # 2. Complex Whitening LayerNorm (64 x 512 x 256 cfloat)
    B, S, D = 64, 512, 256
    x_ln = torch.randn(B, S, D, dtype=torch.cfloat, device="cuda")
    g_rr = torch.ones(D, dtype=torch.float32, device="cuda")
    g_ii = torch.ones(D, dtype=torch.float32, device="cuda")
    g_ri = torch.zeros(D, dtype=torch.float32, device="cuda")
    gamma_ln = torch.stack([g_rr, g_ii, g_ri], dim=-1).contiguous()
    beta_ln = torch.zeros(D, dtype=torch.cfloat, device="cuda")

    def eager_ln() -> torch.Tensor:
        xr, xi = x_ln.real, x_ln.imag
        cr, ci = xr - xr.mean(-1, keepdim=True), xi - xi.mean(-1, keepdim=True)
        vrr = (cr * cr).mean(-1, keepdim=True) + 1e-5
        vii = (ci * ci).mean(-1, keepdim=True) + 1e-5
        vri = (cr * ci).mean(-1, keepdim=True)
        tr = vrr + vii
        s = torch.sqrt((vrr * vii - vri * vri).clamp_min(1e-12))
        inv = 1.0 / (torch.sqrt((tr + 2.0 * s).clamp_min(1e-12)) * s)
        nr = (vii + s) * inv * cr + (-vri * inv) * ci
        ni = (-vri * inv) * cr + (vrr + s) * inv * ci
        return torch.complex(g_rr * nr + g_ri * ni, g_ri * nr + g_ii * ni) + beta_ln

    record("layernorm_whitening_64x512x256_cfloat", eager_ln, lambda: ct.complex_layernorm(x_ln, gamma_ln, beta_ln, 1e-5))
    record("rmsnorm_64x512x256_cfloat", None, lambda: ct.complex_rmsnorm(x_ln, g_rr, 1e-5))
    del x_ln, g_rr, g_ii, g_ri, gamma_ln, beta_ln

    # 3. Parallel Complex Diagonal Scan (64 x 512 x 256 cfloat)
    a_sc = torch.randn(64, 512, 256, dtype=torch.cfloat, device="cuda") * 0.9
    u_sc = torch.randn(64, 512, 256, dtype=torch.cfloat, device="cuda")

    def eager_scan() -> torch.Tensor:
        hs = []
        h = torch.zeros(64, 256, dtype=torch.cfloat, device="cuda")
        for t in range(512):
            h = a_sc[:, t, :] * h + u_sc[:, t, :]
            hs.append(h)
        return torch.stack(hs, dim=1)

    record("diag_scan_64x512x256_cfloat", eager_scan, lambda: ct.complex_diag_scan(a_sc, u_sc))
    del a_sc, u_sc

    # 4. Complex Linear 2048x2048: native FP32 cfloat vs 4M bf16 / fp16 & chalf
    M = K = N = 2048
    x_lin = torch.randn(M, K, dtype=torch.cfloat, device="cuda")
    w_lin = torch.randn(N, K, dtype=torch.cfloat, device="cuda")
    b_lin = torch.randn(N, dtype=torch.cfloat, device="cuda")
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    record("linear_2048_cfloat_default_vs_4m_bf16", lambda: F.linear(x_lin, w_lin, b_lin), lambda: ct.complex_linear(x_lin, w_lin, b_lin, precision="bf16"))
    torch.backends.cuda.matmul.allow_tf32 = old_tf32
    x_ch = x_lin.to(torch.complex32)
    w_ch = w_lin.to(torch.complex32)
    b_ch = b_lin.to(torch.complex32)
    record("linear_2048_chalf_new_capability", None, lambda: ct.complex_linear(x_ch, w_ch, b_ch, precision="auto"))
    del x_lin, w_lin, b_lin, x_ch, w_ch, b_ch

    out_path = Path("reports/bench/cplx_torch_speedups.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "results": pairs}, indent=2) + "\n", encoding="utf-8")

    print(f"{'Operation':<40} {'Eager (ms)':>11} {'cplx_torch (ms)':>16} {'Speedup':>9}")
    print("-" * 80)
    for row in pairs:
        e_ms = f"{row['eager']['mean_ms']:.3f}" if row["eager"] else "N/A (crash)"
        f_ms = f"{row['cplx_torch']['mean_ms']:.3f}"
        sp = f"{row['speedup']:.2f}x" if row["speedup"] else "enables"
        print(f"{row['name']:<40} {e_ms:>11} {f_ms:>16} {sp:>9}")
    print("Wrote:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
