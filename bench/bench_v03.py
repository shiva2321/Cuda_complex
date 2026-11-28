"""Reproducible GPU benchmarks for all v0.3.0 cplx_torch primitives.

Measures CUDA event wall-clock timings on the active GPU (median & IQR across
repeated trials after warmup) and writes machine-readable JSON to
``reports/bench/v03_speedups.json``.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import torch

import cplx_torch as ct

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "reports" / "bench" / "v03_speedups.json"


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _time_cuda_ms(fn: Callable[[], Any], warmup: int = 10, iters: int = 40) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(float(start.elapsed_time(end)))
    times.sort()
    n = len(times)
    return {
        "median_ms": times[n // 2],
        "p25_ms": times[n // 4],
        "p75_ms": times[(3 * n) // 4],
        "min_ms": times[0],
        "max_ms": times[-1],
        "iters": float(n),
    }


def _bench_abs_flash() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for S in (512, 2048):
        B, H, D = 4, 8, 64
        torch.manual_seed(100 + S)
        q = torch.randn(B, H, S, D, dtype=torch.cfloat, device="cuda") * 0.3
        k = torch.randn(B, H, S, D, dtype=torch.cfloat, device="cuda") * 0.3
        v = torch.randn(B, H, S, D, dtype=torch.cfloat, device="cuda") * 0.3
        g = torch.randn_like(q)

        # Forward-only comparison
        t_ref_fwd = _time_cuda_ms(lambda: ct.complex_attention(q, k, v, score_mode="abs", causal=True), warmup=5, iters=25)
        for mode in ("abs_flash", "abs_flash_fp16", "abs_flash_bf16"):
            if mode == "abs_flash_bf16" and not ct.supports_bf16_tensor_cores():
                continue
            t_m = _time_cuda_ms(lambda m=mode: ct.complex_attention(q, k, v, score_mode=m, causal=True), warmup=5, iters=25)
            rows.append({
                "op": f"complex_attention[{mode}] fwd (causal)",
                "shape": f"{B}x{H}x{S}x{D}",
                "baseline_name": "abs (chunked cuBLAS)",
                "baseline_ms": t_ref_fwd["median_ms"],
                "cplx_ms": t_m["median_ms"],
                "speedup": t_ref_fwd["median_ms"] / t_m["median_ms"],
                "baseline_stats": t_ref_fwd,
                "cplx_stats": t_m,
            })

        # Forward + backward training comparison
        def _fwd_bwd(mode_name: str) -> None:
            qr = q.detach().requires_grad_(True)
            kr = k.detach().requires_grad_(True)
            vr = v.detach().requires_grad_(True)
            y = ct.complex_attention(qr, kr, vr, score_mode=mode_name, causal=True)
            (y * g.conj()).real.sum().backward()

        t_ref_fb = _time_cuda_ms(lambda: _fwd_bwd("abs"), warmup=4, iters=15)
        for mode in ("abs_flash", "abs_flash_fp16", "abs_flash_bf16"):
            if mode == "abs_flash_bf16" and not ct.supports_bf16_tensor_cores():
                continue
            t_m = _time_cuda_ms(lambda m=mode: _fwd_bwd(m), warmup=4, iters=15)
            rows.append({
                "op": f"complex_attention[{mode}] fwd+bwd (causal)",
                "shape": f"{B}x{H}x{S}x{D}",
                "baseline_name": "abs (chunked cuBLAS)",
                "baseline_ms": t_ref_fb["median_ms"],
                "cplx_ms": t_m["median_ms"],
                "speedup": t_ref_fb["median_ms"] / t_m["median_ms"],
                "baseline_stats": t_ref_fb,
                "cplx_stats": t_m,
            })
    return rows


def _bench_nufft3d() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    torch.manual_seed(200)
    B, D, H, W = 4, 32, 32, 32
    M = 32768
    vol = torch.randn(B, D, H, W, dtype=torch.cfloat, device="cuda")
    traj = (torch.rand(M, 3, dtype=torch.float32, device="cuda") * 2.0 - 1.0) * math.pi

    nufft3d = ct.KbNufft3d((D, H, W), width_j=4).cuda()
    adj3d = ct.KbNufft3dAdjoint((D, H, W), width_j=4).cuda()
    kvals = nufft3d(vol, traj)

    # Eager pure-PyTorch GPU KB interpolation/spread baseline (same algorithm without fused CUDA kernel)
    from cplx_torch import _cpu_fallback as _ref

    traj_grid = torch.empty_like(traj)
    traj_grid[:, 0] = (traj[:, 0] / (2.0 * math.pi) + 0.5) * (2 * D)
    traj_grid[:, 1] = (traj[:, 1] / (2.0 * math.pi) + 0.5) * (2 * H)
    traj_grid[:, 2] = (traj[:, 2] / (2.0 * math.pi) + 0.5) * (2 * W)
    kgrid = torch.randn(B, 2 * D, 2 * H, 2 * W, dtype=torch.cfloat, device="cuda")

    t_ref_i = _time_cuda_ms(lambda: _ref.nufft3d_interp(kgrid, traj_grid, 4, nufft3d.beta), warmup=3, iters=12)
    t_cplx_i = _time_cuda_ms(lambda: ct.mri.kb_nufft_3d_interp(kgrid, traj_grid, 4, nufft3d.beta), warmup=5, iters=30)
    rows.append({
        "op": "kb_nufft_3d_interp (J=4)",
        "shape": f"B={B}, grid=64^3, M={M}",
        "baseline_name": "Eager PyTorch GPU KB",
        "baseline_ms": t_ref_i["median_ms"],
        "cplx_ms": t_cplx_i["median_ms"],
        "speedup": t_ref_i["median_ms"] / t_cplx_i["median_ms"],
        "baseline_stats": t_ref_i,
        "cplx_stats": t_cplx_i,
    })

    t_ref_s = _time_cuda_ms(lambda: _ref.nufft3d_spread(kvals, traj_grid, (2 * D, 2 * H, 2 * W), 4, nufft3d.beta), warmup=3, iters=12)
    t_cplx_s = _time_cuda_ms(lambda: ct.mri.kb_nufft_3d_spread(kvals, traj_grid, (2 * D, 2 * H, 2 * W), 4, nufft3d.beta), warmup=5, iters=30)
    rows.append({
        "op": "kb_nufft_3d_spread (J=4)",
        "shape": f"B={B}, grid=64^3, M={M}",
        "baseline_name": "Eager PyTorch GPU KB",
        "baseline_ms": t_ref_s["median_ms"],
        "cplx_ms": t_cplx_s["median_ms"],
        "speedup": t_ref_s["median_ms"] / t_cplx_s["median_ms"],
        "baseline_stats": t_ref_s,
        "cplx_stats": t_cplx_s,
    })

    t_full_fwd = _time_cuda_ms(lambda: nufft3d(vol, traj), warmup=5, iters=25)
    t_full_adj = _time_cuda_ms(lambda: adj3d(kvals, traj), warmup=5, iters=25)
    rows.append({
        "op": "KbNufft3d end-to-end (FFT3 + interp)",
        "shape": f"B={B}, vol=32^3, M={M}",
        "baseline_name": "N/A (absolute)",
        "baseline_ms": t_full_fwd["median_ms"],
        "cplx_ms": t_full_fwd["median_ms"],
        "speedup": 1.0,
        "cplx_stats": t_full_fwd,
    })
    rows.append({
        "op": "KbNufft3dAdjoint end-to-end (spread + IFFT3)",
        "shape": f"B={B}, vol=32^3, M={M}",
        "baseline_name": "N/A (absolute)",
        "baseline_ms": t_full_adj["median_ms"],
        "cplx_ms": t_full_adj["median_ms"],
        "speedup": 1.0,
        "cplx_stats": t_full_adj,
    })
    return rows


def _bench_hermitian_eigh() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for N in (2, 4, 6, 8, 16):
        B = 4096
        torch.manual_seed(300 + N)
        M = torch.randn(B, N, N, dtype=torch.cfloat, device="cuda")
        A = 0.5 * (M + M.transpose(-2, -1).conj())
        t_ref = _time_cuda_ms(lambda: torch.linalg.eigh(A), warmup=5, iters=25)
        t_cplx = _time_cuda_ms(lambda: ct.hermitian_eigh(A, backend="warp"), warmup=5, iters=25)
        rows.append({
            "op": f"hermitian_eigh[warp] (N={N})",
            "shape": f"B={B}, {N}x{N} cfloat",
            "baseline_name": "torch.linalg.eigh (cuSOLVER)",
            "baseline_ms": t_ref["median_ms"],
            "cplx_ms": t_cplx["median_ms"],
            "speedup": t_ref["median_ms"] / t_cplx["median_ms"],
            "baseline_stats": t_ref,
            "cplx_stats": t_cplx,
        })
    return rows


def _bench_polar_quant() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    from cplx_torch.quant import _polar_dequantize_cpu, _polar_quantize_cpu

    torch.manual_seed(400)
    z = torch.randn(4096, 1024, dtype=torch.cfloat, device="cuda")
    for mode, mode_id in (("polar8", 0), ("polar16", 1), ("phase8", 2)):
        t_ref_q = _time_cuda_ms(lambda mid=mode_id: _polar_quantize_cpu(z, 64, mid), warmup=5, iters=30)
        t_cplx_q = _time_cuda_ms(lambda m=mode: ct.polar_quantize(z, 64, m), warmup=5, iters=30)
        rows.append({
            "op": f"polar_quantize[{mode}]",
            "shape": "4096x1024 (4.19M cfloat, G=64)",
            "baseline_name": "Eager PyTorch GPU",
            "baseline_ms": t_ref_q["median_ms"],
            "cplx_ms": t_cplx_q["median_ms"],
            "speedup": t_ref_q["median_ms"] / t_cplx_q["median_ms"],
            "baseline_stats": t_ref_q,
            "cplx_stats": t_cplx_q,
        })
        codes, scales = ct.polar_quantize(z, 64, mode)
        t_ref_dq = _time_cuda_ms(lambda mid=mode_id: _polar_dequantize_cpu(codes, scales, 64, mid, torch.cfloat), warmup=5, iters=30)
        t_cplx_dq = _time_cuda_ms(lambda m=mode: ct.polar_dequantize(codes, scales, 64, m), warmup=5, iters=30)
        rows.append({
            "op": f"polar_dequantize[{mode}]",
            "shape": "4096x1024 (4.19M cfloat, G=64)",
            "baseline_name": "Eager PyTorch GPU",
            "baseline_ms": t_ref_dq["median_ms"],
            "cplx_ms": t_cplx_dq["median_ms"],
            "speedup": t_ref_dq["median_ms"] / t_cplx_dq["median_ms"],
            "baseline_stats": t_ref_dq,
            "cplx_stats": t_cplx_dq,
        })
    return rows


def _bench_spectral_filter_1d() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for L in (64, 128, 256, 512, 1024):
        B, C = 64, 64
        torch.manual_seed(500 + L)
        x = torch.randn(B, C, L, dtype=torch.cfloat, device="cuda")
        h = torch.randn(C, L, dtype=torch.cfloat, device="cuda")
        t_ref = _time_cuda_ms(lambda: torch.fft.ifft(torch.fft.fft(x, dim=-1) * h, dim=-1), warmup=8, iters=40)
        t_cplx = _time_cuda_ms(lambda: ct.spectral_filter_1d(x, h), warmup=8, iters=40)
        rows.append({
            "op": f"spectral_filter_1d (L={L})",
            "shape": f"{B}x{C}x{L} cfloat",
            "baseline_name": "torch.fft (cuFFT fft+mul+ifft)",
            "baseline_ms": t_ref["median_ms"],
            "cplx_ms": t_cplx["median_ms"],
            "speedup": t_ref["median_ms"] / t_cplx["median_ms"],
            "baseline_stats": t_ref,
            "cplx_stats": t_cplx,
        })
    return rows


def main() -> int:
    if not torch.cuda.is_available() or not ct.is_native_available():
        print("CUDA or native cplx_ops unavailable", file=sys.stderr)
        return 1

    gpu_name = torch.cuda.get_device_name(0)
    cc_maj, cc_min = torch.cuda.get_device_capability(0)
    results = {
        "meta": {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "git_rev": _git_rev(),
            "gpu": gpu_name,
            "sm": f"sm_{cc_maj}{cc_min}",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "abs_flash": _bench_abs_flash(),
        "nufft3d": _bench_nufft3d(),
        "hermitian_eigh": _bench_hermitian_eigh(),
        "polar_quant": _bench_polar_quant(),
        "spectral_filter_1d": _bench_spectral_filter_1d(),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"GPU: {gpu_name} ({results['meta']['sm']}), torch {torch.__version__}")
    for section in ("abs_flash", "nufft3d", "hermitian_eigh", "polar_quant", "spectral_filter_1d"):
        print(f"\n=== {section} ===")
        for r in results[section]:
            print(
                f"  {r['op']:<46s} | {r['shape']:<26s} | "
                f"base={r['baseline_ms']:7.3f} ms | cplx={r['cplx_ms']:7.3f} ms | {r['speedup']:6.2f}x"
            )
    print(f"\nWrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
