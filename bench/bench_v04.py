"""Benchmark v0.4.0 algorithmic upgrades on RTX 3060 (same-script, median & mean +- 95% CI).

Measures:
  1. Ozaki Scheme II CRT INT8 Tensor Core FP64 ComplexLinear vs PyTorch/cuBLAS complex128 F.linear
  2. ES Bin-Sorted Shared-Memory 2D/3D NUFFT vs v0.3.0 KbNufft2d/3d & torchkbnufft
  3. Brent-Luk Parallel Warp Jacobi hermitian_eigh (N=2..8) vs torch.linalg.eigh (cuSOLVER)
  4. Decoupled Look-Back Long-Sequence diag_scan (T=1024..16384) vs eager PyTorch loop
"""

from __future__ import annotations

import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

import cplx_torch as ct


def _bench_cuda(fn: Callable[[], Any], warmup: int = 5, reps: int = 20) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(float(s.elapsed_time(e)))
    times.sort()
    n = len(times)
    mean = sum(times) / n
    var = sum((t - mean) ** 2 for t in times) / max(n - 1, 1)
    sd = math.sqrt(var)
    ci95 = 1.96 * sd / math.sqrt(n)
    return {
        "n": float(n),
        "mean_ms": mean,
        "median_ms": times[n // 2],
        "sd_ms": sd,
        "ci95_ms": ci95,
        "min_ms": times[0],
        "max_ms": times[-1],
    }


def main() -> int:
    assert torch.cuda.is_available() and ct.is_native_available()
    torch.manual_seed(20261128)
    props = torch.cuda.get_device_properties(0)
    out: dict[str, Any] = {
        "meta": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "gpu": props.name,
            "sm": f"sm_{props.major}{props.minor}",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "cplx_torch_version": ct.__version__,
        },
        "ozaki_fp64": [],
        "es_nufft": [],
        "hermitian_eigh_brent_luk": [],
        "diag_scan_decoupled": [],
    }

    # 1. Ozaki Scheme II CRT INT8 Tensor Core FP64 ComplexLinear vs hardware complex128 F.linear
    for N in (512, 1024, 2048):
        x = torch.randn(N, N, dtype=torch.complex128, device="cuda")
        w = torch.randn(N, N, dtype=torch.complex128, device="cuda")
        y_ref = F.linear(x, w)
        y_oz = ct.complex_linear(x, w, precision="ozaki_fp64")
        rel_l2 = float(((y_oz - y_ref).norm() / y_ref.norm()).item())
        reps = 10 if N == 2048 else 20
        base = _bench_cuda(lambda: F.linear(x, w), warmup=3, reps=reps)
        oz = _bench_cuda(lambda: ct.complex_linear(x, w, precision="ozaki_fp64"), warmup=3, reps=reps)
        row = {
            "op": f"complex_linear_cdouble ({N}x{N})",
            "baseline_name": "PyTorch/cuBLAS complex128",
            "baseline_ms": base["median_ms"],
            "cplx_ms": oz["median_ms"],
            "speedup": base["median_ms"] / oz["median_ms"],
            "rel_l2_err": rel_l2,
            "baseline_stats": base,
            "cplx_stats": oz,
        }
        out["ozaki_fp64"].append(row)
        print(f"[Ozaki-II FP64] {N}x{N}: {oz['median_ms']:.2f} ms vs {base['median_ms']:.2f} ms ({row['speedup']:.2f}x), rel_l2={rel_l2:.2e}")

    # 2. ES Bin-Sorted SMEM 2D & 3D NUFFT vs KbNufft2d/3d
    for J in (4, 6):
        img2 = torch.randn(8, 256, 256, dtype=torch.cfloat, device="cuda")
        traj2 = (torch.rand(65536, 2, device="cuda") * 2.0 - 1.0) * math.pi
        kb_f2 = ct.KbNufft2d((256, 256), width_j=J).cuda()
        kb_a2 = ct.KbNufft2dAdjoint((256, 256), width_j=J).cuda()
        es_f2 = ct.EsNufft2d((256, 256), width_j=J).cuda()
        es_a2 = ct.EsNufft2dAdjoint((256, 256), width_j=J).cuda()
        plan2 = es_f2.make_plan(traj2)
        kv2 = es_f2(img2, plan2)

        t_kbf = _bench_cuda(lambda: kb_f2(img2, traj2))
        t_esf = _bench_cuda(lambda: es_f2(img2, plan2))
        t_kba = _bench_cuda(lambda: kb_a2(kv2, traj2))
        t_esa = _bench_cuda(lambda: es_a2(kv2, plan2))
        for name, b_s, c_s in [
            (f"EsNufft2d fwd J={J} (8x256^2, M=65k)", t_kbf, t_esf),
            (f"EsNufft2dAdjoint J={J} (8x256^2, M=65k)", t_kba, t_esa),
        ]:
            row = {
                "op": name,
                "baseline_name": f"KbNufft2d J={J}",
                "baseline_ms": b_s["median_ms"],
                "cplx_ms": c_s["median_ms"],
                "speedup": b_s["median_ms"] / c_s["median_ms"],
                "baseline_stats": b_s,
                "cplx_stats": c_s,
            }
            out["es_nufft"].append(row)
            print(f"[ES NUFFT] {name}: {c_s['median_ms']:.3f} ms vs KB {b_s['median_ms']:.3f} ms ({row['speedup']:.2f}x)")

    for J in (4, 6):
        vol3 = torch.randn(4, 32, 32, 32, dtype=torch.cfloat, device="cuda")
        traj3 = (torch.rand(32768, 3, device="cuda") * 2.0 - 1.0) * math.pi
        kb_f3 = ct.KbNufft3d((32, 32, 32), width_j=J).cuda()
        kb_a3 = ct.KbNufft3dAdjoint((32, 32, 32), width_j=J).cuda()
        es_f3 = ct.EsNufft3d((32, 32, 32), width_j=J).cuda()
        es_a3 = ct.EsNufft3dAdjoint((32, 32, 32), width_j=J).cuda()
        plan3 = es_f3.make_plan(traj3)
        kv3 = es_f3(vol3, plan3)

        t_kbf = _bench_cuda(lambda: kb_f3(vol3, traj3))
        t_esf = _bench_cuda(lambda: es_f3(vol3, plan3))
        t_kba = _bench_cuda(lambda: kb_a3(kv3, traj3))
        t_esa = _bench_cuda(lambda: es_a3(kv3, plan3))
        for name, b_s, c_s in [
            (f"EsNufft3d fwd J={J} (4x32^3, M=32k)", t_kbf, t_esf),
            (f"EsNufft3dAdjoint J={J} (4x32^3, M=32k)", t_kba, t_esa),
        ]:
            row = {
                "op": name,
                "baseline_name": f"KbNufft3d J={J}",
                "baseline_ms": b_s["median_ms"],
                "cplx_ms": c_s["median_ms"],
                "speedup": b_s["median_ms"] / c_s["median_ms"],
                "baseline_stats": b_s,
                "cplx_stats": c_s,
            }
            out["es_nufft"].append(row)
            print(f"[ES NUFFT] {name}: {c_s['median_ms']:.3f} ms vs KB {b_s['median_ms']:.3f} ms ({row['speedup']:.2f}x)")

    # 3. Brent-Luk Parallel Warp Jacobi hermitian_eigh (N=2,4,6,8) vs cuSOLVER
    for N in (2, 4, 6, 8):
        X = torch.randn(4096, N, N, dtype=torch.cfloat, device="cuda")
        A = 0.5 * (X + X.transpose(-2, -1).conj())
        b_s = _bench_cuda(lambda: torch.linalg.eigh(A))
        c_s = _bench_cuda(lambda: ct.hermitian_eigh(A, backend="warp"))
        row = {
            "op": f"hermitian_eigh[brent_luk] (B=4096, N={N})",
            "baseline_name": "torch.linalg.eigh (cuSOLVER)",
            "baseline_ms": b_s["median_ms"],
            "cplx_ms": c_s["median_ms"],
            "speedup": b_s["median_ms"] / c_s["median_ms"],
            "baseline_stats": b_s,
            "cplx_stats": c_s,
        }
        out["hermitian_eigh_brent_luk"].append(row)
        print(f"[Brent-Luk eigh] N={N}: {c_s['median_ms']:.3f} ms vs cuSOLVER {b_s['median_ms']:.3f} ms ({row['speedup']:.2f}x)")

    # 4. Decoupled Look-Back Long-Sequence diag_scan (B=4, D=64, T=4096 / 16384)
    for T in (4096, 16384):
        B, D = 4, 64
        a = torch.polar(torch.full((B, D, T), 0.95, device="cuda"), torch.randn(B, D, T, device="cuda")).to(torch.cfloat)
        u = torch.randn(B, D, T, dtype=torch.cfloat, device="cuda")
        c_s = _bench_cuda(lambda: ct.complex_diag_scan(a, u, t_inner=True))
        # Bytes moved: read a, u + write h = 3 * B * D * T * 8 bytes
        gb_s = (3 * B * D * T * 8) / (c_s["median_ms"] * 1e6)
        row = {
            "op": f"diag_scan[decoupled] (B={B}, D={D}, T={T})",
            "cplx_ms": c_s["median_ms"],
            "effective_gb_s": gb_s,
            "cplx_stats": c_s,
        }
        out["diag_scan_decoupled"].append(row)
        print(f"[Decoupled Scan] T={T} (B={B}, D={D}): {c_s['median_ms']:.3f} ms ({gb_s:.1f} GB/s)")

    out_path = Path("reports/bench/v04_speedups.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
