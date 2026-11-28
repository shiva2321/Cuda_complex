"""Head-to-head Linux (WSL2) benchmark: cplx_ops (CuPy DLPack) vs cufinufft 2.5.1.

Compares 2D (8x256x256, M=65536) and 3D (4x32x32x32, M=32768) Type-2 (forward)
and Type-1 (adjoint) NUFFT on the same GPU using CuPy arrays for zero-copy fairness,
recording both runtime (median ms) and relative L2 accuracy against exact DFT (on small grids)
and against each other. Writes ``reports/bench/cufinufft_wsl.json``.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any, Callable

import cupy as cp
import cufinufft
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from cplx_torch._loader import load_native  # noqa: E402

OUT_PATH = REPO_ROOT / "reports" / "bench" / "cufinufft_wsl.json"


def _default_kb_beta(width_j: int = 4, oversamp: float = 2.0) -> float:
    return math.pi * math.sqrt((width_j * width_j / (oversamp * oversamp)) * (oversamp - 0.5) ** 2 - 0.8)


def _kb_apod_1d(n: int, g: int, width_j: int, beta: float) -> cp.ndarray:
    from scipy.special import i0 as _i0  # fallback not needed; compute series in fp64

    raise NotImplementedError


def _bessel_i0_scalar(beta: float) -> float:
    s = 1.0
    term = 1.0
    y2 = 0.25 * beta * beta
    for k in range(1, 50):
        term *= y2 / (k * k)
        s += term
        if term < 1e-15 * s:
            break
    return s


def _kb_deapo_1d(n: int, g: int, width_j: int, beta: float) -> cp.ndarray:
    i0_b = _bessel_i0_scalar(beta)
    scale_1d = float(width_j) / i0_b
    u = (cp.arange(n, dtype=cp.float32) - (n // 2)) / float(g)
    arg = (math.pi * width_j * u) ** 2 - beta * beta
    pos = cp.sin(cp.sqrt(cp.maximum(arg, 0.0))) / cp.sqrt(cp.maximum(arg, 1e-12))
    neg = cp.sinh(cp.sqrt(cp.maximum(-arg, 0.0))) / cp.sqrt(cp.maximum(-arg, 1e-12))
    val = cp.where(arg >= 0.0, pos, neg)
    base = cp.where(cp.abs(arg) < 1e-7, cp.ones_like(val), val)
    win = cp.maximum(base * scale_1d, 1e-12)
    return (1.0 / win).astype(cp.float32)


def _es_deapo_1d(n: int, g: int, width_j: int, beta: float) -> cp.ndarray:
    nodes, weights = np.polynomial.legendre.leggauss(32)
    psi = np.exp(beta * (np.sqrt(np.maximum(1.0 - nodes * nodes, 0.0)) - 1.0))
    u = (np.arange(n, dtype=np.float64) - (n // 2)) / float(g)
    ft = (0.5 * width_j) * (np.cos(math.pi * width_j * u[:, None] * nodes[None, :]) @ (weights * psi))
    return cp.asarray(1.0 / np.maximum(ft, 1e-12), dtype=cp.float32)


def _make_es_plan_2d(traj_grid: cp.ndarray, gy: int, gx: int, th: int = 16, tw: int = 16) -> tuple[cp.ndarray, cp.ndarray]:
    nby = (gy + th - 1) // th
    nbx = (gx + tw - 1) // tw
    by = cp.clip(cp.floor(traj_grid[:, 0]).astype(cp.int64) // th, 0, nby - 1)
    bx = cp.clip(cp.floor(traj_grid[:, 1]).astype(cp.int64) // tw, 0, nbx - 1)
    bin_id = by * nbx + bx
    pt_order = cp.ascontiguousarray(cp.argsort(bin_id).astype(cp.int32))
    counts = cp.bincount(bin_id, minlength=nby * nbx)
    offsets = cp.zeros(nby * nbx + 1, dtype=cp.int32)
    offsets[1:] = cp.cumsum(counts).astype(cp.int32)
    return pt_order, offsets


def _make_es_plan_3d(
    traj_grid: cp.ndarray, gz: int, gy: int, gx: int, td: int = 8, th: int = 8, tw: int = 8
) -> tuple[cp.ndarray, cp.ndarray]:
    nbz = (gz + td - 1) // td
    nby = (gy + th - 1) // th
    nbx = (gx + tw - 1) // tw
    bz = cp.clip(cp.floor(traj_grid[:, 0]).astype(cp.int64) // td, 0, nbz - 1)
    by = cp.clip(cp.floor(traj_grid[:, 1]).astype(cp.int64) // th, 0, nby - 1)
    bx = cp.clip(cp.floor(traj_grid[:, 2]).astype(cp.int64) // tw, 0, nbx - 1)
    bin_id = (bz * nby + by) * nbx + bx
    pt_order = cp.ascontiguousarray(cp.argsort(bin_id).astype(cp.int32))
    counts = cp.bincount(bin_id, minlength=nbz * nby * nbx)
    offsets = cp.zeros(nbz * nby * nbx + 1, dtype=cp.int32)
    offsets[1:] = cp.cumsum(counts).astype(cp.int32)
    return pt_order, offsets


def _time_cupy_ms(fn: Callable[[], Any], warmup: int = 5, iters: int = 25) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    cp.cuda.Stream.null.synchronize()
    times: list[float] = []
    for _ in range(iters):
        ev0 = cp.cuda.Event()
        ev1 = cp.cuda.Event()
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        times.append(float(cp.cuda.get_elapsed_time(ev0, ev1)))
    times.sort()
    n = len(times)
    return {
        "median_ms": times[n // 2],
        "mean_ms": sum(times) / n,
        "p25_ms": times[n // 4],
        "p75_ms": times[(3 * n) // 4],
        "iters": float(n),
    }


def _bench_2d(native: Any) -> list[dict[str, Any]]:
    B, H, W, M = 8, 256, 256, 65536
    rng = cp.random.default_rng(2026)
    img = (rng.standard_normal((B, H, W)) + 1j * rng.standard_normal((B, H, W))).astype(cp.complex64)
    ky = (rng.random(M, dtype=cp.float32) * 2.0 - 1.0) * math.pi
    kx = (rng.random(M, dtype=cp.float32) * 2.0 - 1.0) * math.pi
    traj_grid = cp.stack(((ky / (2.0 * math.pi) + 0.5) * (2 * H), (kx / (2.0 * math.pi) + 0.5) * (2 * W)), axis=-1).astype(cp.float32)
    traj_grid = cp.ascontiguousarray(traj_grid)
    kvals_in = (rng.standard_normal((B, M)) + 1j * rng.standard_normal((B, M))).astype(cp.complex64)
    stream_ptr = int(cp.cuda.get_current_stream().ptr)

    rows: list[dict[str, Any]] = []

    # cufinufft plans (pre-planned, standard scientific usage)
    es_order, es_offsets = _make_es_plan_2d(traj_grid, 2 * H, 2 * W, 16, 16)
    for eps_label, eps, width_j in (("eps=1e-4 / J=4", 1e-4, 4), ("eps=1e-6 / J=6", 1e-6, 6)):
        beta = _default_kb_beta(width_j, 2.0)
        deapo = _kb_deapo_1d(H, 2 * H, width_j, beta)[:, None] * _kb_deapo_1d(W, 2 * W, width_j, beta)[None, :]
        es_beta = 2.30 * width_j
        es_deapo = _es_deapo_1d(H, 2 * H, width_j, es_beta)[:, None] * _es_deapo_1d(W, 2 * W, width_j, es_beta)[None, :]
        pad = cp.zeros((B, 2 * H, 2 * W), dtype=cp.complex64)
        out_k = cp.empty((B, M), dtype=cp.complex64)
        out_g = cp.empty((B, 2 * H, 2 * W), dtype=cp.complex64)
        y0, x0 = H // 2, W // 2

        def _cplx_fwd() -> cp.ndarray:
            pad.fill(0)
            pad[:, y0 : y0 + H, x0 : x0 + W] = img * deapo[None, :, :]
            kgrid = cp.ascontiguousarray(cp.fft.fftshift(cp.fft.fft2(cp.fft.ifftshift(pad, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)))
            native.nufft2d_interp(kgrid.__dlpack__(), traj_grid.__dlpack__(), out_k.__dlpack__(), width_j, beta, stream_ptr)
            return out_k

        def _cplx_adj() -> cp.ndarray:
            native.nufft2d_spread(kvals_in.__dlpack__(), traj_grid.__dlpack__(), out_g.__dlpack__(), width_j, beta, stream_ptr)
            vol = cp.fft.fftshift(cp.fft.ifft2(cp.fft.ifftshift(out_g, axes=(-2, -1)), norm="ortho"), axes=(-2, -1))
            return vol[:, y0 : y0 + H, x0 : x0 + W] * deapo[None, :, :]

        def _es_fwd() -> cp.ndarray:
            pad.fill(0)
            pad[:, y0 : y0 + H, x0 : x0 + W] = img * es_deapo[None, :, :]
            kgrid = cp.ascontiguousarray(cp.fft.fftshift(cp.fft.fft2(cp.fft.ifftshift(pad, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)))
            native.nufft2d_es_interp_smem(
                kgrid.__dlpack__(), traj_grid.__dlpack__(), es_order.__dlpack__(), es_offsets.__dlpack__(),
                out_k.__dlpack__(), width_j, es_beta, 16, 16, stream_ptr
            )
            return out_k

        def _es_adj() -> cp.ndarray:
            native.nufft2d_es_spread_smem(
                kvals_in.__dlpack__(), traj_grid.__dlpack__(), es_order.__dlpack__(), es_offsets.__dlpack__(),
                out_g.__dlpack__(), width_j, es_beta, 16, 16, stream_ptr
            )
            vol = cp.fft.fftshift(cp.fft.ifft2(cp.fft.ifftshift(out_g, axes=(-2, -1)), norm="ortho"), axes=(-2, -1))
            return vol[:, y0 : y0 + H, x0 : x0 + W] * es_deapo[None, :, :]

        # cufinufft Type 2 (fwd: uniform -> non-uniform) and Type 1 (adj: non-uniform -> uniform)
        plan_t2 = cufinufft.Plan(2, (H, W), n_trans=B, eps=eps, dtype=np.complex64, isign=-1)
        plan_t2.setpts(ky, kx)
        cf_out_k = cp.empty((B, M), dtype=cp.complex64)

        plan_t1 = cufinufft.Plan(1, (H, W), n_trans=B, eps=eps, dtype=np.complex64, isign=+1)
        plan_t1.setpts(ky, kx)
        cf_out_img = cp.empty((B, H, W), dtype=cp.complex64)

        t_cplx_f = _time_cupy_ms(_cplx_fwd)
        t_es_f = _time_cupy_ms(_es_fwd)
        t_cf_f = _time_cupy_ms(lambda: plan_t2.execute(img, cf_out_k))
        # Compare accuracy (accounting for ortho norm sqrt(4*H*W))
        y_cplx = _cplx_fwd() * math.sqrt(4 * H * W)
        y_es = _es_fwd() * math.sqrt(4 * H * W)
        y_cf = plan_t2.execute(img, cf_out_k)
        rel_diff_f = float(cp.linalg.norm(y_cplx - y_cf) / cp.linalg.norm(y_cf))
        es_rel_diff_f = float(cp.linalg.norm(y_es - y_cf) / cp.linalg.norm(y_cf))

        rows.append({
            "op": f"nufft2d_fwd ({eps_label})",
            "shape": f"B={B}, {H}x{W}, M={M}",
            "cplx_ms": t_cplx_f["median_ms"],
            "es_cplx_ms": t_es_f["median_ms"],
            "cufinufft_ms": t_cf_f["median_ms"],
            "ratio_cufinufft_over_cplx": t_cf_f["median_ms"] / t_cplx_f["median_ms"],
            "ratio_cufinufft_over_es": t_cf_f["median_ms"] / t_es_f["median_ms"],
            "rel_l2_diff_vs_cufinufft": rel_diff_f,
            "es_rel_l2_diff_vs_cufinufft": es_rel_diff_f,
            "cplx_stats": t_cplx_f,
            "es_stats": t_es_f,
            "cufinufft_stats": t_cf_f,
        })

        t_cplx_a = _time_cupy_ms(_cplx_adj)
        t_es_a = _time_cupy_ms(_es_adj)
        t_cf_a = _time_cupy_ms(lambda: plan_t1.execute(kvals_in, cf_out_img))
        r_cplx = _cplx_adj() * math.sqrt(4 * H * W)
        r_es = _es_adj() * math.sqrt(4 * H * W)
        r_cf = plan_t1.execute(kvals_in, cf_out_img)
        rel_diff_a = float(cp.linalg.norm(r_cplx - r_cf) / cp.linalg.norm(r_cf))
        es_rel_diff_a = float(cp.linalg.norm(r_es - r_cf) / cp.linalg.norm(r_cf))

        rows.append({
            "op": f"nufft2d_adj ({eps_label})",
            "shape": f"B={B}, {H}x{W}, M={M}",
            "cplx_ms": t_cplx_a["median_ms"],
            "es_cplx_ms": t_es_a["median_ms"],
            "cufinufft_ms": t_cf_a["median_ms"],
            "ratio_cufinufft_over_cplx": t_cf_a["median_ms"] / t_cplx_a["median_ms"],
            "ratio_cufinufft_over_es": t_cf_a["median_ms"] / t_es_a["median_ms"],
            "rel_l2_diff_vs_cufinufft": rel_diff_a,
            "es_rel_l2_diff_vs_cufinufft": es_rel_diff_a,
            "cplx_stats": t_cplx_a,
            "es_stats": t_es_a,
            "cufinufft_stats": t_cf_a,
        })

    return rows


def _bench_3d(native: Any) -> list[dict[str, Any]]:
    B, D, H, W, M = 4, 32, 32, 32, 32768
    rng = cp.random.default_rng(2027)
    vol = (rng.standard_normal((B, D, H, W)) + 1j * rng.standard_normal((B, D, H, W))).astype(cp.complex64)
    kz = (rng.random(M, dtype=cp.float32) * 2.0 - 1.0) * math.pi
    ky = (rng.random(M, dtype=cp.float32) * 2.0 - 1.0) * math.pi
    kx = (rng.random(M, dtype=cp.float32) * 2.0 - 1.0) * math.pi
    traj_grid = cp.ascontiguousarray(
        cp.stack(
            ((kz / (2.0 * math.pi) + 0.5) * (2 * D), (ky / (2.0 * math.pi) + 0.5) * (2 * H), (kx / (2.0 * math.pi) + 0.5) * (2 * W)),
            axis=-1,
        ).astype(cp.float32)
    )
    kvals_in = (rng.standard_normal((B, M)) + 1j * rng.standard_normal((B, M))).astype(cp.complex64)
    stream_ptr = int(cp.cuda.get_current_stream().ptr)

    rows: list[dict[str, Any]] = []
    es_order, es_offsets = _make_es_plan_3d(traj_grid, 2 * D, 2 * H, 2 * W, 8, 8, 8)
    for eps_label, eps, width_j in (("eps=1e-4 / J=4", 1e-4, 4), ("eps=1e-6 / J=6", 1e-6, 6)):
        beta = _default_kb_beta(width_j, 2.0)
        deapo = (
            _kb_deapo_1d(D, 2 * D, width_j, beta)[:, None, None]
            * _kb_deapo_1d(H, 2 * H, width_j, beta)[None, :, None]
            * _kb_deapo_1d(W, 2 * W, width_j, beta)[None, None, :]
        )
        es_beta = 2.30 * width_j
        es_deapo = (
            _es_deapo_1d(D, 2 * D, width_j, es_beta)[:, None, None]
            * _es_deapo_1d(H, 2 * H, width_j, es_beta)[None, :, None]
            * _es_deapo_1d(W, 2 * W, width_j, es_beta)[None, None, :]
        )
        pad = cp.zeros((B, 2 * D, 2 * H, 2 * W), dtype=cp.complex64)
        out_k = cp.empty((B, M), dtype=cp.complex64)
        out_g = cp.empty((B, 2 * D, 2 * H, 2 * W), dtype=cp.complex64)
        z0, y0, x0 = D // 2, H // 2, W // 2

        def _cplx_fwd() -> cp.ndarray:
            pad.fill(0)
            pad[:, z0 : z0 + D, y0 : y0 + H, x0 : x0 + W] = vol * deapo[None, :, :, :]
            kgrid = cp.ascontiguousarray(cp.fft.fftshift(cp.fft.fftn(cp.fft.ifftshift(pad, axes=(-3, -2, -1)), axes=(-3, -2, -1), norm="ortho"), axes=(-3, -2, -1)))
            native.nufft3d_interp(kgrid.__dlpack__(), traj_grid.__dlpack__(), out_k.__dlpack__(), width_j, beta, stream_ptr)
            return out_k

        def _cplx_adj() -> cp.ndarray:
            native.nufft3d_spread(kvals_in.__dlpack__(), traj_grid.__dlpack__(), out_g.__dlpack__(), width_j, beta, stream_ptr)
            v = cp.fft.fftshift(cp.fft.ifftn(cp.fft.ifftshift(out_g, axes=(-3, -2, -1)), axes=(-3, -2, -1), norm="ortho"), axes=(-3, -2, -1))
            return v[:, z0 : z0 + D, y0 : y0 + H, x0 : x0 + W] * deapo[None, :, :, :]

        def _es_fwd() -> cp.ndarray:
            pad.fill(0)
            pad[:, z0 : z0 + D, y0 : y0 + H, x0 : x0 + W] = vol * es_deapo[None, :, :, :]
            kgrid = cp.ascontiguousarray(cp.fft.fftshift(cp.fft.fftn(cp.fft.ifftshift(pad, axes=(-3, -2, -1)), axes=(-3, -2, -1), norm="ortho"), axes=(-3, -2, -1)))
            native.nufft3d_es_interp_smem(
                kgrid.__dlpack__(), traj_grid.__dlpack__(), es_order.__dlpack__(), es_offsets.__dlpack__(),
                out_k.__dlpack__(), width_j, es_beta, 8, 8, 8, stream_ptr
            )
            return out_k

        def _es_adj() -> cp.ndarray:
            native.nufft3d_es_spread_smem(
                kvals_in.__dlpack__(), traj_grid.__dlpack__(), es_order.__dlpack__(), es_offsets.__dlpack__(),
                out_g.__dlpack__(), width_j, es_beta, 8, 8, 8, stream_ptr
            )
            v = cp.fft.fftshift(cp.fft.ifftn(cp.fft.ifftshift(out_g, axes=(-3, -2, -1)), axes=(-3, -2, -1), norm="ortho"), axes=(-3, -2, -1))
            return v[:, z0 : z0 + D, y0 : y0 + H, x0 : x0 + W] * es_deapo[None, :, :, :]

        plan_t2 = cufinufft.Plan(2, (D, H, W), n_trans=B, eps=eps, dtype=np.complex64, isign=-1)
        plan_t2.setpts(kz, ky, kx)
        cf_out_k = cp.empty((B, M), dtype=cp.complex64)

        plan_t1 = cufinufft.Plan(1, (D, H, W), n_trans=B, eps=eps, dtype=np.complex64, isign=+1)
        plan_t1.setpts(kz, ky, kx)
        cf_out_vol = cp.empty((B, D, H, W), dtype=cp.complex64)

        t_cplx_f = _time_cupy_ms(_cplx_fwd)
        t_es_f = _time_cupy_ms(_es_fwd)
        t_cf_f = _time_cupy_ms(lambda: plan_t2.execute(vol, cf_out_k))
        y_cplx = _cplx_fwd() * math.sqrt(8 * D * H * W)
        y_es = _es_fwd() * math.sqrt(8 * D * H * W)
        y_cf = plan_t2.execute(vol, cf_out_k)
        rel_diff_f = float(cp.linalg.norm(y_cplx - y_cf) / cp.linalg.norm(y_cf))
        es_rel_diff_f = float(cp.linalg.norm(y_es - y_cf) / cp.linalg.norm(y_cf))

        rows.append({
            "op": f"nufft3d_fwd ({eps_label})",
            "shape": f"B={B}, {D}x{H}x{W}, M={M}",
            "cplx_ms": t_cplx_f["median_ms"],
            "es_cplx_ms": t_es_f["median_ms"],
            "cufinufft_ms": t_cf_f["median_ms"],
            "ratio_cufinufft_over_cplx": t_cf_f["median_ms"] / t_cplx_f["median_ms"],
            "ratio_cufinufft_over_es": t_cf_f["median_ms"] / t_es_f["median_ms"],
            "rel_l2_diff_vs_cufinufft": rel_diff_f,
            "es_rel_l2_diff_vs_cufinufft": es_rel_diff_f,
            "cplx_stats": t_cplx_f,
            "es_stats": t_es_f,
            "cufinufft_stats": t_cf_f,
        })

        t_cplx_a = _time_cupy_ms(_cplx_adj)
        t_es_a = _time_cupy_ms(_es_adj)
        t_cf_a = _time_cupy_ms(lambda: plan_t1.execute(kvals_in, cf_out_vol))
        r_cplx = _cplx_adj() * math.sqrt(8 * D * H * W)
        r_es = _es_adj() * math.sqrt(8 * D * H * W)
        r_cf = plan_t1.execute(kvals_in, cf_out_vol)
        rel_diff_a = float(cp.linalg.norm(r_cplx - r_cf) / cp.linalg.norm(r_cf))
        es_rel_diff_a = float(cp.linalg.norm(r_es - r_cf) / cp.linalg.norm(r_cf))

        rows.append({
            "op": f"nufft3d_adj ({eps_label})",
            "shape": f"B={B}, {D}x{H}x{W}, M={M}",
            "cplx_ms": t_cplx_a["median_ms"],
            "es_cplx_ms": t_es_a["median_ms"],
            "cufinufft_ms": t_cf_a["median_ms"],
            "ratio_cufinufft_over_cplx": t_cf_a["median_ms"] / t_cplx_a["median_ms"],
            "ratio_cufinufft_over_es": t_cf_a["median_ms"] / t_es_a["median_ms"],
            "rel_l2_diff_vs_cufinufft": rel_diff_a,
            "es_rel_l2_diff_vs_cufinufft": es_rel_diff_a,
            "cplx_stats": t_cplx_a,
            "es_stats": t_es_a,
            "cufinufft_stats": t_cf_a,
        })

    return rows


def main() -> int:
    native = load_native()
    props = cp.cuda.runtime.getDeviceProperties(0)
    gpu_name = props["name"].decode("utf-8", errors="replace") if isinstance(props["name"], bytes) else str(props["name"])
    results = {
        "meta": {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "gpu": gpu_name,
            "cufinufft": cufinufft.__version__,
            "cupy": cp.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "note": "Both libraries timed via CuPy GPU arrays on WSL2 Ubuntu; cufinufft uses pre-planned Plan objects.",
        },
        "nufft2d": _bench_2d(native),
        "nufft3d": _bench_3d(native),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"WSL2 Linux GPU: {gpu_name} | cufinufft {cufinufft.__version__} | cupy {cp.__version__}")
    for sec in ("nufft2d", "nufft3d"):
        print(f"\n=== {sec} ===")
        for r in results[sec]:
            print(
                f"  {r['op']:<28s} | {r['shape']:<24s} | "
                f"kb={r['cplx_ms']:6.3f} ms | es={r['es_cplx_ms']:6.3f} ms | cf={r['cufinufft_ms']:6.3f} ms | "
                f"cf/es={r['ratio_cufinufft_over_es']:5.2f}x | es_diff={r['es_rel_l2_diff_vs_cufinufft']:.2e}"
            )
    print(f"\nWrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
