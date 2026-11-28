"""Fast baseline profiler for PyTorch complex operations on RTX 3060.

Measures real eager PyTorch timings (5 warmup, 20 timed CUDA-event reps)
across memory-copy baseline, pointwise activations (modReLU), complex
whitening LayerNorm, GEMM (cfloat/chalf/planar f16/bf16/f32/cdouble),
FFT + mode-multiply + iFFT, and sequential complex diagonal scan.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F


WARMUP = 5
REPS = 20
SEED = 20261127


def time_cuda_op(fn: Callable[[], Any], warmup: int = WARMUP, reps: int = REPS) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(float(start.elapsed_time(end)))

    mean_ms = statistics.mean(times_ms)
    sd_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    ci95_ms = 1.96 * sd_ms / math.sqrt(len(times_ms))
    return {
        "n": len(times_ms),
        "mean_ms": mean_ms,
        "median_ms": statistics.median(times_ms),
        "sd_ms": sd_ms,
        "ci95_ms": ci95_ms,
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
    }


def try_bench(
    name: str,
    fn: Callable[[], Any],
    bytes_moved: float | None = None,
    flops: float | None = None,
) -> dict[str, Any]:
    try:
        stats = time_cuda_op(fn)
        sec = stats["mean_ms"] * 1e-3
        entry: dict[str, Any] = {"name": name, "status": "ok", **stats}
        if bytes_moved is not None and sec > 0:
            entry["gb_per_s"] = bytes_moved / sec / 1e9
        if flops is not None and sec > 0:
            entry["tflops"] = flops / sec / 1e12
        return entry
    except Exception as exc:
        return {"name": name, "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def probe_torch_compile() -> dict[str, Any]:
    x = torch.randn(1024, dtype=torch.cfloat, device="cuda")

    def modrelu(z: torch.Tensor) -> torch.Tensor:
        r = z.abs()
        return F.relu(r - 0.1) * (z / (r + 1e-6))

    try:
        compiled = torch.compile(modrelu)
        out = compiled(x)
        torch.cuda.synchronize()
        return {"status": "ok", "shape": list(out.shape), "dtype": str(out.dtype)}
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA not available", file=sys.stderr)
        return 1

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    results: dict[str, Any] = {
        "env": {
            "python": sys.version,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "warmup": WARMUP,
            "reps": REPS,
            "seed": SEED,
        },
        "torch_compile_cfloat": probe_torch_compile(),
        "benchmarks": [],
    }
    benches: list[dict[str, Any]] = results["benchmarks"]

    # 1. DRAM bandwidth roofline (64 MB read + 64 MB write = 128 MB per step)
    src_f32 = torch.randn(16_777_216, dtype=torch.float32, device="cuda")
    dst_f32 = torch.empty_like(src_f32)
    benches.append(try_bench("memcpy_f32_64MB", lambda: dst_f32.copy_(src_f32), bytes_moved=2 * 64e6))
    del src_f32, dst_f32

    # 2. Pointwise chains (8,388,608 cfloat = 67.1 MB per tensor)
    n_pw = 8_388_608
    z_pw = torch.randn(n_pw, dtype=torch.cfloat, device="cuda")
    w_pw = torch.randn(n_pw, dtype=torch.cfloat, device="cuda")
    bias_pw = torch.tensor(-0.1, dtype=torch.float32, device="cuda")

    def cfloat_modrelu() -> torch.Tensor:
        r = z_pw.abs()
        scale = F.relu(r + bias_pw) / (r + 1e-6)
        return z_pw * scale

    def cfloat_mul_only() -> torch.Tensor:
        return z_pw * w_pw

    # External I/O bytes if fused: read z (67.1 MB) + write out (67.1 MB) = 134.2 MB
    # For mul_only: read z, read w, write out = 201.3 MB
    benches.append(try_bench("pointwise_modrelu_cfloat_8M", cfloat_modrelu, bytes_moved=2 * n_pw * 8))
    benches.append(try_bench("pointwise_mul_cfloat_8M", cfloat_mul_only, bytes_moved=3 * n_pw * 8))

    z_h = z_pw.to(torch.complex32)
    b_h = torch.tensor(-0.1, dtype=torch.float16, device="cuda")

    def chalf_modrelu() -> torch.Tensor:
        r = z_h.abs()
        scale = F.relu(r + b_h) / (r + 1e-3)
        return z_h * scale

    benches.append(try_bench("pointwise_modrelu_chalf_8M", chalf_modrelu, bytes_moved=2 * n_pw * 4))
    del z_pw, w_pw, bias_pw, z_h, b_h

    # 3. Complex whitening LayerNorm vs real LayerNorm (64 MB activations)
    B, S, D = 64, 512, 256  # 8,388,608 cfloat = 67.1 MB
    x_ln_c = torch.randn(B, S, D, dtype=torch.cfloat, device="cuda")
    g_rr = torch.ones(D, dtype=torch.float32, device="cuda")
    g_ii = torch.ones(D, dtype=torch.float32, device="cuda")
    g_ri = torch.zeros(D, dtype=torch.float32, device="cuda")
    beta_c = torch.zeros(D, dtype=torch.cfloat, device="cuda")

    def eager_complex_whitening_ln() -> torch.Tensor:
        xr = x_ln_c.real
        xi = x_ln_c.imag
        mr = xr.mean(dim=-1, keepdim=True)
        mi = xi.mean(dim=-1, keepdim=True)
        cr = xr - mr
        ci = xi - mi
        vrr = (cr * cr).mean(dim=-1, keepdim=True) + 1e-5
        vii = (ci * ci).mean(dim=-1, keepdim=True) + 1e-5
        vri = (cr * ci).mean(dim=-1, keepdim=True)
        # 2x2 inverse square root via closed form
        tr = vrr + vii
        det = vrr * vii - vri * vri
        s = torch.sqrt(det.clamp_min(1e-12))
        denom = torch.sqrt((tr + 2.0 * s).clamp_min(1e-12)) * s
        inv_s = 1.0 / denom
        wrr = (vii + s) * inv_s
        wii = (vrr + s) * inv_s
        wri = -vri * inv_s
        nr = wrr * cr + wri * ci
        ni = wri * cr + wii * ci
        yr = g_rr * nr + g_ri * ni
        yi = g_ri * nr + g_ii * ni
        return torch.complex(yr, yi) + beta_c

    x_ln_r = torch.randn(B, S, D * 2, dtype=torch.float32, device="cuda")
    w_ln_r = torch.ones(D * 2, dtype=torch.float32, device="cuda")
    b_ln_r = torch.zeros(D * 2, dtype=torch.float32, device="cuda")

    # Ideal single-pass read+write = 2 * 67.1 MB
    benches.append(try_bench("layernorm_complex_whitening_eager_64x512x256", eager_complex_whitening_ln, bytes_moved=2 * B * S * D * 8))
    benches.append(try_bench("layernorm_real_f32_64x512x512", lambda: F.layer_norm(x_ln_r, (D * 2,), w_ln_r, b_ln_r), bytes_moved=2 * B * S * D * 8))
    del x_ln_c, g_rr, g_ii, g_ri, beta_c, x_ln_r, w_ln_r, b_ln_r

    # 4. GEMM: real vs native cfloat vs 4M planar vs chalf vs cdouble
    M = N = K = 2048
    real_flops = 2.0 * M * N * K
    cplx_flops = 8.0 * M * N * K  # 4 real matmuls worth of FMA

    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_fp16_red = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction

    a_f32 = torch.randn(M, K, dtype=torch.float32, device="cuda")
    b_f32 = torch.randn(K, N, dtype=torch.float32, device="cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    benches.append(try_bench("gemm_real_f32_fp32math_2048", lambda: a_f32 @ b_f32, flops=real_flops))
    torch.backends.cuda.matmul.allow_tf32 = True
    benches.append(try_bench("gemm_real_f32_tf32_2048", lambda: a_f32 @ b_f32, flops=real_flops))
    del a_f32, b_f32

    a_f16 = torch.randn(M, K, dtype=torch.float16, device="cuda")
    b_f16 = torch.randn(K, N, dtype=torch.float16, device="cuda")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    benches.append(try_bench("gemm_real_f16_fp16acc_2048", lambda: a_f16 @ b_f16, flops=real_flops))
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    benches.append(try_bench("gemm_real_f16_fp32acc_2048", lambda: a_f16 @ b_f16, flops=real_flops))
    del a_f16, b_f16

    a_bf16 = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    b_bf16 = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")
    benches.append(try_bench("gemm_real_bf16_2048", lambda: a_bf16 @ b_bf16, flops=real_flops))
    del a_bf16, b_bf16

    a_c = torch.randn(M, K, dtype=torch.cfloat, device="cuda")
    b_c = torch.randn(K, N, dtype=torch.cfloat, device="cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    benches.append(try_bench("gemm_cfloat_native_fp32math_2048", lambda: a_c @ b_c, flops=cplx_flops))
    torch.backends.cuda.matmul.allow_tf32 = True
    benches.append(try_bench("gemm_cfloat_native_tf32_2048", lambda: a_c @ b_c, flops=cplx_flops))

    ar = a_c.real.contiguous()
    ai = a_c.imag.contiguous()
    br = b_c.real.contiguous()
    bi = b_c.imag.contiguous()

    def planar_4m_cfloat() -> tuple[torch.Tensor, torch.Tensor]:
        return ar @ br - ai @ bi, ar @ bi + ai @ br

    benches.append(try_bench("gemm_planar_4m_f32_tf32_2048", planar_4m_cfloat, flops=cplx_flops))

    ar_h, ai_h = ar.to(torch.float16), ai.to(torch.float16)
    br_h, bi_h = br.to(torch.float16), bi.to(torch.float16)

    def planar_4m_f16() -> tuple[torch.Tensor, torch.Tensor]:
        return ar_h @ br_h - ai_h @ bi_h, ar_h @ bi_h + ai_h @ br_h

    benches.append(try_bench("gemm_planar_4m_f16_2048", planar_4m_f16, flops=cplx_flops))

    ar_b, ai_b = ar.to(torch.bfloat16), ai.to(torch.bfloat16)
    br_b, bi_b = br.to(torch.bfloat16), bi.to(torch.bfloat16)

    def planar_4m_bf16() -> tuple[torch.Tensor, torch.Tensor]:
        return ar_b @ br_b - ai_b @ bi_b, ar_b @ bi_b + ai_b @ br_b

    benches.append(try_bench("gemm_planar_4m_bf16_2048", planar_4m_bf16, flops=cplx_flops))

    a_ch = a_c.to(torch.complex32)
    b_ch = b_c.to(torch.complex32)
    benches.append(try_bench("gemm_chalf_native_2048", lambda: a_ch @ b_ch, flops=cplx_flops))
    del a_c, b_c, ar, ai, br, bi, ar_h, ai_h, br_h, bi_h, ar_b, ai_b, br_b, bi_b, a_ch, b_ch

    # Batched small GEMM (typical complex attention / linear head: [64, 512, 256] @ [64, 256, 256])
    Ab = torch.randn(64, 512, 256, dtype=torch.cfloat, device="cuda")
    Bb = torch.randn(64, 256, 256, dtype=torch.cfloat, device="cuda")
    benches.append(try_bench("bmm_cfloat_64x512x256", lambda: torch.bmm(Ab, Bb), flops=8.0 * 64 * 512 * 256 * 256))
    Ab_h = Ab.real.to(torch.float16).contiguous(), Ab.imag.to(torch.float16).contiguous()
    Bb_h = Bb.real.to(torch.float16).contiguous(), Bb.imag.to(torch.float16).contiguous()
    benches.append(
        try_bench(
            "bmm_planar_4m_f16_64x512x256",
            lambda: (
                torch.bmm(Ab_h[0], Bb_h[0]) - torch.bmm(Ab_h[1], Bb_h[1]),
                torch.bmm(Ab_h[0], Bb_h[1]) + torch.bmm(Ab_h[1], Bb_h[0]),
            ),
            flops=8.0 * 64 * 512 * 256 * 256,
        )
    )
    del Ab, Bb, Ab_h, Bb_h

    # cdouble 1024 to keep run short
    Md = 1024
    ad_c = torch.randn(Md, Md, dtype=torch.cdouble, device="cuda")
    bd_c = torch.randn(Md, Md, dtype=torch.cdouble, device="cuda")
    benches.append(try_bench("gemm_cdouble_native_1024", lambda: ad_c @ bd_c, flops=8.0 * Md * Md * Md))
    del ad_c, bd_c

    torch.backends.cuda.matmul.allow_tf32 = old_tf32
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = old_fp16_red

    # 5. Spectral op: Batched 1D FFT -> mode multiply -> iFFT (1024 x 4096 cfloat = 33.5 MB)
    x_fft = torch.randn(1024, 4096, dtype=torch.cfloat, device="cuda")
    w_fft = torch.randn(1024, 4096, dtype=torch.cfloat, device="cuda")
    benches.append(try_bench("fft_only_cfloat_1024x4096", lambda: torch.fft.fft(x_fft, dim=-1), bytes_moved=2 * x_fft.numel() * 8))
    benches.append(
        try_bench(
            "fft_mul_ifft_cfloat_1024x4096",
            lambda: torch.fft.ifft(torch.fft.fft(x_fft, dim=-1) * w_fft, dim=-1),
            bytes_moved=3 * x_fft.numel() * 8,  # ideal fused external traffic (x, w, out)
        )
    )
    x_fft_h = x_fft.to(torch.complex32)
    benches.append(try_bench("fft_only_chalf_1024x4096", lambda: torch.fft.fft(x_fft_h, dim=-1), bytes_moved=2 * x_fft_h.numel() * 4))
    del x_fft, w_fft, x_fft_h

    # 6. Complex diagonal recurrence scan: h[t] = a[t] * h[t-1] + u[t], B=64, T=512, D=256
    T_scan = 512
    a_scan = torch.randn(T_scan, 64, 256, dtype=torch.cfloat, device="cuda") * 0.99
    u_scan = torch.randn(T_scan, 64, 256, dtype=torch.cfloat, device="cuda")

    def naive_scan() -> torch.Tensor:
        hs = []
        h = torch.zeros(64, 256, dtype=torch.cfloat, device="cuda")
        for t in range(T_scan):
            h = a_scan[t] * h + u_scan[t]
            hs.append(h)
        return torch.stack(hs, dim=0)

    benches.append(try_bench("scan_diag_eager_loop_512x64x256", naive_scan, bytes_moved=3 * a_scan.numel() * 8))
    del a_scan, u_scan

    out_path = Path("reports/bench/pytorch_bottlenecks.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("Device:", results["env"]["device"], "torch:", results["env"]["torch"], "cuda:", results["env"]["torch_cuda"])
    print("torch.compile(cfloat):", results["torch_compile_cfloat"])
    print(f"{'Benchmark':<42} {'mean_ms':>9} {'sd_ms':>8} {'GB/s':>8} {'TFLOP/s':>8}  Notes")
    print("-" * 92)
    for b in benches:
        if b["status"] != "ok":
            print(f"{b['name']:<42} {'ERROR':>9}  {b['error'][:60]}")
        else:
            gb = f"{b['gb_per_s']:.1f}" if "gb_per_s" in b else "-"
            tf = f"{b['tflops']:.2f}" if "tflops" in b else "-"
            print(f"{b['name']:<42} {b['mean_ms']:9.3f} {b['sd_ms']:8.3f} {gb:>8} {tf:>8}")
    print("Wrote:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
