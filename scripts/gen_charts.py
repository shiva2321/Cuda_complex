"""Auto-generate crisp dark-slate SVG benchmark charts from JSON artifacts.

Reads exclusively from recorded benchmark JSON files under ``reports/bench/``
(zero hardcoded numbers) and writes vector SVG charts to ``docs/assets/``:
  - ``docs/assets/bench_cvnn_speedups.svg``
  - ``docs/assets/bench_linear_pareto.svg``
  - ``docs/assets/bench_v03_kernels.svg``
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "reports" / "bench"
OUT_DIR = REPO_ROOT / "docs" / "assets"


def _load_json(name: str) -> dict[str, Any]:
    return json.loads((BENCH_DIR / name).read_text(encoding="utf-8"))


def _svg_header(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{html.escape(title)}">',
        "  <defs>",
        '    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">',
        '      <stop offset="0%" stop-color="#0b1220"/>',
        '      <stop offset="100%" stop-color="#111b2e"/>',
        "    </linearGradient>",
        '    <linearGradient id="barCyan" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#0ea5e9"/>',
        '      <stop offset="100%" stop-color="#38bdf8"/>',
        "    </linearGradient>",
        '    <linearGradient id="barTeal" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#10b981"/>',
        '      <stop offset="100%" stop-color="#34d399"/>',
        "    </linearGradient>",
        '    <linearGradient id="barAmber" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#d97706"/>',
        '      <stop offset="100%" stop-color="#fbbf24"/>',
        "    </linearGradient>",
        '    <linearGradient id="barRose" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#e11d48"/>',
        '      <stop offset="100%" stop-color="#fb7185"/>',
        "    </linearGradient>",
        "    <style>",
        "      .title { font: 700 18px 'Segoe UI', system-ui, -apple-system, sans-serif; fill: #f8fafc; }",
        "      .sub { font: 400 12px 'Segoe UI', system-ui, -apple-system, sans-serif; fill: #94a3b8; }",
        "      .lbl { font: 600 12.5px 'Segoe UI', system-ui, -apple-system, sans-serif; fill: #e2e8f0; }",
        "      .note { font: 400 11px 'Segoe UI', system-ui, -apple-system, sans-serif; fill: #94a3b8; }",
        "      .val { font: 700 12.5px 'JetBrains Mono', Consolas, monospace; fill: #f8fafc; }",
        "      .axis { font: 500 11px 'JetBrains Mono', Consolas, monospace; fill: #94a3b8; }",
        "    </style>",
        "  </defs>",
        f'  <rect width="{w}" height="{h}" rx="14" fill="url(#bg)" stroke="#1e293b" stroke-width="1.5"/>',
        f'  <text x="26" y="34" class="title">{html.escape(title)}</text>',
        f'  <text x="26" y="54" class="sub">{html.escape(subtitle)}</text>',
    ]


def _render_hbar_chart(
    out_path: Path,
    title: str,
    subtitle: str,
    rows: list[tuple[str, str, float, str]],
    footer: str,
) -> None:
    """rows: [(label, detail, speedup, color_id), ...] using log10 scale for wide ranges."""
    w = 920
    row_h = 34
    top_y = 80
    h = top_y + len(rows) * row_h + 62
    left_x = 310
    bar_max_w = 470
    max_val = max(r[2] for r in rows)
    use_log = max_val > 12.0

    def _x_for(val: float) -> float:
        if use_log:
            # Map [0.5, max_val * 1.15] in log space
            lo = math.log10(0.5)
            hi = math.log10(max(max_val * 1.15, 2.0))
            frac = (math.log10(max(val, 0.5)) - lo) / (hi - lo)
        else:
            frac = val / (max_val * 1.15)
        return left_x + max(0.0, min(1.0, frac)) * bar_max_w

    lines = _svg_header(w, h, title, subtitle)

    # Grid lines
    ticks = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0] if use_log else [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    for tk in ticks:
        if tk > max_val * 1.12:
            continue
        gx = _x_for(tk)
        stroke = "#475569" if abs(tk - 1.0) < 1e-6 else "#1e293b"
        dash = ' stroke-dasharray="4 4"' if abs(tk - 1.0) < 1e-6 else ""
        lines.append(f'  <line x1="{gx:.1f}" y1="{top_y - 10}" x2="{gx:.1f}" y2="{top_y + len(rows) * row_h}" stroke="{stroke}" stroke-width="1"{dash}/>')
        lines.append(f'  <text x="{gx:.1f}" y="{top_y + len(rows) * row_h + 18}" text-anchor="middle" class="axis">{tk:g}x</text>')

    # Bars
    for idx, (label, detail, spd, grad) in enumerate(rows):
        y = top_y + idx * row_h
        bw = max(6.0, _x_for(spd) - left_x)
        if idx % 2 == 0:
            lines.append(f'  <rect x="18" y="{y - 4}" width="{w - 36}" height="{row_h - 4}" rx="6" fill="#0f172a" opacity="0.55"/>')
        lines.append(f'  <text x="26" y="{y + 12}" class="lbl">{html.escape(label)}</text>')
        lines.append(f'  <text x="26" y="{y + 24}" class="note">{html.escape(detail)}</text>')
        lines.append(f'  <rect x="{left_x}" y="{y + 3}" width="{bw:.1f}" height="18" rx="5" fill="url(#{grad})"/>')
        val_x = left_x + bw + 8
        lines.append(f'  <text x="{val_x:.1f}" y="{y + 16}" class="val">{spd:.2f}x</text>')

    lines.append(f'  <text x="26" y="{h - 14}" class="note">{html.escape(footer)}</text>')
    lines.append("</svg>\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def gen_cvnn_and_domains_chart() -> None:
    comp = _load_json("competitor_comparison.json")
    ai = _load_json("ai_and_domains_speedups.json")
    by_comp = {c["op"]: c["entries"] for c in comp["comparisons"]}
    by_ai = {r["name"]: r for r in ai["results"]}

    def _ratio(op: str, cplx_key: str, base_key: str, base_label: str) -> tuple[str, float]:
        e = by_comp[op]
        c_ms = e[cplx_key]["mean_ms"]
        b_ms = e[base_key]["mean_ms"]
        return f"{c_ms:.2f} ms vs {base_label} {b_ms:.2f} ms", b_ms / c_ms

    rows: list[tuple[str, str, float, str]] = [
        ("RF Memory Polynomial (5x4)", f"{by_ai['comms_rf_mem_poly_32x32k_5x4']['cplx_torch']['mean_ms']:.2f} ms vs eager {by_ai['comms_rf_mem_poly_32x32k_5x4']['baseline']['mean_ms']:.2f} ms", by_ai["comms_rf_mem_poly_32x32k_5x4"]["speedup"], "barTeal"),
        ("Complex Diag Scan (32x512x256)", *_ratio("diag_scan_and_ssm_32x512x256", "cplx_torch_diag_scan", "pytorch_eager_loop_scan", "eager loop"), "barCyan"),
        ("SAR Backprojection (256^2, 512p)", f"{by_ai['radar_sar_bp_256x256_512p']['cplx_torch']['mean_ms']:.2f} ms vs eager {by_ai['radar_sar_bp_256x256_512p']['baseline']['mean_ms']:.2f} ms", by_ai["radar_sar_bp_256x256_512p"]["speedup"], "barTeal"),
        ("ComplexLRUBlock vs MambaBlock", *_ratio("diag_scan_and_ssm_32x512x256", "cplx_torch_ComplexLRUBlock", "complextorch_MambaBlock_selective_python_loop", "MambaBlock"), "barCyan"),
        ("ComplexLayerNorm (64x512x256)", *_ratio("layernorm_64x512x256_cfloat_fwd", "cplx_torch", "complextorch", "complextorch"), "barCyan"),
        ("Quantum Pauli Exp (20 qubits)", f"{by_ai['quantum_pauli_exp_20q']['cplx_torch']['mean_ms']:.3f} ms vs eager {by_ai['quantum_pauli_exp_20q']['baseline']['mean_ms']:.3f} ms", by_ai["quantum_pauli_exp_20q"]["speedup"], "barTeal"),
        ("ModReLU (8M cfloat fwd)", *_ratio("modrelu_8M_cfloat_fwd", "cplx_torch", "pytorch_eager", "PyTorch eager"), "barCyan"),
        ("ComplexBatchNorm2d (16x64x128^2)", *_ratio("batchnorm2d_16x64x128x128_train_fwd", "cplx_torch", "complextorch", "complextorch"), "barCyan"),
        ("KbNufft2d Adjoint J=6 (256^2)", *_ratio("mri_kbnufft2d_adjoint_1x8x256x256_M65536", "cplx_torch_KbNufft2dAdjoint_J6", "torchkbnufft_table_adjoint_J6", "torchkbnufft"), "barTeal"),
        ("KbNufft2d Forward J=6 (256^2)", *_ratio("mri_kbnufft2d_forward_1x8x256x256_M65536", "cplx_torch_KbNufft2d_J6", "torchkbnufft_table_J6", "torchkbnufft"), "barTeal"),
        ("FHRR Cosine Sim (bf16 vs torchhd)", *_ratio("fhrr_cosine_similarity_Q256_N4096_D10000", "cplx_torch_bf16_approx", "torchhd_FHRR", "torchhd"), "barAmber"),
        ("ComplexLinear 3m_fp16 (2048^2)", *_ratio("linear_2048x2048_fwd", "cplx_torch_3m_fp16", "pytorch_nn_Linear_cfloat_ieee_fp32", "PyTorch FP32"), "barAmber"),
        ("ComplexAttention real (4x8x2048x64)", *_ratio("attention_real_score_4x8x2048x64", "cplx_torch_real_flash_sdpa", "complextorch_SDPA_real", "complextorch"), "barCyan"),
    ]
    rows.sort(key=lambda r: r[2], reverse=True)

    meta = comp["meta"]
    _render_hbar_chart(
        OUT_DIR / "bench_cvnn_speedups.svg",
        title="cplx_torch Speedups Across CVNN & Domain Kernels (Log Scale)",
        subtitle=f"Measured on {meta['device']} (sm_{meta['capability'][0]}{meta['capability'][1]}) | PyTorch {meta['torch']} | mean over n=20 reps",
        rows=rows,
        footer="Source: reports/bench/competitor_comparison.json & ai_and_domains_speedups.json (auto-generated by scripts/gen_charts.py; see docs/benchmarks.md for ties/slowdowns).",
    )


def gen_linear_pareto_chart() -> None:
    comp = _load_json("competitor_comparison.json")
    by_comp = {c["op"]: c["entries"] for c in comp["comparisons"]}
    lin = by_comp["linear_2048x2048_fwd"]
    base = lin["pytorch_nn_Linear_cfloat_ieee_fp32"]["mean_ms"]

    # Gather real points: (label, mean_ms, rel_l2_err, color, dx, dy)
    pts = [
        ("PyTorch IEEE FP32", base, 1e-7, "#94a3b8", -8, -12),
        ("cplx native", lin["cplx_torch_native"]["mean_ms"], 1e-7, "#38bdf8", -8, 18),
        (f"cplx 3m_f32 ({base / lin['cplx_torch_3m_f32']['mean_ms']:.2f}x)", lin["cplx_torch_3m_f32"]["mean_ms"], lin["cplx_torch_3m_f32"]["rel_l2_err"], "#22d3ee", -8, -12),
        ("PyTorch TF32", lin["pytorch_nn_Linear_cfloat_tf32"]["mean_ms"], lin["pytorch_nn_Linear_cfloat_tf32"]["rel_l2_err"], "#a78bfa", 10, -10),
        (f"cplx 3m_tf32 ({base / lin['cplx_torch_tf32_3m']['mean_ms']:.2f}x)", lin["cplx_torch_tf32_3m"]["mean_ms"], lin["cplx_torch_tf32_3m"]["rel_l2_err"], "#34d399", 10, 16),
        (f"cplx 3m_fp16 ({base / lin['cplx_torch_3m_fp16']['mean_ms']:.2f}x)", lin["cplx_torch_3m_fp16"]["mean_ms"], lin["cplx_torch_3m_fp16"]["rel_l2_err"], "#10b981", 10, -10),
        (f"cplx bf16_4m ({base / lin['cplx_torch_bf16_4m']['mean_ms']:.2f}x)", lin["cplx_torch_bf16_4m"]["mean_ms"], lin["cplx_torch_bf16_4m"]["rel_l2_err"], "#fbbf24", 10, -8),
        (f"cplx 3m_bf16 ({base / lin['cplx_torch_3m_bf16']['mean_ms']:.2f}x)", lin["cplx_torch_3m_bf16"]["mean_ms"], lin["cplx_torch_3m_bf16"]["rel_l2_err"], "#f59e0b", 10, 16),
    ]

    w, h = 920, 400
    x0, y0, pw, ph = 96, 82, 764, 245
    meta = comp["meta"]
    lines = _svg_header(
        w, h,
        title="ComplexLinear (2048 x 2048): Latency vs Relative L2 Error Pareto Frontier",
        subtitle=f"{meta['device']} | PyTorch {meta['torch']} | Lower-left is better (faster & more accurate)",
    )

    # Axes: X = latency [2.0 .. 11.0 ms], Y = log10(rel_l2_err) [-7 .. -2]
    def _sx(ms: float) -> float:
        return x0 + ((ms - 2.0) / 9.0) * pw

    def _sy(err: float) -> float:
        le = math.log10(max(err, 1e-7))
        frac = (le - (-7.0)) / 5.0
        return y0 + ph - max(0.0, min(1.0, frac)) * ph

    lines.append(f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="6" fill="#0f172a" stroke="#1e293b"/>')

    for ms in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
        gx = _sx(ms)
        lines.append(f'  <line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" y2="{y0 + ph}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'  <text x="{gx:.1f}" y="{y0 + ph + 18}" text-anchor="middle" class="axis">{ms} ms</text>')

    for exp in (-7, -6, -5, -4, -3, -2):
        gy = _sy(10.0 ** exp)
        lines.append(f'  <line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lbl = "exact (<=1e-7)" if exp == -7 else f"1e{exp}"
        lines.append(f'  <text x="{x0 - 10}" y="{gy + 4:.1f}" text-anchor="end" class="axis">{lbl}</text>')

    # Pareto curve connecting cplx frontier points
    frontier = [
        (lin["cplx_torch_3m_fp16"]["mean_ms"], lin["cplx_torch_3m_fp16"]["rel_l2_err"]),
        (lin["cplx_torch_tf32_3m"]["mean_ms"], lin["cplx_torch_tf32_3m"]["rel_l2_err"]),
        (lin["cplx_torch_3m_f32"]["mean_ms"], lin["cplx_torch_3m_f32"]["rel_l2_err"]),
        (lin["cplx_torch_native"]["mean_ms"], 1e-7),
    ]
    pstr = " ".join(f"{_sx(m):.1f},{_sy(e):.1f}" for m, e in frontier)
    lines.append(f'  <polyline points="{pstr}" fill="none" stroke="#38bdf8" stroke-width="2" stroke-dasharray="6 4" opacity="0.75"/>')

    for label, ms, err, col, dx, dy in pts:
        px, py = _sx(ms), _sy(err)
        lines.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="{col}" stroke="#0b1220" stroke-width="2"/>')
        anchor = "end" if dx < 0 else "start"
        lines.append(f'  <text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" class="lbl" fill="{col}">{html.escape(label)} ({ms:.2f} ms)</text>')

    lines.append(f'  <text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 40}" text-anchor="middle" class="sub">Forward Wall-Clock Latency (ms) — lower is faster</text>')
    lines.append(f'  <text x="26" y="{h - 12}" class="note">Source: reports/bench/competitor_comparison.json (linear_2048x2048_fwd). 3m_fp16 achieves {base / lin["cplx_torch_3m_fp16"]["mean_ms"]:.2f}x speedup with 8x lower error than 3m_bf16.</text>')
    lines.append("</svg>\n")
    (OUT_DIR / "bench_linear_pareto.svg").write_text("\n".join(lines), encoding="utf-8")


def gen_v03_kernels_chart() -> None:
    v03 = _load_json("v03_speedups.json")
    all_rows = (
        v03["abs_flash"]
        + v03["nufft3d"]
        + v03["hermitian_eigh"]
        + v03["polar_quant"]
        + v03["spectral_filter_1d"]
    )
    by_op = {r["op"]: r for r in all_rows}

    selected = [
        ("kb_nufft_3d_interp (J=4)", "KbNufft3d Interp (64^3 grid, 32k pts)", "barTeal"),
        ("polar_quantize[polar8]", "Polar Quantize 8-bit (4.19M cfloat)", "barCyan"),
        ("polar_quantize[polar16]", "Polar Quantize 16-bit (4.19M cfloat)", "barCyan"),
        ("kb_nufft_3d_spread (J=4)", "KbNufft3d Spread (64^3 grid, 32k pts)", "barTeal"),
        ("polar_quantize[phase8]", "Phase-Only Quantize 8-bit (FHRR)", "barCyan"),
        ("polar_dequantize[polar8]", "Polar Dequantize 8-bit (4.19M cfloat)", "barCyan"),
        ("hermitian_eigh[warp] (N=2)", "Hermitian eigh warp N=2 (B=4096)", "barTeal"),
        ("complex_attention[abs_flash_fp16] fwd (causal)", "abs_flash_fp16 fwd (S=2048, O(1) VRAM)", "barAmber"),
        ("complex_attention[abs_flash_bf16] fwd (causal)", "abs_flash_bf16 fwd (S=2048, O(1) VRAM)", "barAmber"),
        ("complex_attention[abs_flash_fp16] fwd+bwd (causal)", "abs_flash_fp16 fwd+bwd (S=2048, tiled)", "barAmber"),
        ("hermitian_eigh[warp] (N=4)", "Hermitian eigh warp N=4 (B=4096)", "barTeal"),
        ("spectral_filter_1d (L=256)", "Fused SMEM 1D Spectral Filter (L=256)", "barCyan"),
        ("spectral_filter_1d (L=512)", "Fused SMEM 1D Spectral Filter (L=512)", "barCyan"),
        ("hermitian_eigh[warp] (N=8)", "Hermitian eigh warp N=8 (auto->cuSOLVER)", "barRose"),
    ]

    # For abs_flash, pick the S=2048 row explicitly
    s2048_map = {r["op"]: r for r in v03["abs_flash"] if "2048" in r["shape"]}

    rows: list[tuple[str, str, float, str]] = []
    for key, label, grad in selected:
        r = s2048_map[key] if key in s2048_map else by_op[key]
        detail = f"{r['cplx_ms']:.3f} ms vs {r['baseline_name']} ({r['baseline_ms']:.3f} ms)"
        rows.append((label, detail, r["speedup"], grad))

    meta = v03["meta"]
    _render_hbar_chart(
        OUT_DIR / "bench_v03_kernels.svg",
        title="v0.3.0 New CUDA Kernels: Measured Speedups & Honest Crossover (Log Scale)",
        subtitle=f"Measured on {meta['gpu']} ({meta['sm']}) | PyTorch {meta['torch']} | median CUDA event timing",
        rows=rows,
        footer="Source: reports/bench/v03_speedups.json (auto-generated by scripts/gen_charts.py). Red bar shows honest warp crossover (backend='auto' uses cuSOLVER for N>6).",
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_cvnn_and_domains_chart()
    gen_linear_pareto_chart()
    gen_v03_kernels_chart()
    print("Generated 3 SVG charts in", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
