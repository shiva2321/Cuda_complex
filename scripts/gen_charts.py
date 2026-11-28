"""Auto-generate crisp dark-slate SVG benchmark charts from JSON artifacts.

Reads exclusively from recorded benchmark JSON files under ``reports/bench/``
(zero hardcoded numbers), writes vector SVG charts to ``docs/assets/``, and
validates XML well-formedness on every generated SVG plus ``architecture.svg``:
  - ``docs/assets/bench_cvnn_speedups.svg``
  - ``docs/assets/bench_linear_pareto.svg``
  - ``docs/assets/bench_v03_kernels.svg``
"""

from __future__ import annotations

import html
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "reports" / "bench"
OUT_DIR = REPO_ROOT / "docs" / "assets"

MAX_LABEL_CHARS = 40
MAX_DETAIL_CHARS = 48


def _load_json(name: str) -> dict[str, Any]:
    return json.loads((BENCH_DIR / name).read_text(encoding="utf-8"))


def _validate_svg(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    ET.fromstring(text)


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
        "      .leg { font: 500 11px 'Segoe UI', system-ui, -apple-system, sans-serif; fill: #cbd5e1; }",
        "    </style>",
        "  </defs>",
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="14" fill="url(#bg)" stroke="#1e293b" stroke-width="1.5"/>',
        f'  <text x="26" y="34" class="title">{html.escape(title)}</text>',
        f'  <text x="26" y="54" class="sub">{html.escape(subtitle)}</text>',
    ]


def _render_hbar_chart(
    out_path: Path,
    title: str,
    subtitle: str,
    rows: list[tuple[str, str, float, str]],
    legend: list[tuple[str, str]],
    footer: str,
    crossover_divider_idx: int | None = None,
) -> None:
    """Render horizontal bar chart with strict label-width guards and legend."""
    for label, detail, _, _ in rows:
        if len(label) > MAX_LABEL_CHARS:
            raise ValueError(f"Label too wide ({len(label)} > {MAX_LABEL_CHARS}): {label!r}")
        if len(detail) > MAX_DETAIL_CHARS:
            raise ValueError(f"Sub-label too wide ({len(detail)} > {MAX_DETAIL_CHARS}): {detail!r}")

    w = 960
    row_h = 38
    top_y = 96
    extra_gap = 12 if crossover_divider_idx is not None else 0
    h = top_y + len(rows) * row_h + extra_gap + 60
    left_x = 365
    bar_max_w = 485
    max_val = max(r[2] for r in rows)
    use_log = max_val > 12.0

    def _x_for(val: float) -> float:
        if use_log:
            lo = math.log10(0.5)
            hi = math.log10(max(max_val * 1.18, 2.0))
            frac = (math.log10(max(val, 0.5)) - lo) / (hi - lo)
        else:
            frac = val / (max_val * 1.18)
        return left_x + max(0.0, min(1.0, frac)) * bar_max_w

    lines = _svg_header(w, h, title, subtitle)

    # Inline color legend
    lx = 26
    for color_hex, leg_text in legend:
        lines.append(f'  <rect x="{lx}" y="66" width="11" height="11" rx="3" fill="{color_hex}"/>')
        lines.append(f'  <text x="{lx + 16}" y="75.5" class="leg">{html.escape(leg_text)}</text>')
        lx += 16 + len(leg_text) * 6.6 + 22

    # Grid lines
    chart_bottom = top_y + len(rows) * row_h + extra_gap
    ticks = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0] if use_log else [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    for tk in ticks:
        if tk > max_val * 1.15:
            continue
        gx = _x_for(tk)
        is_one = abs(tk - 1.0) < 1e-6
        stroke = "#64748b" if is_one else "#1e293b"
        dash = ' stroke-dasharray="4 4"' if is_one else ""
        lines.append(
            f'  <line x1="{gx:.1f}" y1="{top_y - 8}" x2="{gx:.1f}" y2="{chart_bottom}" '
            f'stroke="{stroke}" stroke-width="1"{dash}/>'
        )
        lines.append(
            f'  <text x="{gx:.1f}" y="{chart_bottom + 18}" text-anchor="middle" class="axis">{tk:g}x</text>'
        )

    # Bars
    for idx, (label, detail, spd, grad) in enumerate(rows):
        y = top_y + idx * row_h
        if crossover_divider_idx is not None and idx == crossover_divider_idx:
            lines.append(
                f'  <line x1="20" y1="{y + 2}" x2="{w - 20}" y2="{y + 2}" '
                f'stroke="#334155" stroke-width="1" stroke-dasharray="5 4"/>'
            )
        if crossover_divider_idx is not None and idx >= crossover_divider_idx:
            y += extra_gap

        bw = max(8.0, _x_for(spd) - left_x)
        if idx % 2 == 0:
            lines.append(
                f'  <rect x="18" y="{y - 2}" width="{w - 36}" height="{row_h - 4}" rx="6" fill="#0f172a" opacity="0.58"/>'
            )
        lines.append(f'  <text x="26" y="{y + 13}" class="lbl">{html.escape(label)}</text>')
        lines.append(f'  <text x="26" y="{y + 27}" class="note">{html.escape(detail)}</text>')
        lines.append(f'  <rect x="{left_x}" y="{y + 7}" width="{bw:.1f}" height="18" rx="5" fill="url(#{grad})"/>')
        val_x = left_x + bw + 9
        val_fill = "#fda4af" if grad == "barRose" else "#f8fafc"
        lines.append(f'  <text x="{val_x:.1f}" y="{y + 20}" class="val" fill="{val_fill}">{spd:.2f}x</text>')

    lines.append(f'  <text x="26" y="{h - 14}" class="note">{html.escape(footer)}</text>')
    lines.append("</svg>\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    _validate_svg(out_path)


def gen_cvnn_and_domains_chart() -> None:
    comp = _load_json("competitor_comparison.json")
    ai = _load_json("ai_and_domains_speedups.json")
    by_comp = {c["op"]: c["entries"] for c in comp["comparisons"]}
    by_ai = {r["name"]: r for r in ai["results"]}

    def _ratio(op: str, cplx_key: str, base_key: str, base_label: str) -> tuple[str, float]:
        e = by_comp[op]
        c_ms = e[cplx_key]["mean_ms"]
        b_ms = e[base_key]["mean_ms"]
        return f"{c_ms:.2f} ms vs {base_label} ({b_ms:.2f} ms)", b_ms / c_ms

    rows: list[tuple[str, str, float, str]] = [
        (
            "RF Memory Polynomial (5x4)",
            f"{by_ai['comms_rf_mem_poly_32x32k_5x4']['cplx_torch']['mean_ms']:.2f} ms vs eager ({by_ai['comms_rf_mem_poly_32x32k_5x4']['baseline']['mean_ms']:.2f} ms)",
            by_ai["comms_rf_mem_poly_32x32k_5x4"]["speedup"],
            "barTeal",
        ),
        (
            "Complex Diag Scan (32x512x256)",
            *_ratio("diag_scan_and_ssm_32x512x256", "cplx_torch_diag_scan", "pytorch_eager_loop_scan", "eager loop"),
            "barCyan",
        ),
        (
            "SAR Backprojection (256^2, 512p)",
            f"{by_ai['radar_sar_bp_256x256_512p']['cplx_torch']['mean_ms']:.2f} ms vs eager ({by_ai['radar_sar_bp_256x256_512p']['baseline']['mean_ms']:.2f} ms)",
            by_ai["radar_sar_bp_256x256_512p"]["speedup"],
            "barTeal",
        ),
        (
            "ComplexLRUBlock vs MambaBlock",
            *_ratio("diag_scan_and_ssm_32x512x256", "cplx_torch_ComplexLRUBlock", "complextorch_MambaBlock_selective_python_loop", "MambaBlock"),
            "barCyan",
        ),
        (
            "ComplexLayerNorm (64x512x256)",
            *_ratio("layernorm_64x512x256_cfloat_fwd", "cplx_torch", "complextorch", "complextorch"),
            "barCyan",
        ),
        (
            "Quantum Pauli Exp (20 qubits)",
            f"{by_ai['quantum_pauli_exp_20q']['cplx_torch']['mean_ms']:.3f} ms vs eager ({by_ai['quantum_pauli_exp_20q']['baseline']['mean_ms']:.3f} ms)",
            by_ai["quantum_pauli_exp_20q"]["speedup"],
            "barTeal",
        ),
        (
            "ModReLU (8M cfloat fwd)",
            *_ratio("modrelu_8M_cfloat_fwd", "cplx_torch", "pytorch_eager", "PyTorch eager"),
            "barCyan",
        ),
        (
            "ComplexBatchNorm2d (16x64x128^2)",
            *_ratio("batchnorm2d_16x64x128x128_train_fwd", "cplx_torch", "complextorch", "complextorch"),
            "barCyan",
        ),
        (
            "KbNufft2d Adjoint J=6 (256^2)",
            *_ratio("mri_kbnufft2d_adjoint_1x8x256x256_M65536", "cplx_torch_KbNufft2dAdjoint_J6", "torchkbnufft_table_adjoint_J6", "torchkbnufft"),
            "barTeal",
        ),
        (
            "KbNufft2d Forward J=6 (256^2)",
            *_ratio("mri_kbnufft2d_forward_1x8x256x256_M65536", "cplx_torch_KbNufft2d_J6", "torchkbnufft_table_J6", "torchkbnufft"),
            "barTeal",
        ),
        (
            "FHRR Cosine Sim (bf16 vs torchhd)",
            *_ratio("fhrr_cosine_similarity_Q256_N4096_D10000", "cplx_torch_bf16_approx", "torchhd_FHRR", "torchhd"),
            "barAmber",
        ),
        (
            "ComplexLinear 3m_fp16 (2048^2)",
            *_ratio("linear_2048x2048_fwd", "cplx_torch_3m_fp16", "pytorch_nn_Linear_cfloat_ieee_fp32", "PyTorch FP32"),
            "barAmber",
        ),
        (
            "ComplexAttention real (4x8x2048x64)",
            *_ratio("attention_real_score_4x8x2048x64", "cplx_torch_real_flash_sdpa", "complextorch_SDPA_real", "complextorch"),
            "barCyan",
        ),
    ]
    rows.sort(key=lambda r: r[2], reverse=True)

    meta = comp["meta"]
    _render_hbar_chart(
        OUT_DIR / "bench_cvnn_speedups.svg",
        title="cplx_torch Speedups Across CVNN & Domain Kernels (Log Scale)",
        subtitle=f"Measured on {meta['device']} (sm_{meta['capability'][0]}{meta['capability'][1]}) | PyTorch {meta['torch']} | mean over n=20 reps",
        rows=rows,
        legend=[
            ("#38bdf8", "CVNN Core"),
            ("#34d399", "Scientific & Signal"),
            ("#fbbf24", "Tensor Core / Mixed-Precision"),
        ],
        footer="Source: reports/bench/competitor_comparison.json & ai_and_domains_speedups.json (see docs/benchmarks.md for ties & non-wins).",
    )


def gen_linear_pareto_chart() -> None:
    comp = _load_json("competitor_comparison.json")
    by_comp = {c["op"]: c["entries"] for c in comp["comparisons"]}
    lin = by_comp["linear_2048x2048_fwd"]
    base = lin["pytorch_nn_Linear_cfloat_ieee_fp32"]["mean_ms"]

    w, h = 960, 432
    x0, y0, pw, ph = 114, 86, 804, 260
    meta = comp["meta"]
    lines = _svg_header(
        w,
        h,
        title="ComplexLinear (2048 x 2048): Latency vs Relative L2 Error Pareto Frontier",
        subtitle=f"{meta['device']} | PyTorch {meta['torch']} | Lower-left is faster and more accurate (dashed = cplx Pareto frontier)",
    )

    # Axes: X = latency [1.2 .. 10.6 ms], Y = log10(rel_l2_err) [-7 .. -2]
    x_min, x_max = 1.2, 10.6

    def _sx(ms: float) -> float:
        return x0 + ((ms - x_min) / (x_max - x_min)) * pw

    def _sy(err: float) -> float:
        le = math.log10(max(err, 1e-7))
        frac = (le - (-7.0)) / 5.0
        return y0 + ph - max(0.0, min(1.0, frac)) * ph

    lines.append(f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="6" fill="#0f172a" stroke="#1e293b"/>')

    for ms in (2, 3, 4, 5, 6, 7, 8, 9, 10):
        gx = _sx(float(ms))
        lines.append(f'  <line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" y2="{y0 + ph}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'  <text x="{gx:.1f}" y="{y0 + ph + 18}" text-anchor="middle" class="axis">{ms} ms</text>')

    for exp in (-7, -6, -5, -4, -3, -2):
        gy = _sy(10.0 ** exp)
        lines.append(f'  <line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lbl = "≤ 1e-7 (exact)" if exp == -7 else f"1e{exp}"
        lines.append(f'  <text x="{x0 - 10}" y="{gy + 4:.1f}" text-anchor="end" class="axis">{html.escape(lbl)}</text>')

    # Pareto curve connecting cplx frontier points
    frontier = [
        (lin["cplx_torch_3m_fp16"]["mean_ms"], lin["cplx_torch_3m_fp16"]["rel_l2_err"]),
        (lin["cplx_torch_tf32_3m"]["mean_ms"], lin["cplx_torch_tf32_3m"]["rel_l2_err"]),
        (lin["cplx_torch_3m_f32"]["mean_ms"], lin["cplx_torch_3m_f32"]["rel_l2_err"]),
        (lin["cplx_torch_native"]["mean_ms"], 1e-7),
    ]
    pstr = " ".join(f"{_sx(m):.1f},{_sy(e):.1f}" for m, e in frontier)
    lines.append(
        f'  <polyline points="{pstr}" fill="none" stroke="#38bdf8" stroke-width="2" stroke-dasharray="6 4" opacity="0.80"/>'
    )

    # Explicit non-overlapping label layout:
    # (label, mean_ms, rel_l2_err, color, tx, ty, anchor, leader)
    pts: list[tuple[str, float, float, str, float, float, str, bool]] = [
        (
            f"3m_fp16 ({base / lin['cplx_torch_3m_fp16']['mean_ms']:.2f}x)",
            lin["cplx_torch_3m_fp16"]["mean_ms"],
            lin["cplx_torch_3m_fp16"]["rel_l2_err"],
            "#10b981",
            _sx(lin["cplx_torch_3m_fp16"]["mean_ms"]) + 14,
            _sy(lin["cplx_torch_3m_fp16"]["rel_l2_err"]) + 20,
            "start",
            True,
        ),
        (
            f"3m_bf16 ({base / lin['cplx_torch_3m_bf16']['mean_ms']:.2f}x)",
            lin["cplx_torch_3m_bf16"]["mean_ms"],
            lin["cplx_torch_3m_bf16"]["rel_l2_err"],
            "#f59e0b",
            _sx(lin["cplx_torch_3m_bf16"]["mean_ms"]) + 14,
            _sy(lin["cplx_torch_3m_bf16"]["rel_l2_err"]) - 6,
            "start",
            False,
        ),
        (
            f"bf16_4m ({base / lin['cplx_torch_bf16_4m']['mean_ms']:.2f}x)",
            lin["cplx_torch_bf16_4m"]["mean_ms"],
            lin["cplx_torch_bf16_4m"]["rel_l2_err"],
            "#fbbf24",
            _sx(lin["cplx_torch_bf16_4m"]["mean_ms"]) + 14,
            _sy(lin["cplx_torch_bf16_4m"]["rel_l2_err"]) + 10,
            "start",
            False,
        ),
        (
            f"3m_tf32 ({base / lin['cplx_torch_tf32_3m']['mean_ms']:.2f}x)",
            lin["cplx_torch_tf32_3m"]["mean_ms"],
            lin["cplx_torch_tf32_3m"]["rel_l2_err"],
            "#34d399",
            _sx(lin["cplx_torch_tf32_3m"]["mean_ms"]) + 14,
            _sy(lin["cplx_torch_tf32_3m"]["rel_l2_err"]) + 4,
            "start",
            False,
        ),
        (
            f"3m_f32 ({base / lin['cplx_torch_3m_f32']['mean_ms']:.2f}x)",
            lin["cplx_torch_3m_f32"]["mean_ms"],
            lin["cplx_torch_3m_f32"]["rel_l2_err"],
            "#22d3ee",
            _sx(lin["cplx_torch_3m_f32"]["mean_ms"]) - 14,
            _sy(lin["cplx_torch_3m_f32"]["rel_l2_err"]) + 4,
            "end",
            False,
        ),
        (
            "PyTorch TF32",
            lin["pytorch_nn_Linear_cfloat_tf32"]["mean_ms"],
            lin["pytorch_nn_Linear_cfloat_tf32"]["rel_l2_err"],
            "#a78bfa",
            _sx(lin["pytorch_nn_Linear_cfloat_tf32"]["mean_ms"]),
            _sy(1e-7) - 22,
            "middle",
            True,
        ),
        (
            "PyTorch IEEE FP32",
            base,
            1e-7,
            "#cbd5e1",
            _sx(base) - 22,
            _sy(1e-7) - 38,
            "end",
            True,
        ),
        (
            "cplx native",
            lin["cplx_torch_native"]["mean_ms"],
            1e-7,
            "#38bdf8",
            _sx(lin["cplx_torch_native"]["mean_ms"]) - 22,
            _sy(1e-7) - 16,
            "end",
            True,
        ),
    ]

    for label, ms, err, col, tx, ty, anchor, leader in pts:
        px, py = _sx(ms), _sy(err)
        if leader:
            lx2 = tx + (4 if anchor == "end" else (-4 if anchor == "start" else 0))
            ly2 = ty - 3 if ty < py else ty - 5
            y_start = py - 6 if ty < py else py + 6
            lines.append(
                f'  <line x1="{px:.1f}" y1="{y_start:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
                f'stroke="{col}" stroke-width="1" stroke-dasharray="3 2" opacity="0.75"/>'
            )
        lines.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="{col}" stroke="#0b1220" stroke-width="2"/>')
        text_str = f"{label} · {ms:.2f} ms"
        lines.append(
            f'  <text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" class="lbl" fill="{col}">{html.escape(text_str)}</text>'
        )

    lines.append(
        f'  <text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 40}" text-anchor="middle" class="sub">'
        f"{html.escape('Forward Wall-Clock Latency (ms) — lower is faster')}</text>"
    )
    bf16_err = lin["cplx_torch_3m_bf16"]["rel_l2_err"]
    fp16_err = lin["cplx_torch_3m_fp16"]["rel_l2_err"]
    footer = (
        f"Source: reports/bench/competitor_comparison.json (linear_2048x2048_fwd). "
        f"3m_fp16 reaches {base / lin['cplx_torch_3m_fp16']['mean_ms']:.2f}x speedup with {bf16_err / fp16_err:.1f}x lower error than 3m_bf16."
    )
    lines.append(f'  <text x="26" y="{h - 14}" class="note">{html.escape(footer)}</text>')
    lines.append("</svg>\n")
    out_path = OUT_DIR / "bench_linear_pareto.svg"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    _validate_svg(out_path)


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
    s2048_map = {r["op"]: r for r in v03["abs_flash"] if "2048" in r["shape"]}

    base_short = {
        "Eager PyTorch GPU KB": "eager 3D KB",
        "Eager PyTorch GPU": "eager GPU",
        "torch.linalg.eigh (cuSOLVER)": "cuSOLVER",
        "abs (chunked cuBLAS)": "chunked cuBLAS",
        "torch.fft (cuFFT fft+mul+ifft)": "cuFFT 3-pass",
    }

    selected = [
        ("polar_quantize[polar8]", "Polar Quantize 8-bit (4.19M cfloat)", "barCyan"),
        ("kb_nufft_3d_interp (J=4)", "KbNufft3d Interp (64^3 grid, 32k pts)", "barTeal"),
        ("polar_quantize[polar16]", "Polar Quantize 16-bit (4.19M cfloat)", "barCyan"),
        ("kb_nufft_3d_spread (J=4)", "KbNufft3d Spread (64^3 grid, 32k pts)", "barTeal"),
        ("polar_quantize[phase8]", "Phase-Only Quantize 8-bit (FHRR)", "barCyan"),
        ("polar_dequantize[polar8]", "Polar Dequantize 8-bit (4.19M cfloat)", "barCyan"),
        ("complex_attention[abs_flash_fp16] fwd (causal)", "abs_flash_fp16 fwd (S=2048, O(1) VRAM)", "barAmber"),
        ("complex_attention[abs_flash_bf16] fwd (causal)", "abs_flash_bf16 fwd (S=2048, O(1) VRAM)", "barAmber"),
        ("hermitian_eigh[warp] (N=2)", "Hermitian eigh warp N=2 (B=4096)", "barTeal"),
        ("complex_attention[abs_flash_fp16] fwd+bwd (causal)", "abs_flash_fp16 fwd+bwd (S=2048)", "barAmber"),
        ("complex_attention[abs_flash] fwd (causal)", "abs_flash TF32 fwd (S=2048, O(1) VRAM)", "barAmber"),
        ("hermitian_eigh[warp] (N=4)", "Hermitian eigh warp N=4 (B=4096)", "barTeal"),
        ("spectral_filter_1d (L=256)", "Fused SMEM 1D Spectral Filter (L=256)", "barCyan"),
        ("spectral_filter_1d (L=512)", "Fused SMEM 1D Spectral Filter (L=512)", "barCyan"),
    ]

    rows: list[tuple[str, str, float, str]] = []
    for key, label, grad in selected:
        r = s2048_map[key] if key in s2048_map else by_op[key]
        bname = base_short.get(r["baseline_name"], r["baseline_name"])
        detail = f"{r['cplx_ms']:.2f} ms vs {bname} ({r['baseline_ms']:.2f} ms)"
        rows.append((label, detail, r["speedup"], grad))

    rows.sort(key=lambda r: r[2], reverse=True)

    # Append honest crossover row at bottom below a visual divider
    r_n8 = by_op["hermitian_eigh[warp] (N=8)"]
    crossover_idx = len(rows)
    rows.append(
        (
            "Hermitian eigh warp N=8 (auto->cuSOLVER)",
            f"{r_n8['cplx_ms']:.2f} ms vs cuSOLVER ({r_n8['baseline_ms']:.2f} ms)",
            r_n8["speedup"],
            "barRose",
        )
    )

    meta = v03["meta"]
    _render_hbar_chart(
        OUT_DIR / "bench_v03_kernels.svg",
        title="v0.3.0 CUDA Kernels: Measured Speedups & Honest Crossover (Log Scale)",
        subtitle=f"Measured on {meta['gpu']} ({meta['sm']}) | PyTorch {meta['torch']} | median CUDA event timing",
        rows=rows,
        legend=[
            ("#38bdf8", "Quant & Spectral"),
            ("#34d399", "3D NUFFT & Linalg"),
            ("#fbbf24", "WMMA Flash Attention"),
            ("#fb7185", "Crossover (<1x; auto delegates)"),
        ],
        footer="Source: reports/bench/v03_speedups.json (auto-generated by scripts/gen_charts.py). Red row shows honest N=8 warp crossover.",
        crossover_divider_idx=crossover_idx,
    )


def gen_v04_upgrades_chart() -> None:
    v04 = _load_json("v04_speedups.json")
    cf = _load_json("cufinufft_wsl.json")
    cf_map = {r["op"]: r for r in (cf["nufft2d"] + cf["nufft3d"])}

    rows: list[tuple[str, str, float, str]] = []
    # 1. Ozaki Scheme II CRT FP64 on INT8 Tensor Cores
    for r in v04["ozaki_fp64"]:
        sz = r["op"].split("(")[1].rstrip(")")
        rows.append(
            (
                f"Ozaki-II INT8-TC FP64 ({sz})",
                f"{r['cplx_ms']:.2f} vs {r['baseline_ms']:.2f} ms (rel {r['rel_l2_err']:.1e})",
                r["speedup"],
                "barAmber",
            )
        )
    # 2. Brent-Luk Parallel Warp Jacobi eigh (N=2..8)
    for r in v04["hermitian_eigh_brent_luk"]:
        n_tag = r["op"].split("N=")[1].rstrip(")")
        rows.append(
            (
                f"Brent-Luk Warp eigh N={n_tag} (B=4096)",
                f"{r['cplx_ms']:.3f} ms vs cuSOLVER ({r['baseline_ms']:.3f} ms)",
                r["speedup"],
                "barTeal",
            )
        )
    # 3. ES Window + Bin-Sorted SMEM NUFFT vs v0.3 KbNufft & cuFINUFFT 2.5.1
    es_by_op = {r["op"]: r for r in v04["es_nufft"]}
    for key, lbl in (
        ("EsNufft3d fwd J=6 (4x32^3, M=32k)", "ES SMEM 3D NUFFT fwd J=6 vs KB"),
        ("EsNufft2d fwd J=6 (8x256^2, M=65k)", "ES SMEM 2D NUFFT fwd J=6 vs KB"),
        ("EsNufft2dAdjoint J=6 (8x256^2, M=65k)", "ES SMEM 2D NUFFT adj J=6 vs KB"),
        ("EsNufft3dAdjoint J=6 (4x32^3, M=32k)", "ES SMEM 3D NUFFT adj J=6 vs KB"),
    ):
        r = es_by_op[key]
        rows.append(
            (
                lbl,
                f"{r['cplx_ms']:.2f} ms vs v0.3 KB ({r['baseline_ms']:.2f} ms)",
                r["speedup"],
                "barCyan",
            )
        )
    # Head-to-head vs cuFINUFFT 2.5.1 (3D adjoint win + honest 2D fwd loss)
    r_3a6 = cf_map["nufft3d_adj (eps=1e-6 / J=6)"]
    rows.append(
        (
            "ES SMEM 3D Adj J=6 vs cuFINUFFT 2.5.1",
            f"{r_3a6['es_cplx_ms']:.2f} ms vs cuFINUFFT ({r_3a6['cufinufft_ms']:.2f} ms)",
            r_3a6["ratio_cufinufft_over_es"],
            "barCyan",
        )
    )
    rows.sort(key=lambda r: r[2], reverse=True)

    # Honest non-win row vs cuFINUFFT 2.5.1 2D forward below visual divider
    r_2f6 = cf_map["nufft2d_fwd (eps=1e-6 / J=6)"]
    crossover_idx = len(rows)
    rows.append(
        (
            "ES SMEM 2D Fwd J=6 vs cuFINUFFT 2.5.1",
            f"{r_2f6['es_cplx_ms']:.2f} ms vs cuFINUFFT ({r_2f6['cufinufft_ms']:.2f} ms)",
            r_2f6["ratio_cufinufft_over_es"],
            "barRose",
        )
    )

    meta = v04["meta"]
    _render_hbar_chart(
        OUT_DIR / "bench_v04_upgrades.svg",
        title="v0.4.0 Algorithmic Upgrades: Ozaki-II FP64, ES SMEM NUFFT & Brent-Luk eigh",
        subtitle=f"Measured on {meta['gpu']} ({meta['sm']}) | PyTorch {meta['torch']} & WSL2 cuFINUFFT 2.5.1 | median CUDA timing",
        rows=rows,
        legend=[
            ("#fbbf24", "Ozaki-II INT8-TC FP64"),
            ("#34d399", "Brent-Luk Warp eigh"),
            ("#38bdf8", "ES SMEM 2D/3D NUFFT"),
            ("#fb7185", "Non-win vs cuFINUFFT 2D fwd"),
        ],
        footer="Sources: reports/bench/v04_speedups.json & reports/bench/cufinufft_wsl.json (auto-generated by scripts/gen_charts.py).",
        crossover_divider_idx=crossover_idx,
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_cvnn_and_domains_chart()
    gen_linear_pareto_chart()
    gen_v03_kernels_chart()
    gen_v04_upgrades_chart()
    arch_svg = OUT_DIR / "architecture.svg"
    if arch_svg.is_file():
        _validate_svg(arch_svg)
    print("Generated & XML-validated SVG charts in", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
