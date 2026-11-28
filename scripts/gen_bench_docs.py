#!/usr/bin/env python3
"""Generate docs/resources.md and docs/cost_table.md strictly from measured bench outputs."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def generate_resources_md(ptxas_path: Path, out_path: Path) -> None:
    text = ptxas_path.read_text(encoding="utf-8", errors="replace")
    rows: list[tuple[str, str, int, int, int, int, int, int]] = []
    # Match kernel blocks in ptxas output
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m_ent = re.search(r"Compiling entry function '([^']+)' for '(sm_\d+)'", lines[i])
        if m_ent:
            mangled, arch = m_ent.group(1), m_ent.group(2)
            # Extract probe_<op>_<dtype>
            m_name = re.search(r"probe_([a-z0-9_]+?)(?:PKN|PN)", mangled)
            label = m_name.group(1) if m_name else mangled
            stack = spills_s = spills_l = regs = cmem0 = cmem2 = 0
            for j in range(i + 1, min(i + 8, len(lines))):
                if "bytes stack frame" in lines[j]:
                    m_st = re.search(r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads", lines[j])
                    if m_st:
                        stack, spills_s, spills_l = int(m_st.group(1)), int(m_st.group(2)), int(m_st.group(3))
                if "Used " in lines[j] and "registers" in lines[j]:
                    m_rg = re.search(r"Used (\d+) registers", lines[j])
                    if m_rg:
                        regs = int(m_rg.group(1))
                    m_c0 = re.search(r"(\d+) bytes cmem\[0\]", lines[j])
                    m_c2 = re.search(r"(\d+) bytes cmem\[2\]", lines[j])
                    if m_c0:
                        cmem0 = int(m_c0.group(1))
                    if m_c2:
                        cmem2 = int(m_c2.group(1))
                    break
            rows.append((label, arch, regs, stack, spills_s, spills_l, cmem0, cmem2))
        i += 1

    rows.sort(key=lambda r: (r[0].split("_")[-1], r[0]))
    md = [
        "# PTXAS Register & Stack Resource Table",
        "",
        "Measured via `nvcc -O3 -Xptxas=-v` on [`bench/ptxas_probe.cu`](../bench/ptxas_probe.cu) (`sm_86`, RTX 3060).",
        "",
        "| Kernel (`probe_<op>_<dtype>`) | Arch | Registers | Stack (B) | Spill Stores (B) | Spill Loads (B) | `cmem[0]` (B) | `cmem[2]` (B) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, arch, regs, stack, ss, sl, c0, c2 in rows:
        md.append(f"| `{label}` | `{arch}` | {regs} | {stack} | {ss} | {sl} | {c0} | {c2} |")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md) + "\n", encoding="utf-8")


def generate_cost_table_md(bench_json: Path, out_path: Path) -> None:
    data = json.loads(bench_json.read_text(encoding="utf-8"))
    meta = data["meta"]
    by_key: dict[tuple[str, str, str], dict[str, tuple[float, float]]] = defaultdict(dict)
    for r in data["benchmarks"]:
        by_key[(r["mode"], r["dtype"], r["op"])][r["impl"]] = (r["ns_per_elem"], r["gbps"])

    md = [
        "# Micro-Benchmark Cost Table",
        "",
        f"- **GPU:** {meta.get('gpu', 'unknown')}",
        f"- **Memory-bound N:** `{meta.get('n_mem')}` (`67,108,864` elements per trial)",
        f"- **Compute-bound N:** `{meta.get('n_cmp')} x {meta.get('cmp_iters')}` serial iterations",
        "",
        "## Compute-Bound Latency / Throughput (`ns / op`, lower is faster)",
        "",
        "| Dtype | Op | `cplx` (ns/op) | `cudastd` (ns/op) | `thrust` (ns/op) | `cuComplex` (ns/op) | `cplx / cudastd` |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    def fmt(v: float | None) -> str:
        return f"{v:.4f}" if v is not None else "—"

    for (mode, dt, op) in sorted(by_key):
        if mode != "cmp":
            continue
        m = by_key[(mode, dt, op)]
        c_ns = m.get("cplx", (None, 0.0))[0]
        cs_ns = m.get("cudastd", (None, 0.0))[0]
        th_ns = m.get("thrust", (None, 0.0))[0]
        cu_ns = m.get("cucomplex", (None, 0.0))[0]
        ratio = f"{c_ns / cs_ns:.2f}x" if (c_ns and cs_ns) else "—"
        md.append(f"| `{dt}` | `{op}` | {fmt(c_ns)} | {fmt(cs_ns)} | {fmt(th_ns)} | {fmt(cu_ns)} | {ratio} |")

    fast_rows = [
        (op, by_key[("cmp", "f32", op)])
        for (_, dt, op) in sorted(by_key)
        if _ == "cmp" and dt == "f32" and "cplx_fast" in by_key[("cmp", "f32", op)]
    ]
    if fast_rows:
        md.extend([
            "",
            "## Opt-in `cplx::fast` (`f32`) Compute Speedup vs Default `cplx` (>= 1.30x gate)",
            "",
            "| Op | `cplx` (ns/op) | `cplx::fast` (ns/op) | Speedup (`cplx / fast`) |",
            "|---|---:|---:|---:|",
        ])
        for op, m in fast_rows:
            c_ns = m.get("cplx", (None, 0.0))[0]
            f_ns = m.get("cplx_fast", (None, 0.0))[0]
            sp = f"{c_ns / f_ns:.2f}x" if (c_ns and f_ns) else "—"
            md.append(f"| `{op}` | {fmt(c_ns)} | {fmt(f_ns)} | {sp} |")

    md.extend([
        "",
        "## Memory-Bound Bandwidth (`GB/s`, higher is faster; `ns / elem`)",
        "",
        "| Dtype | Op | `cplx` (GB/s) | `cudastd` (GB/s) | `thrust` (GB/s) | `cuComplex` (GB/s) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for (mode, dt, op) in sorted(by_key):
        if mode != "mem":
            continue
        m = by_key[(mode, dt, op)]
        def fgb(imp: str) -> str:
            return f"{m[imp][1]:.1f} ({m[imp][0]:.3f}ns)" if imp in m else "—"
        md.append(f"| `{dt}` | `{op}` | {fgb('cplx')} | {fgb('cudastd')} | {fgb('thrust')} | {fgb('cucomplex')} |")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate_resources_md(REPO_ROOT / "reports" / "bench" / "ptxas.txt", REPO_ROOT / "docs" / "resources.md")
    generate_cost_table_md(REPO_ROOT / "reports" / "bench" / "baseline.json", REPO_ROOT / "docs" / "cost_table.md")
    print("Generated docs/resources.md and docs/cost_table.md")
