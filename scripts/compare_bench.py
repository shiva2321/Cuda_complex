#!/usr/bin/env python3
"""Compare candidate benchmark JSON against a frozen baseline benchmark JSON."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BenchRegression:
    bench_id: str
    baseline_ns: float
    candidate_ns: float
    ratio_delta: float


def _load_map(path: Path) -> dict[str, float]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for row in data.get("benchmarks", []):
        if "id" in row and "ns_per_elem" in row:
            out[str(row["id"])] = float(row["ns_per_elem"])
    return out


def compare_runs(
    baseline_path: Path | str,
    candidate_path: Path | str,
    max_regression: float = 0.10,
) -> list[BenchRegression]:
    base = _load_map(Path(baseline_path))
    cand = _load_map(Path(candidate_path))
    regressions: list[BenchRegression] = []
    for k, b_val in sorted(base.items()):
        if k not in cand or b_val <= 0.0:
            continue
        c_val = cand[k]
        delta = (c_val - b_val) / b_val
        if delta > max_regression:
            regressions.append(BenchRegression(k, b_val, c_val, delta))
    return regressions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check benchmark JSON against baseline.")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--max-regression", type=float, default=0.10)
    args = parser.parse_args(argv)

    regs = compare_runs(args.baseline, args.candidate, max_regression=args.max_regression)
    if regs:
        for r in regs:
            print(
                f"BENCH_REGRESSION {r.bench_id}: baseline={r.baseline_ns:.4f}ns "
                f"candidate={r.candidate_ns:.4f}ns (+{r.ratio_delta * 100.0:.2f}% > {args.max_regression * 100.0:.1f}%)"
            )
        return 1
    print("BENCH_OK: no regressions above threshold.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
