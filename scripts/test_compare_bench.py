import json
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_bench(path: Path, entries: dict[str, float]) -> None:
    payload = {
        "benchmarks": [
            {"id": k, "ns_per_elem": v} for k, v in sorted(entries.items())
        ]
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_compare_bench_passes_within_threshold(tmp_path: Path) -> None:
    import compare_bench  # noqa: E402

    base = tmp_path / "base.json"
    cand = tmp_path / "cand.json"
    _write_bench(base, {"mem/mul/f32/cplx": 10.0, "cmp/sin/f32/cplx": 20.0})
    _write_bench(cand, {"mem/mul/f32/cplx": 10.8, "cmp/sin/f32/cplx": 19.5})
    regressions = compare_bench.compare_runs(base, cand, max_regression=0.10)
    assert regressions == []


def test_compare_bench_flags_over_10pct_regression(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    cand = tmp_path / "cand.json"
    _write_bench(base, {"mem/mul/f32/cplx": 10.0, "cmp/sin/f32/cplx": 20.0})
    _write_bench(cand, {"mem/mul/f32/cplx": 10.5, "cmp/sin/f32/cplx": 22.5})

    script = REPO_ROOT / "scripts" / "compare_bench.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--baseline", str(base), "--candidate", str(cand), "--max-regression", "0.10"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "cmp/sin/f32/cplx" in proc.stdout or "cmp/sin/f32/cplx" in proc.stderr
