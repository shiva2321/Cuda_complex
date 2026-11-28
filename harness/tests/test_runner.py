import json
from pathlib import Path

from cplx_harness.report import render_markdown, write_run
from cplx_harness.runner import run_sampled
from cplx_harness.thresholds import check, check_targets


def test_run_sampled_cudastd_conj() -> None:
    res = run_sampled("cudastd", "conj", "f32", "bits_uniform", 2000, seed=1)
    assert res.max_err_u == 0.0
    assert res.p999_err_u == 0.0
    assert res.mean_err_u == 0.0
    assert res.n == 2000


def test_write_run_deterministic_except_date(tmp_path: Path) -> None:
    res1 = run_sampled("cudastd", "conj", "f32", "bits_uniform", 200, seed=1)
    res2 = run_sampled("cudastd", "conj", "f32", "bits_uniform", 200, seed=1)
    p1 = tmp_path / "run1.json"
    p2 = tmp_path / "run2.json"
    write_run(p1, [res1])
    write_run(p2, [res2])
    d1 = json.loads(p1.read_text(encoding="utf-8"))
    d2 = json.loads(p2.read_text(encoding="utf-8"))
    d1["meta"].pop("date")
    d2["meta"].pop("date")
    assert d1 == d2


def test_thresholds_check_and_targets(tmp_path: Path) -> None:
    res = run_sampled("cudastd", "conj", "f32", "bits_uniform", 200, seed=1)
    run_path = tmp_path / "run.json"
    write_run(run_path, [res])

    ceil_bad = tmp_path / "ceil_bad.json"
    ceil_bad.write_text(json.dumps({"conj/f32/bits_uniform": -1.0}), encoding="utf-8")
    assert len(check(run_path, ceil_bad)) == 1

    ceil_ok = tmp_path / "ceil_ok.json"
    ceil_ok.write_text(json.dumps({"conj/f32/bits_uniform": 0.0}), encoding="utf-8")
    assert check(run_path, ceil_ok) == []

    # Target check: ceiling > target without entry in deviations_md -> 1 message; with entry -> 0
    ceil_high = tmp_path / "ceil_high.json"
    ceil_high.write_text(json.dumps({"conj/f32/bits_uniform": 4.0}), encoding="utf-8")
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps({"conj/f32": 1.0}), encoding="utf-8")
    dev_md = tmp_path / "deviations.md"
    dev_md.write_text("# Known Deviations\n\nNo entries yet.\n", encoding="utf-8")

    msgs = check_targets(ceil_high, targets, dev_md)
    assert len(msgs) == 1
    assert "conj" in msgs[0]

    dev_md.write_text("# Known Deviations\n\n- `conj` (`f32`): documented test entry.\n", encoding="utf-8")
    assert check_targets(ceil_high, targets, dev_md) == []

    md_out = tmp_path / "report.md"
    render_markdown(run_path, md_out)
    text = md_out.read_text(encoding="utf-8")
    assert "conj" in text and "bits_uniform" in text


def test_freeze_from_run_preserves_nonzero_target_ceilings(tmp_path: Path) -> None:
    from cplx_harness.runner import RegionResult
    from cplx_harness.thresholds import freeze_from_run

    run_path = tmp_path / "run.json"
    rows = [
        RegionResult("conj", "cplx", "bf16", "unit_box", 100, 0.0, 0.0, 0.0, [], 0),
        RegionResult("mul", "cplx", "bf16", "unit_box", 100, 0.0, 0.0, 0.0, [], 0),
        RegionResult("rcp", "cplx", "bf16", "unit_box", 100, 0.0, 0.0, 0.0, [], 0),
        RegionResult("rcp", "cplx", "bf16", "near_overflow", 100, 3.16, 0.5, 0.01, [], 0),
    ]
    write_run(run_path, rows)
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps({"conj": 0.0, "mul": 2.0, "rcp": 3.0}), encoding="utf-8")
    ceilings = tmp_path / "ceilings.json"
    freeze_from_run(run_path, ceilings, targets)
    frozen = json.loads(ceilings.read_text(encoding="utf-8"))
    assert frozen["conj/bf16"] == 0.0
    assert frozen["mul/bf16"] == 2.0
    assert frozen["rcp/bf16"] == 3.0
    assert frozen["rcp/bf16/near_overflow"] > 3.0
