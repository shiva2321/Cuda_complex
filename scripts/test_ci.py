from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_lanes_manifest_schema() -> None:
    lanes_path = REPO_ROOT / "scripts" / "lanes.json"
    data = json.loads(lanes_path.read_text(encoding="utf-8"))
    lanes = data["lanes"]
    assert len(lanes) >= 3
    names = {l["name"] for l in lanes}
    assert "cuda13.5-win" in names
    assert "cuda13.5-wsl-gcc" in names
    assert "cuda13.5-wsl-clang" in names
    for lane in lanes:
        assert "cuda_root" in lane
        assert "execute" in lane


def test_ci_orchestrator_plan_and_filter() -> None:
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import ci

    lanes = ci.load_lanes(REPO_ROOT / "scripts" / "lanes.json")
    wsl_lanes = ci.select_lanes(lanes, platform="wsl", execute_only=True)
    assert len(wsl_lanes) >= 2
    assert all(l.get("platform") == "wsl" and l.get("execute") for l in wsl_lanes)


def test_sanitizer_scripts_and_workflow_exist() -> None:
    sh = (REPO_ROOT / "scripts" / "sanitize.sh").read_text(encoding="utf-8")
    ps1 = (REPO_ROOT / "scripts" / "sanitize.ps1").read_text(encoding="utf-8")
    wf = (REPO_ROOT / ".github" / "workflows" / "compile.yml").read_text(encoding="utf-8")
    for tool in ("memcheck", "initcheck", "synccheck", "racecheck"):
        assert tool in sh
        assert tool in ps1
    for arch in ("75", "80", "86", "89", "90", "100", "120"):
        assert arch in wf
