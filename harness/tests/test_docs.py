from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_DOCS = [
    REPO_ROOT / "README.md",
    REPO_ROOT / "docs" / "setup.md",
    REPO_ROOT / "docs" / "baseline" / "scorecard.md",
    REPO_ROOT / "docs" / "baseline" / "findings.md",
    REPO_ROOT / "docs" / "baseline" / "special_values.md",
    REPO_ROOT / "docs" / "known_deviations.md",
    REPO_ROOT / "docs" / "resources.md",
    REPO_ROOT / "docs" / "cost_table.md",
    REPO_ROOT / "docs" / "flags.md",
    REPO_ROOT / "docs" / "numerics.md",
    REPO_ROOT / "docs" / "api.md",
    REPO_ROOT / "docs" / "how-to-verify.md",
    REPO_ROOT / "docs" / "done-checklist.md",
    REPO_ROOT / "docs" / "accuracy" / "final_full.md",
]


def test_required_docs_and_artifacts_exist() -> None:
    missing = [str(p.relative_to(REPO_ROOT)) for p in REQUIRED_DOCS if not p.is_file()]
    assert not missing, f"Missing required documentation files: {missing}"

    for rel in (
        "thresholds/ceilings.json",
        "thresholds/targets.json",
        "reports/bench/baseline.json",
        "reports/final_full.json",
    ):
        p = REPO_ROOT / rel
        assert p.is_file(), f"Missing artifact {rel}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0


def test_docs_have_no_placeholders() -> None:
    bad_pat = re.compile(r"\b(TBD|TODO|FIXME|PLACEHOLDER|XXX)\b", re.IGNORECASE)
    for p in REQUIRED_DOCS:
        if not p.is_file():
            pytest.fail(f"Missing {p}")
        text = p.read_text(encoding="utf-8")
        assert not bad_pat.search(text), f"Unresolved placeholder found in {p.relative_to(REPO_ROOT)}"
