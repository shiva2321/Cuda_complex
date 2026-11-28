from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Violation:
    key: str
    measured: float
    ceiling: float
    reason: str


def _as_float(v: Any) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    if v == "Inf":
        return math.inf
    if v == "-Inf":
        return -math.inf
    if v == "NaN":
        return math.nan
    return float(v)


def _lookup_threshold(table: dict[str, Any], func: str, dtype: str, region: str) -> float | None:
    for k in (f"{func}/{dtype}/{region}", f"{func}/{dtype}", func):
        if k in table:
            return _as_float(table[k])
    return None


def check(run_json: Path | str, ceilings_json: Path | str) -> list[Violation]:
    run_data = json.loads(Path(run_json).read_text(encoding="utf-8"))
    ceilings = json.loads(Path(ceilings_json).read_text(encoding="utf-8"))
    violations: list[Violation] = []
    for r in run_data.get("results", []):
        func = r["func"]
        dtype = r["dtype"]
        region = r["region"]
        key = f"{func}/{dtype}/{region}"
        measured = _as_float(r["max_err_u"])
        if int(r.get("special_mismatches", 0)) > 0:
            violations.append(
                Violation(
                    key=key,
                    measured=measured,
                    ceiling=0.0,
                    reason=f"special_mismatches={r['special_mismatches']}",
                )
            )
            continue
        ceil = _lookup_threshold(ceilings, func, dtype, region)
        if ceil is None:
            continue
        if math.isnan(measured) or math.isinf(measured) or measured > ceil:
            violations.append(
                Violation(
                    key=key,
                    measured=measured,
                    ceiling=ceil,
                    reason=f"max_err_u {measured} exceeds ceiling {ceil}",
                )
            )
    return violations


def check_targets(
    source_json: Path | str,
    targets_json: Path | str,
    deviations_md: Path | str,
) -> list[str]:
    src = json.loads(Path(source_json).read_text(encoding="utf-8"))
    targets = json.loads(Path(targets_json).read_text(encoding="utf-8"))
    dev_text = Path(deviations_md).read_text(encoding="utf-8") if Path(deviations_md).exists() else ""

    pairs: list[tuple[str, float]] = []
    if "results" in src:
        for r in src["results"]:
            pairs.append((f"{r['func']}/{r['dtype']}/{r['region']}", _as_float(r["max_err_u"])))
    else:
        for k, v in src.items():
            pairs.append((k, _as_float(v)))

    messages: list[str] = []
    for key, val in pairs:
        parts = key.split("/")
        func = parts[0]
        dtype = parts[1] if len(parts) > 1 else ""
        region = parts[2] if len(parts) > 2 else ""
        target = _lookup_threshold(targets, func, dtype, region)
        if target is None:
            continue
        if math.isnan(val) or math.isinf(val) or val > target:
            pattern = re.compile(rf"(^|\W)`?{re.escape(func)}`?(\W|$)", re.MULTILINE)
            if not pattern.search(dev_text):
                messages.append(
                    f"{key}: ceiling/measured {val} exceeds target {target} and '{func}' is not documented in {deviations_md}"
                )
    return messages


def freeze_from_run(
    run_json: Path | str,
    ceilings_json: Path | str,
    targets_json: Path | str,
    target_overrides: dict[str, float] | None = None,
    headroom: float = 1.15,
) -> tuple[int, int]:
    run_data = json.loads(Path(run_json).read_text(encoding="utf-8"))
    ceil_path = Path(ceilings_json)
    targ_path = Path(targets_json)
    ceilings: dict[str, Any] = json.loads(ceil_path.read_text(encoding="utf-8")) if ceil_path.exists() else {}
    targets: dict[str, Any] = json.loads(targ_path.read_text(encoding="utf-8")) if targ_path.exists() else {}

    if target_overrides:
        for k, v in target_overrides.items():
            targets[k] = float(v)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in run_data.get("results", []):
        grouped.setdefault((r["func"], r["dtype"]), []).append(r)

    updated_ceilings = 0
    for (func, dtype), rows in sorted(grouped.items()):
        t_val = _lookup_threshold(targets, func, dtype, "")
        vals = [_as_float(r["max_err_u"]) for r in rows]
        if any(math.isnan(v) or math.isinf(v) for v in vals):
            raise ValueError(f"Cannot freeze non-finite max_err_u for {func}/{dtype}")
        if t_val is not None:
            base_ceil = t_val
        elif all(v == 0.0 for v in vals):
            base_ceil = 0.0
        else:
            base_ceil = round(max(vals) * headroom, 3)
        ceilings[f"{func}/{dtype}"] = base_ceil
        updated_ceilings += 1
        for r in rows:
            v = _as_float(r["max_err_u"])
            reg_key = f"{func}/{dtype}/{r['region']}"
            if v > base_ceil:
                ceilings[reg_key] = round(v * headroom, 3)
            elif reg_key in ceilings and v <= base_ceil:
                del ceilings[reg_key]

    ceil_path.parent.mkdir(parents=True, exist_ok=True)
    targ_path.parent.mkdir(parents=True, exist_ok=True)
    ceil_path.write_text(json.dumps(ceilings, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    targ_path.write_text(json.dumps(targets, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return updated_ceilings, len(targets)
