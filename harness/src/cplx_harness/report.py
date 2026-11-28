from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import cupy as cp

from cplx_harness.runner import RegionResult
from cplx_harness.runtime import REPO_ROOT


@dataclass(frozen=True)
class RunMeta:
    gpu: str
    driver: str
    cuda_version: str
    nvrtc_version: str
    compiler: str
    flags: list[str]
    git_revision: str
    date: str


def _git_revision() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def collect_meta(flags: Sequence[str] = (), compiler: str = "") -> RunMeta:
    gpu = "unknown"
    driver = "unknown"
    try:
        props = cp.cuda.runtime.getDeviceProperties(0)
        raw_name = props["name"]
        gpu = raw_name.decode("utf-8", "replace") if isinstance(raw_name, bytes) else str(raw_name)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            driver = out.splitlines()[0].strip()
    except Exception:
        pass

    cuda_ver = str(cp.cuda.runtime.runtimeGetVersion())
    try:
        nvrtc_ver = ".".join(str(x) for x in cp.cuda.nvrtc.getVersion())
    except Exception:
        nvrtc_ver = "unknown"

    comp = compiler or f"{platform.system()} {platform.machine()} / nvrtc {nvrtc_ver}"
    return RunMeta(
        gpu=gpu,
        driver=driver,
        cuda_version=cuda_ver,
        nvrtc_version=nvrtc_ver,
        compiler=comp,
        flags=list(flags),
        git_revision=_git_revision(),
        date=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def _json_sanitize(obj: object) -> object:
    if isinstance(obj, float):
        if obj != obj:
            return "NaN"
        if obj == float("inf"):
            return "Inf"
        if obj == float("-inf"):
            return "-Inf"
        return obj
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_sanitize(v) for v in obj]
    return obj


def write_run(path: Path | str, results: Iterable[RegionResult], meta: RunMeta | None = None, flags: Sequence[str] = ()) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m = meta if meta is not None else collect_meta(flags=flags)
    payload = {
        "meta": asdict(m),
        "results": [r.to_dict() for r in results],
    }
    out_path.write_text(json.dumps(_json_sanitize(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


def render_markdown(run_json: Path | str, out_md: Path | str) -> Path:
    data = json.loads(Path(run_json).read_text(encoding="utf-8"))
    meta = data.get("meta", {})
    results = data.get("results", [])

    lines: list[str] = [
        "# Accuracy Measurement Report",
        "",
        "## Metadata",
        "",
        f"- **GPU:** {meta.get('gpu', 'unknown')}",
        f"- **Driver:** {meta.get('driver', 'unknown')}",
        f"- **CUDA Runtime:** {meta.get('cuda_version', 'unknown')}",
        f"- **NVRTC:** {meta.get('nvrtc_version', 'unknown')}",
        f"- **Compiler / Host:** {meta.get('compiler', 'unknown')}",
        f"- **Flags:** `{meta.get('flags', [])}`",
        f"- **Git Revision:** `{meta.get('git_revision', 'uncommitted')}`",
        f"- **Date (UTC):** {meta.get('date', 'unknown')}",
        "",
        "## Results",
        "",
        "| Func | Impl | Dtype | Region | N | Max Err (u) | p99.9 Err (u) | Mean Err (u) | Special Mismatches |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['func']}` | `{r['impl']}` | `{r['dtype']}` | `{r['region']}` | {r['n']} | "
            f"{r['max_err_u']} | {r['p999_err_u']} | {r['mean_err_u']} | {r['special_mismatches']} |"
        )
    out_path = Path(out_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
