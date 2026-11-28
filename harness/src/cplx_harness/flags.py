from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from typing import Any

from cplx_harness.report import write_run
from cplx_harness.runner import SUITES, run_sampled
from cplx_harness.runtime import REPO_ROOT, UnsupportedImpl
from cplx_harness.special_values import run_special_matrix

FLAG_PROFILES: dict[str, tuple[str, ...]] = {
    "default": (),
    "nofma": ("--fmad=false",),
    "ftz": ("--ftz=true",),
    "fastmath": ("--use_fast_math",),
}

FLAG_PROFILE_FUNCS: tuple[str, ...] = (
    "add",
    "mul",
    "div",
    "fma",
    "norm",
    "abs",
    "sqrt",
    "exp",
    "log",
    "log1p",
    "pow",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
)


def profile_flags(name: str) -> tuple[str, ...]:
    if name not in FLAG_PROFILES:
        raise ValueError(f"Unknown flag profile {name!r}; expected one of {tuple(FLAG_PROFILES)}")
    return FLAG_PROFILES[name]


def run_flag_profile(
    profile: str,
    out_json: Path | str,
    impl: str = "cplx",
    funcs: tuple[str, ...] = FLAG_PROFILE_FUNCS,
    dtypes: tuple[str, ...] = ("f16", "bf16", "f32", "f64"),
    suite_name: str = "smoke",
) -> Path:
    flags = list(profile_flags(profile))
    suite = SUITES[suite_name]
    results = []
    workers = min(os.cpu_count() or 1, 8)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fn_name in funcs:
            for dt in dtypes:
                try:
                    spec_mism = len(run_special_matrix(impl, fn_name, dt, flags=flags))
                except UnsupportedImpl:
                    continue
                n_s = suite["n_samples"][dt]
                print(f"[flags:{profile}] {impl}/{fn_name}/{dt} (spec_mism={spec_mism})", flush=True)
                for reg in suite["regions"]:
                    results.append(
                        run_sampled(
                            impl=impl,
                            func=fn_name,
                            dtype=dt,
                            region=reg,
                            n=n_s,
                            seed=suite["seed"],
                            flags=flags,
                            check_specials=False,
                            pool=pool,
                            special_mismatches_override=spec_mism,
                        )
                    )
    return write_run(out_json, results, flags=flags)


def render_flags_markdown(profile_runs: dict[str, Path | str], out_md: Path | str) -> Path:
    # Summarize worst max_err_u and total special_mismatches per (profile, func, dtype) across regions.
    def _v(x: Any) -> float:
        if x in ("Inf", "NaN"):
            return float("inf")
        if x == "-Inf":
            return float("-inf")
        return float(x)

    table: dict[tuple[str, str], dict[str, tuple[str, int]]] = {}
    profiles = list(profile_runs.keys())
    for prof, p_path in profile_runs.items():
        data = json.loads(Path(p_path).read_text(encoding="utf-8"))
        by_fd: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in data["results"]:
            by_fd.setdefault((r["func"], r["dtype"]), []).append(r)
        for fd, rows in by_fd.items():
            worst = max(rows, key=lambda row: _v(row["max_err_u"]))
            spec = max(int(row["special_mismatches"]) for row in rows)
            table.setdefault(fd, {})[prof] = (str(worst["max_err_u"]), spec)

    lines = [
        "# Compiler Flag Profile Matrix",
        "",
        "Measured via NVRTC across flag profiles:",
        "- `default`: IEEE-754 FMA on (`--fmad=true`), FTZ off",
        "- `nofma`: `--fmad=false`",
        "- `ftz`: `--ftz=true`",
        "- `fastmath`: `--use_fast_math`",
        "",
        "| Func | Dtype | " + " | ".join(f"`{p}` max_u (spec)" for p in profiles) + " |",
        "|---|---|" + "|".join(["---:"] * len(profiles)) + "|",
    ]
    for fn, dt in sorted(table):
        cells = []
        for prof in profiles:
            val, sp = table[(fn, dt)].get(prof, ("—", 0))
            if val not in ("—", "Inf", "NaN"):
                val = f"{float(val):.4g}"
            cells.append(f"{val} ({sp})")
        lines.append(f"| `{fn}` | `{dt}` | " + " | ".join(cells) + " |")

    out = Path(out_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
