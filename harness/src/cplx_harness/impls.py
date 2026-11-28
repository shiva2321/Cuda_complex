from __future__ import annotations

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from cplx_harness.codec import DTYPES, decode, decode_real, encode
from cplx_harness.functions import FUNCS
from cplx_harness.metrics import normwise_error_u
from cplx_harness.oracle import reference, round_to
from cplx_harness.regions import sample
from cplx_harness.report import collect_meta, render_markdown, write_run
from cplx_harness.runner import SUITES, RegionResult
from cplx_harness.runtime import REPO_ROOT, NvrtcCompileError, UnsupportedImpl, build
from cplx_harness.special_values import run_special_matrix

IMPLS: tuple[str, ...] = ("cudastd", "thrust", "cucomplex", "naive")


def _compute_oracle_targets_chunk(args_tuple: tuple[str, str, list[tuple[complex, ...]]]) -> list[tuple[Any, Any]]:
    func, dtype, rows = args_tuple
    out: list[tuple[Any, Any]] = []
    for inputs in rows:
        try:
            exact = reference(func, *inputs, bits=256)
        except (ValueError, ZeroDivisionError):
            out.append((None, None))
            continue
        rnd = round_to(dtype, exact)
        out.append((exact == 0, rnd))
    return out


def _precompute_oracle(
    func: str, dtype: str, inputs: list[np.ndarray], pool: ProcessPoolExecutor | None = None
) -> list[tuple[Any, Any]]:
    n = len(inputs[0])
    if len(inputs) == 1:
        rows = [(complex(a),) for a in inputs[0]]
    else:
        rows = [(complex(a), complex(b)) for a, b in zip(inputs[0], inputs[1])]
    workers = min(os.cpu_count() or 1, 8)
    if n < 2048 or workers <= 1:
        return _compute_oracle_targets_chunk((func, dtype, rows))
    chunk_size = max(1024, (n + workers - 1) // workers)
    chunks = [(func, dtype, rows[i : i + chunk_size]) for i in range(0, n, chunk_size)]
    res: list[tuple[Any, Any]] = []
    if pool is not None:
        for part in pool.map(_compute_oracle_targets_chunk, chunks):
            res.extend(part)
        return res
    with ProcessPoolExecutor(max_workers=workers) as own_pool:
        for part in own_pool.map(_compute_oracle_targets_chunk, chunks):
            res.extend(part)
    return res


def _score_chunk(args_tuple: tuple[str, list[tuple[Any, bool, Any]]]) -> list[float]:
    dtype, items = args_tuple
    out: list[float] = []
    for comp, is_zero, rnd in items:
        if rnd is None:
            out.append(0.0)
            continue
        if is_zero:
            out.append(0.0 if complex(comp) == 0 else normwise_error_u(dtype, comp, 0))
            continue
        c_comp = complex(comp)
        c_rnd = complex(rnd)
        if (
            c_comp == c_rnd
            and math.isfinite(c_comp.real)
            and math.isfinite(c_comp.imag)
            and math.isfinite(c_rnd.real)
            and math.isfinite(c_rnd.imag)
        ):
            out.append(0.0)
        else:
            out.append(normwise_error_u(dtype, comp, rnd))
    return out


def _score_against_oracle(
    dtype: str,
    decoded_out: np.ndarray,
    oracle_rows: list[tuple[Any, Any]],
    pool: ProcessPoolExecutor | None = None,
) -> np.ndarray:
    items = [(comp, is_zero, rnd) for comp, (is_zero, rnd) in zip(decoded_out, oracle_rows)]
    n = len(items)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    workers = min(os.cpu_count() or 1, 8)
    if pool is not None and n >= 4096 and workers > 1:
        chunk_size = max(1024, (n + workers - 1) // workers)
        chunks = [(dtype, items[i : i + chunk_size]) for i in range(0, n, chunk_size)]
        res: list[float] = []
        for part in pool.map(_score_chunk, chunks):
            res.extend(part)
        return np.asarray(res, dtype=np.float64)
    return np.asarray(_score_chunk((dtype, items)), dtype=np.float64)


def run_scorecard(
    out_json: Path | str | None = None,
    out_md: Path | str | None = None,
    suite_name: str = "smoke",
    impls: tuple[str, ...] = ("cudastd", "thrust", "cucomplex", "naive"),
    n_override: int | None = None,
) -> Path:
    if out_json is None:
        out_json = REPO_ROOT / "reports" / "baseline" / "scorecard.json"
    if out_md is None:
        out_md = REPO_ROOT / "docs" / "baseline" / "scorecard.md"

    suite = SUITES[suite_name]
    regions: tuple[str, ...] = suite["regions"]
    seed = int(suite["seed"])
    results: list[RegionResult] = []
    compile_failures: list[dict[str, str]] = []

    workers = min(os.cpu_count() or 1, 8)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for func_name, spec in FUNCS.items():
            avail_impls = [im for im in impls if im in spec.exprs]
            if not avail_impls:
                continue
            for dtype in DTYPES:
                # First check which impls actually compile & support this func x dtype
                compiled: dict[str, Any] = {}
                for im in avail_impls:
                    try:
                        compiled[im] = build(im, func_name, dtype)
                    except UnsupportedImpl:
                        continue
                    except NvrtcCompileError as exc:
                        compile_failures.append({"impl": im, "func": func_name, "dtype": dtype, "error": str(exc).splitlines()[0]})
                        continue
                if not compiled:
                    continue

                print(f"[scorecard] {func_name}/{dtype}: {list(compiled.keys())}", flush=True)
                n = n_override if n_override is not None else int(suite["n_samples"][dtype])
                for region in regions:
                    inputs = [sample(region, dtype, n, seed + i * 10007) for i in range(spec.arity)]
                    encoded = [encode(dtype, arr) for arr in inputs]
                    oracle_rows = _precompute_oracle(func_name, dtype, inputs, pool=pool)
                    for im, fn in compiled.items():
                        raw_out = fn(*encoded)
                        decoded_out = decode_real(dtype, raw_out) if spec.real_valued else decode(dtype, raw_out)
                        errs = _score_against_oracle(dtype, decoded_out, oracle_rows, pool=pool)
                        if len(errs) == 0:
                            max_err = p999_err = mean_err = 0.0
                            worst_input: list[list[float]] = []
                        else:
                            nonfinite = np.flatnonzero(~np.isfinite(errs))
                            max_idx = int(nonfinite[0]) if len(nonfinite) > 0 else int(np.argmax(errs))
                            max_err = float(errs[max_idx])
                            if len(nonfinite) == 0:
                                p999_err = float(np.quantile(errs, 0.999))
                                mean_err = float(np.mean(errs))
                            else:
                                p999_err = float("inf")
                                mean_err = float("inf")
                            worst_input = [[float(inp[max_idx].real), float(inp[max_idx].imag)] for inp in inputs]
                        spec_mism = len(run_special_matrix(im, func_name, dtype))
                        results.append(
                            RegionResult(
                                func=func_name,
                                impl=im,
                                dtype=dtype,
                                region=region,
                                n=n,
                                max_err_u=max_err,
                                p999_err_u=p999_err,
                                mean_err_u=mean_err,
                                worst_input=worst_input,
                                special_mismatches=spec_mism,
                            )
                        )

    meta = collect_meta()
    out_path = write_run(out_json, results, meta=meta)
    # Also save compile-unsupported / compile-failure matrix alongside JSON
    data = json.loads(out_path.read_text(encoding="utf-8"))
    data["compile_failures"] = compile_failures
    out_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    md_path = render_markdown(out_path, out_md)
    if compile_failures:
        extra = ["", "## Compile / Unsupported Matrix Entries", "", "| Impl | Func | Dtype | Error |", "|---|---|---|---|"]
        for cf in compile_failures:
            msg = cf["error"].replace("|", "\\|")[:140]
            extra.append(f"| `{cf['impl']}` | `{cf['func']}` | `{cf['dtype']}` | `{msg}` |")
        md_path.write_text(md_path.read_text(encoding="utf-8") + "\n".join(extra) + "\n", encoding="utf-8")
    return out_path
