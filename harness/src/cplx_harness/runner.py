from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import mpmath as mp
import numpy as np

from cplx_harness.codec import decode, decode_real, encode
from cplx_harness.functions import FUNCS
from cplx_harness.metrics import normwise_error_u, pow_conditioned_error_u
from cplx_harness.oracle import reference, round_to
from cplx_harness.regions import REGIONS, sample
from cplx_harness.runtime import build
from cplx_harness.special_values import run_special_matrix

SUITES: dict[str, dict[str, Any]] = {
    "smoke": {
        "n_samples": {"f16": 20_000, "bf16": 20_000, "f32": 20_000, "f64": 20_000},
        "seed": 20261126,
        "regions": tuple(REGIONS.keys()),
    },
    "full": {
        "n_samples": {"f16": 200_000, "bf16": 200_000, "f32": 100_000_000, "f64": 200_000},
        "seed": 20261127,
        "regions": tuple(REGIONS.keys()),
    },
}


@dataclass(frozen=True)
class RegionResult:
    func: str
    impl: str
    dtype: str
    region: str
    n: int
    max_err_u: float
    p999_err_u: float
    mean_err_u: float
    worst_input: list[list[float]]
    special_mismatches: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _eval_oracle_chunk(args_tuple: tuple[str, str, list[tuple[complex, ...]]]) -> list[float]:
    func, dtype, rows = args_tuple
    errs: list[float] = []
    for comp, *inputs in rows:
        try:
            exact = reference(func, *inputs)
        except (ValueError, ZeroDivisionError):
            errs.append(0.0)
            continue
        if func in ("pow", "pow_real"):
            errs.append(
                pow_conditioned_error_u(
                    dtype,
                    comp,
                    inputs[0],
                    inputs[1],
                    exact,
                    is_real_exp=(func == "pow_real"),
                )
            )
            continue
        rnd = round_to(dtype, exact)
        if exact == 0:
            c_comp = complex(comp)
            errs.append(0.0 if c_comp == 0 else normwise_error_u(dtype, c_comp, exact))
        else:
            c_comp = complex(comp)
            c_rnd = complex(rnd)
            if (
                c_comp == c_rnd
                and c_comp.real == c_comp.real
                and c_comp.imag == c_comp.imag
                and abs(c_comp.real) != float("inf")
                and abs(c_comp.imag) != float("inf")
            ):
                errs.append(0.0)
            else:
                errs.append(normwise_error_u(dtype, comp, rnd))
    return errs


def _compute_oracle_errors(
    func: str,
    dtype: str,
    decoded_out: np.ndarray,
    inputs: list[np.ndarray],
    pool: ProcessPoolExecutor | None = None,
) -> np.ndarray:
    n = len(decoded_out)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    # Fast exact shortcut when comparing pure involution/identity-like or small batch
    rows: list[tuple[complex, ...]] = []
    if len(inputs) == 1:
        a_arr = inputs[0]
        for out_v, a_v in zip(decoded_out, a_arr):
            rows.append((complex(out_v), complex(a_v)))
    elif len(inputs) == 2:
        a_arr, b_arr = inputs[0], inputs[1]
        for out_v, a_v, b_v in zip(decoded_out, a_arr, b_arr):
            rows.append((complex(out_v), complex(a_v), complex(b_v)))
    elif len(inputs) == 3:
        a_arr, b_arr, c_arr = inputs[0], inputs[1], inputs[2]
        for out_v, a_v, b_v, c_v in zip(decoded_out, a_arr, b_arr, c_arr):
            rows.append((complex(out_v), complex(a_v), complex(b_v), complex(c_v)))
    else:
        raise ValueError(f"Unsupported arity {len(inputs)}")

    workers = min(os.cpu_count() or 1, 8)
    if n < 4096 or workers <= 1:
        errs = _eval_oracle_chunk((func, dtype, rows))
        return np.asarray(errs, dtype=np.float64)

    chunk_size = max(1024, (n + workers - 1) // workers)
    chunks = [(func, dtype, rows[i : i + chunk_size]) for i in range(0, n, chunk_size)]
    all_errs: list[float] = []
    if pool is not None:
        for part in pool.map(_eval_oracle_chunk, chunks):
            all_errs.extend(part)
        return np.asarray(all_errs, dtype=np.float64)
    with ProcessPoolExecutor(max_workers=workers) as own_pool:
        for part in own_pool.map(_eval_oracle_chunk, chunks):
            all_errs.extend(part)
    return np.asarray(all_errs, dtype=np.float64)


def run_sampled(
    impl: str,
    func: str,
    dtype: str,
    region: str,
    n: int,
    seed: int,
    flags: Sequence[str] = (),
    check_specials: bool = True,
    pool: ProcessPoolExecutor | None = None,
    special_mismatches_override: int | None = None,
    use_devref: bool | None = None,
) -> RegionResult:
    should_use_devref = (dtype in ("f16", "bf16", "f32") and n >= 50_000) if use_devref is None else (
        bool(use_devref) and dtype in ("f16", "bf16", "f32")
    )
    if should_use_devref:
        from cplx_harness.devref import evaluate_sampled_gpu

        return evaluate_sampled_gpu(
            impl=impl,
            func=func,
            dtype=dtype,
            region=region,
            n=n,
            seed=seed,
            flags=flags,
            check_specials=check_specials,
            pool=pool,
            special_mismatches_override=special_mismatches_override,
        )

    spec = FUNCS[func]
    fn = build(impl, func, dtype, flags=flags)

    inputs: list[np.ndarray] = []
    encoded_inputs: list[np.ndarray] = []
    for arg_idx in range(spec.arity):
        arr = sample(region, dtype, n, seed + arg_idx * 10007)
        inputs.append(arr)
        encoded_inputs.append(encode(dtype, arr))

    raw_out = fn(*encoded_inputs)
    decoded_out = decode_real(dtype, raw_out) if spec.real_valued else decode(dtype, raw_out)
    errs = _compute_oracle_errors(func, dtype, decoded_out, inputs, pool=pool)

    if len(errs) == 0:
        max_err = 0.0
        p999_err = 0.0
        mean_err = 0.0
        worst_input: list[list[float]] = []
    else:
        max_idx = int(np.argmax(errs))
        # Ensure inf/nan wins argmax if present
        nonfinite = np.flatnonzero(~np.isfinite(errs))
        if len(nonfinite) > 0:
            max_idx = int(nonfinite[0])
        max_err = float(errs[max_idx])
        finite_errs = errs[np.isfinite(errs)]
        if len(finite_errs) == len(errs):
            p999_err = float(np.quantile(errs, 0.999))
            mean_err = float(np.mean(errs))
        else:
            p999_err = float("inf")
            mean_err = float("inf")
        worst_input = [[float(inp[max_idx].real), float(inp[max_idx].imag)] for inp in inputs]

    if special_mismatches_override is not None:
        spec_mismatches = special_mismatches_override
    else:
        spec_mismatches = len(run_special_matrix(impl, func, dtype, flags=flags)) if check_specials else 0
    return RegionResult(
        func=func,
        impl=impl,
        dtype=dtype,
        region=region,
        n=n,
        max_err_u=max_err,
        p999_err_u=p999_err,
        mean_err_u=mean_err,
        worst_input=worst_input,
        special_mismatches=spec_mismatches,
    )
