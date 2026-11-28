import math

import mpmath as mp
import numpy as np
import pytest

from cplx_harness import devref, exhaustive
from cplx_harness.functions import FUNCS
from cplx_harness.metrics import normwise_error_u, pow_conditioned_error_u
from cplx_harness.oracle import reference
from cplx_harness.regions import sample
from cplx_harness.runner import run_sampled


@pytest.mark.parametrize(
    "func",
    [
        "add",
        "sub",
        "mul",
        "div",
        "fma",
        "rcp",
        "neg",
        "conj",
        "norm",
        "abs",
        "arg",
        "polar",
        "cis",
        "proj",
        "sgn",
        "exp",
        "expm1",
        "log",
        "log10",
        "log1p",
        "sqrt",
        "pow",
        "pow_real",
        "sin",
        "cos",
        "tan",
        "sinh",
        "cosh",
        "tanh",
        "asin",
        "acos",
        "atan",
        "asinh",
        "acosh",
        "atanh",
    ],
)
def test_devref_agrees_with_mpmath_oracle(func: str) -> None:
    spec = FUNCS[func]
    arrays = [sample("unit_box", "f32", 256, seed=101 + i * 37) for i in range(spec.arity)]
    ref_out = devref.eval_devref(func, *arrays)
    assert len(ref_out) == 256

    for idx in range(256):
        in_args = [complex(arr[idx]) for arr in arrays]
        try:
            mp_ref = reference(func, *in_args)
        except (ValueError, ZeroDivisionError):
            continue
        if isinstance(mp_ref, mp.mpc):
            ex_c = complex(float(mp_ref.real), float(mp_ref.imag))
        else:
            ex_c = complex(float(mp_ref), 0.0)

        got = complex(ref_out[idx])
        if math.isfinite(ex_c.real) and math.isfinite(ex_c.imag):
            assert math.isfinite(got.real) and math.isfinite(got.imag), f"{func} at {in_args}"
            scale = max(1.0, abs(ex_c))
            assert abs(got - ex_c) <= 1e-10 * scale, f"{func} at {in_args}: got={got}, mp={ex_c}"
        else:
            assert (math.isnan(got.real) == math.isnan(ex_c.real)) and (
                math.isnan(got.imag) == math.isnan(ex_c.imag)
            ), f"{func} NaN mismatch at {in_args}: got={got}, mp={ex_c}"


def test_devref_gpu_runner_matches_cpu_metrics() -> None:
    cpu_res = run_sampled("cplx", "sin", "f32", "unit_box", 4096, seed=2026, check_specials=False, use_devref=False)
    gpu_res = run_sampled("cplx", "sin", "f32", "unit_box", 4096, seed=2026, check_specials=False, use_devref=True)
    assert abs(gpu_res.max_err_u - cpu_res.max_err_u) < 1e-4
    assert abs(gpu_res.p999_err_u - cpu_res.p999_err_u) < 0.05
    assert abs(gpu_res.mean_err_u - cpu_res.mean_err_u) < 1e-3


def test_devref_fast_f32_large_batch() -> None:
    res = run_sampled("cplx", "exp", "f32", "unit_box", 2_000_000, seed=99, check_specials=False, use_devref=True)
    assert res.n == 2_000_000
    assert math.isfinite(res.max_err_u)
    assert res.max_err_u <= 5.0


@pytest.mark.parametrize(
    "func,dtype",
    [
        ("conj", "f16"),
        ("abs", "f16"),
        ("sin", "bf16"),
    ],
)
def test_exhaustive_16bit_unary_full_2p32(func: str, dtype: str) -> None:
    res = exhaustive.run_exhaustive_16bit("cplx", func, dtype)
    assert res.region == "exhaustive_2p32"
    assert res.n == (1 << 32)
    assert res.special_mismatches == 0
    assert math.isfinite(res.max_err_u)
    assert res.max_err_u <= 3.0


@pytest.mark.parametrize("func,dtype,bound", [("mul", "f16", 3.5), ("fma", "bf16", 10.0)])
def test_exhaustive_16bit_binary_targeted(func: str, dtype: str, bound: float) -> None:
    res = exhaustive.run_exhaustive_16bit("cplx", func, dtype)
    assert res.n >= 16_000_000
    assert res.special_mismatches == 0
    assert math.isfinite(res.max_err_u)
    assert res.max_err_u <= bound


def test_devref_bf16_fma_boundary_matches_oracle() -> None:
    res = run_sampled("cplx", "fma", "bf16", "bits_uniform", 200_000, seed=20261127, use_devref=True)
    assert res.special_mismatches == 0
    assert math.isfinite(res.max_err_u)
    assert res.max_err_u <= 2.5
