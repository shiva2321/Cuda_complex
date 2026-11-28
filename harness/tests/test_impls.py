import math

import numpy as np
import pytest

from cplx_harness.codec import decode, encode
from cplx_harness.impls import IMPLS
from cplx_harness.runner import run_sampled
from cplx_harness.runtime import UnsupportedImpl, build
from cplx_harness.special_values import run_special_matrix


def test_impls_basic_and_unsupported() -> None:
    assert "cudastd" in IMPLS and "thrust" in IMPLS and "cucomplex" in IMPLS

    mul_cs = build("cudastd", "mul", "f32")
    a = encode("f32", np.array([1.0 + 2.0j]))
    b = encode("f32", np.array([3.0 + 4.0j]))
    out = decode("f32", mul_cs(a, b))[0]
    assert out == complex(-5.0, 10.0)

    build("thrust", "exp", "f64")
    build("cucomplex", "div", "f32")

    with pytest.raises(UnsupportedImpl):
        build("cucomplex", "mul", "f16")


def test_naive_self_check_catches_overflow_and_specials() -> None:
    res = run_sampled("naive", "div", "f32", "near_overflow", 20000, seed=1, check_specials=False)
    assert math.isinf(res.max_err_u) or math.isnan(res.max_err_u) or res.max_err_u > 1e6

    mismatches = run_special_matrix("naive", "div", "f32")
    assert len(mismatches) >= 1
