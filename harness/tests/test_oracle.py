import cmath
import math
import random

import mpmath as mp
import pytest

from cplx_harness.oracle import reference, round_to


def test_oracle_signed_zero_branch_cuts() -> None:
    s_neg = reference("sqrt", complex(-1.0, -0.0))
    s_pos = reference("sqrt", complex(-1.0, 0.0))
    with mp.workprec(400):
        assert abs(s_neg - mp.mpc(0, -1)) < mp.mpf("1e-60")
        assert abs(s_pos - mp.mpc(0, 1)) < mp.mpf("1e-60")

        l_neg = reference("log", complex(-1.0, -0.0))
        assert abs(l_neg.imag + mp.pi) < mp.mpf("1e-60")

    a_pos = reference("asin", complex(2.0, 0.0))
    a_neg = reference("asin", complex(2.0, -0.0))
    assert a_pos.imag > 0
    assert a_neg.imag < 0


def test_oracle_axes_and_tiny_anisotropic_inputs() -> None:
    from cplx_harness.special_values import ScalarExpect, expected

    assert reference("arg", complex(4e-38, 0.0)) == 0.0
    exp_inf_neg = expected("arg", complex(math.inf, -1.0))
    assert exp_inf_neg is not None and exp_inf_neg.re == ScalarExpect.exact(-0.0)
    a_neg_zero = reference("arg", complex(-0.0, -0.0))
    assert abs(float(a_neg_zero) + math.pi) < 1e-15

    sq_tiny = reference("sqrt", complex(-1.5e-304, 0.0))
    assert sq_tiny.real == 0.0
    assert sq_tiny.imag > 0

    l1p_neg = reference("log1p", complex(-2.0, -0.0))
    assert l1p_neg.real == 0.0 and abs(float(l1p_neg.imag) + math.pi) < 1e-15

    ac_one = reference("acos", complex(1.0, 0.0))
    assert ac_one.real == 0.0 and ac_one.imag == 0.0

    with mp.workprec(400):
        z = complex(-4.7526085241163925e-303, 5.81472658690818e-121)
        mx, my = mp.mpf(z.real), mp.mpf(z.imag)
        az = reference("atan", z, bits=256)
        assert abs(az.real - mx) / abs(mx) < mp.mpf("1e-50")
        assert abs(az.imag - my) / abs(my) < mp.mpf("1e-50")
        atz = reference("atanh", z, bits=256)
        assert abs(atz.real - mx) / abs(mx) < mp.mpf("1e-50")
        assert abs(atz.imag - my) / abs(my) < mp.mpf("1e-50")


def test_oracle_round_to() -> None:
    assert round_to("f16", mp.mpf(65520)) == math.inf
    assert round_to("f16", mp.mpf(1) / 3) == 0.333251953125
    # Verify round_to does not truncate 400-bit reference outputs down to default 53-bit mp.mp.prec
    ex = reference(
        "fma",
        complex(-2.5312447185357285e+34, 1.8609191940988822e+37),
        complex(-18.25, 7.280015189783752e-32),
        complex(5.645006579141334e+29, 111600430219264.0),
    )
    rnd = round_to("bf16", ex)
    assert math.isfinite(rnd.imag)
    assert rnd.imag < -3.38e+38


@pytest.mark.parametrize(
    "func",
    [
        "sqrt",
        "exp",
        "log",
        "log10",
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
def test_oracle_matches_cmath_random(func: str) -> None:
    rng = random.Random(20261126)
    cm_fn = getattr(cmath, func)
    checked = 0
    while checked < 200:
        r = rng.uniform(0.1, 10.0)
        theta = rng.uniform(-math.pi, math.pi)
        z = complex(r * math.cos(theta), r * math.sin(theta))
        try:
            cm_val = cm_fn(z)
        except ValueError:
            continue
        ref_val = complex(reference(func, z))
        denom = max(abs(ref_val), 1e-30)
        assert abs(ref_val - cm_val) / denom < 1e-13
        checked += 1
