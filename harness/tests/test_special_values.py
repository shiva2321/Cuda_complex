import cmath
import itertools
import math

import pytest

from cplx_harness.special_values import (
    SPECIAL_COMPONENTS,
    Expect,
    ScalarExpect,
    expected,
    run_special_matrix,
)


def _scalar_class(v: float) -> tuple[str, int]:
    if math.isnan(v):
        return ("nan", 0)
    if math.isinf(v):
        return ("inf", -1 if v < 0 else 1)
    if v == 0.0:
        return ("zero", -1 if math.copysign(1.0, v) < 0 else 1)
    return ("finite", -1 if v < 0 else 1)


def _assert_matches_cmath_expect(exp: Expect, z: complex) -> None:
    if exp.re is not None:
        cls, sgn = _scalar_class(z.real)
        if exp.re.kind == "nan":
            assert cls == "nan"
        elif exp.re.kind == "inf":
            assert cls == "inf" and (exp.re.sign == 0 or exp.re.sign == sgn)
        elif exp.re.kind == "any_inf":
            assert cls == "inf"
        elif exp.re.kind == "zero":
            assert cls == "zero" and (exp.re.sign == 0 or exp.re.sign == sgn)
        elif exp.re.kind == "exact":
            assert z.real == pytest.approx(exp.re.value)
            if exp.re.value == 0.0:
                assert math.copysign(1.0, z.real) == math.copysign(1.0, exp.re.value)
    if exp.im is not None:
        cls, sgn = _scalar_class(z.imag)
        if exp.im.kind == "nan":
            assert cls == "nan"
        elif exp.im.kind == "inf":
            assert cls == "inf" and (exp.im.sign == 0 or exp.im.sign == sgn)
        elif exp.im.kind == "any_inf":
            assert cls == "inf"
        elif exp.im.kind == "zero":
            assert cls == "zero" and (exp.im.sign == 0 or exp.im.sign == sgn)
        elif exp.im.kind == "exact":
            assert z.imag == pytest.approx(exp.im.value)
            if exp.im.value == 0.0:
                assert math.copysign(1.0, z.imag) == math.copysign(1.0, exp.im.value)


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
def test_special_values_agree_with_cmath(func: str) -> None:
    cm_fn = getattr(cmath, func)
    for re, im in itertools.product(SPECIAL_COMPONENTS, SPECIAL_COMPONENTS):
        z = complex(re, im)
        exp = expected(func, z)
        if exp is None:
            continue
        try:
            cm_val = cm_fn(z)
        except ValueError:
            continue
        _assert_matches_cmath_expect(exp, cm_val)


def test_special_values_fixed_cases() -> None:
    e_exp1 = expected("exp", (math.inf, 0.0))
    assert e_exp1 is not None
    assert e_exp1.re == ScalarExpect.inf_with_sign(1)
    assert e_exp1.im == ScalarExpect.exact(0.0)

    e_exp2 = expected("exp", (1.0, math.inf))
    assert e_exp2 is not None
    assert e_exp2.re == ScalarExpect.any_nan()
    assert e_exp2.im == ScalarExpect.any_nan()

    e_sqrt = expected("sqrt", (-math.inf, math.nan))
    assert e_sqrt is not None
    assert e_sqrt.re == ScalarExpect.any_nan()
    assert e_sqrt.im is not None and e_sqrt.im.kind in ("inf", "any_inf")


def test_special_matrix_cudastd_conj() -> None:
    assert run_special_matrix("cudastd", "conj", "f32") == []


def test_special_matrix_all_35_cplx_functions_f32() -> None:
    from cplx_harness.functions import FUNCS

    assert len(FUNCS) == 35
    for func in FUNCS:
        assert run_special_matrix("cplx", func, "f32") == [], f"Special mismatch on {func}/f32"

    # Verify non-vacuous coverage on binary, polar, pow, fma
    assert expected("add", (math.inf, 0.0), (-math.inf, 0.0)) is not None
    assert expected("sub", (-0.0, 0.0), (0.0, -0.0)) is not None
    assert expected("mul", (math.inf, 1.0), (0.0, 0.0)) is not None
    assert expected("div", (math.inf, math.nan), (0.0, 0.0)) == Expect(
        ScalarExpect.inf_with_sign(1), ScalarExpect.any_nan()
    )
    assert expected("polar", (-1.0, 0.0), (0.0, 0.0)) is not None
    assert expected("pow", (0.0, 0.0), (1.0, 0.0)) is not None
    assert expected("pow_real", (math.inf, 0.0), (-1.0, 0.0)) is not None
    assert expected("fma", (1.0, 2.0), (3.0, 4.0), (5.0, -6.0)) is not None
