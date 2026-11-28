from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from cplx_harness.codec import decode, decode_real, encode
from cplx_harness.functions import FUNCS
from cplx_harness.oracle import reference, round_to
from cplx_harness.runtime import build

SPECIAL_COMPONENTS: tuple[float, ...] = (
    -math.inf,
    -1.0,
    -0.0,
    0.0,
    1.0,
    math.inf,
    math.nan,
)


@dataclass(frozen=True)
class ScalarExpect:
    kind: str  # "exact", "any_nan", "inf", "any_inf", "zero"
    value: float = 0.0
    sign: int = 0  # +1, -1, or 0 (unspecified)
    is_transcendental: bool = False

    @classmethod
    def exact(cls, val: float, *, transcendental: bool = False) -> ScalarExpect:
        if math.isnan(val):
            return cls(kind="any_nan")
        if math.isinf(val):
            return cls(kind="inf", sign=-1 if val < 0 else 1)
        if val == 0.0:
            return cls(kind="exact", value=val, sign=-1 if math.copysign(1.0, val) < 0 else 1)
        return cls(kind="exact", value=val, sign=-1 if val < 0 else 1, is_transcendental=transcendental)

    @classmethod
    def any_nan(cls) -> ScalarExpect:
        return cls(kind="any_nan")

    @classmethod
    def inf_with_sign(cls, sign: int) -> ScalarExpect:
        return cls(kind="inf", sign=1 if sign >= 0 else -1)

    @classmethod
    def any_inf(cls) -> ScalarExpect:
        return cls(kind="any_inf", sign=0)

    @classmethod
    def zero_with_sign(cls, sign: int) -> ScalarExpect:
        if sign == 0:
            return cls(kind="zero", sign=0)
        return cls(kind="exact", value=-0.0 if sign < 0 else 0.0, sign=-1 if sign < 0 else 1)


@dataclass(frozen=True)
class Expect:
    re: ScalarExpect | None
    im: ScalarExpect | None


@dataclass(frozen=True)
class Mismatch:
    func: str
    impl: str
    dtype: str
    args: tuple[complex, ...]
    expected: Expect
    actual: complex | float


def _as_complex(arg: complex | tuple[float, float]) -> complex:
    if isinstance(arg, tuple):
        return complex(arg[0], arg[1])
    return complex(arg)


def _sgn_f(x: float) -> int:
    return -1 if math.copysign(1.0, x) < 0 else 1


def _neg_scalar(e: ScalarExpect) -> ScalarExpect:
    if e.kind == "any_nan":
        return e
    if e.kind == "any_inf":
        return e
    if e.kind == "inf":
        return ScalarExpect.inf_with_sign(-e.sign)
    if e.kind == "zero":
        return ScalarExpect.zero_with_sign(-e.sign)
    return ScalarExpect.exact(-e.value, transcendental=e.is_transcendental)


def _conj_expect(e: Expect) -> Expect:
    return Expect(e.re, None if e.im is None else _neg_scalar(e.im))


def _neg_expect(e: Expect) -> Expect:
    return Expect(
        None if e.re is None else _neg_scalar(e.re),
        None if e.im is None else _neg_scalar(e.im),
    )


def _mul_i_arg(z: complex) -> complex:
    # i * (x + i*y) = -y + i*x
    return complex(-z.imag, z.real)


def _neg_i_mul_expect(e: Expect) -> Expect:
    # -i * (u + i*v) = v - i*u
    return Expect(
        e.im,
        None if e.re is None else _neg_scalar(e.re),
    )


def _has_special(z: complex) -> bool:
    return (
        math.isnan(z.real)
        or math.isnan(z.imag)
        or math.isinf(z.real)
        or math.isinf(z.imag)
        or z.real == 0.0
        or z.imag == 0.0
    )


def _exp_expect(z: complex) -> Expect:
    x, y = z.real, z.imag
    if math.isnan(x):
        if y == 0.0 and not math.isnan(y):
            return Expect(ScalarExpect.any_nan(), ScalarExpect.exact(y))
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isnan(y) or math.isinf(y):
        if x == -math.inf:
            return Expect(ScalarExpect.zero_with_sign(0), ScalarExpect.zero_with_sign(0))
        if x == math.inf:
            return Expect(ScalarExpect.any_inf(), ScalarExpect.any_nan())
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if x == -math.inf:
        return Expect(
            ScalarExpect.zero_with_sign(_sgn_f(math.cos(y))),
            ScalarExpect.zero_with_sign(_sgn_f(math.sin(y))),
        )
    if x == math.inf:
        if y == 0.0:
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(y))
        return Expect(
            ScalarExpect.inf_with_sign(_sgn_f(math.cos(y))),
            ScalarExpect.inf_with_sign(_sgn_f(math.sin(y))),
        )
    # Finite x, finite y
    if x == 0.0 and y == 0.0:
        return Expect(ScalarExpect.exact(1.0), ScalarExpect.exact(y))
    val = complex(reference("exp", z))
    im_e = ScalarExpect.exact(y) if y == 0.0 else ScalarExpect.exact(val.imag, transcendental=True)
    return Expect(ScalarExpect.exact(val.real, transcendental=True), im_e)


def _log_expect(z: complex) -> Expect:
    x, y = z.real, z.imag
    sy = _sgn_f(y)
    ay = abs(y) if not math.isnan(y) else y
    if sy < 0 and not math.isnan(y):
        res = _log_expect(complex(x, ay))
        return _conj_expect(res)
    if math.isnan(x):
        if math.isinf(y):
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.any_nan())
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isnan(y):
        if math.isinf(x):
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.any_nan())
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if x == -math.inf:
        if y == math.inf:
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(0.75 * math.pi, transcendental=True))
        return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(math.pi, transcendental=True))
    if x == math.inf:
        if y == math.inf:
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(0.25 * math.pi, transcendental=True))
        return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(0.0))
    if y == math.inf:
        return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(0.5 * math.pi, transcendental=True))
    if x == 0.0 and y == 0.0:
        if _sgn_f(x) < 0:
            return Expect(ScalarExpect.inf_with_sign(-1), ScalarExpect.exact(math.pi, transcendental=True))
        return Expect(ScalarExpect.inf_with_sign(-1), ScalarExpect.exact(0.0))
    if x == 1.0 and y == 0.0:
        return Expect(ScalarExpect.exact(0.0), ScalarExpect.exact(0.0))
    val = complex(reference("log", z))
    re_e = ScalarExpect.exact(0.0) if (x == 0.0 and y == 1.0) else ScalarExpect.exact(val.real, transcendental=True)
    im_e = ScalarExpect.exact(0.0) if (x > 0.0 and y == 0.0) else ScalarExpect.exact(val.imag, transcendental=True)
    return Expect(re_e, im_e)


def _sqrt_expect(z: complex) -> Expect:
    x, y = z.real, z.imag
    if not math.isnan(y) and _sgn_f(y) < 0:
        return _conj_expect(_sqrt_expect(complex(x, -y)))
    if math.isinf(y):
        return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.inf_with_sign(1))
    if math.isnan(y):
        if x == -math.inf:
            return Expect(ScalarExpect.any_nan(), ScalarExpect.any_inf())
        if x == math.inf:
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.any_nan())
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isnan(x):
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if x == -math.inf:
        return Expect(ScalarExpect.exact(0.0), ScalarExpect.inf_with_sign(1))
    if x == math.inf:
        return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(0.0))
    if x == 0.0 and y == 0.0:
        return Expect(ScalarExpect.exact(0.0), ScalarExpect.exact(0.0))
    val = complex(reference("sqrt", z))
    tr_finite = y != 0.0
    re_e = ScalarExpect.exact(0.0) if (y == 0.0 and x < 0.0) else ScalarExpect.exact(val.real, transcendental=tr_finite)
    im_e = ScalarExpect.exact(0.0) if (y == 0.0 and x > 0.0) else ScalarExpect.exact(val.imag, transcendental=tr_finite)
    return Expect(re_e, im_e)


def _cosh_expect(z: complex) -> Expect:
    x, y = z.real, z.imag
    # cosh(conj(z)) = conj(cosh(z)); cosh(-z) = cosh(z)
    if math.isnan(x):
        if y == 0.0 and not math.isnan(y):
            return Expect(ScalarExpect.any_nan(), ScalarExpect.zero_with_sign(0))
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isnan(y):
        if x == 0.0:
            return Expect(ScalarExpect.any_nan(), ScalarExpect.zero_with_sign(0))
        if math.isinf(x):
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.any_nan())
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isinf(y):
        if x == 0.0:
            return Expect(ScalarExpect.any_nan(), ScalarExpect.zero_with_sign(0))
        if math.isinf(x):
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.any_nan())
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isinf(x):
        if y == 0.0:
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(math.copysign(0.0, _sgn_f(x) * _sgn_f(y))))
        sx = 1 if x > 0 else -1
        return Expect(
            ScalarExpect.inf_with_sign(_sgn_f(math.cos(y))),
            ScalarExpect.inf_with_sign(sx * _sgn_f(math.sin(y))),
        )
    if x == 0.0 and y == 0.0:
        return Expect(ScalarExpect.exact(1.0), ScalarExpect.exact(math.copysign(0.0, _sgn_f(x) * _sgn_f(y))))
    val = complex(reference("cosh", z))
    if y == 0.0:
        return Expect(ScalarExpect.exact(val.real, transcendental=True), ScalarExpect.exact(math.copysign(0.0, _sgn_f(x) * _sgn_f(y))))
    if x == 0.0:
        return Expect(ScalarExpect.exact(val.real, transcendental=True), ScalarExpect.exact(math.copysign(0.0, _sgn_f(x) * _sgn_f(math.sin(y)))))
    return Expect(ScalarExpect.exact(val.real, transcendental=True), ScalarExpect.exact(val.imag, transcendental=True))


def _sinh_expect(z: complex) -> Expect:
    x, y = z.real, z.imag
    if math.isnan(x):
        if y == 0.0 and not math.isnan(y):
            return Expect(ScalarExpect.any_nan(), ScalarExpect.exact(y))
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isnan(y):
        if x == 0.0:
            return Expect(ScalarExpect.zero_with_sign(0), ScalarExpect.any_nan())
        if math.isinf(x):
            return Expect(ScalarExpect.any_inf(), ScalarExpect.any_nan())
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isinf(y):
        if x == 0.0:
            return Expect(ScalarExpect.zero_with_sign(0), ScalarExpect.any_nan())
        if math.isinf(x):
            return Expect(ScalarExpect.any_inf(), ScalarExpect.any_nan())
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isinf(x):
        sx = 1 if x > 0 else -1
        if y == 0.0:
            return Expect(ScalarExpect.inf_with_sign(sx), ScalarExpect.exact(y))
        return Expect(
            ScalarExpect.inf_with_sign(sx * _sgn_f(math.cos(y))),
            ScalarExpect.inf_with_sign(_sgn_f(math.sin(y))),
        )
    if x == 0.0 and y == 0.0:
        return Expect(ScalarExpect.exact(x), ScalarExpect.exact(y))
    val = complex(reference("sinh", z))
    re_e = ScalarExpect.exact(math.copysign(0.0, _sgn_f(x) * _sgn_f(math.cos(y)))) if x == 0.0 else ScalarExpect.exact(val.real, transcendental=True)
    im_e = ScalarExpect.exact(y) if y == 0.0 else ScalarExpect.exact(val.imag, transcendental=True)
    return Expect(re_e, im_e)


def _tanh_expect(z: complex) -> Expect:
    x, y = z.real, z.imag
    if math.isnan(x):
        if y == 0.0 and not math.isnan(y):
            return Expect(ScalarExpect.any_nan(), ScalarExpect.exact(y))
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isnan(y):
        if math.isinf(x):
            return Expect(ScalarExpect.exact(1.0 if x > 0 else -1.0), ScalarExpect.zero_with_sign(0))
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isinf(y):
        if math.isinf(x):
            return Expect(ScalarExpect.exact(1.0 if x > 0 else -1.0), ScalarExpect.zero_with_sign(0))
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isinf(x):
        sx = 1.0 if x > 0 else -1.0
        if y == 0.0:
            return Expect(ScalarExpect.exact(sx), ScalarExpect.exact(y))
        return Expect(ScalarExpect.exact(sx), ScalarExpect.zero_with_sign(_sgn_f(math.sin(2.0 * y))))
    if x == 0.0 and y == 0.0:
        return Expect(ScalarExpect.exact(x), ScalarExpect.exact(y))
    val = complex(reference("tanh", z))
    re_e = ScalarExpect.exact(x) if x == 0.0 else ScalarExpect.exact(val.real, transcendental=True)
    im_e = ScalarExpect.exact(y) if y == 0.0 else ScalarExpect.exact(val.imag, transcendental=True)
    return Expect(re_e, im_e)


def _asinh_expect(z: complex) -> Expect:
    x, y = z.real, z.imag
    if not math.isnan(x) and _sgn_f(x) < 0:
        return _neg_expect(_asinh_expect(complex(-x, -y)))
    if not math.isnan(y) and _sgn_f(y) < 0:
        return _conj_expect(_asinh_expect(complex(x, -y)))
    # Now x >= +0 (or NaN), y >= +0 (or NaN)
    if math.isnan(x):
        if y == 0.0 and not math.isnan(y):
            return Expect(ScalarExpect.any_nan(), ScalarExpect.exact(y))
        if math.isinf(y):
            return Expect(ScalarExpect.any_inf(), ScalarExpect.any_nan())
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isnan(y):
        if math.isinf(x):
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.any_nan())
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isinf(x):
        if math.isinf(y):
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(0.25 * math.pi, transcendental=True))
        return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(0.0))
    if math.isinf(y):
        return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(0.5 * math.pi, transcendental=True))
    if x == 0.0 and y == 0.0:
        return Expect(ScalarExpect.exact(0.0), ScalarExpect.exact(0.0))
    val = complex(reference("asinh", z))
    re_e = ScalarExpect.exact(0.0) if (x == 0.0 and abs(y) <= 1.0) else ScalarExpect.exact(val.real, transcendental=True)
    return Expect(re_e, ScalarExpect.exact(val.imag, transcendental=True))


def _acosh_expect(z: complex) -> Expect:
    x, y = z.real, z.imag
    if not math.isnan(y) and _sgn_f(y) < 0:
        return _conj_expect(_acosh_expect(complex(x, -y)))
    if math.isnan(x):
        if math.isinf(y):
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.any_nan())
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isnan(y):
        if math.isinf(x):
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.any_nan())
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if x == -math.inf:
        if y == math.inf:
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(0.75 * math.pi, transcendental=True))
        return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(math.pi, transcendental=True))
    if x == math.inf:
        if y == math.inf:
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(0.25 * math.pi, transcendental=True))
        return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(0.0))
    if y == math.inf:
        return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(0.5 * math.pi, transcendental=True))
    if x == 0.0 and y == 0.0:
        return Expect(ScalarExpect.exact(0.0), ScalarExpect.exact(0.5 * math.pi, transcendental=True))
    val = complex(reference("acosh", z))
    re_e = ScalarExpect.exact(0.0) if (y == 0.0 and -1.0 <= x <= 1.0) else ScalarExpect.exact(val.real, transcendental=True)
    im_e = ScalarExpect.exact(0.0) if (y == 0.0 and x >= 1.0) else ScalarExpect.exact(val.imag, transcendental=True)
    return Expect(re_e, im_e)


def _atanh_expect(z: complex) -> Expect:
    x, y = z.real, z.imag
    if not math.isnan(x) and _sgn_f(x) < 0:
        return _neg_expect(_atanh_expect(complex(-x, -y)))
    if not math.isnan(y) and _sgn_f(y) < 0:
        return _conj_expect(_atanh_expect(complex(x, -y)))
    if math.isnan(x):
        if math.isinf(y):
            return Expect(ScalarExpect.zero_with_sign(0), ScalarExpect.exact(0.5 * math.pi, transcendental=True))
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isnan(y):
        if x == 0.0:
            return Expect(ScalarExpect.exact(0.0), ScalarExpect.any_nan())
        if math.isinf(x):
            return Expect(ScalarExpect.exact(0.0), ScalarExpect.any_nan())
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isinf(x) or math.isinf(y):
        return Expect(ScalarExpect.exact(0.0), ScalarExpect.exact(0.5 * math.pi, transcendental=True))
    if x == 1.0 and y == 0.0:
        return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(0.0))
    if x == 0.0 and y == 0.0:
        return Expect(ScalarExpect.exact(0.0), ScalarExpect.exact(0.0))
    val = complex(reference("atanh", z))
    im_e = ScalarExpect.exact(0.0) if (y == 0.0 and abs(x) < 1.0) else ScalarExpect.exact(val.imag, transcendental=True)
    return Expect(ScalarExpect.exact(val.real, transcendental=True), im_e)


def _acos_expect(z: complex) -> Expect:
    x, y = z.real, z.imag
    if not math.isnan(y) and _sgn_f(y) < 0:
        return _conj_expect(_acos_expect(complex(x, -y)))
    if math.isnan(x):
        if math.isinf(y):
            return Expect(ScalarExpect.any_nan(), ScalarExpect.inf_with_sign(-1))
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isnan(y):
        if x == 0.0:
            return Expect(ScalarExpect.exact(0.5 * math.pi, transcendental=True), ScalarExpect.any_nan())
        if math.isinf(x):
            return Expect(ScalarExpect.any_nan(), ScalarExpect.any_inf())
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if x == -math.inf:
        if y == math.inf:
            return Expect(ScalarExpect.exact(0.75 * math.pi, transcendental=True), ScalarExpect.inf_with_sign(-1))
        return Expect(ScalarExpect.exact(math.pi, transcendental=True), ScalarExpect.inf_with_sign(-1))
    if x == math.inf:
        if y == math.inf:
            return Expect(ScalarExpect.exact(0.25 * math.pi, transcendental=True), ScalarExpect.inf_with_sign(-1))
        return Expect(ScalarExpect.exact(0.0), ScalarExpect.inf_with_sign(-1))
    if y == math.inf:
        return Expect(ScalarExpect.exact(0.5 * math.pi, transcendental=True), ScalarExpect.inf_with_sign(-1))
    if x == 0.0 and y == 0.0:
        return Expect(ScalarExpect.exact(0.5 * math.pi, transcendental=True), ScalarExpect.exact(-0.0))
    val = complex(reference("acos", z))
    re_e = ScalarExpect.exact(0.0) if (y == 0.0 and x >= 1.0) else (
        ScalarExpect.exact(math.pi, transcendental=True) if (y == 0.0 and x <= -1.0) else ScalarExpect.exact(val.real, transcendental=True)
    )
    im_e = ScalarExpect.exact(-0.0) if (y == 0.0 and abs(x) <= 1.0) else ScalarExpect.exact(val.imag, transcendental=True)
    return Expect(re_e, im_e)


def _scalar_add_expect(x: float, y: float) -> ScalarExpect:
    if math.isnan(x) or math.isnan(y):
        return ScalarExpect.any_nan()
    if math.isinf(x) and math.isinf(y):
        return ScalarExpect.inf_with_sign(1 if x > 0 else -1) if (x > 0) == (y > 0) else ScalarExpect.any_nan()
    if math.isinf(x):
        return ScalarExpect.inf_with_sign(1 if x > 0 else -1)
    if math.isinf(y):
        return ScalarExpect.inf_with_sign(1 if y > 0 else -1)
    if x == 0.0 and y == 0.0:
        return ScalarExpect.exact(-0.0 if (_sgn_f(x) < 0 and _sgn_f(y) < 0) else 0.0)
    return ScalarExpect.exact(x + y)


def _mul_expect(z: complex, w: complex) -> Expect:
    x, y = z.real, z.imag
    u, v = w.real, w.imag
    z_inf = math.isinf(x) or math.isinf(y)
    w_inf = math.isinf(u) or math.isinf(v)
    z_zero = (x == 0.0 and y == 0.0)
    w_zero = (u == 0.0 and v == 0.0)
    z_all_nan = math.isnan(x) and math.isnan(y)
    w_all_nan = math.isnan(u) and math.isnan(v)
    if (z_inf and (w_zero or w_all_nan)) or (w_inf and (z_zero or z_all_nan)):
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if z_inf or w_inf:
        a1 = math.copysign(1.0 if math.isinf(x) else 0.0, x) if z_inf else (math.copysign(0.0, x) if math.isnan(x) else x)
        b1 = math.copysign(1.0 if math.isinf(y) else 0.0, y) if z_inf else (math.copysign(0.0, y) if math.isnan(y) else y)
        c1 = math.copysign(1.0 if math.isinf(u) else 0.0, u) if w_inf else (math.copysign(0.0, u) if math.isnan(u) else u)
        d1 = math.copysign(1.0 if math.isinf(v) else 0.0, v) if w_inf else (math.copysign(0.0, v) if math.isnan(v) else v)
        rx = a1 * c1 - b1 * d1
        ry = a1 * d1 + b1 * c1
        raw_re = (x * u) - (y * v)
        raw_im = (x * v) + (y * u)
        re_e = (
            (ScalarExpect.inf_with_sign(1 if raw_re > 0 else -1) if math.isinf(raw_re) else ScalarExpect.any_nan())
            if rx == 0.0
            else ScalarExpect.inf_with_sign(1 if rx > 0 else -1)
        )
        im_e = (
            (ScalarExpect.inf_with_sign(1 if raw_im > 0 else -1) if math.isinf(raw_im) else ScalarExpect.any_nan())
            if ry == 0.0
            else ScalarExpect.inf_with_sign(1 if ry > 0 else -1)
        )
        return Expect(re_e, im_e)
    if math.isnan(x) or math.isnan(y) or math.isnan(u) or math.isnan(v):
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    re_val = x * u - y * v
    im_val = x * v + y * u
    re_e = ScalarExpect.zero_with_sign(0) if re_val == 0.0 else ScalarExpect.exact(re_val)
    im_e = ScalarExpect.zero_with_sign(0) if im_val == 0.0 else ScalarExpect.exact(im_val)
    return Expect(re_e, im_e)


def _div_expect(z: complex, w: complex) -> Expect:
    a, b = z.real, z.imag
    c, d = w.real, w.imag
    a_nan = math.isnan(a) or math.isnan(b)
    b_nan = math.isnan(c) or math.isnan(d)
    a_inf = math.isinf(a) or math.isinf(b)
    b_inf = math.isinf(c) or math.isinf(d)
    a_zero = (a == 0.0 and b == 0.0)
    b_zero = (c == 0.0 and d == 0.0)
    if b_zero:
        if a_zero or ((not a_inf) and a_nan):
            return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
        sc = _sgn_f(c)
        re_e = ScalarExpect.any_nan() if (math.isnan(a) or a == 0.0) else ScalarExpect.inf_with_sign(sc * _sgn_f(a))
        im_e = ScalarExpect.any_nan() if (math.isnan(b) or b == 0.0) else ScalarExpect.inf_with_sign(sc * _sgn_f(b))
        return Expect(re_e, im_e)
    if a_inf and (not b_inf) and (not b_nan):
        a1 = math.copysign(1.0 if math.isinf(a) else 0.0, a)
        b1 = math.copysign(1.0 if math.isinf(b) else 0.0, b)
        if b1 == 0.0 and d == 0.0:
            return Expect(
                ScalarExpect.inf_with_sign(1 if (a1 * c > 0.0) else -1),
                ScalarExpect.exact(math.copysign(0.0, b1 * c - a1 * d)),
            )
        rx = a1 * c + b1 * d
        ry = b1 * c - a1 * d
        re_e = ScalarExpect.any_nan() if rx == 0.0 else ScalarExpect.inf_with_sign(1 if rx > 0 else -1)
        im_e = ScalarExpect.any_nan() if ry == 0.0 else ScalarExpect.inf_with_sign(1 if ry > 0 else -1)
        return Expect(re_e, im_e)
    if b_inf and (not a_inf) and (not a_nan):
        c1 = math.copysign(1.0 if math.isinf(c) else 0.0, c)
        d1 = math.copysign(1.0 if math.isinf(d) else 0.0, d)
        return Expect(
            ScalarExpect.exact(math.copysign(0.0, a * c1 + b * d1)),
            ScalarExpect.exact(math.copysign(0.0, b * c1 - a * d1)),
        )
    if a_nan or b_nan or (a_inf and b_inf):
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    val = complex(reference("div", z, w))
    re_e = ScalarExpect.zero_with_sign(0) if val.real == 0.0 else ScalarExpect.exact(val.real)
    im_e = ScalarExpect.zero_with_sign(0) if val.imag == 0.0 else ScalarExpect.exact(val.imag)
    return Expect(re_e, im_e)


def _polar_expect(r: float, th: float) -> Expect:
    if math.isnan(r) or math.isnan(th) or math.isinf(th):
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if math.isinf(r):
        s = math.sin(th)
        c = math.cos(th)
        re_e = ScalarExpect.any_nan() if c == 0.0 else ScalarExpect.inf_with_sign(_sgn_f(r) * _sgn_f(c))
        im_e = ScalarExpect.any_nan() if s == 0.0 else ScalarExpect.inf_with_sign(_sgn_f(r) * _sgn_f(s))
        return Expect(re_e, im_e)
    if r == 0.0 or th == 0.0:
        s = math.sin(th)
        c = math.cos(th)
        re_v = math.copysign(0.0, _sgn_f(r) * _sgn_f(c)) if r == 0.0 else r * c
        im_v = math.copysign(0.0, _sgn_f(r) * _sgn_f(s))
        return Expect(ScalarExpect.exact(re_v), ScalarExpect.exact(im_v))
    val = complex(reference("polar", r, th))
    return Expect(ScalarExpect.exact(val.real, transcendental=True), ScalarExpect.exact(val.imag, transcendental=True))


def _pow_expect(z: complex, w: complex, *, real_exp: bool) -> Expect | None:
    w_eff = complex(w.real, 0.0) if real_exp else w
    a0, b0 = z.real, z.imag
    c0, d0 = w_eff.real, w_eff.imag
    a_nan = math.isnan(a0) or math.isnan(b0)
    w_nan = math.isnan(c0) or math.isnan(d0)
    a_inf = math.isinf(a0) or math.isinf(b0)
    w_inf = math.isinf(c0) or math.isinf(d0)
    if c0 == 0.0 and d0 == 0.0 and (not a_nan):
        return Expect(ScalarExpect.exact(1.0), ScalarExpect.exact(0.0))
    if a0 == 0.0 and b0 == 0.0:
        if (not w_nan) and d0 == 0.0 and c0 > 0.0:
            return Expect(ScalarExpect.exact(0.0), ScalarExpect.exact(0.0))
        if (not w_nan) and d0 == 0.0 and c0 < 0.0:
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.any_nan())
        return None
    if a_inf and d0 == 0.0 and math.isfinite(c0):
        if c0 < 0.0:
            return Expect(ScalarExpect.zero_with_sign(0), ScalarExpect.zero_with_sign(0))
        if c0 > 0.0:
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.any_nan())
    if (not a_inf) and (not w_inf) and (a_nan or w_nan):
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if a_inf and w_inf:
        return None
    if math.isfinite(a0) and math.isfinite(b0) and w_inf:
        if a0 == 1.0 and b0 == 0.0 and (math.isinf(c0) or d0 == 0.0):
            return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
        return None
    if math.isfinite(a0) and math.isfinite(b0) and math.isfinite(c0) and math.isfinite(d0):
        val = complex(reference("pow_real" if real_exp else "pow", z, w_eff))
        re_e = None if (abs(val.real) < 1e-30 and abs(val.imag) > 1.0) else ScalarExpect.exact(val.real, transcendental=True)
        im_e = None if (abs(val.imag) < 1e-30 and abs(val.real) > 1.0) else ScalarExpect.exact(val.imag, transcendental=True)
        return Expect(re_e, im_e)
    return None


def _fma_expect(a: complex, b: complex, c: complex) -> Expect | None:
    a_fin = math.isfinite(a.real) and math.isfinite(a.imag)
    b_fin = math.isfinite(b.real) and math.isfinite(b.imag)
    c_fin = math.isfinite(c.real) and math.isfinite(c.imag)
    if a_fin and b_fin and c_fin:
        ex = reference("fma", a, b, c)
        re_v, im_v = float(ex.real), float(ex.imag)
        return Expect(
            ScalarExpect.zero_with_sign(0) if re_v == 0.0 else ScalarExpect.exact(re_v),
            ScalarExpect.zero_with_sign(0) if im_v == 0.0 else ScalarExpect.exact(im_v),
        )
    a_inf = math.isinf(a.real) or math.isinf(a.imag)
    b_inf = math.isinf(b.real) or math.isinf(b.imag)
    c_inf = math.isinf(c.real) or math.isinf(c.imag)
    if (math.isnan(a.real) and math.isnan(a.imag)) or (math.isnan(b.real) and math.isnan(b.imag)) or (math.isnan(c.real) and math.isnan(c.imag)):
        if a_inf or b_inf or c_inf:
            return None
        return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
    if a_fin and b_fin and c_inf:
        pr = a.real * b.real - a.imag * b.imag
        pi = a.real * b.imag + a.imag * b.real
        return Expect(_scalar_add_expect(pr, c.real), _scalar_add_expect(pi, c.imag))
    return None


def expected(func: str, *args: complex | tuple[float, float]) -> Expect | None:
    if func in ("conj", "neg", "proj", "rcp", "abs", "arg", "norm", "sqrt", "exp", "expm1", "log", "log10", "log1p", "sin", "cos", "tan", "sinh", "cosh", "tanh", "asin", "acos", "atan", "asinh", "acosh", "atanh", "cis", "sgn"):
        z = _as_complex(args[0])
    elif func == "fma" and len(args) >= 3:
        return _fma_expect(_as_complex(args[0]), _as_complex(args[1]), _as_complex(args[2]))
    elif len(args) >= 2:
        z = _as_complex(args[0])
        w = _as_complex(args[1])
    else:
        return None

    if func == "conj":
        return Expect(ScalarExpect.exact(z.real), ScalarExpect.exact(-z.imag))
    if func == "neg":
        return Expect(ScalarExpect.exact(-z.real), ScalarExpect.exact(-z.imag))
    if func == "proj":
        if math.isinf(z.real) or math.isinf(z.imag):
            return Expect(ScalarExpect.inf_with_sign(1), ScalarExpect.exact(math.copysign(0.0, z.imag)))
        return Expect(ScalarExpect.exact(z.real), ScalarExpect.exact(z.imag))
    if func == "abs":
        if math.isinf(z.real) or math.isinf(z.imag):
            return Expect(ScalarExpect.inf_with_sign(1), None)
        if math.isnan(z.real) or math.isnan(z.imag):
            return Expect(ScalarExpect.any_nan(), None)
        return Expect(ScalarExpect.exact(float(reference("abs", z))), None)
    if func == "arg":
        x, y = z.real, z.imag
        if math.isnan(x) or math.isnan(y):
            return Expect(ScalarExpect.any_nan(), None)
        sy = _sgn_f(y)
        if math.isinf(x):
            if math.isinf(y):
                return Expect(ScalarExpect.exact(sy * (0.75 * math.pi if x < 0 else 0.25 * math.pi), transcendental=True), None)
            if x < 0:
                return Expect(ScalarExpect.exact(sy * math.pi, transcendental=True), None)
            return Expect(ScalarExpect.exact(-0.0 if sy < 0 else 0.0), None)
        if math.isinf(y):
            return Expect(ScalarExpect.exact(sy * 0.5 * math.pi, transcendental=True), None)
        if y == 0.0:
            if x < 0.0 or (x == 0.0 and _sgn_f(x) < 0):
                return Expect(ScalarExpect.exact(sy * math.pi, transcendental=True), None)
            return Expect(ScalarExpect.exact(-0.0 if sy < 0 else 0.0), None)
        if x == 0.0:
            return Expect(ScalarExpect.exact(sy * 0.5 * math.pi, transcendental=True), None)
        val = float(reference("arg", z))
        return Expect(ScalarExpect.exact(val, transcendental=True), None)
    if func == "norm":
        if math.isinf(z.real) or math.isinf(z.imag):
            return Expect(ScalarExpect.inf_with_sign(1), None)
        if math.isnan(z.real) or math.isnan(z.imag):
            return Expect(ScalarExpect.any_nan(), None)
        return Expect(ScalarExpect.exact(float(reference("norm", z))), None)
    if func == "sgn":
        if math.isnan(z.real) or math.isnan(z.imag):
            return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
        if z.real == 0.0 and z.imag == 0.0:
            return Expect(ScalarExpect.exact(z.real), ScalarExpect.exact(z.imag))
        if math.isinf(z.real) and math.isinf(z.imag):
            return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
        if math.isinf(z.real):
            return Expect(ScalarExpect.exact(1.0 if z.real > 0 else -1.0), ScalarExpect.exact(math.copysign(0.0, z.imag)))
        if math.isinf(z.imag):
            return Expect(ScalarExpect.exact(math.copysign(0.0, z.real)), ScalarExpect.exact(1.0 if z.imag > 0 else -1.0))
        val = complex(reference("sgn", z))
        re_e = ScalarExpect.exact(z.real) if z.real == 0.0 else ScalarExpect.exact(val.real, transcendental=True)
        im_e = ScalarExpect.exact(z.imag) if z.imag == 0.0 else ScalarExpect.exact(val.imag, transcendental=True)
        return Expect(re_e, im_e)
    if func == "exp":
        return _exp_expect(z)
    if func == "expm1":
        if not math.isnan(z.real) and z.real == -math.inf:
            return Expect(ScalarExpect.exact(-1.0), ScalarExpect.zero_with_sign(0))
        if z.real == 0.0 and z.imag == 0.0:
            return Expect(ScalarExpect.exact(z.real), ScalarExpect.exact(z.imag))
        if not math.isfinite(z.real) or not math.isfinite(z.imag):
            return _exp_expect(z)
        val = complex(reference("expm1", z))
        im_e = ScalarExpect.exact(z.imag) if z.imag == 0.0 else ScalarExpect.exact(val.imag, transcendental=True)
        return Expect(ScalarExpect.exact(val.real, transcendental=True), im_e)
    if func == "log":
        return _log_expect(z)
    if func == "log10":
        e = _log_expect(z)
        if e.re is not None and e.re.kind == "exact" and e.re.value != 0.0:
            re_val = float(reference("log10", z).real) if not math.isinf(z.real) and not math.isinf(z.imag) else e.re.value
            return Expect(ScalarExpect.exact(re_val, transcendental=True), e.im if e.im is None or e.im.kind != "exact" or e.im.value == 0.0 else ScalarExpect.exact(e.im.value / math.log(10.0), transcendental=True))
        if e.im is not None and e.im.kind == "exact" and e.im.value != 0.0:
            return Expect(e.re, ScalarExpect.exact(e.im.value / math.log(10.0), transcendental=True))
        return e
    if func == "log1p":
        if z.real == -1.0 and z.imag == 0.0:
            return Expect(ScalarExpect.inf_with_sign(-1), ScalarExpect.exact(z.imag))
        if z.real == 0.0 and z.imag == 0.0:
            return Expect(ScalarExpect.exact(z.real), ScalarExpect.exact(z.imag))
        if _has_special(z):
            return _log_expect(complex(1.0 + z.real, z.imag))
        val = complex(reference("log1p", z))
        return Expect(ScalarExpect.exact(val.real, transcendental=True), ScalarExpect.exact(val.imag, transcendental=True))
    if func == "sqrt":
        return _sqrt_expect(z)
    if func == "cosh":
        return _cosh_expect(z)
    if func == "sinh":
        return _sinh_expect(z)
    if func == "tanh":
        return _tanh_expect(z)
    if func == "cos":
        return _cosh_expect(_mul_i_arg(z))
    if func == "sin":
        return _neg_i_mul_expect(_sinh_expect(_mul_i_arg(z)))
    if func == "tan":
        return _neg_i_mul_expect(_tanh_expect(_mul_i_arg(z)))
    if func == "asinh":
        return _asinh_expect(z)
    if func == "acosh":
        return _acosh_expect(z)
    if func == "atanh":
        return _atanh_expect(z)
    if func == "asin":
        return _neg_i_mul_expect(_asinh_expect(_mul_i_arg(z)))
    if func == "acos":
        return _acos_expect(z)
    if func == "atan":
        return _neg_i_mul_expect(_atanh_expect(_mul_i_arg(z)))

    # Binary arithmetic, polar, and pow special checks
    if func == "add":
        return Expect(_scalar_add_expect(z.real, w.real), _scalar_add_expect(z.imag, w.imag))
    if func == "sub":
        return Expect(_scalar_add_expect(z.real, -w.real), _scalar_add_expect(z.imag, -w.imag))
    if func == "mul":
        return _mul_expect(z, w)
    if func == "rcp":
        return _div_expect(complex(1.0, 0.0), z)
    if func == "div":
        return _div_expect(z, w)
    if func == "cis":
        th = z.real
        if math.isnan(th) or math.isinf(th):
            return Expect(ScalarExpect.any_nan(), ScalarExpect.any_nan())
        if th == 0.0:
            return Expect(ScalarExpect.exact(1.0), ScalarExpect.exact(th))
        val = complex(reference("cis", z))
        return Expect(ScalarExpect.exact(val.real, transcendental=True), ScalarExpect.exact(val.imag, transcendental=True))
    if func == "polar":
        return _polar_expect(z.real, w.real)
    if func == "pow":
        return _pow_expect(z, w, real_exp=False)
    if func == "pow_real":
        return _pow_expect(z, w, real_exp=True)
    return None


def _matches_scalar(se: ScalarExpect, actual: float, dtype: str) -> bool:
    if se.kind == "any_nan":
        return math.isnan(actual)
    if se.kind == "any_inf":
        return math.isinf(actual)
    if se.kind == "inf":
        return math.isinf(actual) and ((actual > 0) == (se.sign > 0))
    if se.kind == "zero":
        return actual == 0.0 and (se.sign == 0 or (_sgn_f(actual) == se.sign))
    if se.kind == "exact":
        if se.value == 0.0:
            return actual == 0.0 and _sgn_f(actual) == _sgn_f(se.value)
        if math.isnan(actual) or math.isinf(actual):
            return False
        target = float(round_to(dtype, se.value))
        if se.is_transcendental:
            u = {"f16": 2**-11, "bf16": 2**-8, "f32": 2**-24, "f64": 2**-53}[dtype]
            return abs(actual - target) <= 8.0 * u * max(abs(target), 1.0)
        return actual == target
    return False


def run_special_matrix(impl: str, func: str, dtype: str, flags: Sequence[str] = ()) -> list[Mismatch]:
    spec = FUNCS[func]
    fn = build(impl, func, dtype, flags=flags)

    if spec.arity == 1:
        inputs = [complex(re, im) for re, im in itertools.product(SPECIAL_COMPONENTS, SPECIAL_COMPONENTS)]
        arr = np.array(inputs, dtype=np.complex128)
        raw_out = fn(encode(dtype, arr))
        decoded = decode_real(dtype, raw_out) if spec.real_valued else decode(dtype, raw_out)
        mismatches: list[Mismatch] = []
        for z, out in zip(inputs, decoded):
            exp = expected(func, z)
            if exp is None:
                continue
            if spec.real_valued:
                ok = exp.re is None or _matches_scalar(exp.re, float(out), dtype)
                actual_val: complex | float = float(out)
            else:
                z_out = complex(out)
                ok = (exp.re is None or _matches_scalar(exp.re, z_out.real, dtype)) and (
                    exp.im is None or _matches_scalar(exp.im, z_out.imag, dtype)
                )
                actual_val = z_out
            if not ok:
                mismatches.append(Mismatch(func=func, impl=impl, dtype=dtype, args=(z,), expected=exp, actual=actual_val))
        return mismatches

    if spec.arity == 2:
        grid = [complex(re, im) for re, im in itertools.product(SPECIAL_COMPONENTS, SPECIAL_COMPONENTS)]
        pairs = list(itertools.product(grid, grid))
        a = np.array([p[0] for p in pairs], dtype=np.complex128)
        b = np.array([p[1] for p in pairs], dtype=np.complex128)
        raw_out = fn(encode(dtype, a), encode(dtype, b))
        decoded = decode_real(dtype, raw_out) if spec.real_valued else decode(dtype, raw_out)
        mismatches = []
        for (za, zb), out in zip(pairs, decoded):
            exp = expected(func, za, zb)
            if exp is None:
                continue
            z_out = complex(out)
            ok = (exp.re is None or _matches_scalar(exp.re, z_out.real, dtype)) and (
                exp.im is None or _matches_scalar(exp.im, z_out.imag, dtype)
            )
            if not ok:
                mismatches.append(Mismatch(func=func, impl=impl, dtype=dtype, args=(za, zb), expected=exp, actual=z_out))
        return mismatches

    if spec.arity == 3:
        pts3 = [
            complex(-math.inf, 0.0),
            complex(-1.0, -1.0),
            complex(-1.0, 0.0),
            complex(-0.0, -0.0),
            complex(0.0, 0.0),
            complex(1.0, 0.0),
            complex(1.0, 1.0),
            complex(math.inf, 0.0),
            complex(math.inf, 1.0),
            complex(math.nan, 0.0),
            complex(math.nan, math.nan),
        ]
        triples = list(itertools.product(pts3, pts3, pts3))
        a = np.array([t[0] for t in triples], dtype=np.complex128)
        b = np.array([t[1] for t in triples], dtype=np.complex128)
        c = np.array([t[2] for t in triples], dtype=np.complex128)
        raw_out = fn(encode(dtype, a), encode(dtype, b), encode(dtype, c))
        decoded = decode_real(dtype, raw_out) if spec.real_valued else decode(dtype, raw_out)
        mismatches = []
        for (za, zb, zc), out in zip(triples, decoded):
            exp = expected(func, za, zb, zc)
            if exp is None:
                continue
            z_out = complex(out)
            ok = (exp.re is None or _matches_scalar(exp.re, z_out.real, dtype)) and (
                exp.im is None or _matches_scalar(exp.im, z_out.imag, dtype)
            )
            if not ok:
                mismatches.append(Mismatch(func=func, impl=impl, dtype=dtype, args=(za, zb, zc), expected=exp, actual=z_out))
        return mismatches

    raise ValueError(f"Unsupported arity {spec.arity}")


def _fmt_double(val: float) -> str:
    if math.isnan(val):
        return "std::numeric_limits<double>::quiet_NaN()"
    if math.isinf(val):
        return "std::numeric_limits<double>::infinity()" if val > 0 else "-std::numeric_limits<double>::infinity()"
    if val == 0.0:
        return "-0.0" if math.copysign(1.0, val) < 0 else "0.0"
    return repr(val)


def _fmt_scalar_expect(se: ScalarExpect | None) -> str:
    if se is None:
        return "{ScalarKind::Any, 0.0, 0}"
    if se.kind == "any_nan":
        return "{ScalarKind::AnyNan, 0.0, 0}"
    if se.kind == "any_inf":
        return "{ScalarKind::AnyInf, 0.0, 0}"
    if se.kind == "inf":
        return f"{{ScalarKind::Inf, 0.0, {se.sign}}}"
    if se.kind == "zero":
        return f"{{ScalarKind::Zero, 0.0, {se.sign}}}"
    return f"{{ScalarKind::Exact, {_fmt_double(se.value)}, {se.sign}}}"


def generate_special_table(out_path: Path) -> int:
    funcs = [
        "conj",
        "neg",
        "proj",
        "abs",
        "arg",
        "norm",
        "sgn",
        "cis",
        "exp",
        "expm1",
        "log",
        "log10",
        "log1p",
        "sqrt",
        "cos",
        "sin",
        "tan",
        "cosh",
        "sinh",
        "tanh",
        "acos",
        "asin",
        "atan",
        "acosh",
        "asinh",
        "atanh",
    ]
    lines: list[str] = [
        "// Auto-generated by `python -m cplx_harness gen-special-table`. Do not edit by hand.",
        "#include <limits>",
        "",
        "enum class ScalarKind { Any, Exact, AnyNan, Inf, AnyInf, Zero };",
        "struct ScalarExpect { ScalarKind kind; double value; int sign; };",
        "struct SpecialCaseRow { const char* func; double in_re; double in_im; bool real_valued; ScalarExpect exp_re; ScalarExpect exp_im; };",
        "",
        "inline const SpecialCaseRow kSpecialCases[] = {",
    ]
    count = 0
    for fn in funcs:
        real_valued = fn in ("abs", "arg", "norm")
        for re, im in itertools.product(SPECIAL_COMPONENTS, SPECIAL_COMPONENTS):
            exp = expected(fn, (re, im))
            if exp is None:
                continue
            lines.append(
                f'    {{"{fn}", {_fmt_double(re)}, {_fmt_double(im)}, '
                f'{"true" if real_valued else "false"}, '
                f'{_fmt_scalar_expect(exp.re)}, {_fmt_scalar_expect(exp.im)}}},'
            )
            count += 1
    lines.append("};")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return count
