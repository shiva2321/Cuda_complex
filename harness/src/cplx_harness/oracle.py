from __future__ import annotations

import math
from typing import Any

import mpmath as mp

_DTYPE_PARAMS: dict[str, tuple[int, int, int]] = {
    # (precision_bits, emax, emin)
    "f16": (11, 15, -14),
    "bf16": (8, 127, -126),
    "f32": (24, 127, -126),
    "f64": (53, 1023, -1022),
}


def _to_mp_scalar(x: float, *, eps: mp.mpf | None = None) -> mp.mpf:
    if math.isnan(x):
        return mp.nan
    if math.isinf(x):
        return mp.inf if x > 0 else -mp.inf
    if x == 0.0:
        if eps is not None:
            return -eps if math.copysign(1.0, x) < 0 else eps
        return mp.mpf("-0.0") if math.copysign(1.0, x) < 0 else mp.mpf("0.0")
    return mp.mpf(x)


def _sgn_f(x: float) -> int:
    return -1 if math.copysign(1.0, x) < 0 else 1


def _zero_mp(sign: int) -> mp.mpf:
    return mp.mpf("-0.0") if sign < 0 else mp.mpf("0.0")


def _to_mpc_exact(z: complex) -> mp.mpc:
    return mp.mpc(_to_mp_scalar(z.real), _to_mp_scalar(z.imag))


def _arg_mp(z0: complex) -> mp.mpf:
    x, y = z0.real, z0.imag
    if math.isnan(x) or math.isnan(y):
        return mp.nan
    sy = _sgn_f(y)
    if math.isinf(x):
        if math.isinf(y):
            return sy * (3 * mp.pi / 4 if x < 0 else mp.pi / 4)
        return sy * mp.pi if x < 0 else _zero_mp(sy)
    if math.isinf(y):
        return sy * mp.pi / 2
    if y == 0.0:
        sx = _sgn_f(x)
        if x < 0.0 or (x == 0.0 and sx < 0):
            return sy * mp.pi
        return _zero_mp(sy)
    return mp.atan2(_to_mp_scalar(y), _to_mp_scalar(x))


def _log_mp(z0: complex) -> mp.mpc:
    x, y = z0.real, z0.imag
    if math.isnan(x) or math.isnan(y) or math.isinf(x) or math.isinf(y):
        return mp.mpc(mp.inf if (math.isinf(x) or math.isinf(y)) else mp.nan, _arg_mp(z0))
    if y == 0.0:
        if x == 0.0:
            return mp.mpc(-mp.inf, _arg_mp(z0))
        return mp.mpc(mp.log(abs(_to_mp_scalar(x))), _arg_mp(z0))
    if x == 0.0:
        return mp.mpc(mp.log(abs(_to_mp_scalar(y))), _sgn_f(y) * mp.pi / 2)
    return mp.log(_to_mpc_exact(z0))


def _sqrt_mp(z0: complex) -> mp.mpc:
    x, y = z0.real, z0.imag
    if y == 0.0 and not math.isnan(x) and not math.isinf(x):
        sy = _sgn_f(y)
        if x == 0.0:
            return mp.mpc(mp.mpf("0.0"), _zero_mp(sy))
        if x > 0.0:
            return mp.mpc(mp.sqrt(_to_mp_scalar(x)), _zero_mp(sy))
        return mp.mpc(mp.mpf("0.0"), sy * mp.sqrt(_to_mp_scalar(-x)))
    return mp.sqrt(_to_mpc_exact(z0))


def _atanh_mp(z0: complex) -> mp.mpc:
    x, y = z0.real, z0.imag
    sx, sy = _sgn_f(x), _sgn_f(y)
    if y == 0.0 and math.isfinite(x):
        ax = abs(x)
        mx = _to_mp_scalar(ax)
        if ax < 1.0:
            re = _zero_mp(sx) if x == 0.0 else (-mp.atanh(mx) if x < 0.0 else mp.atanh(mx))
            return mp.mpc(re, _zero_mp(sy))
        if ax == 1.0:
            return mp.mpc(-mp.inf if x < 0.0 else mp.inf, _zero_mp(sy))
        re = 0.5 * mp.log((mx + 1) / (mx - 1))
        return mp.mpc(-re if x < 0.0 else re, sy * mp.pi / 2)
    if x == 0.0 and math.isfinite(y):
        return mp.mpc(_zero_mp(sx), mp.atan(_to_mp_scalar(y)))
    mx, my = _to_mp_scalar(x), _to_mp_scalar(y)
    ax = abs(mx)
    denom = (1 - ax) ** 2 + my ** 2
    u = 0.25 * mp.log1p(4 * ax / denom)
    v = 0.5 * mp.atan2(2 * my, (1 - ax) * (1 + ax) - my ** 2)
    return mp.mpc(-u if x < 0 else u, v)


def _mp_bit_prec(x: Any) -> int:
    if isinstance(x, mp.mpc):
        b0 = getattr(x._mpc_[0][1], "bit_length", lambda: 0)()
        b1 = getattr(x._mpc_[1][1], "bit_length", lambda: 0)()
        return max(512, b0 + 64, b1 + 64)
    if isinstance(x, mp.mpf):
        return max(512, getattr(x._mpf_[1], "bit_length", lambda: 0)() + 64)
    return 512


def _round_mpf_to_dtype(dtype: str, val: mp.mpf) -> float:
    if dtype not in _DTYPE_PARAMS:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    if mp.isnan(val):
        return math.nan
    if mp.isinf(val):
        return math.inf if val > 0 else -math.inf

    # Extract sign bit (handles -0.0 in mpmath too)
    is_neg = bool(val._mpf_[0]) or (val < 0)
    if val == 0:
        return -0.0 if is_neg else 0.0

    prec_bits, emax, emin = _DTYPE_PARAMS[dtype]
    av = abs(val)
    with mp.workprec(max(mp.mp.prec, _mp_bit_prec(val))):
        m, e = mp.frexp(av)
        e_unbiased = e - 1
        if e_unbiased > emax:
            return -math.inf if is_neg else math.inf
        if e_unbiased < emin - prec_bits:
            return -0.0 if is_neg else 0.0
        shift = max(e_unbiased, emin) - (prec_bits - 1)
        scaled = mp.ldexp(av, -shift)
        floor_int = int(mp.floor(scaled))
        frac = scaled - floor_int
        if frac > mp.mpf("0.5") or (frac == mp.mpf("0.5") and (floor_int & 1) == 1):
            rounded_int = floor_int + 1
        else:
            rounded_int = floor_int
        mag = mp.ldexp(mp.mpf(rounded_int), shift)
        if mag >= mp.ldexp(mp.mpf(1), emax + 1):
            return -math.inf if is_neg else math.inf
        if rounded_int == 0:
            return -0.0 if is_neg else 0.0
        res = float(mag)
        return -res if is_neg else res


def round_to(dtype: str, x: Any) -> complex | float:
    with mp.workprec(max(mp.mp.prec, _mp_bit_prec(x))):
        if isinstance(x, mp.mpc) or isinstance(x, complex):
            re = _round_mpf_to_dtype(dtype, x.real if isinstance(x.real, mp.mpf) else mp.mpf(x.real))
            im = _round_mpf_to_dtype(dtype, x.imag if isinstance(x.imag, mp.mpf) else mp.mpf(x.imag))
            return complex(re, im)
        return _round_mpf_to_dtype(dtype, x if isinstance(x, mp.mpf) else mp.mpf(x))


def reference(func: str, *args: complex | float, bits: int = 400) -> mp.mpc | mp.mpf:
    trig_exp = 0
    if func in ("sin", "cos", "tan", "cis"):
        re0 = float(args[0].real if isinstance(args[0], (complex, mp.mpc)) else args[0])
        if math.isfinite(re0) and re0 != 0.0:
            _, trig_exp = math.frexp(abs(re0))
    elif func == "polar":
        th0 = float(args[1].real if isinstance(args[1], (complex, mp.mpc)) else args[1])
        if math.isfinite(th0) and th0 != 0.0:
            _, trig_exp = math.frexp(abs(th0))
    elif func in ("sinh", "cosh", "tanh") and isinstance(args[0], (complex, mp.mpc)):
        im0 = float(args[0].imag)
        if math.isfinite(im0) and im0 != 0.0:
            _, trig_exp = math.frexp(abs(im0))
    eff_bits = max(bits, trig_exp + 256) if trig_exp > 16 else bits
    with mp.workprec(eff_bits):
        def c(idx: int) -> mp.mpc:
            val = args[idx]
            if isinstance(val, (complex, mp.mpc)):
                return _to_mpc_exact(complex(val.real, val.imag))
            return _to_mpc_exact(complex(float(val), 0.0))

        def z_py(idx: int) -> complex:
            val = args[idx]
            return complex(val.real, val.imag) if isinstance(val, (complex, mp.mpc)) else complex(float(val), 0.0)

        def r(idx: int) -> mp.mpf:
            return _to_mp_scalar(float(args[idx].real if isinstance(args[idx], complex) else args[idx]))

        if func == "real":
            return _to_mp_scalar(complex(args[0]).real)
        if func == "imag":
            return _to_mp_scalar(complex(args[0]).imag)
        if func == "conj":
            z = complex(args[0])
            return mp.mpc(_to_mp_scalar(z.real), _to_mp_scalar(-z.imag))
        if func == "neg":
            z = complex(args[0])
            return mp.mpc(_to_mp_scalar(-z.real), _to_mp_scalar(-z.imag))
        if func == "add":
            return c(0) + c(1)
        if func == "sub":
            return c(0) - c(1)
        if func == "mul":
            return c(0) * c(1)
        if func == "div":
            return c(0) / c(1)
        if func == "fma":
            return c(0) * c(1) + c(2)
        if func == "rcp":
            return mp.mpc(1) / c(0)
        if func == "norm":
            z = c(0)
            return z.real * z.real + z.imag * z.imag
        if func == "abs":
            return abs(c(0))
        if func == "arg":
            return _arg_mp(z_py(0))
        if func == "polar":
            rr = r(0)
            th = r(1)
            return mp.mpc(rr * mp.cos(th), rr * mp.sin(th))
        if func == "proj":
            z0 = z_py(0)
            if math.isinf(z0.real) or math.isinf(z0.imag):
                im_sign = _zero_mp(_sgn_f(z0.imag))
                return mp.mpc(mp.inf, im_sign)
            return mp.mpc(_to_mp_scalar(z0.real), _to_mp_scalar(z0.imag))
        if func == "sgn":
            z = c(0)
            if z == 0:
                return mp.mpc(_to_mp_scalar(z_py(0).real), _to_mp_scalar(z_py(0).imag))
            return z / abs(z)
        if func == "cis":
            th = r(0)
            return mp.mpc(mp.cos(th), mp.sin(th))
        if func == "exp":
            return mp.exp(c(0))
        if func == "expm1":
            z0 = z_py(0)
            mx, my = _to_mp_scalar(z0.real), _to_mp_scalar(z0.imag)
            if abs(z0.real) <= 1.0:
                return mp.mpc(mp.expm1(mx) * mp.cos(my) - 2 * mp.sin(my / 2) ** 2, mp.exp(mx) * mp.sin(my))
            return mp.exp(c(0)) - 1
        if func == "log":
            return _log_mp(z_py(0))
        if func == "log10":
            l = _log_mp(z_py(0))
            return l / mp.log(10)
        if func == "log1p":
            z0 = z_py(0)
            if z0.imag == 0.0 and math.isfinite(z0.real):
                if z0.real == -1.0:
                    return mp.mpc(-mp.inf, mp.mpf("0.0"))
                if z0.real < -1.0:
                    return mp.mpc(mp.log(abs(1 + _to_mp_scalar(z0.real))), _sgn_f(z0.imag) * mp.pi)
                return mp.mpc(mp.log1p(_to_mp_scalar(z0.real)), mp.mpf("0.0"))
            return mp.log1p(c(0))
        if func == "pow":
            z0 = z_py(0)
            w0 = c(1)
            if z0.real == 0.0 and z0.imag == 0.0:
                if w0.real > 0 and w0.imag == 0:
                    return mp.mpc(0, 0)
            return mp.exp(w0 * _log_mp(z0))
        if func == "pow_real":
            z0 = z_py(0)
            w0 = r(1)
            if z0.real == 0.0 and z0.imag == 0.0 and w0 > 0:
                return mp.mpc(0, 0)
            return mp.exp(w0 * _log_mp(z0))
        if func == "sqrt":
            return _sqrt_mp(z_py(0))
        if func == "sin":
            return mp.sin(c(0))
        if func == "cos":
            return mp.cos(c(0))
        if func == "tan":
            return mp.tan(c(0))
        if func == "sinh":
            return mp.sinh(c(0))
        if func == "cosh":
            return mp.cosh(c(0))
        if func == "tanh":
            return mp.tanh(c(0))
        if func == "asin":
            z0 = z_py(0)
            x, y = z0.real, z0.imag
            if y == 0.0 and math.isfinite(x):
                sy = _sgn_f(y)
                if abs(x) <= 1.0:
                    return mp.mpc(mp.asin(_to_mp_scalar(x)), _zero_mp(sy))
                return mp.mpc(math.copysign(1.0, x) * mp.pi / 2, sy * mp.acosh(abs(_to_mp_scalar(x))))
            return mp.asin(c(0))
        if func == "acos":
            z0 = z_py(0)
            x, y = z0.real, z0.imag
            if y == 0.0 and math.isfinite(x):
                sy = _sgn_f(y)
                if abs(x) <= 1.0:
                    return mp.mpc(mp.acos(_to_mp_scalar(x)), _zero_mp(-sy))
                re = mp.mpf("0.0") if x > 1.0 else mp.pi
                return mp.mpc(re, -sy * mp.acosh(abs(_to_mp_scalar(x))))
            return mp.acos(c(0))
        if func == "atan":
            z0 = z_py(0)
            # atan(x + i*y) = -i * atanh(-y + i*x)
            u, v = (_w := _atanh_mp(complex(-z0.imag, z0.real))).real, _w.imag
            return mp.mpc(v, -u)
        if func == "asinh":
            z0 = z_py(0)
            x, y = z0.real, z0.imag
            if x == 0.0 and math.isfinite(y):
                sx = _sgn_f(x)
                if abs(y) <= 1.0:
                    return mp.mpc(_zero_mp(sx), mp.asin(_to_mp_scalar(y)))
                return mp.mpc(sx * mp.acosh(abs(_to_mp_scalar(y))), math.copysign(1.0, y) * mp.pi / 2)
            return mp.asinh(c(0))
        if func == "acosh":
            z0 = z_py(0)
            x, y = z0.real, z0.imag
            if y == 0.0 and math.isfinite(x):
                sy = _sgn_f(y)
                if x >= 1.0:
                    return mp.mpc(mp.acosh(_to_mp_scalar(x)), _zero_mp(sy))
                if x <= -1.0:
                    return mp.mpc(mp.acosh(_to_mp_scalar(-x)), sy * mp.pi)
                return mp.mpc(mp.mpf("0.0"), sy * mp.acos(_to_mp_scalar(x)))
            return mp.acosh(c(0))
        if func == "atanh":
            return _atanh_mp(z_py(0))
        raise ValueError(f"Unsupported function in oracle: {func!r}")
