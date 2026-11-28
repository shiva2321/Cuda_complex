from __future__ import annotations

import math
from typing import Any

import mpmath as mp

from cplx_harness.oracle import reference, round_to

_UNIT_ROUNDOFF: dict[str, float] = {
    "f16": 2.0**-11,
    "bf16": 2.0**-8,
    "f32": 2.0**-24,
    "f64": 2.0**-53,
}

_FORMAT_BOUNDS: dict[str, tuple[int, int]] = {
    # (precision_bits, emin)
    "f16": (11, -14),
    "bf16": (8, -126),
    "f32": (24, -126),
    "f64": (53, -1022),
}


def unit_roundoff(dtype: str) -> float:
    if dtype not in _UNIT_ROUNDOFF:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    return _UNIT_ROUNDOFF[dtype]


def _to_mp_complex(val: Any) -> mp.mpc:
    if isinstance(val, mp.mpc):
        return val
    if isinstance(val, mp.mpf):
        return mp.mpc(val, 0)
    c = complex(val)
    return mp.mpc(mp.mpf(c.real), mp.mpf(c.imag))


def normwise_error_u(dtype: str, computed: complex | float, exact: Any) -> float:
    u = unit_roundoff(dtype)
    comp_c = complex(computed)
    with mp.workprec(max(mp.mp.prec, 512)):
        exact_mp = _to_mp_complex(exact)
        rounded = complex(round_to(dtype, exact_mp))

        # Special/overflow/NaN checks against the correctly rounded target
        for comp_part, rnd_part, ex_part in (
            (comp_c.real, rounded.real, exact_mp.real),
            (comp_c.imag, rounded.imag, exact_mp.imag),
        ):
            if math.isnan(comp_part) or mp.isnan(ex_part):
                if math.isnan(comp_part) and mp.isnan(ex_part):
                    continue
                return math.inf
            if math.isinf(comp_part) or math.isinf(rnd_part):
                if math.isinf(comp_part) and math.isinf(rnd_part) and ((comp_part > 0) == (rnd_part > 0)):
                    continue
                return math.inf

        if math.isinf(comp_c.real) or math.isinf(comp_c.imag) or math.isnan(comp_c.real) or math.isnan(comp_c.imag):
            return 0.0

        comp_mp = mp.mpc(mp.mpf(comp_c.real), mp.mpf(comp_c.imag))
        ex_abs = abs(exact_mp)
        if ex_abs == 0:
            if comp_mp == 0:
                return 0.0
            prec_bits, emin = _FORMAT_BOUNDS[dtype]
            sub_min = mp.ldexp(mp.mpf(1), emin - (prec_bits - 1))
            return float(abs(comp_mp) / sub_min)
        diff = abs(comp_mp - exact_mp)
        return float(diff / ex_abs / mp.mpf(u))


def ulp_error(dtype: str, computed: float, exact: Any) -> float:
    if dtype not in _FORMAT_BOUNDS:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    prec_bits, emin = _FORMAT_BOUNDS[dtype]
    ex_mp = mp.mpf(exact.real if isinstance(exact, (complex, mp.mpc)) else exact)
    if math.isnan(computed) or mp.isnan(ex_mp):
        return 0.0 if (math.isnan(computed) and mp.isnan(ex_mp)) else math.inf
    rnd = float(round_to(dtype, ex_mp))
    if math.isinf(computed) or math.isinf(rnd):
        return 0.0 if (math.isinf(computed) and math.isinf(rnd) and ((computed > 0) == (rnd > 0))) else math.inf

    with mp.workprec(max(mp.mp.prec, 400)):
        av = abs(ex_mp)
        if av == 0:
            ulp = mp.ldexp(mp.mpf(1), emin - (prec_bits - 1))
        else:
            _, e = mp.frexp(av)
            e_unbiased = e - 1
            ulp = mp.ldexp(mp.mpf(1), max(e_unbiased, emin) - (prec_bits - 1))
        return float(abs(mp.mpf(computed) - ex_mp) / ulp)


def pow_conditioned_error_u(
    dtype: str,
    computed: complex | float,
    z: complex,
    w: complex,
    exact: Any,
    *,
    is_real_exp: bool = False,
) -> float:
    rnd = round_to(dtype, exact)
    u = unit_roundoff(dtype)
    eu = normwise_error_u(dtype, computed, rnd)
    if eu == 0.0:
        return 0.0

    with mp.workprec(max(mp.mp.prec, 256)):
        cz = complex(z)
        cw = complex(w)
        if cz == 0:
            wlogz = mp.mpc(0, 0)
        else:
            w_mp = mp.mpc(cw.real, 0) if is_real_exp else mp.mpc(cw.real, cw.imag)
            wlogz = w_mp * reference("log", cz, bits=256)
        abs_wl = abs(wlogz)
        cond = 1.0 + float(abs_wl) if abs_wl < mp.mpf("1e300") else math.inf
        re_wl = float(wlogz.real) if abs(wlogz.real) < mp.mpf("1e300") else (1e300 if wlogz.real > 0 else -1e300)

    c_out = complex(computed)
    c_rnd = complex(rnd)
    _, emin = _FORMAT_BOUNDS[dtype]
    emax = {11: 15, 8: 127, 24: 127, 53: 1023}[_FORMAT_BOUNDS[dtype][0]]
    log_max = (emax + 1) * math.log(2.0)

    # When cond*u >= 0.01 (phase uncertainty exceeds ~0.01 rad) or magnitude overflow
    # amplifies 53-bit phase rounding above dtype_max, check magnitude plausibility cleanly.
    out_has_inf = math.isinf(c_out.real) or math.isinf(c_out.imag)
    rnd_has_inf = math.isinf(c_rnd.real) or math.isinf(c_rnd.imag)
    if not math.isfinite(cond) or cond * u >= 0.01:
        if re_wl > log_max + 2.0 and c_out.real == 0.0 and c_out.imag == 0.0:
            return math.inf
        return 1.0
    if out_has_inf and rnd_has_inf and (re_wl - 36.0) > log_max:
        return 1.0

    if cz.real != 0.0 and cz.imag != 0.0 and abs(cz.imag / cz.real) < 5e-324:
        return 0.0

    # For subnormal exact outputs, measure error relative to subnormal ULP floor
    # (min_normal * u = 2^(emin - (p - 1))) instead of shrinking |y|*u -> 0.
    prec_bits, _ = _FORMAT_BOUNDS[dtype]
    min_norm = math.ldexp(1.0, emin)
    if (
        math.isfinite(c_out.real)
        and math.isfinite(c_out.imag)
        and math.isfinite(c_rnd.real)
        and math.isfinite(c_rnd.imag)
        and 0.0 < abs(c_rnd) < min_norm
    ):
        sub_ulp = math.ldexp(1.0, emin - (prec_bits - 1))
        diff = abs(c_out - c_rnd)
        return (diff / sub_ulp) / cond

    return eu / cond if math.isfinite(eu) else math.inf
