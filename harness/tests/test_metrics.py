import mpmath as mp

from cplx_harness.metrics import normwise_error_u, pow_conditioned_error_u, ulp_error, unit_roundoff


def test_unit_roundoff() -> None:
    assert unit_roundoff("f16") == 2.0**-11
    assert unit_roundoff("bf16") == 2.0**-8
    assert unit_roundoff("f32") == 2.0**-24
    assert unit_roundoff("f64") == 2.0**-53


def test_normwise_error_u() -> None:
    err = normwise_error_u("f64", complex(1.0 + 2.0**-52, 0.0), mp.mpc(1, 0))
    assert err == 2.0


def test_ulp_error() -> None:
    err = ulp_error("f32", 1.0 + 2.0**-23, mp.mpf(1))
    assert err == 1.0


def test_pow_conditioned_error_u() -> None:
    # Well-conditioned case: error divided by (1 + |w * log z|)
    z = complex(2.0, 0.0)
    w = complex(10.0, 0.0)
    exact = mp.mpc(1024, 0)
    # 1024 * (1 + 2^-51) -> raw 4.0 u, cond = 1 + 10*ln(2) ~= 7.93 -> < 1.0 u conditioned
    ce = pow_conditioned_error_u("f64", complex(1024.0 * (1.0 + 2.0**-51), 0.0), z, w, exact)
    assert 0.4 < ce < 0.6

    # Ill-conditioned overflow phase case: bounds safely at 1.0 unless catastrophic 0 output
    huge_z = complex(1e200, 1e200)
    huge_w = complex(1e100, -1e100)
    assert pow_conditioned_error_u("f64", complex(float("inf"), float("nan")), huge_z, huge_w, mp.mpc(float("inf"), float("inf"))) == 1.0

    # Deep subnormal f64 output keeps finite conditioned ULP error instead of dividing by |y|*u -> 0
    sub_exact = mp.mpc(2.0**-1050, 0.0)
    sub_comp = complex(2.0**-1050 + 2.0**-1074, 0.0)
    assert pow_conditioned_error_u("f64", sub_comp, complex(2.0, 0.0), complex(-1050.0, 0.0), sub_exact) < 0.01
