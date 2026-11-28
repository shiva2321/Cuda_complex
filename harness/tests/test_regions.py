import numpy as np
import pytest

from cplx_harness.codec import DTYPES, decode, encode
from cplx_harness.regions import REGIONS, sample


def test_regions_determinism_and_representability() -> None:
    for region in REGIONS:
        a1 = sample(region, "f32", 200, seed=42)
        a2 = sample(region, "f32", 200, seed=42)
        b = sample(region, "f32", 200, seed=43)
        assert a1.shape == (200,)
        assert a1.dtype == np.complex128
        np.testing.assert_array_equal(encode("f32", a1), encode("f32", a2))
        assert not np.array_equal(encode("f32", a1), encode("f32", b))


@pytest.mark.parametrize("dtype", DTYPES)
def test_regions_all_exact_in_dtype(dtype: str) -> None:
    for region in REGIONS:
        z = sample(region, dtype, 100, seed=7)
        rt = decode(dtype, encode(dtype, z))
        for g, e in zip(rt, z):
            for pg, pe in ((g.real, e.real), (g.imag, e.imag)):
                if np.isnan(pe):
                    assert np.isnan(pg)
                else:
                    assert pg == pe
                    assert np.signbit(pg) == np.signbit(pe)


def test_bits_uniform_f32_exponent_coverage() -> None:
    z = sample("bits_uniform", "f32", 100000, seed=1)
    bits = encode("f32", z).ravel()
    exps = (bits >> np.uint32(23)) & np.uint32(0xFF)
    normal_exps = np.unique(exps[(exps >= 1) & (exps <= 254)])
    assert len(normal_exps) >= int(0.90 * 254)


def test_subnormal_f16() -> None:
    z = sample("subnormal", "f16", 500, seed=3)
    assert np.all(np.abs(z.real) < 2.0**-14)
    assert np.all(np.abs(z.imag) < 2.0**-14)


def test_near_overflow_f32() -> None:
    z = sample("near_overflow", "f32", 500, seed=5)
    assert np.all(np.maximum(np.abs(z.real), np.abs(z.imag)) > 1e37)


def test_cut_neg_real() -> None:
    z = sample("cut_neg_real", "f32", 500, seed=9)
    assert np.all(z.real < 0.0)
    assert np.all(z.imag == 0.0)
    signs = np.signbit(z.imag)
    assert np.any(signs) and np.any(~signs)


def test_cut_imag_axis() -> None:
    z = sample("cut_imag_axis", "f32", 500, seed=11)
    assert np.all(z.real == 0.0)
    assert np.all(np.abs(z.imag) > 1.0)
    signs = np.signbit(z.real)
    assert np.any(signs) and np.any(~signs)


def test_exp_overflow_band_f32_and_f64() -> None:
    z32 = sample("exp_overflow_band", "f32", 500, seed=13)
    m32 = np.maximum(np.abs(z32.real), np.abs(z32.imag))
    assert np.all((m32 >= 87.9) & (m32 <= 103.6))
    z64 = sample("exp_overflow_band", "f64", 500, seed=13)
    m64 = np.maximum(np.abs(z64.real), np.abs(z64.imag))
    assert np.all((m64 >= 708.9) & (m64 <= 745.1))
