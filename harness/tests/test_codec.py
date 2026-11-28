import numpy as np
import pytest

from cplx_harness.codec import DTYPES, decode, decode_real, encode, encode_real


def _assert_complex_bits_match(got: np.ndarray, expected: np.ndarray) -> None:
    assert got.shape == expected.shape
    for g, e in zip(got.ravel(), expected.ravel()):
        for part_g, part_e in ((g.real, e.real), (g.imag, e.imag)):
            if np.isnan(part_e):
                assert np.isnan(part_g)
            else:
                assert part_g == part_e
                assert np.signbit(part_g) == np.signbit(part_e)


@pytest.mark.parametrize("dtype", DTYPES)
def test_codec_roundtrip_specials(dtype: str) -> None:
    z = np.array(
        [
            complex(-0.0, 0.0),
            complex(np.inf, -np.inf),
            complex(np.nan, 1.0),
            complex(1.0, -2.0),
        ],
        dtype=np.complex128,
    )
    bits = encode(dtype, z)
    assert bits.shape == (len(z), 2)
    out = decode(dtype, bits)
    assert out.dtype == np.complex128
    _assert_complex_bits_match(out, z)


def test_codec_f16_one_third() -> None:
    z = np.array([1.0 / 3.0 + 0.0j], dtype=np.complex128)
    out = decode("f16", encode("f16", z))
    assert out[0] == complex(0.333251953125, 0.0)


def test_codec_bf16_one_third_and_no_double_rounding() -> None:
    # 1/3 in bf16: 0.333984375 (0x3eab)
    b = encode_real("bf16", np.array([1.0 / 3.0], dtype=np.float64))
    assert int(b[0]) == 0x3EAB
    assert decode_real("bf16", b)[0] == 0.333984375

    # Double-rounding check for f16: 1.0 + 2^-11 + 2^-52 -> must round up to 0x3c01
    v_f16 = np.array([1.0 + 2.0**-11 + 2.0**-52], dtype=np.float64)
    assert int(encode_real("f16", v_f16)[0]) == 0x3C01

    # Double-rounding check for bf16: 1.0 + 2^-8 + 2^-52 -> must round up to 0x3f81
    v_bf16 = np.array([1.0 + 2.0**-8 + 2.0**-52], dtype=np.float64)
    assert int(encode_real("bf16", v_bf16)[0]) == 0x3F81


@pytest.mark.parametrize("dtype", DTYPES)
def test_codec_real_roundtrip(dtype: str) -> None:
    x = np.array([-0.0, 0.0, 1.5, -2.25, np.inf, -np.inf, np.nan], dtype=np.float64)
    bits = encode_real(dtype, x)
    assert bits.shape == (len(x),)
    out = decode_real(dtype, bits)
    for g, e in zip(out, x):
        if np.isnan(e):
            assert np.isnan(g)
        else:
            assert g == e
            assert np.signbit(g) == np.signbit(e)
