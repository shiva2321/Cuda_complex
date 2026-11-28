from __future__ import annotations

import hashlib
import numpy as np

from cplx_harness.codec import decode, decode_real, encode, encode_real

REGIONS: dict[str, str] = {
    "bits_uniform": "Uniform random finite bit patterns across all normal and subnormal exponents",
    "unit_box": "Uniform samples in [-1, 1] x [-1, 1] including axes and zero",
    "subnormal": "Subnormal magnitudes strictly below min_normal",
    "near_underflow": "Magnitudes near the normal/subnormal boundary [min_normal, 16*min_normal]",
    "near_overflow": "Magnitudes near max_finite [max_finite/16, max_finite]",
    "real_axis": "Finite real part with signed zero imaginary part (+0 / -0)",
    "imag_axis": "Signed zero real part (+0 / -0) with finite imaginary part",
    "cut_neg_real": "Negative real axis (re < 0, im = +-0)",
    "cut_imag_axis": "Branch cut on imaginary axis (re = +-0, |im| > 1)",
    "near_unit_circle": "Points on and within 16 ULP of the unit circle |z| = 1",
    "exp_overflow_band": "Critical exp/trig scaling band where exp(x) overflows max_finite while scaled exp(x)*cos/sin(y) remains representable ([10.5,18] f16, [88,103.5] f32/bf16, [709,745] f64)",
}

_FORMAT_SPEC: dict[str, tuple[int, int, int, int]] = {
    # (total_bits, exp_bits, mant_bits, exp_bias)
    "f16": (16, 5, 10, 15),
    "bf16": (16, 8, 7, 127),
    "f32": (32, 8, 23, 127),
    "f64": (64, 11, 52, 1023),
}


def _rng_for(region: str, dtype: str, seed: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{region}:{dtype}:{seed}".encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed_int)


def _sample_finite_bits(rng: np.random.Generator, dtype: str, count: int) -> np.ndarray:
    total_bits, exp_bits, mant_bits, _ = _FORMAT_SPEC[dtype]
    max_finite_exp = (1 << exp_bits) - 2
    sign = rng.integers(0, 2, size=count, dtype=np.uint64)
    exp = rng.integers(0, max_finite_exp + 1, size=count, dtype=np.uint64)
    mant = rng.integers(0, 1 << mant_bits, size=count, dtype=np.uint64) if mant_bits < 32 else (
        (rng.integers(0, 1 << 26, size=count, dtype=np.uint64) << np.uint64(26))
        | rng.integers(0, 1 << 26, size=count, dtype=np.uint64)
    )
    bits = (sign << np.uint64(total_bits - 1)) | (exp << np.uint64(mant_bits)) | mant
    st = {16: np.uint16, 32: np.uint32, 64: np.uint64}[total_bits]
    return bits.astype(st)


def _sample_subnormal_bits(rng: np.random.Generator, dtype: str, count: int) -> np.ndarray:
    total_bits, _, mant_bits, _ = _FORMAT_SPEC[dtype]
    sign = rng.integers(0, 2, size=count, dtype=np.uint64)
    if mant_bits < 32:
        mant = rng.integers(1, 1 << mant_bits, size=count, dtype=np.uint64)
    else:
        mant = ((rng.integers(0, 1 << 26, size=count, dtype=np.uint64) << np.uint64(26))
                | rng.integers(1, 1 << 26, size=count, dtype=np.uint64))
    bits = (sign << np.uint64(total_bits - 1)) | mant
    st = {16: np.uint16, 32: np.uint32, 64: np.uint64}[total_bits]
    return bits.astype(st)


def _sample_exp_range_bits(
    rng: np.random.Generator, dtype: str, count: int, exp_lo: int, exp_hi: int
) -> np.ndarray:
    total_bits, _, mant_bits, _ = _FORMAT_SPEC[dtype]
    sign = rng.integers(0, 2, size=count, dtype=np.uint64)
    exp = rng.integers(exp_lo, exp_hi + 1, size=count, dtype=np.uint64)
    if mant_bits < 32:
        mant = rng.integers(0, 1 << mant_bits, size=count, dtype=np.uint64)
    else:
        mant = ((rng.integers(0, 1 << 26, size=count, dtype=np.uint64) << np.uint64(26))
                | rng.integers(0, 1 << 26, size=count, dtype=np.uint64))
    bits = (sign << np.uint64(total_bits - 1)) | (exp << np.uint64(mant_bits)) | mant
    st = {16: np.uint16, 32: np.uint32, 64: np.uint64}[total_bits]
    return bits.astype(st)


def _signed_zeros(rng: np.random.Generator, n: int) -> np.ndarray:
    neg = rng.integers(0, 2, size=n, dtype=np.uint8).astype(bool)
    return np.where(neg, -0.0, 0.0)


def _pack_complex(dtype: str, re: np.ndarray, im: np.ndarray) -> np.ndarray:
    z = np.empty(len(re), dtype=np.complex128)
    z.real = re
    z.imag = im
    return decode(dtype, encode(dtype, z))


def sample(region: str, dtype: str, n: int, seed: int) -> np.ndarray:
    if region not in REGIONS:
        raise ValueError(f"Unknown region: {region!r}")
    if dtype not in _FORMAT_SPEC:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if n == 0:
        return np.empty(0, dtype=np.complex128)

    rng = _rng_for(region, dtype, seed)
    total_bits, exp_bits, mant_bits, exp_bias = _FORMAT_SPEC[dtype]
    max_finite_exp = (1 << exp_bits) - 2

    if region == "bits_uniform":
        raw = _sample_finite_bits(rng, dtype, 2 * n).reshape(n, 2)
        return decode(dtype, raw)

    if region == "unit_box":
        re = rng.uniform(-1.0, 1.0, size=n)
        im = rng.uniform(-1.0, 1.0, size=n)
        return _pack_complex(dtype, re, im)

    if region == "subnormal":
        raw = _sample_subnormal_bits(rng, dtype, 2 * n).reshape(n, 2)
        return decode(dtype, raw)

    if region == "near_underflow":
        # Exponents 1..4 correspond to [min_normal, 16 * min_normal)
        raw = _sample_exp_range_bits(rng, dtype, 2 * n, 1, min(4, max_finite_exp)).reshape(n, 2)
        return decode(dtype, raw)

    if region == "near_overflow":
        # Exponents [max_finite_exp - 3, max_finite_exp] span [max_finite/16, max_finite]
        # Ensure at least one component per complex number lies in the near-overflow band.
        lo_exp = max(1, max_finite_exp - 3)
        hi_bits = _sample_exp_range_bits(rng, dtype, n, lo_exp, max_finite_exp)
        other_bits = _sample_exp_range_bits(rng, dtype, n, max(1, lo_exp - 4), max_finite_exp)
        swap = rng.integers(0, 2, size=n, dtype=bool)
        re_bits = np.where(swap, other_bits, hi_bits)
        im_bits = np.where(swap, hi_bits, other_bits)
        return decode(dtype, np.stack([re_bits, im_bits], axis=-1))

    if region == "real_axis":
        re = decode_real(dtype, _sample_finite_bits(rng, dtype, n))
        im = _signed_zeros(rng, n)
        return _pack_complex(dtype, re, im)

    if region == "imag_axis":
        re = _signed_zeros(rng, n)
        im = decode_real(dtype, _sample_finite_bits(rng, dtype, n))
        return _pack_complex(dtype, re, im)

    if region == "cut_neg_real":
        # Biased positive exponents from [1, max_finite_exp] negated -> strictly < 0
        raw = _sample_exp_range_bits(rng, dtype, n, 1, max_finite_exp)
        re = -np.abs(decode_real(dtype, raw))
        im = _signed_zeros(rng, n)
        return _pack_complex(dtype, re, im)

    if region == "cut_imag_axis":
        # |im| > 1 -> exponent >= exp_bias (with mantissa > 0 when exp == exp_bias)
        re = _signed_zeros(rng, n)
        raw = _sample_exp_range_bits(rng, dtype, n, exp_bias, max_finite_exp)
        im = decode_real(dtype, raw)
        eq_one = np.abs(im) == 1.0
        if np.any(eq_one):
            im[eq_one] = np.copysign(1.5, im[eq_one])
        return _pack_complex(dtype, re, im)

    if region == "near_unit_circle":
        theta = rng.uniform(-np.pi, np.pi, size=n)
        u = 2.0 ** (-(mant_bits + 1))
        radius = 1.0 + rng.integers(-16, 17, size=n) * u
        re = radius * np.cos(theta)
        im = radius * np.sin(theta)
        return _pack_complex(dtype, re, im)

    if region == "exp_overflow_band":
        band_bounds = {
            "f16": (10.5, 18.0),
            "bf16": (88.0, 103.5),
            "f32": (88.0, 103.5),
            "f64": (709.0, 745.0),
        }
        lo, hi = band_bounds[dtype]
        mag = rng.uniform(lo, hi, size=n)
        sgn_im = np.where(rng.integers(0, 2, size=n, dtype=bool), 1.0, -1.0)
        # Half near multiples of pi/2 (so cos/sin is tiny -> finite product), half uniform in [-10, 10]
        k_half = rng.integers(-6, 7, size=n)
        near_zero_trig = k_half * (0.5 * np.pi) + rng.uniform(-1e-3, 1e-3, size=n)
        unif_angle = rng.uniform(-10.0, 10.0, size=n)
        other = np.where(rng.integers(0, 2, size=n, dtype=bool), near_zero_trig, unif_angle)
        swap = rng.integers(0, 2, size=n, dtype=bool)
        # Real band strictly positive (+lo..+hi) so exp(x) tests overflow scaling, not subnormal underflow;
        # imaginary band signed (+-lo..+-hi) so sin/cos test both half-planes.
        re = np.where(swap, other, mag)
        im = np.where(swap, mag * sgn_im, other)
        return _pack_complex(dtype, re, im)

    raise AssertionError(f"Unhandled region: {region}")
