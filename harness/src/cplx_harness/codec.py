from __future__ import annotations

import numpy as np

DTYPES: tuple[str, ...] = ("f16", "bf16", "f32", "f64")

_STORAGE_DTYPES: dict[str, np.dtype] = {
    "f16": np.dtype(np.uint16),
    "bf16": np.dtype(np.uint16),
    "f32": np.dtype(np.uint32),
    "f64": np.dtype(np.uint64),
}


def storage_dtype(dtype: str) -> np.dtype:
    if dtype not in _STORAGE_DTYPES:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    return _STORAGE_DTYPES[dtype]


def _encode_f64_to_16(x: np.ndarray, *, mant_bits: int, exp_bias: int, max_exp: int) -> np.ndarray:
    """Vectorized IEEE-754 binary64 -> binary16/bfloat16 round-to-nearest-even (single rounding)."""
    arr = np.asarray(x, dtype=np.float64)
    shape = arr.shape
    u = arr.ravel().view(np.uint64)
    out = np.zeros(u.shape, dtype=np.uint16)

    sign = ((u >> np.uint64(63)) << np.uint64(15)).astype(np.uint16)
    abs_u = u & np.uint64(0x7FFFFFFFFFFFFFFF)
    exp64 = (abs_u >> np.uint64(52)).astype(np.int64)
    mant64 = abs_u & np.uint64(0x000FFFFFFFFFFFFF)

    inf_bits = np.uint16(((exp_bias + max_exp + 1) << mant_bits))
    qnan_bit = np.uint16(1 << (mant_bits - 1))
    mant_mask = np.uint16((1 << mant_bits) - 1)
    shift_normal = 52 - mant_bits

    is_zero_or_sub64 = exp64 == 0
    is_inf_nan = exp64 == 0x7FF
    is_inf = is_inf_nan & (mant64 == 0)
    is_nan = is_inf_nan & (mant64 != 0)

    out[is_zero_or_sub64] = sign[is_zero_or_sub64]
    out[is_inf] = sign[is_inf] | inf_bits
    if np.any(is_nan):
        payload = (mant64[is_nan] >> np.uint64(shift_normal)).astype(np.uint16) & mant_mask
        out[is_nan] = sign[is_nan] | inf_bits | qnan_bit | payload

    finite_mask = (~is_zero_or_sub64) & (~is_inf_nan)
    if np.any(finite_mask):
        idx = np.flatnonzero(finite_mask)
        e = exp64[idx] - 1023
        sig = mant64[idx] | np.uint64(0x0010000000000000)
        s = sign[idx]
        res = np.zeros(idx.shape, dtype=np.uint16)

        over = e > max_exp
        res[over] = s[over] | inf_bits

        min_norm = 1 - exp_bias
        norm = (~over) & (e >= min_norm)
        if np.any(norm):
            e_n = e[norm]
            sig_n = sig[norm]
            base = (((e_n + exp_bias).astype(np.uint64) << np.uint64(mant_bits)) | (
                (sig_n >> np.uint64(shift_normal)) & np.uint64(mant_mask)
            )).astype(np.uint16)
            rem_mask = np.uint64((1 << shift_normal) - 1)
            half = np.uint64(1 << (shift_normal - 1))
            rem = sig_n & rem_mask
            lsb = base & np.uint16(1)
            inc = ((rem > half) | ((rem == half) & (lsb == 1))).astype(np.uint16)
            res[norm] = s[norm] | (base + inc)

        min_sub = min_norm - mant_bits - 1
        sub = (~over) & (e < min_norm) & (e >= min_sub)
        if np.any(sub):
            e_s = e[sub]
            sig_s = sig[sub]
            rshift = (shift_normal + (min_norm - e_s)).astype(np.uint64)
            base_s = (sig_s >> rshift).astype(np.uint16)
            rem_mask_s = (np.uint64(1) << rshift) - np.uint64(1)
            half_s = np.uint64(1) << (rshift - np.uint64(1))
            rem_s = sig_s & rem_mask_s
            lsb_s = base_s & np.uint16(1)
            inc_s = ((rem_s > half_s) | ((rem_s == half_s) & (lsb_s == 1))).astype(np.uint16)
            res[sub] = s[sub] | (base_s + inc_s)

        under = (~over) & (e < min_sub)
        res[under] = s[under]
        out[idx] = res

    return out.reshape(shape)


def encode_real(dtype: str, x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if dtype == "f64":
        return np.ascontiguousarray(arr).view(np.uint64).copy()
    if dtype == "f32":
        return np.ascontiguousarray(arr.astype(np.float32)).view(np.uint32).copy()
    if dtype == "f16":
        return _encode_f64_to_16(arr, mant_bits=10, exp_bias=15, max_exp=15)
    if dtype == "bf16":
        return _encode_f64_to_16(arr, mant_bits=7, exp_bias=127, max_exp=127)
    raise ValueError(f"Unsupported dtype: {dtype!r}")


def decode_real(dtype: str, bits: np.ndarray) -> np.ndarray:
    if dtype == "f64":
        arr = np.ascontiguousarray(bits, dtype=np.uint64)
        return arr.view(np.float64).copy()
    if dtype == "f32":
        arr = np.ascontiguousarray(bits, dtype=np.uint32)
        return arr.view(np.float32).astype(np.float64)
    if dtype == "f16":
        arr = np.ascontiguousarray(bits, dtype=np.uint16)
        return arr.view(np.float16).astype(np.float64)
    if dtype == "bf16":
        arr = np.ascontiguousarray(bits, dtype=np.uint16)
        return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
    raise ValueError(f"Unsupported dtype: {dtype!r}")


def encode(dtype: str, z: np.ndarray) -> np.ndarray:
    arr = np.asarray(z, dtype=np.complex128)
    re_bits = encode_real(dtype, arr.real)
    im_bits = encode_real(dtype, arr.imag)
    return np.stack([re_bits, im_bits], axis=-1)


def decode(dtype: str, bits: np.ndarray) -> np.ndarray:
    arr = np.asarray(bits)
    if arr.ndim < 1 or arr.shape[-1] != 2:
        raise ValueError(f"Expected bit array ending in shape (..., 2), got {arr.shape}")
    out = np.empty(arr.shape[:-1], dtype=np.complex128)
    out.real = decode_real(dtype, arr[..., 0])
    out.imag = decode_real(dtype, arr[..., 1])
    return out
