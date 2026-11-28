import numpy as np
import pytest

from cplx_harness.codec import DTYPES, decode, encode
from cplx_harness.runtime import NvrtcCompileError, UnsupportedImpl, build


@pytest.mark.parametrize("dtype", DTYPES)
def test_runtime_conj_all_dtypes(dtype: str) -> None:
    fn = build("cplx", "conj", dtype)
    z = np.array([1.0 + 2.0j, -3.5 + 0.0j, -3.5 - 0.0j], dtype=np.complex128)
    out = decode(dtype, fn(encode(dtype, z)))
    assert out[0] == 1.0 - 2.0j
    assert out[1].real == -3.5 and out[1].imag == 0.0 and np.signbit(out[1].imag)
    assert out[2].real == -3.5 and out[2].imag == 0.0 and not np.signbit(out[2].imag)


def test_runtime_cpp17_compile_error() -> None:
    with pytest.raises(NvrtcCompileError) as exc_info:
        build("cplx", "conj", "f32", flags=("-std=c++17",))
    assert "requires C++20" in exc_info.value.log or "requires C++20" in str(exc_info.value)


def test_runtime_unsupported_impl() -> None:
    with pytest.raises(UnsupportedImpl):
        build("nonexistent_impl", "conj", "f32")
