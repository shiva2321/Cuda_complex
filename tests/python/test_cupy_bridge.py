"""Smoke test verifying Limited-ABI _cplx_dlpack works directly on Python 3.14 + CuPy."""

from __future__ import annotations

import sys
from pathlib import Path

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from cplx_torch._loader import load_native  # noqa: E402


def test_cupy_modrelu_dlpack_parity() -> None:
    mod = load_native()
    rng = np.random.default_rng(7)
    hx = rng.standard_normal(1024, dtype=np.float32) + 1j * rng.standard_normal(1024, dtype=np.float32)
    x = cp.asarray(hx.astype(np.complex64))
    b = cp.asarray(np.array([-0.2], dtype=np.float32))
    out = cp.empty_like(x)
    stream_ptr = int(cp.cuda.get_current_stream().ptr)
    mod.modrelu_fwd(x.__dlpack__(), b.__dlpack__(), out.__dlpack__(), 1e-6, stream_ptr)
    r = cp.abs(x)
    ref = cp.maximum(r + b, 0.0) / (r + 1e-6) * x
    assert float(cp.abs(out - ref).max()) < 1e-6
