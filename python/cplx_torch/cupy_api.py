"""First-class zero-copy CuPy wrapper around ``cplx_ops`` via ``_cplx_dlpack``.

Allows scientific Python users working with CuPy GPU arrays (without PyTorch tensors)
to call ``cplx_ops`` CUDA kernels directly with zero host/device copies.
"""

from __future__ import annotations

from typing import Any

from ._loader import load_native


def _require_cupy() -> Any:
    try:
        import cupy as cp  # type: ignore
    except ImportError as exc:
        raise ImportError("cplx_torch.cupy_api requires CuPy (e.g. cupy-cuda13x or cupy-cuda12x)") from exc
    return cp


def _cp_cap(arr: Any) -> Any:
    return arr.__dlpack__()


def _cp_stream_ptr(cp: Any) -> int:
    return int(cp.cuda.get_current_stream().ptr)


def modrelu(z: Any, bias: Any, eps: float = 1e-6) -> Any:
    cp = _require_cupy()
    zc = cp.ascontiguousarray(z)
    bc = cp.ascontiguousarray(bias, dtype=cp.float32)
    out = cp.empty_like(zc)
    load_native().modrelu_fwd(_cp_cap(zc), _cp_cap(bc), _cp_cap(out), float(eps), _cp_stream_ptr(cp))
    return out


def cardioid(z: Any, eps: float = 1e-12) -> Any:
    cp = _require_cupy()
    zc = cp.ascontiguousarray(z)
    out = cp.empty_like(zc)
    load_native().cardioid_fwd(_cp_cap(zc), _cp_cap(out), float(eps), _cp_stream_ptr(cp))
    return out


def zrelu(z: Any) -> Any:
    cp = _require_cupy()
    zc = cp.ascontiguousarray(z)
    out = cp.empty_like(zc)
    load_native().zrelu_fwd(_cp_cap(zc), _cp_cap(out), _cp_stream_ptr(cp))
    return out


def cis(angles: Any, cycles: bool = False, fast: bool = False) -> Any:
    cp = _require_cupy()
    ac = cp.ascontiguousarray(angles)
    out_dtype = cp.complex128 if ac.dtype == cp.float64 else cp.complex64
    out = cp.empty(ac.shape, dtype=out_dtype)
    load_native().cis(_cp_cap(ac), _cp_cap(out), 1 if cycles else 0, 1 if fast else 0, _cp_stream_ptr(cp))
    return out


def angular_spectrum(field_k: Any, kx: Any, ky: Any, k_wavenumber: float, z_dist: float, conj: bool = False, fast: bool = False) -> Any:
    cp = _require_cupy()
    fc = cp.ascontiguousarray(field_k)
    kxc = cp.ascontiguousarray(kx, dtype=cp.float32)
    kyc = cp.ascontiguousarray(ky, dtype=cp.float32)
    out = cp.empty_like(fc)
    load_native().angular_spectrum_fwd(
        _cp_cap(fc), _cp_cap(kxc), _cp_cap(kyc), _cp_cap(out),
        float(k_wavenumber), float(z_dist), 1 if conj else 0, 1 if fast else 0, _cp_stream_ptr(cp),
    )
    return out


def fhrr_bundle(stack: Any, eps: float = 1e-8) -> Any:
    cp = _require_cupy()
    sc = cp.ascontiguousarray(stack)
    out = cp.empty((*sc.shape[:-2], sc.shape[-1]), dtype=sc.dtype)
    load_native().fhrr_bundle_norm(_cp_cap(sc), _cp_cap(out), float(eps), _cp_stream_ptr(cp))
    return out


def fhrr_multibind(stack: Any) -> Any:
    cp = _require_cupy()
    sc = cp.ascontiguousarray(stack)
    out = cp.empty((*sc.shape[:-2], sc.shape[-1]), dtype=sc.dtype)
    load_native().fhrr_multibind(_cp_cap(sc), _cp_cap(out), _cp_stream_ptr(cp))
    return out


def poincare_dist_matrix(u: Any, v: Any, curvature: float = 1.0) -> Any:
    cp = _require_cupy()
    uc = cp.ascontiguousarray(u)
    vc = cp.ascontiguousarray(v)
    out = cp.empty((uc.shape[0], vc.shape[0]), dtype=cp.float32)
    load_native().poincare_dist_matrix(_cp_cap(uc), _cp_cap(vc), _cp_cap(out), float(curvature), _cp_stream_ptr(cp))
    return out


def hermitian_eigh(A: Any, max_sweeps: int = 15) -> tuple[Any, Any]:
    cp = _require_cupy()
    Ac = cp.ascontiguousarray(A)
    orig = Ac.shape
    N = orig[-1]
    A3 = Ac.reshape(-1, N, N)
    rdtype = cp.float64 if Ac.dtype == cp.complex128 else cp.float32
    evals = cp.empty((A3.shape[0], N), dtype=rdtype)
    evecs = cp.empty_like(A3)
    load_native().hermitian_eigh(_cp_cap(A3), _cp_cap(evals), _cp_cap(evecs), int(max_sweeps), _cp_stream_ptr(cp))
    return evals.reshape(*orig[:-1]), evecs.reshape(*orig)


def spectral_filter_1d(x: Any, h_ft: Any) -> Any:
    cp = _require_cupy()
    xc = cp.ascontiguousarray(x)
    hc = cp.ascontiguousarray(h_ft, dtype=xc.dtype)
    out = cp.empty_like(xc)
    load_native().spectral_filter_1d_fused(_cp_cap(xc), _cp_cap(hc), _cp_cap(out), _cp_stream_ptr(cp))
    return out


def polar_quantize(z: Any, group_size: int = 64, mode: str = "polar8") -> tuple[Any, Any]:
    cp = _require_cupy()
    mode_id = {"polar8": 0, "polar16": 1, "phase8": 2}[mode]
    zc = cp.ascontiguousarray(z)
    scales_shape = (*zc.shape[:-1], zc.shape[-1] // group_size)
    codes_shape = (*zc.shape, 2) if mode_id == 1 else tuple(zc.shape)
    codes = cp.empty(codes_shape, dtype=cp.uint8)
    scales = cp.empty(scales_shape, dtype=cp.float32)
    load_native().polar_quantize(_cp_cap(zc), _cp_cap(codes), _cp_cap(scales), int(group_size), mode_id, _cp_stream_ptr(cp))
    return codes, scales


def polar_dequantize(codes: Any, scales: Any, group_size: int = 64, mode: str = "polar8", dtype: Any = None) -> Any:
    cp = _require_cupy()
    mode_id = {"polar8": 0, "polar16": 1, "phase8": 2}[mode]
    cc = cp.ascontiguousarray(codes, dtype=cp.uint8)
    sc = cp.ascontiguousarray(scales, dtype=cp.float32)
    out_shape = (*sc.shape[:-1], sc.shape[-1] * group_size)
    out = cp.empty(out_shape, dtype=(cp.complex64 if dtype is None else dtype))
    load_native().polar_dequantize(_cp_cap(cc), _cp_cap(sc), _cp_cap(out), int(group_size), mode_id, _cp_stream_ptr(cp))
    return out


__all__ = [
    "modrelu",
    "cardioid",
    "zrelu",
    "cis",
    "angular_spectrum",
    "fhrr_bundle",
    "fhrr_multibind",
    "poincare_dist_matrix",
    "hermitian_eigh",
    "spectral_filter_1d",
    "polar_quantize",
    "polar_dequantize",
]
