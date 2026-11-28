"""Loader for Limited-ABI _cplx_dlpack native bridge and DLPack helpers."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

_NATIVE_DIR = Path(__file__).resolve().parent / "_native"
_CACHED_MOD: Any = None
_NATIVE_CHECKED: bool = False
_NATIVE_AVAILABLE: bool = False
_DLL_HANDLE: Any = None
_DIR_COOKIE: Any = None


def is_native_available() -> bool:
    """Return True if the compiled cplx_ops + _cplx_dlpack CUDA native bridge is loadable."""
    global _NATIVE_CHECKED, _NATIVE_AVAILABLE
    if _NATIVE_CHECKED:
        return _NATIVE_AVAILABLE
    try:
        load_native()
        _NATIVE_AVAILABLE = True
    except (ImportError, OSError):
        _NATIVE_AVAILABLE = False
    _NATIVE_CHECKED = True
    return _NATIVE_AVAILABLE


def load_native() -> Any:
    global _CACHED_MOD, _DLL_HANDLE, _DIR_COOKIE, _NATIVE_CHECKED, _NATIVE_AVAILABLE
    if _CACHED_MOD is not None:
        return _CACHED_MOD

    if os.name == "nt":
        dll_path = _NATIVE_DIR / "cplx_ops.dll"
        ext_path = _NATIVE_DIR / "_cplx_dlpack.pyd"
        if not ext_path.exists() or not dll_path.exists():
            raise ImportError(
                f"Missing native binaries in {_NATIVE_DIR}. "
                "Install with CUDA enabled (`pip install .`) or run `python scripts/build_python.py`."
            )
        _DIR_COOKIE = os.add_dll_directory(str(_NATIVE_DIR))
        _DLL_HANDLE = ctypes.CDLL(str(dll_path))
    else:
        so_path = _NATIVE_DIR / "libcplx_ops.so"
        ext_path = _NATIVE_DIR / "_cplx_dlpack.abi3.so"
        if not ext_path.exists() or not so_path.exists():
            raise ImportError(
                f"Missing native binaries in {_NATIVE_DIR}. "
                "Install with CUDA enabled (`pip install .`) or run `python scripts/build_python.py`."
            )
        _DLL_HANDLE = ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)

    spec = importlib.util.spec_from_file_location("cplx_torch._native._cplx_dlpack", ext_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {ext_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _CACHED_MOD = mod
    _NATIVE_CHECKED = True
    _NATIVE_AVAILABLE = True
    return mod
