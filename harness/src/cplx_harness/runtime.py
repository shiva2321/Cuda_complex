from __future__ import annotations

import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence


def _find_vcvars64() -> Path | None:
    if sys.platform != "win32":
        return None
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.is_file():
        try:
            out = subprocess.check_output(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                cand = Path(out) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.is_file():
                    return cand
        except Exception:
            pass
    for edition in ("Community", "Professional", "Enterprise", "BuildTools"):
        for year in ("2022", "2019"):
            cand = Path(rf"C:\Program Files\Microsoft Visual Studio\{year}\{edition}\VC\Auxiliary\Build\vcvars64.bat")
            if cand.is_file():
                return cand
    return None


@lru_cache(maxsize=1)
def _ensure_windows_msvc_env() -> None:
    if sys.platform != "win32" or shutil.which("cl.exe"):
        return
    vcvars = _find_vcvars64()
    if vcvars is None:
        return
    try:
        res = subprocess.run(
            f'cmd.exe /c ""{vcvars}" >nul 2>&1 && set"',
            shell=True,
            text=True,
            capture_output=True,
            check=True,
        )
    except Exception:
        return
    upper_map = {k.upper(): k for k in os.environ}
    for line in res.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            ku = k.upper()
            if ku in ("PATH", "INCLUDE", "LIB", "LIBPATH", "VCTOOLSINSTALLDIR", "WINDOWSSDKDIR", "WINDOWSSDKVERSION"):
                target = upper_map.get(ku, k)
                os.environ[target] = v
                upper_map[ku] = target


def _ensure_windows_cuda_dlls() -> None:
    if sys.platform != "win32":
        return
    candidates: list[Path] = []
    if cuda_path := os.environ.get("CUDA_PATH"):
        candidates.append(Path(cuda_path))
    candidates.append(Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"))
    for base in candidates:
        for sub in (base / "bin" / "x64", base / "bin"):
            if sub.is_dir():
                s = str(sub)
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(s)
                    except OSError:
                        pass
                if s not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = s + os.pathsep + os.environ.get("PATH", "")


_ensure_windows_cuda_dlls()

import cupy as cp
import numpy as np

from cplx_harness.codec import DTYPES, storage_dtype
from cplx_harness.functions import FUNCS

REPO_ROOT = Path(__file__).resolve().parents[3]


class UnsupportedImpl(ValueError):
    """Raised when an implementation or dtype/function combination is unsupported."""


class NvrtcCompileError(RuntimeError):
    """Raised when NVRTC fails to compile the generated kernel."""

    def __init__(self, message: str, log: str = "") -> None:
        super().__init__(message)
        self.log = log


_SCALAR_CTYPES: dict[str, str] = {
    "f16": "__half",
    "bf16": "__nv_bfloat16",
    "f32": "float",
    "f64": "double",
}

_STORAGE_CTYPES: dict[str, str] = {
    "f16": "unsigned short",
    "bf16": "unsigned short",
    "f32": "unsigned int",
    "f64": "unsigned long long",
}


def _find_cuda_include_dirs() -> list[str]:
    dirs: list[str] = []
    candidates: list[Path] = []
    if cuda_path := os.environ.get("CUDA_PATH"):
        candidates.append(Path(cuda_path))
    if sys.platform == "win32":
        candidates.append(Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"))
    candidates.append(Path("/usr/local/cuda-13.5"))
    candidates.append(Path("/usr/local/cuda"))
    for base in candidates:
        inc = base / "include"
        if inc.is_dir():
            dirs.append(str(inc))
            cccl = inc / "cccl"
            if cccl.is_dir():
                dirs.append(str(cccl))
            break
        targets_inc = base / "targets" / "x86_64-linux" / "include"
        if targets_inc.is_dir():
            dirs.append(str(targets_inc))
            cccl = targets_inc / "cccl"
            if cccl.is_dir():
                dirs.append(str(cccl))
            break
    return dirs


def _validate_support(impl: str, func: str, dtype: str) -> None:
    if dtype not in DTYPES:
        raise UnsupportedImpl(f"Unknown dtype: {dtype!r}")
    if func not in FUNCS:
        raise UnsupportedImpl(f"Unknown function: {func!r}")
    spec = FUNCS[func]
    if impl not in spec.exprs:
        raise UnsupportedImpl(f"Impl {impl!r} does not define function {func!r}")
    if impl in ("cucomplex", "thrust", "naive") and dtype not in ("f32", "f64"):
        raise UnsupportedImpl(f"Impl {impl!r} does not support {dtype}")


def _generate_source(impl: str, func: str, dtype: str) -> str:
    spec = FUNCS[func]
    scalar_t = _SCALAR_CTYPES[dtype]
    stor_t = _STORAGE_CTYPES[dtype]
    expr = spec.exprs[impl]

    lines: list[str] = []
    if impl == "cplx":
        lines.append("#include <cplx/complex.hpp>")
        lines.append("#include <cuda/std/bit>")
        lines.append(f"using ComplexT = cplx::complex<{scalar_t}>;")
    elif impl == "cudastd":
        lines.append("#include <cuda_fp16.h>")
        lines.append("#include <cuda_bf16.h>")
        lines.append("#include <cuda/std/complex>")
        lines.append("#include <cuda/std/bit>")
        lines.append(f"using ComplexT = cuda::std::complex<{scalar_t}>;")
    elif impl == "thrust":
        lines.append("#include <thrust/complex.h>")
        lines.append("#include <cuda/std/bit>")
        lines.append(f"using ComplexT = thrust::complex<{scalar_t}>;")
    elif impl == "cucomplex":
        lines.append("#include <cuComplex.h>")
        lines.append("#include <cuda/std/bit>")
        if dtype == "f32":
            lines.extend([
                "using ComplexT = cuFloatComplex;",
                "__device__ inline ComplexT cu_conj(ComplexT z) { return cuConjf(z); }",
                "__device__ inline ComplexT cu_add(ComplexT a, ComplexT b) { return cuCaddf(a, b); }",
                "__device__ inline ComplexT cu_sub(ComplexT a, ComplexT b) { return cuCsubf(a, b); }",
                "__device__ inline ComplexT cu_mul(ComplexT a, ComplexT b) { return cuCmulf(a, b); }",
                "__device__ inline ComplexT cu_div(ComplexT a, ComplexT b) { return cuCdivf(a, b); }",
                "__device__ inline float cu_abs(ComplexT a) { return cuCabsf(a); }",
            ])
        else:
            lines.extend([
                "using ComplexT = cuDoubleComplex;",
                "__device__ inline ComplexT cu_conj(ComplexT z) { return cuConj(z); }",
                "__device__ inline ComplexT cu_add(ComplexT a, ComplexT b) { return cuCadd(a, b); }",
                "__device__ inline ComplexT cu_sub(ComplexT a, ComplexT b) { return cuCsub(a, b); }",
                "__device__ inline ComplexT cu_mul(ComplexT a, ComplexT b) { return cuCmul(a, b); }",
                "__device__ inline ComplexT cu_div(ComplexT a, ComplexT b) { return cuCdiv(a, b); }",
                "__device__ inline double cu_abs(ComplexT a) { return cuCabs(a); }",
            ])
    elif impl == "naive":
        lines.append("#include <cuda/std/bit>")
        lines.append("#include <cuda/std/cmath>")
        lines.append(f"""
struct NaiveComplex {{
    {scalar_t} re;
    {scalar_t} im;
}};
using ComplexT = NaiveComplex;
__device__ inline ComplexT naive_conj(ComplexT a) {{ return {{a.re, -a.im}}; }}
__device__ inline ComplexT naive_add(ComplexT a, ComplexT b) {{ return {{a.re + b.re, a.im + b.im}}; }}
__device__ inline ComplexT naive_sub(ComplexT a, ComplexT b) {{ return {{a.re - b.re, a.im - b.im}}; }}
__device__ inline ComplexT naive_mul(ComplexT a, ComplexT b) {{
    return {{a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}};
}}
__device__ inline ComplexT naive_div(ComplexT a, ComplexT b) {{
    {scalar_t} d = b.re * b.re + b.im * b.im;
    return {{(a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d}};
}}
__device__ inline {scalar_t} naive_abs(ComplexT a) {{ return cuda::std::sqrt(a.re * a.re + a.im * a.im); }}
""")
    else:
        raise UnsupportedImpl(f"Unknown impl: {impl!r}")

    # Load/store scalar helpers
    if dtype == "f16":
        lines.append(f"__device__ inline {scalar_t} load_s({stor_t} x) {{ __half_raw r{{x}}; return __half(r); }}")
        lines.append(f"__device__ inline {stor_t} store_s({scalar_t} x) {{ return static_cast<__half_raw>(x).x; }}")
    elif dtype == "bf16":
        lines.append(f"__device__ inline {scalar_t} load_s({stor_t} x) {{ __nv_bfloat16_raw r{{x}}; return __nv_bfloat16(r); }}")
        lines.append(f"__device__ inline {stor_t} store_s({scalar_t} x) {{ return static_cast<__nv_bfloat16_raw>(x).x; }}")
    else:
        lines.append(f"__device__ inline {scalar_t} load_s({stor_t} x) {{ return cuda::std::bit_cast<{scalar_t}>(x); }}")
        lines.append(f"__device__ inline {stor_t} store_s({scalar_t} x) {{ return cuda::std::bit_cast<{stor_t}>(x); }}")

    if impl in ("cplx", "naive"):
        lines.append(f"__device__ inline ComplexT load_c(const {stor_t}* p) {{ return ComplexT{{load_s(p[0]), load_s(p[1])}}; }}")
        lines.append(f"__device__ inline void store_c({stor_t}* p, ComplexT z) {{ p[0] = store_s(z.re); p[1] = store_s(z.im); }}")
    elif impl == "cucomplex":
        lines.append(f"__device__ inline ComplexT load_c(const {stor_t}* p) {{ return ComplexT{{load_s(p[0]), load_s(p[1])}}; }}")
        lines.append(f"__device__ inline void store_c({stor_t}* p, ComplexT z) {{ p[0] = store_s(z.x); p[1] = store_s(z.y); }}")
    else:
        lines.append(f"__device__ inline ComplexT load_c(const {stor_t}* p) {{ return ComplexT(load_s(p[0]), load_s(p[1])); }}")
        lines.append(f"__device__ inline void store_c({stor_t}* p, ComplexT z) {{ p[0] = store_s(z.real()); p[1] = store_s(z.imag()); }}")

    if spec.arity == 1:
        params = f"const {stor_t}* a_buf, {stor_t}* out_buf, unsigned long long n"
        load_args = "ComplexT a = load_c(a_buf + 2 * idx);"
    elif spec.arity == 2:
        params = f"const {stor_t}* a_buf, const {stor_t}* b_buf, {stor_t}* out_buf, unsigned long long n"
        load_args = "ComplexT a = load_c(a_buf + 2 * idx);\n    ComplexT b = load_c(b_buf + 2 * idx);"
    elif spec.arity == 3:
        params = f"const {stor_t}* a_buf, const {stor_t}* b_buf, const {stor_t}* c_buf, {stor_t}* out_buf, unsigned long long n"
        load_args = "ComplexT a = load_c(a_buf + 2 * idx);\n    ComplexT b = load_c(b_buf + 2 * idx);\n    ComplexT c = load_c(c_buf + 2 * idx);"
    else:
        raise ValueError(f"Unsupported arity {spec.arity}")

    if spec.real_valued:
        store_res = f"{scalar_t} r = ({expr});\n    out_buf[idx] = store_s(r);"
    else:
        store_res = f"ComplexT r = ({expr});\n    store_c(out_buf + 2 * idx, r);"

    lines.append(f"""
extern "C" __global__ void k({params}) {{
    unsigned long long idx = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    {load_args}
    {store_res}
}}
""")
    return "\n".join(lines)


@lru_cache(maxsize=256)
def _compile_kernel(impl: str, func: str, dtype: str, flags: tuple[str, ...]) -> tuple[cp.cuda.Function, int, bool, np.dtype, cp.cuda.Module]:
    _validate_support(impl, func, dtype)
    spec = FUNCS[func]
    code = _generate_source(impl, func, dtype)

    has_std = any(f.startswith("-std=") for f in flags)
    opts: list[str] = []
    if not has_std:
        opts.append("-std=c++20")
    opts.append(f"-I{REPO_ROOT / 'include'}")
    for inc in _find_cuda_include_dirs():
        opts.append(f"-I{inc}")
    opts.extend(flags)

    try:
        cc_major, cc_minor = cp.cuda.Device().compute_capability
        arch = int(f"{cc_major}{cc_minor}")
        if impl == "thrust":
            # CCCL 3.5 thrust/detail/complex/stream.h requires host <ostream>,
            # so compile Thrust kernels via nvcc instead of bare NVRTC.
            if sys.platform == "win32":
                _ensure_windows_msvc_env()
            nvcc_opts = [o for o in opts if not o.startswith("--gpu-architecture=")]
            if sys.platform == "win32":
                # MSVC requires /Zc:preprocessor and /Zc:__cplusplus for CCCL 3.x C++20 headers.
                nvcc_opts.extend(["-Xcompiler", "/Zc:preprocessor", "-Xcompiler", "/Zc:__cplusplus"])
            cubin = cp.cuda.compiler.compile_using_nvcc(code, options=tuple(nvcc_opts), arch=arch, code_type="cubin")
        else:
            # Use compile_using_nvrtc directly rather than cp.RawModule so CuPy neither
            # injects stale bundled _cccl headers nor appends -ftz=true behind our back.
            cubin, _ = cp.cuda.compiler.compile_using_nvrtc(code, options=tuple(opts), arch=arch)
        mod = cp.cuda.Module()
        mod.load(cubin)
        kern = mod.get_function("k")
    except Exception as exc:
        log = str(exc)
        raise NvrtcCompileError(f"NVRTC failed for {impl}/{func}/{dtype}: {log}", log=log) from exc

    return kern, spec.arity, spec.real_valued, storage_dtype(dtype), mod


def build(impl: str, func: str, dtype: str, flags: Sequence[str] = ()) -> Callable[..., np.ndarray]:
    kern, arity, real_valued, st_dtype, _mod = _compile_kernel(impl, func, dtype, tuple(flags))

    def _run(*args: np.ndarray) -> np.ndarray:
        if len(args) != arity:
            raise ValueError(f"{func} expects {arity} argument(s), got {len(args)}")
        d_args = []
        n: int | None = None
        for idx, arg in enumerate(args):
            arr = np.ascontiguousarray(arg, dtype=st_dtype)
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError(f"Argument {idx} must have shape (n, 2), got {arr.shape}")
            if n is None:
                n = arr.shape[0]
            elif arr.shape[0] != n:
                raise ValueError(f"Mismatched batch sizes: {n} vs {arr.shape[0]}")
            d_args.append(cp.asarray(arr))
        assert n is not None
        if n == 0:
            return np.empty((0,) if real_valued else (0, 2), dtype=st_dtype)
        d_out = cp.empty((n,) if real_valued else (n, 2), dtype=st_dtype)
        threads = 256
        blocks = (n + threads - 1) // threads
        kern((blocks,), (threads,), (*d_args, d_out, np.uint64(n)))
        return d_out.get()

    return _run
