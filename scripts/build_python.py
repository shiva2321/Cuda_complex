#!/usr/bin/env python3
"""Build cplx_ops and the Limited-ABI _cplx_dlpack Python extension.

Produces a single ABI3 Python extension (.pyd on Windows, .abi3.so on Linux) inside
python/cplx_torch/_native/ that works across Python 3.11+ without depending on
PyTorch C++ headers or matching torch's bundled CUDA runtime version.

Supports multi-GPU fatbin + PTX forward-compatible builds (`--archs portable`,
the default for pip builds) as well as fast single-GPU builds (`--archs 86` or
`--archs native`).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "python" / "cplx_torch" / "_native"


def _run(cmd: list[str] | str, env: dict[str, str] | None = None, shell: bool = False) -> None:
    print("+", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, env=env, shell=shell, check=True)


def _find_vs_install() -> Path | None:
    if os.name != "nt":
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
            if out and Path(out).is_dir():
                return Path(out)
        except Exception:
            pass
    for year in ("2022", "2019"):
        for edition in ("Community", "Professional", "Enterprise", "BuildTools"):
            cand = Path(rf"C:\Program Files\Microsoft Visual Studio\{year}\{edition}")
            if (cand / "VC" / "Auxiliary" / "Build" / "vcvars64.bat").is_file():
                return cand
    return None


def _vcvars64_env() -> dict[str, str]:
    vs_dir = _find_vs_install()
    if vs_dir is None:
        return dict(os.environ)
    vcvars = vs_dir / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not vcvars.is_file():
        return dict(os.environ)
    res = subprocess.run(
        ["cmd.exe", "/d", "/c", "call", str(vcvars), ">nul", "2>&1", "&&", "set"],
        text=True,
        capture_output=True,
        check=True,
    )
    env = dict(os.environ)
    upper_map = {k.upper(): k for k in env}
    for line in res.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            ku = k.upper()
            target = "PATH" if ku == "PATH" else upper_map.get(ku, k)
            env[target] = v
            upper_map[ku] = target
    # Also add bundled Visual Studio CMake / Ninja if not already on PATH
    extra = [
        vs_dir / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "CMake" / "bin",
        vs_dir / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "Ninja",
    ]
    path_key = upper_map.get("PATH", "PATH")
    cur_path = env.get(path_key, "")
    prepend = [str(p) for p in extra if p.is_dir() and str(p) not in cur_path]
    if prepend:
        env[path_key] = os.pathsep.join(prepend + [cur_path])
    return env


def _find_nvcc(env: dict[str, str]) -> str | None:
    found = shutil.which("nvcc", path=env.get("PATH"))
    if found:
        return found
    for base in (env.get("CUDA_PATH"), env.get("CUDA_HOME"), "/usr/local/cuda", "/usr/local/cuda-13.5"):
        if not base:
            continue
        cand = Path(base) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
        if cand.is_file():
            return str(cand)
    return None


def build_native(archs: str | None = None, build_tests: bool = False) -> bool:
    """Build cplx_ops + _cplx_dlpack into python/cplx_torch/_native/. Returns True if built."""
    if os.environ.get("CPLX_CPU_ONLY", "").strip() in ("1", "true", "TRUE", "yes"):
        print("[build_python] CPLX_CPU_ONLY=1 set; skipping CUDA native extension build.")
        return False

    NATIVE_DIR.mkdir(parents=True, exist_ok=True)
    is_win = os.name == "nt"
    env = _vcvars64_env() if is_win else dict(os.environ)
    nvcc = _find_nvcc(env)
    if nvcc is None:
        print("[build_python] nvcc not found on PATH/CUDA_PATH; installing cplx_torch in CPU-only fallback mode.")
        return False

    cuda_bin = str(Path(nvcc).parent)
    if cuda_bin not in env.get("PATH", ""):
        env["PATH"] = cuda_bin + os.pathsep + env.get("PATH", "")

    sel_archs = (archs or os.environ.get("CPLX_CUDA_ARCHS") or "portable").strip()
    tag = "portable" if sel_archs == "portable" else sel_archs.replace(";", "_").replace("-", "_")
    build_dir = REPO_ROOT / "build" / (f"py-win-{tag}" if is_win else f"py-linux-{tag}")
    # Reuse existing default preset build dir if explicitly targeting single arch 86
    if sel_archs == "86" and (REPO_ROOT / "build" / ("cuda13.5-win" if is_win else "cuda13.5-linux")).exists():
        build_dir = REPO_ROOT / "build" / ("cuda13.5-win" if is_win else "cuda13.5-linux")

    cmake_exe = shutil.which("cmake", path=env.get("PATH")) or "cmake"
    ninja_exe = shutil.which("ninja", path=env.get("PATH"))
    if not (build_dir / "CMakeCache.txt").exists():
        cfg = [
            cmake_exe,
            "-S", str(REPO_ROOT),
            "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCPLX_ARCHS={sel_archs}",
            f"-DBUILD_TESTING={'ON' if build_tests else 'OFF'}",
        ]
        if ninja_exe:
            cfg.extend(["-G", "Ninja"])
        _run(cfg, env=env)

    targets = ["cplx_ops"] + (["test_ops", "test_domains"] if build_tests else [])
    _run([cmake_exe, "--build", str(build_dir), "--target", *targets, "-j"], env=env)

    src_c = REPO_ROOT / "python" / "csrc" / "cplx_dlpack.c"
    inc_cplx = REPO_ROOT / "include"
    py_inc = Path(sysconfig.get_path("include"))
    if not (py_inc / "Python.h").exists():
        raise FileNotFoundError(f"Python.h not found under {py_inc}")

    if is_win:
        ops_dll = build_dir / "cplx_ops.dll"
        ops_lib = build_dir / "cplx_ops.lib"
        if not ops_dll.exists() or not ops_lib.exists():
            # Multi-config Visual Studio generator fallback
            ops_dll = build_dir / "Release" / "cplx_ops.dll"
            ops_lib = build_dir / "Release" / "cplx_ops.lib"
        if not ops_dll.exists() or not ops_lib.exists():
            raise FileNotFoundError(f"Expected cplx_ops.dll and cplx_ops.lib under {build_dir}")
        shutil.copy2(ops_dll, NATIVE_DIR / "cplx_ops.dll")
        py_libs = Path(sysconfig.get_config_var("installed_base")) / "libs"
        abi_lib = py_libs / "python3.lib"
        if not abi_lib.exists():
            raise FileNotFoundError(f"Limited ABI library {abi_lib} not found")
        out_pyd = NATIVE_DIR / "_cplx_dlpack.pyd"
        obj_file = build_dir / "cplx_dlpack.obj"
        cl_exe = shutil.which("cl", path=env.get("PATH")) or "cl"
        _run([
            cl_exe,
            "/nologo",
            "/O2",
            "/MD",
            "/W3",
            "/LD",
            "/DCPLX_OPS_SHARED",
            f"/I{inc_cplx}",
            f"/I{py_inc}",
            f"/Fo{obj_file}",
            str(src_c),
            "/link",
            f"/LIBPATH:{py_libs}",
            "python3.lib",
            str(ops_lib),
            f"/OUT:{out_pyd}",
        ], env=env)
    else:
        ops_so = build_dir / "libcplx_ops.so"
        shutil.copy2(ops_so, NATIVE_DIR / "libcplx_ops.so")
        cc = shutil.which("gcc") or shutil.which("cc") or "cc"
        out_so = NATIVE_DIR / "_cplx_dlpack.abi3.so"
        _run([
            cc,
            "-O3",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-DCPLX_OPS_SHARED",
            f"-I{inc_cplx}",
            f"-I{py_inc}",
            str(src_c),
            f"-L{NATIVE_DIR}",
            "-lcplx_ops",
            "-Wl,-rpath,$ORIGIN",
            "-o",
            str(out_so),
        ], env=env)

    print(f"Built Python Limited-ABI bridge (archs={sel_archs}) in {NATIVE_DIR}", flush=True)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build cplx_ops + Limited-ABI _cplx_dlpack extension.")
    parser.add_argument(
        "--archs",
        default=None,
        help="CUDA architectures ('portable' [default], 'native', or semicolon list like '86'). Overrides CPLX_CUDA_ARCHS.",
    )
    parser.add_argument("--tests", action="store_true", help="Also build C++ test_ops and test_domains.")
    args = parser.parse_args(argv)
    build_native(archs=args.archs, build_tests=args.tests)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
