#!/usr/bin/env python3
"""Local CI lane orchestrator reading scripts/lanes.json and CMakePresets.json."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_lanes(path: Path | str = REPO_ROOT / "scripts" / "lanes.json") -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(data["lanes"])


def select_lanes(
    lanes: list[dict[str, Any]],
    platform: str | None = None,
    names: list[str] | None = None,
    execute_only: bool = False,
) -> list[dict[str, Any]]:
    out = []
    for lane in lanes:
        if platform and lane.get("platform") != platform:
            continue
        if names and lane.get("name") not in names:
            continue
        if execute_only and not lane.get("execute", False):
            continue
        out.append(lane)
    return out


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


def _load_vcvars64(base_env: dict[str, str]) -> dict[str, str]:
    vs_dir = _find_vs_install()
    if vs_dir is None:
        return dict(base_env)
    vcvars = vs_dir / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    res = subprocess.run(
        f'cmd.exe /c ""{vcvars}" >nul 2>&1 && set"',
        env=base_env,
        shell=True,
        text=True,
        capture_output=True,
    )
    if res.returncode != 0:
        return dict(base_env)
    merged: dict[str, str] = {}
    upper_map: dict[str, str] = {}
    for k, v in base_env.items():
        ku = k.upper()
        merged[ku if ku == "PATH" else k] = v
        upper_map[ku] = ku if ku == "PATH" else k
    for line in res.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            ku = k.upper()
            target_k = "PATH" if ku == "PATH" else upper_map.get(ku, k)
            merged[target_k] = v
            upper_map[ku] = target_k
    return merged


def _lane_env(lane: dict[str, Any]) -> dict[str, str]:
    env = os.environ.copy()
    cuda_root = lane.get("cuda_root", "")
    if lane.get("platform") == "wsl":
        path_parts = [
            str(Path.home() / ".local" / "bin"),
            f"{cuda_root}/bin",
            "/usr/lib/wsl/lib",
            env.get("PATH", ""),
        ]
        env["PATH"] = ":".join(p for p in path_parts if p)
        env["CUDA_HOME"] = cuda_root
        env["CUDA_PATH"] = cuda_root
    elif lane.get("platform") == "win":
        env = _load_vcvars64(env)
        env["CUDA_PATH"] = cuda_root
        parts = [f"{cuda_root}\\bin", f"{cuda_root}\\bin\\x64", f"{cuda_root}\\compute-sanitizer"]
        vs_dir = _find_vs_install()
        if vs_dir is not None:
            vs_cmake = vs_dir / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "CMake" / "bin"
            vs_ninja = vs_dir / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "Ninja"
            if vs_cmake.is_dir():
                parts.append(str(vs_cmake))
            if vs_ninja.is_dir():
                parts.append(str(vs_ninja))
        torch_lib = REPO_ROOT / ".venv_bench" / "Lib" / "site-packages" / "torch" / "lib"
        if torch_lib.is_dir():
            parts.append(str(torch_lib))
        parts.append(env.get("PATH", ""))
        env["PATH"] = ";".join(p for p in parts if p)
    return env


def run_lane(lane: dict[str, Any], repo_root: Path = REPO_ROOT, clean: bool = False) -> dict[str, Any]:
    name = lane["name"]
    env = _lane_env(lane)
    cmake_exe = shutil.which("cmake", path=env.get("PATH")) or "cmake"
    ctest_exe = shutil.which("ctest", path=env.get("PATH")) or "ctest"
    cfg_cmd = [cmake_exe, "--preset", name] + (["--fresh"] if clean else [])
    res = subprocess.run(cfg_cmd, cwd=repo_root, env=env, text=True, capture_output=True)
    if res.returncode == 0:
        bld = subprocess.run([cmake_exe, "--build", "--preset", name, "-j"], cwd=repo_root, env=env, text=True, capture_output=True)
        res = subprocess.CompletedProcess(
            bld.args, bld.returncode, res.stdout + "\n" + bld.stdout, res.stderr + "\n" + bld.stderr
        )
    if res.returncode == 0 and lane.get("execute", False) and not lane.get("compile_only", False):
        tst = subprocess.run([ctest_exe, "--preset", name, "--output-on-failure"], cwd=repo_root, env=env, text=True, capture_output=True)
        res = subprocess.CompletedProcess(
            tst.args, tst.returncode, res.stdout + "\n" + tst.stdout, res.stderr + "\n" + tst.stderr
        )

    return {
        "name": name,
        "platform": lane.get("platform"),
        "cuda_root": lane.get("cuda_root"),
        "execute": bool(lane.get("execute", False)),
        "returncode": res.returncode,
        "ok": res.returncode == 0,
        "stdout_tail": "\n".join(res.stdout.splitlines()[-30:]),
        "stderr_tail": "\n".join(res.stderr.splitlines()[-30:]),
    }


def run_host_checks(repo_root: Path = REPO_ROOT, out_dir: Path = REPO_ROOT / "reports") -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    host_src = repo_root / "tests" / "unit" / "test_host.cpp"
    fm_src = repo_root / "tests" / "unit" / "host_fastmath" / "fail_fastmath.cpp"
    inc1 = repo_root / "include"
    inc2 = repo_root / "tests" / "third_party" / "doctest"

    if os.name == "nt":
        vs_dir = _find_vs_install()
        vcvars = str(vs_dir / "VC" / "Auxiliary" / "Build" / "vcvars64.bat") if vs_dir else ""
        build_dir = repo_root / "build" / "host-msvc"
        build_dir.mkdir(parents=True, exist_ok=True)
        exe = build_dir / "test_host_msvc.exe"
        obj = build_dir / "test_host_msvc.obj"
        fm_obj = build_dir / "fm_msvc.obj"
        prefix = f'call "{vcvars}" >nul 2>&1 && ' if vcvars else ""
        cmd = f'cmd.exe /c "{prefix}cl /nologo /std:c++20 /O2 /W4 /WX /EHsc /I"{inc1}" /I"{inc2}" "{host_src}" /Fe:"{exe}" /Fo:"{obj}" && "{exe}""'
        res = subprocess.run(cmd, cwd=repo_root, shell=True, text=True, capture_output=True)
        fm_cmd = f'cmd.exe /c "{prefix}cl /nologo /std:c++20 /fp:fast /I"{inc1}" /c "{fm_src}" /Fo:"{fm_obj}""'
        fm = subprocess.run(fm_cmd, cwd=repo_root, shell=True, text=True, capture_output=True)
        fm_blocked = fm.returncode != 0 and ("is not supported" in (fm.stdout + fm.stderr))
        rec = {
            "compiler": "msvc",
            "ok": res.returncode == 0 and fm_blocked,
            "warnings_as_errors": "/W4 /WX",
            "fastmath_blocked": fm_blocked,
            "stdout_tail": "\n".join(res.stdout.splitlines()[-15:]),
        }
        (out_dir / "host-msvc.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        records.append(rec)
    else:
        for label, cc in (("gcc", "g++"), ("clang", "clang++")):
            if not shutil.which(cc):
                continue
            exe = Path(f"/tmp/cplx_test_host_{label}")
            fm_obj = Path(f"/tmp/cplx_fm_{label}.o")
            res = subprocess.run(
                [cc, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{inc1}", f"-I{inc2}", str(host_src), "-o", str(exe)],
                cwd=repo_root,
                text=True,
                capture_output=True,
            )
            run_out = ""
            run_rc = res.returncode
            if res.returncode == 0:
                run = subprocess.run([str(exe)], text=True, capture_output=True)
                run_rc = run.returncode
                run_out = run.stdout + "\n" + run.stderr
            fm = subprocess.run(
                [cc, "-std=c++20", "-ffast-math", f"-I{inc1}", "-c", str(fm_src), "-o", str(fm_obj)],
                cwd=repo_root,
                text=True,
                capture_output=True,
            )
            fm_blocked = fm.returncode != 0 and ("is not supported" in (fm.stdout + fm.stderr))
            rec = {
                "compiler": label,
                "ok": run_rc == 0 and fm_blocked,
                "warnings_as_errors": "-Wall -Wextra -Werror",
                "fastmath_blocked": fm_blocked,
                "stdout_tail": "\n".join(run_out.splitlines()[-15:]),
                "build_stderr": res.stderr,
            }
            (out_dir / f"host-{label}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            records.append(rec)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run configured CMake/CUDA/host CI lanes.")
    parser.add_argument("--platform", choices=("win", "wsl", "all"), default="wsl" if os.name != "nt" else "win")
    parser.add_argument("--lane", action="append", default=[])
    parser.add_argument("--execute-only", action="store_true")
    parser.add_argument("--host", action="store_true", help="Also run standalone zero-warning host checks")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    lanes = load_lanes()
    plat = None if args.platform == "all" else args.platform
    selected = select_lanes(lanes, platform=plat, names=args.lane or None, execute_only=args.execute_only)
    results = []
    for lane in selected:
        print(f"[ci] running lane {lane['name']}...", flush=True)
        r = run_lane(lane, clean=args.clean)
        print(f"[ci] lane {lane['name']} -> {'PASS' if r['ok'] else 'FAIL'} (rc={r['returncode']})", flush=True)
        results.append(r)

    host_recs = run_host_checks() if args.host else []
    for hr in host_recs:
        print(f"[ci] host {hr['compiler']} -> {'PASS' if hr['ok'] else 'FAIL'}", flush=True)

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "lanes": results,
        "host": host_recs,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    ok = all(r["ok"] for r in results) and all(hr["ok"] for hr in host_recs)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
