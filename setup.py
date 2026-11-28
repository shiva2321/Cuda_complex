"""PEP 517 setuptools build script for cplx-torch (CUDA multi-arch + ABI3 + CPU fallback)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from setuptools import Distribution, find_packages, setup
from setuptools.command.build_py import build_py as _build_py

REPO_ROOT = Path(__file__).resolve().parent


def _is_cpu_only() -> bool:
    return os.environ.get("CPLX_CPU_ONLY", "").strip() in ("1", "true", "TRUE", "yes")


def _run_native_build() -> None:
    if os.environ.get("CPLX_SKIP_NATIVE_BUILD", "").strip() in ("1", "true", "TRUE", "yes"):
        return
    if _is_cpu_only():
        return
    build_script = REPO_ROOT / "scripts" / "build_python.py"
    if not build_script.is_file():
        return
    spec = importlib.util.spec_from_file_location("_cplx_build_python", build_script)
    if spec is None or spec.loader is None:
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.build_native()


class BuildPyWithCuda(_build_py):
    def run(self) -> None:
        _run_native_build()
        super().run()
        native_out = Path(self.build_lib) / "cplx_torch" / "_native"
        if native_out.is_dir():
            if _is_cpu_only():
                drop = {".dll", ".pyd", ".so", ".lib", ".exp"}
            elif os.name == "nt":
                drop = {".so", ".lib", ".exp"}
            else:
                drop = {".dll", ".pyd", ".lib", ".exp"}
            for p in native_out.iterdir():
                if p.suffix in drop:
                    p.unlink(missing_ok=True)


CMDCLASS: dict[str, type] = {"build_py": BuildPyWithCuda}

try:
    from setuptools.command.editable_wheel import editable_wheel as _editable_wheel

    class EditableWithCuda(_editable_wheel):
        def run(self) -> None:
            _run_native_build()
            super().run()

    CMDCLASS["editable_wheel"] = EditableWithCuda
except ImportError:
    pass

try:
    try:
        from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

    class BdistWheelAbi3(_bdist_wheel):
        """Tag native CUDA wheels as cp311-abi3-<platform>; keep CPLX_CPU_ONLY=1 pure."""

        def finalize_options(self) -> None:
            super().finalize_options()
            if not _is_cpu_only():
                self.root_is_pure = False

        def get_tag(self) -> tuple[str, str, str]:
            python, abi, plat = super().get_tag()
            if _is_cpu_only():
                return ("py3", "none", "any")
            return ("cp311", "abi3", plat)

    CMDCLASS["bdist_wheel"] = BdistWheelAbi3
except ImportError:
    pass


class BinaryDistribution(Distribution):
    """Ensure native CUDA builds install into platlib (required by auditwheel)."""

    def has_ext_modules(self) -> bool:
        return not _is_cpu_only()


_CPU_ONLY = _is_cpu_only()
_NATIVE_PATTERNS = (
    ["_native/*.dll", "_native/*.pyd"] if os.name == "nt" else ["_native/*.so"]
)

setup(
    distclass=BinaryDistribution,
    packages=find_packages(where="python"),
    package_dir={"": "python"},
    package_data=({} if _CPU_ONLY else {"cplx_torch": _NATIVE_PATTERNS}),
    exclude_package_data=({"cplx_torch": ["_native/*"]} if _CPU_ONLY else {}),
    include_package_data=not _CPU_ONLY,
    cmdclass=CMDCLASS,
    zip_safe=False,
)
