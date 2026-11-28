"""PEP 517 setuptools build script for cplx-torch (CUDA multi-arch + ABI3 + CPU fallback)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py as _build_py

REPO_ROOT = Path(__file__).resolve().parent


def _run_native_build() -> None:
    if os.environ.get("CPLX_SKIP_NATIVE_BUILD", "").strip() in ("1", "true", "TRUE", "yes"):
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


class EditableWheelHook:
    """Ensure editable installs (`pip install -e .`) also trigger the native build."""


try:
    from setuptools.command.editable_wheel import editable_wheel as _editable_wheel

    class EditableWithCuda(_editable_wheel):
        def run(self) -> None:
            _run_native_build()
            super().run()

    CMDCLASS = {"build_py": BuildPyWithCuda, "editable_wheel": EditableWithCuda}
except ImportError:
    CMDCLASS = {"build_py": BuildPyWithCuda}


setup(
    packages=find_packages(where="python"),
    package_dir={"": "python"},
    package_data={
        "cplx_torch": [
            "_native/*.dll",
            "_native/*.pyd",
            "_native/*.so",
        ]
    },
    include_package_data=True,
    cmdclass=CMDCLASS,
    zip_safe=False,
)
