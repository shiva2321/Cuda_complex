# Toolchain & Python Bridge Setup

## 1. Windows (`cuda13.5-win`, `cuda-portable-win`)

Prerequisites:
- Windows 11 x64 with NVIDIA Driver >= 580 (verified on `610.60`, GeForce RTX 3060, `sm_86`)
- Visual Studio 2022 (or 2019/2026) with C++ x64 build tools (`vcvars64.bat`, auto-discovered via `vswhere.exe`)
- `uv` and `winget`

Bootstrap command (run from an **elevated / Administrator PowerShell** so NVIDIA's CUDA installer and Visual Studio integration can write to `C:\Program Files\`):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/bootstrap.ps1
```

What `scripts/bootstrap.ps1` installs:
- **CMake `4.4.4`** and **Ninja `1.13.2`** via `winget`
- **CUDA `13.5`** subpackages (`nvcc_13.5`, `nvvm_13.5`, `cudart_13.5`, `cccl_13.5`, `nvrtc_13.5`, `nvrtc_dev_13.5`, `crt_13.5`, `visual_studio_integration_13.5`, `sanitizer_13.5`)
- **Python `3.14` `.venv`** via `uv` with `numpy`, `mpmath`, `pytest`, `hypothesis`, `cupy-cuda13x`, `cuda-python` (`cupy-cuda13x==14.2.0` and `cuda-python==13.5.0` both ship Python 3.14 wheels)
- Records `cuda13.5-win` in `scripts/lanes.json`

Verify Windows lane:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/verify_toolchain.ps1
```

---

## 2. Linux / WSL2 Ubuntu 24.04 (`cuda13.5-wsl-gcc`, `cuda13.5-wsl-clang`, `cuda-portable-linux`)

Bootstrap command (from Windows PowerShell for WSL2):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/bootstrap_wsl.ps1
```

Notes:
- Uses NVIDIA's `ubuntu2404/x86_64` APT repository because `wsl-ubuntu/x86_64` stops at `13.3` while `ubuntu2404` provides `13.5`.
- Installs **toolkit subpackages only** (`cuda-nvcc-13-5`, `cuda-cudart-dev-13-5`, `cuda-cccl-13-5`, `cuda-nvrtc-dev-13-5`, `cuda-sanitizer-13-5`) and preserves WSL2 GPU passthrough from the Windows host driver.
- Installs `build-essential` (GCC), `clang` (Clang 18 on Ubuntu 24.04), `ninja-build`, `uv`, `cmake` (`4.4.5`), and a Python `3.14` venv at `~/.venvs/cplx-cuda13.5`.
- Sets `"execute": true` in `scripts/lanes.json` when passthrough succeeds.

Verify WSL lane directly inside Ubuntu:

```bash
bash scripts/verify_toolchain.sh /usr/local/cuda-13.5
```

---

## 3. CMake + Ninja Build & CTest (`cplx::cplx` and `cplx::ops`)

[`CMakeLists.txt`](../CMakeLists.txt) defaults to `-DCPLX_ARCHS=portable`, which queries `nvcc --list-gpu-arch`, intersects against `75;80;86;89;90;100;120`, and emits `<sm>-real` SASS plus `<highest>-virtual` PTX for forward compatibility across NVIDIA Turing through Blackwell GPUs.

Windows (`build/cuda13.5-win` or `build/cuda-portable-win`):
```powershell
cmake --preset cuda13.5-win
cmake --build --preset cuda13.5-win
ctest --preset cuda13.5-win --output-on-failure
```

WSL2 / Linux (strip `/mnt/` paths from `PATH` on WSL2 so `FindCUDAToolkit` skips 9P mounts):
```bash
export PATH="$HOME/.local/bin:/usr/local/cuda-13.5/bin:/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
cmake --preset cuda13.5-wsl-gcc && cmake --build --preset cuda13.5-wsl-gcc && ctest --preset cuda13.5-wsl-gcc --output-on-failure
cmake --preset cuda13.5-wsl-clang && cmake --build --preset cuda13.5-wsl-clang && ctest --preset cuda13.5-wsl-clang --output-on-failure
```

### Installing as a System / Prefix CMake Package (`find_package(cplx CONFIG REQUIRED)`)

`CMakeLists.txt` exports `cplx::cplx` (header-only) and `cplx::ops` (shared CUDA library) via `cplxConfig.cmake`, `cplxConfigVersion.cmake`, and `cplxTargets.cmake`:

```bash
cmake -S . -B build/install-stage -G Ninja -DCMAKE_BUILD_TYPE=Release -DCPLX_BUILD_TESTS=OFF -DCPLX_ARCHS=portable -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build build/install-stage --target cplx_ops -j
cmake --install build/install-stage
```

External projects then consume the package via:
```cmake
find_package(cplx CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE cplx::cplx cplx::ops) # or cplx::cplx alone
```

Verify the full install + external `find_package(cplx)` round-trip locally via [`scripts/verify_cmake_install.sh`](../scripts/verify_cmake_install.sh).

---

## 4. Installing `cplx_torch` via `pip` (Windows, Linux, or CPU-Only)

Top-level [`pyproject.toml`](../pyproject.toml) and [`setup.py`](../setup.py) invoke [`scripts/build_python.py`](../scripts/build_python.py), which builds `cplx_ops` (with `CPLX_ARCHS=portable` by default) and compiles the Python 3.11+ Limited-ABI (`abi3`) DLPack bridge [`python/csrc/cplx_dlpack.c`](../python/csrc/cplx_dlpack.c) with zero dependency on PyTorch C++ headers or matching torch's bundled CUDA runtime:
- **Windows outputs in `python/cplx_torch/_native/`:** `cplx_ops.dll` and `_cplx_dlpack.pyd` (Visual Studio discovered automatically via `vswhere.exe`).
- **Linux outputs in `python/cplx_torch/_native/`:** `libcplx_ops.so` and `_cplx_dlpack.abi3.so` (`-Wl,-rpath,$ORIGIN`).

```bash
# Editable install (Windows or Linux, builds portable multi-arch CUDA fatbin + PTX)
pip install --no-build-isolation --no-deps -e .

# Optional: restrict architectures for faster local iteration
CPLX_ARCHS=86 pip install --no-build-isolation --no-deps -e .

# CPU-only install (no CUDA toolkit required; pure-PyTorch CPU fallback)
CPLX_CPU_ONLY=1 pip install --no-build-isolation --no-deps -e .
```

You can also invoke the native build script directly:
```bash
python scripts/build_python.py --archs portable
```

### Benchmark & PyTorch `2.15.0+cu132` Environment Notes
- `pyproject.toml` declares `torch>=2.1` as the minimum Python DLPack API surface (`torch.library.custom_op` registration automatically activates on `torch>=2.4`), while local verification was executed exclusively on `torch 2.15.0+cu132` (`Python 3.12.10`, [`.venv_bench`](../.venv_bench)).
- Wheel builds (`setup.py`) tag native CUDA wheels as `cp311-abi3-<platform>` (verified locally as `cplx_torch-0.3.0-cp311-abi3-win_amd64.whl`) and `CPLX_CPU_ONLY=1` builds as pure-Python `py3-none-any` excluding `_native/*` binaries. Note that `.github/workflows/wheels.yml` targets `nvidia/cuda:12.8.0-devel-ubuntu24.04` in GitHub Actions and has not been executed locally (`CUDA 13.5` is installed on this host).
- Competitor versions audited on Windows: `cupy-cuda13x 14.2.0`, `torchcvnn 0.10.0`, `complextorch 2.1.1`, `complexPyTorch 0.4`, `torchkbnufft 1.5.2`, `torch-hd 5.8.4`, `numpy 2.5.5`, `scipy 1.18.1`, `pytest 9.2.0`.
- `cufinufft 2.5.1` (Linux `manylinux` wheels) was benchmarked head-to-head on WSL2 Ubuntu (`reports/bench/cufinufft_wsl.json`).
