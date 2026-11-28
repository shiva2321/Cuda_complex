# How to Verify `cplx`, `cplx_ops`, and `cplx_torch`

All commands below execute against real CUDA/host hardware (`NVIDIA GeForce RTX 3060`, `sm_86`). Environment blockers observed on Windows WDDM are explicitly noted.

## 1. Toolchain Check

Windows (`cuda13.5-win`):
```powershell
powershell -ExecutionPolicy Bypass -File scripts/verify_toolchain.ps1
```

WSL2 Ubuntu 24.04 (`cuda13.5-wsl-gcc`, `cuda13.5-wsl-clang`):
```bash
export PATH="$HOME/.local/bin:/usr/local/cuda-13.5/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
bash scripts/verify_toolchain.sh /usr/local/cuda-13.5
```

## 2. C++20 & CUDA Preset Suites (`25/25` CTest + Host Checks)

With `CPLX_BUILD_OPS=ON` (default in [`CMakeLists.txt`](../CMakeLists.txt)), each CUDA preset builds and runs `25` CTest cases (scalar math, include-order/hygiene, host fast-math rejection, `unit_ops`, `unit_domains`, `unit_linalg`, and `unit_guard_zones`):

```powershell
# Windows (CUDA 13.5 + MSVC 2022 + <windows.h> without NOMINMAX + host /W4 /WX + /fp:fast block)
.\.venv\Scripts\python.exe scripts\ci.py --platform win --host --out reports\ci\win.json
```

```bash
# WSL2 (GCC, Clang, sm_75..sm_120 multi-arch compile/link, host GCC/Clang -Wall -Wextra -Werror + -ffast-math block)
/home/asta/.venvs/cplx-cuda13.5/bin/python scripts/ci.py --platform wsl --host --out reports/ci/wsl.json
```

To verify `<cplx/linalg.hpp>` strictly (requiring `cublas` + `cufft` shared libraries rather than skipping when absent), ensure `cublas` and `cufft` DLLs/SOs are on `PATH`/`LD_LIBRARY_PATH` (e.g. PyTorch's `torch/lib`) and set `CPLX_REQUIRE_LINALG=1`:
```powershell
cmd /c "set PATH=E:\Cuda_Complex\.venv_bench\Lib\site-packages\torch\lib;C:\Windows\System32 && set CPLX_REQUIRE_LINALG=1 && E:\Cuda_Complex\build\cuda13.5-win\tests\test_linalg.exe"
```

## 3. Python `pip install`, `cplx_torch` Tests (`87` Tests), CMake `find_package`, & Examples

Install the package (builds portable multi-arch `cplx_ops` + Limited-ABI `_cplx_dlpack`) and run all `87` Python tests (including `torch.library.opcheck` on CPU & CUDA, FP16/BF16 WMMA `abs_flash` fwd+bwd, 3D NUFFT, `hermitian_eigh`, polar quantization, fused SMEM 1D spectral filter, and `cupy_api`) without setting `PYTHONPATH` (`1` expected PyTorch `ComplexHalf` `UserWarning`):

```powershell
.\.venv_bench\Scripts\pip.exe install --no-build-isolation --no-deps -e .
.\.venv_bench\Scripts\pytest.exe tests\python -v
```

Run the 4 end-to-end GPU examples and regenerate SVG benchmark charts:
```powershell
.\.venv_bench\Scripts\python.exe examples\01_mri_kspace_recon.py
.\.venv_bench\Scripts\python.exe examples\02_complex_transformer_lru.py
.\.venv_bench\Scripts\python.exe examples\03_speech_deep_filter.py
.\.venv_bench\Scripts\python.exe examples\04_magnet_directed_gnn.py
.\.venv_bench\Scripts\python.exe scripts\gen_charts.py
```

Linux portable native build & CMake `find_package(cplx CONFIG REQUIRED)` verification:
```bash
/home/asta/.venvs/cplx-cuda13.5/bin/python scripts/build_python.py --archs portable
bash scripts/verify_cmake_install.sh
```

## 4. Benchmarks (Python Domain / Competitor Suites + C++ Scalar `bench_ops`)

Python & PyTorch `2.15.0+cu132` GPU comparisons (`warmup=5`, `reps=20`, `seed=20261127`):
```powershell
.\.venv_bench\Scripts\python.exe bench\bench_vs_competitors.py
.\.venv_bench\Scripts\python.exe bench\bench_cplx_torch.py
.\.venv_bench\Scripts\python.exe bench\bench_domains.py
.\.venv_bench\Scripts\python.exe bench\bench_ai_and_domains.py
```

C++ scalar micro-benchmarks (`bench_ops`):
```powershell
# Windows Release build (inside Visual Studio x64 Developer Command Prompt)
cmake -S . -B build/cuda13.5-win-bench -G Ninja -DCMAKE_BUILD_TYPE=Release -DCPLX_BUILD_BENCH=ON -DCPLX_BUILD_TESTS=OFF -DCPLX_BUILD_OPS=OFF -DCPLX_ARCHS=86
cmake --build build/cuda13.5-win-bench --target bench_ops
.\build\cuda13.5-win-bench\bench\bench_ops.exe --selfcheck
.\build\cuda13.5-win-bench\bench\bench_ops.exe --out reports\bench\bench_ops_rtx3060.json
```
```bash
# WSL2 baseline & doc generation
cmake -S . -B ~/.cache/cplx-build/cuda13.5-wsl-bench -G Ninja -DCMAKE_BUILD_TYPE=Release -DCPLX_BUILD_BENCH=ON -DCPLX_BUILD_TESTS=OFF -DCPLX_BUILD_OPS=OFF -DCMAKE_CUDA_ARCHITECTURES=86 -DCPLX_ARCHS=86
cmake --build ~/.cache/cplx-build/cuda13.5-wsl-bench -j
~/.cache/cplx-build/cuda13.5-wsl-bench/bench/bench_ops --selfcheck
~/.cache/cplx-build/cuda13.5-wsl-bench/bench/bench_ops --out reports/bench/baseline.json
/home/asta/.venvs/cplx-cuda13.5/bin/python scripts/compare_bench.py --baseline reports/bench/baseline.json --candidate reports/bench/baseline.json
/home/asta/.venvs/cplx-cuda13.5/bin/python scripts/gen_bench_docs.py
```

## 5. Python Verification Harness & Threshold Gates (`126` Tests)

Both Windows MSVC and WSL2 Linux pass cleanly (`126 passed, 0 failed` on Windows `.venv`; `7 passed` on WSL2 `test_impls`/`test_ci`/`test_compare_bench`):
```powershell
.\.venv\Scripts\pytest.exe harness\tests scripts\test_ci.py scripts\test_compare_bench.py -v
```
```bash
/home/asta/.venvs/cplx-cuda13.5/bin/pytest harness/tests/test_impls.py scripts/test_ci.py scripts/test_compare_bench.py -v
```

Check frozen threshold gates & exhaustive/full sweeps:
```powershell
.\.venv\Scripts\python.exe -m cplx_harness check --run reports\final_full.json
.\.venv\Scripts\python.exe -m cplx_harness check --run reports\task14_exhaustive.json
```

Re-running full accuracy & flag sweeps:
```bash
/home/asta/.venvs/cplx-cuda13.5/bin/python -m cplx_harness exhaustive --impl cplx --dtypes f16,bf16 --out reports/task14_exhaustive.json
/home/asta/.venvs/cplx-cuda13.5/bin/python -m cplx_harness run --suite full --impl cplx --out reports/final_full.json
/home/asta/.venvs/cplx-cuda13.5/bin/python -m cplx_harness render --run reports/final_full.json --out docs/accuracy/final_full.md
/home/asta/.venvs/cplx-cuda13.5/bin/python -m cplx_harness flags --suite smoke --impl cplx
```

## 6. Compute Sanitizer (`memcheck`, `initcheck`, `synccheck`, `racecheck`)

```bash
bash scripts/sanitize.sh
```
```powershell
powershell -ExecutionPolicy Bypass -File scripts/sanitize.ps1
```
> [!NOTE]
> On Windows WDDM drivers (including WSL2 `/dev/dxg`), NVIDIA Compute Sanitizer requires an Administrator to run `EnableDebuggerInterface.bat` once; otherwise `compute-sanitizer` aborts with `Error: Failed to initialize WDDM debugger interface` and sanitizer instrumentation remains `UNAUDITED`. Device buffer guard-zone canary checks and 4-stream concurrency tests run unconditionally in CTest target `unit_guard_zones` (`35,736` assertions).
