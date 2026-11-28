param(
    [string]$BuildDir = "build\cuda13.5-win",
    [string]$CudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$env:CUDA_PATH = $CudaRoot
$env:PATH = "$CudaRoot\bin;$CudaRoot\bin\x64;$CudaRoot\compute-sanitizer;$env:PATH"

$UnitBins = @(
    "test_type.exe",
    "test_fp16_include_order.exe",
    "test_arith.exe",
    "test_parts.exe",
    "test_expfam.exe",
    "test_trig.exe",
    "test_fast.exe",
    "test_ops.exe",
    "test_domains.exe",
    "test_linalg.exe",
    "test_guard_zones.exe"
)

$Tools = @("memcheck", "initcheck", "synccheck", "racecheck")

foreach ($tool in $Tools) {
    foreach ($bin in $UnitBins) {
        $exe = Join-Path $RepoRoot (Join-Path $BuildDir (Join-Path "tests" $bin))
        Write-Output "=== compute-sanitizer --tool $tool $bin ==="
        & compute-sanitizer --tool $tool --error-exitcode 1 $exe | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "compute-sanitizer $tool failed on $bin (exit $LASTEXITCODE)"
        }
    }
}

Write-Output "SANITIZE_WIN_OK: all binaries clean across memcheck/initcheck/synccheck/racecheck"
