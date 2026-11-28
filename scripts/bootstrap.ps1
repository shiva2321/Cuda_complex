param(
    [string]$CudaVersion = "13.5",
    [string]$InstallerVersion = "13.5.0",
    [switch]$SkipCuda,
    [switch]$SkipBuildTools,
    [switch]$SkipVenv
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$CacheDir = Join-Path $RepoRoot ".cache"
if (-not (Test-Path $CacheDir)) {
    New-Item -ItemType Directory -Path $CacheDir -Force | Out-Null
}

function Refresh-SessionPath {
    $machinePath = [System.Environment]::GetEnvironmentVariable("Path", "Machine")
    $userPath = [System.Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$machinePath;$userPath"
}

function Test-IsAdmin {
    $principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

if (-not $SkipBuildTools) {
    Refresh-SessionPath
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
        Write-Output "[*] Installing Kitware.CMake via winget..."
        & winget install --id Kitware.CMake --version 4.4.4 --exact --silent --accept-package-agreements --accept-source-agreements
        if ($LASTEXITCODE -ne 0) {
            throw "winget install Kitware.CMake failed with exit code $LASTEXITCODE"
        }
    } else {
        Write-Output "[OK] cmake already present."
    }

    if (-not (Get-Command ninja -ErrorAction SilentlyContinue)) {
        Write-Output "[*] Installing Ninja-build.Ninja via winget..."
        & winget install --id Ninja-build.Ninja --version 1.13.2 --exact --silent --accept-package-agreements --accept-source-agreements
        if ($LASTEXITCODE -ne 0) {
            throw "winget install Ninja-build.Ninja failed with exit code $LASTEXITCODE"
        }
    } else {
        Write-Output "[OK] ninja already present."
    }
    Refresh-SessionPath
}

$cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v$CudaVersion"
$nvccPath = Join-Path $cudaRoot "bin\nvcc.exe"
$sanitizerBat = Join-Path $cudaRoot "bin\compute-sanitizer.bat"
$sanitizerExe = Join-Path $cudaRoot "compute-sanitizer\compute-sanitizer.exe"

if (-not $SkipCuda) {
    $needsCuda = (-not (Test-Path $nvccPath)) -or ((-not (Test-Path $sanitizerBat)) -and (-not (Test-Path $sanitizerExe)))
    if ($needsCuda) {
        $netUrl = "https://developer.download.nvidia.com/compute/cuda/$InstallerVersion/network_installers/cuda_${InstallerVersion}_windows_x86_64_network.exe"
        $netExe = Join-Path $CacheDir "cuda_${InstallerVersion}_windows_x86_64_network.exe"
        if (-not (Test-Path $netExe)) {
            Write-Output "[*] Downloading CUDA $InstallerVersion network installer..."
            & curl.exe -fL -o $netExe $netUrl
            if ($LASTEXITCODE -ne 0) {
                throw "Failed to download $netUrl"
            }
        }

        if (-not (Test-IsAdmin)) {
            throw "Administrator privileges are required to run NVIDIA's CUDA installer ($netExe). Please run this script from an elevated PowerShell window: powershell -ExecutionPolicy Bypass -File `"$PSCommandPath`""
        }

        $subpackages = @(
            "nvcc_$CudaVersion",
            "nvvm_$CudaVersion",
            "cudart_$CudaVersion",
            "cccl_$CudaVersion",
            "nvrtc_$CudaVersion",
            "nvrtc_dev_$CudaVersion",
            "crt_$CudaVersion",
            "visual_studio_integration_$CudaVersion",
            "sanitizer_$CudaVersion"
        )
        $argsList = @("-s", "-n") + $subpackages
        Write-Output ("[i] Launching CUDA $CudaVersion silent subpackage install: " + ($argsList -join " "))
        $proc = Start-Process -FilePath $netExe -ArgumentList $argsList -Wait -PassThru
        if (($proc.ExitCode -ne 0) -and ($proc.ExitCode -ne 3010)) {
            Write-Warning "[!] Subpackage install exited with $($proc.ExitCode). Checking if full toolkit fallback is needed..."
            $cDrive = Get-PSDrive C
            $freeGB = [math]::Round($cDrive.Free / 1GB, 2)
            if ($freeGB -lt 15) {
                throw "CUDA subpackage install failed (exit $($proc.ExitCode)) and C: has only $freeGB GB free (< 15 GB required for full toolkit fallback)."
            }
            $localUrl = "https://developer.download.nvidia.com/compute/cuda/$InstallerVersion/local_installers/cuda_${InstallerVersion}_windows_x86_64.exe"
            $localExe = Join-Path $CacheDir "cuda_${InstallerVersion}_windows_x86_64.exe"
            if (-not (Test-Path $localExe)) {
                Write-Output "[*] Downloading full local installer for fallback..."
                & curl.exe -fL -o $localExe $localUrl
                if ($LASTEXITCODE -ne 0) { throw "Failed to download full installer." }
            }
            $proc2 = Start-Process -FilePath $localExe -ArgumentList @("-s", "-n") -Wait -PassThru
            if (($proc2.ExitCode -ne 0) -and ($proc2.ExitCode -ne 3010)) {
                throw "CUDA full installer failed with exit code $($proc2.ExitCode)"
            }
        }
        Refresh-SessionPath
    } else {
        Write-Output "[OK] CUDA $CudaVersion already installed at $cudaRoot"
    }
}

if (-not (Test-Path $nvccPath)) {
    throw "nvcc.exe not found at $nvccPath after installation."
}

$venvDir = Join-Path $RepoRoot ".venv"
$venvPy = Join-Path $venvDir "Scripts\python.exe"
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
$uvExe = if ($uvCmd) { $uvCmd.Source } else { Join-Path $env:USERPROFILE ".local\bin\uv.exe" }
if (-not $SkipVenv) {
    if (-not (Test-Path $venvPy)) {
        Write-Output "[*] Creating Python 3.14 uv venv at $venvDir..."
        & $uvExe venv --python 3.14 $venvDir
        if ($LASTEXITCODE -ne 0) {
            throw "uv venv failed with exit code $LASTEXITCODE"
        }
    }
    Write-Output "[*] Installing Python harness dependencies into .venv..."
    & $uvExe pip install --python $venvPy numpy mpmath pytest hypothesis cupy-cuda13x cuda-python
    if ($LASTEXITCODE -ne 0) {
        throw "uv pip install failed with exit code $LASTEXITCODE"
    }
}

$lanesPath = Join-Path $RepoRoot "scripts\lanes.json"
$lanesObj = @{
    lanes = @(
        @{
            name = "cuda${CudaVersion}-win"
            cuda_root = $cudaRoot
            venv = ".venv"
            execute = $true
        }
    )
}
if (Test-Path $lanesPath) {
    $existing = Get-Content $lanesPath -Raw | ConvertFrom-Json
    $others = @($existing.lanes | Where-Object { $_.name -ne "cuda${CudaVersion}-win" })
    $lanesObj.lanes = @($lanesObj.lanes) + $others
}
$lanesObj | ConvertTo-Json -Depth 10 | Out-File -FilePath $lanesPath -Encoding UTF8
Write-Output "[OK] Wrote $lanesPath"
