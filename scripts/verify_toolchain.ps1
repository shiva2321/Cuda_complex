param(
    [string]$CudaRoot = "",
    [string]$Arch = "sm_86"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)

function Import-VcVars64 {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "vswhere.exe not found at $vswhere"
    }
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) {
        throw "Visual Studio 2022 C++ x64 toolset not found."
    }
    $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $vcvars)) {
        throw "vcvars64.bat not found at $vcvars"
    }
    $envDump = & cmd.exe /c "`"$vcvars`" >nul 2>&1 && set"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to run vcvars64.bat (exit $LASTEXITCODE)"
    }
    foreach ($line in $envDump) {
        if ($line -match "^([^=]+)=(.*)$") {
            [System.Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], "Process")
        }
    }
}

Import-VcVars64

if ($CudaRoot) {
    $env:CUDA_PATH = $CudaRoot
    $cudaBin = Join-Path $CudaRoot "bin"
    $cudaBinX64 = Join-Path $CudaRoot "bin\x64"
    $cudaSan = Join-Path $CudaRoot "compute-sanitizer"
    $env:PATH = "$cudaBinX64;$cudaBin;$cudaSan;$env:PATH"
} elseif ((Test-Path (Join-Path $RepoRoot "scripts\lanes.json")) -and (-not (Get-Command nvcc -ErrorAction SilentlyContinue))) {
    $lanes = Get-Content (Join-Path $RepoRoot "scripts\lanes.json") -Raw | ConvertFrom-Json
    $winLane = $lanes.lanes | Where-Object { $_.name -like "*-win*" } | Select-Object -First 1
    if ($winLane -and $winLane.cuda_root) {
        $env:CUDA_PATH = $winLane.cuda_root
        $cudaBin = Join-Path $winLane.cuda_root "bin"
        $cudaBinX64 = Join-Path $winLane.cuda_root "bin\x64"
        $cudaSan = Join-Path $winLane.cuda_root "compute-sanitizer"
        $env:PATH = "$cudaBinX64;$cudaBin;$cudaSan;$env:PATH"
    }
}

$nvccCmd = Get-Command nvcc -ErrorAction SilentlyContinue
if (-not $nvccCmd) {
    Write-Error "[!] nvcc not found on PATH."
    exit 1
}

$sanitizerCmd = Get-Command compute-sanitizer -ErrorAction SilentlyContinue
if (-not $sanitizerCmd) {
    Write-Error "[!] compute-sanitizer not found on PATH."
    exit 1
}

Write-Output ("Using nvcc: " + $nvccCmd.Source)
& nvcc --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Output ("Using compute-sanitizer: " + $sanitizerCmd.Source)
& compute-sanitizer --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$outDir = Join-Path $RepoRoot "build\smoke"
if (-not (Test-Path $outDir)) {
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null
}
$src = Join-Path $RepoRoot "tests\smoke\hello.cu"
$exe = Join-Path $outDir "hello.exe"

& nvcc -std=c++20 "-arch=$Arch" $src -o $exe
if ($LASTEXITCODE -ne 0) {
    Write-Error "[!] nvcc compile failed."
    exit $LASTEXITCODE
}

& $exe
if ($LASTEXITCODE -ne 0) {
    Write-Error "[!] hello.exe failed."
    exit $LASTEXITCODE
}
