param(
    [string]$Distro = "Ubuntu",
    [string]$CudaVersion = "13.5"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$drive = $RepoRoot.Substring(0, 1).ToLower()
$rest = ($RepoRoot.Substring(2) -replace "\\", "/")
$wslRepo = "/mnt/$drive$rest"

& wsl -d $Distro -- bash -c "sed -i 's/\r$//' '$wslRepo/scripts/bootstrap_wsl.sh' '$wslRepo/scripts/verify_toolchain.sh' && chmod +x '$wslRepo/scripts/bootstrap_wsl.sh' '$wslRepo/scripts/verify_toolchain.sh'"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to prepare WSL scripts in $Distro"
}

$wslUser = (& wsl -d $Distro -- whoami).Trim()
$wslHome = (& wsl -d $Distro -- bash -c 'echo $HOME').Trim()
Write-Output "[i] WSL user: $wslUser ($wslHome)"

Write-Output "[*] Installing system packages and CUDA $CudaVersion subpackages in WSL ($Distro)..."
& wsl -d $Distro -u root -- bash "$wslRepo/scripts/bootstrap_wsl.sh" --phase=system "$CudaVersion"
if ($LASTEXITCODE -ne 0) {
    throw "WSL system bootstrap failed with exit code $LASTEXITCODE"
}

Write-Output "[*] Installing uv, CMake 4.x, and Python 3.14 venv in WSL ($Distro)..."
& wsl -d $Distro -- bash "$wslRepo/scripts/bootstrap_wsl.sh" --phase=user "$CudaVersion"
if ($LASTEXITCODE -ne 0) {
    throw "WSL user bootstrap failed with exit code $LASTEXITCODE"
}

Write-Output "[*] Verifying WSL toolchain (g++, clang++, nvidia-smi, compute-sanitizer)..."
& wsl -d $Distro -- bash "$wslRepo/scripts/verify_toolchain.sh" "/usr/local/cuda-$CudaVersion"
$execOk = ($LASTEXITCODE -eq 0)

$lanesPath = Join-Path $RepoRoot "scripts\lanes.json"
$lanesList = @()
if (Test-Path $lanesPath) {
    $existing = Get-Content $lanesPath -Raw | ConvertFrom-Json
    $lanesList = @($existing.lanes | Where-Object { ($_.name -ne "cuda${CudaVersion}-wsl-gcc") -and ($_.name -ne "cuda${CudaVersion}-wsl-clang") })
}
$venvPath = "$wslHome/.venvs/cplx-cuda$CudaVersion"
$cudaRootLinux = "/usr/local/cuda-$CudaVersion"
$lanesList += @{
    name = "cuda${CudaVersion}-wsl-gcc"
    cuda_root = $cudaRootLinux
    venv = $venvPath
    compiler = "g++"
    platform = "wsl"
    execute = $execOk
}
$lanesList += @{
    name = "cuda${CudaVersion}-wsl-clang"
    cuda_root = $cudaRootLinux
    venv = $venvPath
    compiler = "clang++"
    platform = "wsl"
    execute = $execOk
}
@{ lanes = $lanesList } | ConvertTo-Json -Depth 10 | Out-File -FilePath $lanesPath -Encoding UTF8
Write-Output "[OK] Updated $lanesPath (WSL execute=$execOk)"
