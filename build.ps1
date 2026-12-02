param(
    [ValidateSet("Release", "Debug")]
    [string]$Configuration = "Release",
    [string]$Architecture = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$buildDir = Join-Path $root "build"
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

if (Get-Command cmake -ErrorAction SilentlyContinue) {
    cmake -S $root -B $buildDir
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed." }
    cmake --build $buildDir --config $Configuration
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed." }
    exit 0
}

if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
    throw "Neither CMake nor nvcc is available. Install CMake and the NVIDIA CUDA Toolkit."
}
if (-not $Architecture) {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        throw "CMake is unavailable and GPU architecture could not be detected. Pass -Architecture 86 (for sm_86)."
    }
    $capability = (& nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim()
    if ($capability -notmatch '^\d+\.\d+$') {
        throw "Could not detect GPU compute capability. Pass -Architecture, for example 86."
    }
    $Architecture = $capability.Replace('.', '')
}

$optimization = if ($Configuration -eq "Release") { "-O3" } else { "-O0" }
$output = Join-Path $buildDir "matmul_bench.exe"
Push-Location $root
try {
    nvcc -std=c++17 $optimization "-arch=sm_$Architecture" -I include src\main.cpp src\cpu.cpp src\cuda_kernels.cu -o $output
    if ($LASTEXITCODE -ne 0) { throw "nvcc build failed." }
} finally {
    Pop-Location
}
Write-Output "Built $output"
