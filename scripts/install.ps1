# Betelgeuse installer for Windows. No administrator rights are required.
# The published release binaries are Linux x86-64 SM86 only, so Windows uses a
# source build. This path is not part of the validated release configuration.

param(
    [ValidateSet("Prebuilt", "Source")]
    [string]$Mode = "Source",
    [switch]$Build,
    [switch]$Check,
    [string]$InstallDir
)

$ErrorActionPreference = "Stop"
$version = "v0.8.0"
$repo = "Betelgeuse-AI/Betelgeuse"
$dataRoot = if ($env:XDG_DATA_HOME) { $env:XDG_DATA_HOME } else { Join-Path $env:LOCALAPPDATA "betelgeuse" }
if (-not $InstallDir) { $InstallDir = Join-Path $dataRoot $version }

function Say($text) { Write-Host $text }
function Die($text) { Write-Error "betelgeuse installer: $text"; exit 1 }

Say "Betelgeuse $version installer"
Say "  This computer: Windows $([Environment]::OSVersion.Version) $([Environment]::GetEnvironmentVariable('PROCESSOR_ARCHITEW6432'))"
if (-not [Environment]::GetEnvironmentVariable('PROCESSOR_ARCHITEW6432')) {
    Say "  Architecture: $env:PROCESSOR_ARCHITECTURE"
}
if ([Environment]::GetEnvironmentVariable('PROCESSOR_ARCHITEW6432') -eq "ARM64" -or $env:PROCESSOR_ARCHITECTURE -eq "ARM64") {
    Die "Windows ARM64 is not a validated target; see docs/install.md"
}

$gpu = ""
try {
    $gpu = & nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader,nounits 2>$null | Select-Object -First 1
} catch { $gpu = "" }
if ($gpu) { Say "  GPU: $gpu" } else { Say "  GPU: no NVIDIA GPU detected" }

if ($Check) {
    Say "  Mode: $Mode"
    Say "  Install directory: $InstallDir"
    Say "Check only. Nothing was installed."
    exit 0
}

if ($Mode -eq "Prebuilt") {
    Die "No Windows prebuilt binary is published. Use -Mode Source -Build, or install WSL2 and use the Linux x86-64 SM86 archive."
}

foreach ($tool in @("git", "cmake", "python")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Die "$tool is needed for a source build; install Git for Windows, CMake and Python 3.10+"
    }
}
$python = (Get-Command python).Source
$nvcc = Get-Command nvcc -ErrorAction SilentlyContinue
if (-not $nvcc) {
    Die "CUDA nvcc is not on PATH. Install the CUDA 13.3 toolkit and Visual Studio 2022 Build Tools with the C++ workload, then reopen this terminal."
}
Say "  CUDA compiler: $($nvcc.Source)"
Say "  Source builds on Windows are not part of the validated release configuration."

$srcDir = Join-Path $dataRoot "src-$version"
if (-not (Test-Path (Join-Path $srcDir ".git"))) {
    Say "  Fetching source $version"
    git clone --depth 1 --branch $version "https://github.com/$repo.git" $srcDir
    if ($LASTEXITCODE -ne 0) { Die "git clone failed" }
}

if ($Build) {
    $arch = "86"
    if ($gpu) {
        $cap = ($gpu -split ",")[1].Trim()
        if ($cap -match "^\d+\.\d+$") { $arch = $cap.Replace(".", "") }
    }
    Say "  Building SM$arch from source"
    cmake -S $srcDir -B (Join-Path $srcDir "build") -DCMAKE_BUILD_TYPE=Release `
        -DGGML_CUDA=ON -DGGML_CUDA_ARCHITECTURES=$arch -DCMAKE_CUDA_ARCHITECTURES=$arch `
        -DLLAMA_BUILD_INKLING2_ENGINE=ON -DLLAMA_BUILD_SERVER=ON `
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF `
        -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
    if ($LASTEXITCODE -ne 0) { Die "cmake configure failed" }
    cmake --build (Join-Path $srcDir "build") --target bel-server bel-cli llama-ink2 --config Release
    if ($LASTEXITCODE -ne 0) { Die "cmake build failed" }
}

$binDir = Join-Path $env:LOCALAPPDATA "Microsoft\WindowsApps"
New-Item -ItemType Directory -Force -Path $binDir | Out-Null
$wrapper = Join-Path $binDir "betelgeuse.cmd"
@"
@echo off
set BETELGEUSE_HOME=$srcDir
"$python" "$srcDir\tools\ux\betelgeuse.py" %*
"@ | Set-Content -Path $wrapper
Say "Installed launcher: $wrapper"
Say "Next: betelgeuse pull inkling-2-mini"
Say "This source-built Windows binary is not validated by the v0.8.0 release."
