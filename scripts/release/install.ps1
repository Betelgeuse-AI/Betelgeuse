$ErrorActionPreference = "Stop"
$Backend = "auto"
$Version = "latest"
$InstallDir = "$env:LOCALAPPDATA\Programs\Betelgeuse"
$CpuOnly = $false
$Uninstall = $false
for ($i = 0; $i -lt $args.Count; $i++) {
    switch ($args[$i].ToLowerInvariant()) {
        "--backend" { $i++; if ($i -ge $args.Count) { throw "--backend needs a value." }; $Backend = $args[$i] }
        "--version" { $i++; if ($i -ge $args.Count) { throw "--version needs a value." }; $Version = $args[$i] }
        "--install-dir" { $i++; if ($i -ge $args.Count) { throw "--install-dir needs a value." }; $InstallDir = $args[$i] }
        "--cpu-only" { $CpuOnly = $true }
        "--uninstall" { $Uninstall = $true }
        "--help" { Write-Host "Usage: install.ps1 [--backend NAME] [--version VERSION] [--install-dir DIR] [--cpu-only] [--uninstall]"; exit 0 }
        default { throw "Unknown option: $($args[$i])" }
    }
}
$Repository = if ($env:BETELGEUSE_REPOSITORY) { $env:BETELGEUSE_REPOSITORY } else { "Betelgeuse-AI/Betelgeuse" }
if ($Uninstall) {
    @("bin", "lib", "licenses", "build-info.json", "README.md", "LICENSE", "RELEASE_NOTES.md", "THIRD_PARTY_LICENSES", "LICENSE.Strata", "CONTRIBUTING-Inkling.md", "NVIDIA-EULA.txt", "NVIDIA-LICENSE", "LICENSE.cpp-httplib", "LICENSE.jsonhpp") | ForEach-Object {
        $path = Join-Path $InstallDir $_
        if (Test-Path $path) { Remove-Item -Recurse -Force $path }
    }
    Write-Host "Removed Betelgeuse binaries from $InstallDir. User data was left untouched."
    exit 0
}
if ($CpuOnly) { $Backend = "cpu" }
if ([Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne [Runtime.InteropServices.Architecture]::X64) {
    throw "This release has no Windows package for this CPU architecture."
}
if ($Backend -eq "auto") {
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $Driver = (& nvidia-smi --query-gpu=driver_version --format=csv,noheader | Select-Object -First 1).Trim()
        $Capability = (& nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim()
        if ($Capability -ne "8.6") { throw "This verified archive targets SM86; detected compute capability $Capability." }
        $DriverVersion = [version]$Driver
        if ($DriverVersion -ge [version]"620.00") {
            $Backend = "cuda13"
        } elseif ($DriverVersion -ge [version]"551.61") {
            $Backend = "cuda12"
        } else {
            throw "CUDA 12.4 requires NVIDIA driver 551.61 or newer, and CUDA 13.5 requires driver 620 or newer; found $Driver."
        }
    }
    else { throw "No supported NVIDIA CUDA installation was detected. This release has no CPU-only fallback." }
}
$Version = $Version.TrimStart("v")
if ($Version -eq "latest") {
    $Release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repository/releases/latest"
    $Version = $Release.tag_name.TrimStart("v")
}
$Tag = "v$Version"
$Base = "https://github.com/$Repository/releases/download/$Tag"
$Temp = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $Temp | Out-Null
try {
    $Manifest = Join-Path $Temp "install-manifest.txt"
    Invoke-WebRequest -Uri "$Base/install-manifest.txt" -OutFile $Manifest
    $Row = Get-Content $Manifest | Where-Object { $_ -notmatch '^#' -and $_ -match "^([^`t]+)`twindows`t(x86_64|amd64)`t$([regex]::Escape($Backend))`t" } | Select-Object -First 1
    if (-not $Row) { throw "No verified Windows x86_64 $Backend archive is available in $Tag." }
    $Fields = $Row -split "`t"
    $Artifact = $Fields[0]
    $Expected = $Fields[5]
    $Archive = Join-Path $Temp $Artifact
    Invoke-WebRequest -Uri "$Base/$Artifact" -OutFile $Archive
    $Actual = (Get-FileHash -Algorithm SHA256 $Archive).Hash.ToLowerInvariant()
    if ($Actual -ne $Expected.ToLowerInvariant()) { throw "SHA-256 verification failed for $Artifact" }
    $Extract = Join-Path $Temp "unpacked"
    Expand-Archive -LiteralPath $Archive -DestinationPath $Extract
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    @("bin", "lib", "licenses", "build-info.json", "README.md", "LICENSE", "RELEASE_NOTES.md", "THIRD_PARTY_LICENSES", "LICENSE.Strata", "CONTRIBUTING-Inkling.md", "NVIDIA-EULA.txt", "NVIDIA-LICENSE", "LICENSE.cpp-httplib", "LICENSE.jsonhpp") | ForEach-Object {
        $Source = Join-Path $Extract $_
        if (Test-Path $Source) {
            $Target = Join-Path $InstallDir $_
            if (Test-Path $Target) { Remove-Item -Recurse -Force $Target }
            Copy-Item -Recurse -Force $Source $Target
        }
    }
    Write-Host "Installed Betelgeuse $Version ($Backend) in $InstallDir"
} finally {
    Remove-Item -Recurse -Force $Temp -ErrorAction SilentlyContinue
}
