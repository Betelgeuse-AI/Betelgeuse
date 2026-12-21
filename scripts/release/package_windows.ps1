param(
    [Parameter(Mandatory = $true)][string]$BuildDir,
    [Parameter(Mandatory = $true)][string]$OutputDir,
    [Parameter(Mandatory = $true)][string]$Version,
    [Parameter(Mandatory = $true)][string]$Commit,
    [Parameter(Mandatory = $true)][ValidateSet("cuda12", "cuda13")][string]$Backend
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$BuildBin = Join-Path (Resolve-Path $BuildDir).Path "bin"
$CudaBin = Join-Path $env:CUDA_PATH "bin"
$Out = [IO.Path]::GetFullPath($OutputDir)
$ArchiveName = "betelgeuse-$Version-windows-x86_64-$Backend.zip"
$Temp = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
$Stage = Join-Path $Temp "package"
$StageBin = Join-Path $Stage "bin"
New-Item -ItemType Directory -Path $StageBin, $Out -Force | Out-Null

try {
    foreach ($Name in @("bel-server.exe", "bel-cli.exe", "bel-monitor.exe")) {
        $Source = Join-Path $BuildBin $Name
        if (-not (Test-Path $Source -PathType Leaf)) { throw "Required executable missing: $Source" }
        Copy-Item $Source $StageBin
    }
    # Exclude the CI smoke-test stub nvcuda.dll (built into build\bin): shipping it
    # would shadow the real NVIDIA driver library (issue #42).
    Get-ChildItem $BuildBin -Filter "*.dll" -File |
        Where-Object { $_.Name -ine "nvcuda.dll" } | Copy-Item -Destination $StageBin

    $Redist = Get-ChildItem "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -ErrorAction SilentlyContinue
    if ($Redist) {
        $VsPath = (& $Redist.FullName -latest -products '*' -property installationPath | Select-Object -First 1).Trim()
        if ($VsPath) {
            $RuntimeRoots = Get-ChildItem (Join-Path $VsPath "VC\Redist\MSVC") -Directory -ErrorAction SilentlyContinue |
                Sort-Object Name -Descending
            foreach ($Runtime in $RuntimeRoots) {
                $CrtDirs = Get-ChildItem (Join-Path $Runtime.FullName "x64") -Directory -Filter "Microsoft.VC*.CRT" -ErrorAction SilentlyContinue
                $RuntimeDlls = $CrtDirs | ForEach-Object { Get-ChildItem $_.FullName -Filter "*.dll" -File -ErrorAction SilentlyContinue }
                if ($RuntimeDlls) {
                    $RuntimeDlls | ForEach-Object { Copy-Item $_.FullName $StageBin -Force }
                    break
                }
            }
        }
    }

    $Dumpbin = (Get-Command dumpbin.exe -ErrorAction Stop).Source
    $Queue = [Collections.Generic.Queue[string]]::new()
    Get-ChildItem $StageBin -File | Where-Object { $_.Extension -in @(".exe", ".dll") } |
        ForEach-Object { $Queue.Enqueue($_.FullName) }
    $Visited = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    $System32 = Join-Path $env:windir "System32"
    while ($Queue.Count -gt 0) {
        $Image = $Queue.Dequeue()
        if (-not $Visited.Add($Image)) { continue }
        $Output = & $Dumpbin /nologo /DEPENDENTS $Image 2>&1
        if ($LASTEXITCODE -ne 0) { throw "dumpbin dependency scan failed for $Image" }
        foreach ($Line in $Output) {
            if ($Line -notmatch '^\s+([A-Za-z0-9_.-]+\.dll)\s*$') { continue }
            $Name = $Matches[1]
            if (Test-Path (Join-Path $StageBin $Name)) { continue }
            if ($Name -ieq "nvcuda.dll") { continue }
            # api-ms-win-*/ext-ms-win-* are virtual UCRT API sets with no on-disk file.
            if ($Name -match '^(api|ext)-ms-win-') { continue }
            $Candidates = @((Join-Path $CudaBin $Name), (Join-Path $System32 $Name))
            $Source = $Candidates | Where-Object { Test-Path $_ -PathType Leaf } | Select-Object -First 1
            if (-not $Source) {
                # CUDA 13 redist keeps DLLs under bin\x64, so search the whole toolkit.
                $Rec = Get-ChildItem $env:CUDA_PATH -Recurse -Filter $Name -File -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($Rec) { $Source = $Rec.FullName }
            }
            if (-not $Source) {
                # Fall back to any directory on PATH (e.g. OpenSSL's libssl-3-x64.dll).
                $PathDir = $env:PATH -split ';' | Where-Object { $_ -and (Test-Path (Join-Path $_ $Name) -PathType Leaf) } | Select-Object -First 1
                if ($PathDir) { $Source = Join-Path $PathDir $Name }
            }
            if (-not $Source) { throw "Unresolved runtime dependency $Name required by $Image" }
            if ($Source.StartsWith($System32, [StringComparison]::OrdinalIgnoreCase)) { continue }
            Copy-Item $Source $StageBin
            $Queue.Enqueue((Join-Path $StageBin $Name))
        }
    }

    foreach ($Item in @(
        @{ Source = "README.md"; Target = "README.md" },
        @{ Source = "LICENSE"; Target = "LICENSE" },
        @{ Source = "AUTHORS"; Target = "AUTHORS" },
        @{ Source = "tools/inkling2/LICENSE.Strata"; Target = "LICENSE.Strata" },
        @{ Source = "tools/inkling2/CONTRIBUTING.md"; Target = "CONTRIBUTING-Inkling.md" },
        @{ Source = "vendor/cpp-httplib/LICENSE"; Target = "LICENSE.cpp-httplib" },
        @{ Source = "licenses/LICENSE-jsonhpp"; Target = "LICENSE.jsonhpp" },
        @{ Source = "RELEASE_NOTES-$Version.md"; Target = "RELEASE_NOTES.md" }
    )) {
        Copy-Item (Join-Path $Root $Item.Source) (Join-Path $Stage $Item.Target)
    }

    $CudaNotice = Get-ChildItem $env:CUDA_PATH -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -in @("EULA.txt", "LICENSE") } | Select-Object -First 1 -ExpandProperty FullName
    if (-not $CudaNotice) { throw "CUDA redistribution notice is missing from $env:CUDA_PATH" }
    Copy-Item $CudaNotice (Join-Path $Stage "NVIDIA-EULA.txt")

    $Notes = @(
        "Betelgeuse and llama.cpp: MIT; see LICENSE and AUTHORS.",
        "Native Inkling provenance notices: see LICENSE.Strata and CONTRIBUTING-Inkling.md.",
        "cpp-httplib and nlohmann/json notices: see LICENSE.cpp-httplib and LICENSE.jsonhpp.",
        "CUDA runtime and cuBLAS redistributables: NVIDIA CUDA Toolkit license terms apply; see NVIDIA-EULA.txt.",
        "The NVIDIA display-driver library nvcuda.dll is not included and must be installed separately.",
        "This Windows package is GGUF-only. The native Inkling engine is not enabled in this build.",
        "The packed Muse Glimmer engine (FQ4_G256/MT12) is Linux/SM86-only and is not included in this Windows build; ordinary GGUF inference is unaffected."
    ) -join "`n"
    Set-Content (Join-Path $Stage "THIRD_PARTY_LICENSES") $Notes -Encoding utf8

    $BuildInfo = @{
        schema_version = 1
        version = $Version
        commit = $Commit
        os = "windows"
        architecture = "x86_64"
        backend = $Backend
        supported_gpu_architectures = @("sm_86")
        model_formats = @("GGUF")
        validation = "compile-tested; GitHub-hosted runners have no supported GPU for runtime testing"
    } | ConvertTo-Json -Depth 4
    Set-Content (Join-Path $Stage "build-info.json") $BuildInfo -Encoding utf8

    $Archive = Join-Path $Out $ArchiveName
    if (Test-Path $Archive) { Remove-Item $Archive -Force }
    Compress-Archive -Path (Join-Path $Stage "*") -DestinationPath $Archive -CompressionLevel Optimal

    $Extracted = Join-Path $Temp "verify"
    Expand-Archive -Path $Archive -DestinationPath $Extracted
    $ExtractBin = Join-Path $Extracted "bin"
    # The driver (nvcuda.dll) is not shipped; add a stub so the CUDA backend loads
    # on the GPU-less CI runner during this verify step only.
    & (Join-Path $Root 'scripts\release\stub-nvcuda.ps1') -Bin $ExtractBin
    $env:PATH = "$ExtractBin;$env:PATH"
    foreach ($Name in @("bel-server.exe", "bel-cli.exe")) {
        $Result = & (Join-Path $ExtractBin $Name) --version 2>&1
        if ($LASTEXITCODE -ne 0) { throw "$Name did not start from the extracted archive: $Result" }
    }
    $MonitorHelp = & (Join-Path $ExtractBin "bel-monitor.exe") --help 2>&1
    if ($LASTEXITCODE -ne 0) { throw "bel-monitor.exe --help failed: $MonitorHelp" }
    Write-Output $Archive
} finally {
    Remove-Item $Temp -Recurse -Force -ErrorAction SilentlyContinue
}
