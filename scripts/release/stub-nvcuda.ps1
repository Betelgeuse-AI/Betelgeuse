param(
    [Parameter(Mandatory = $true)][string]$Bin
)

# Build a stub nvcuda.dll (the NVIDIA display driver) so the CUDA backend DLL
# can load on machines without a driver, e.g. GPU-less CI runners. ggml-cuda.dll
# imports nvcuda.dll statically, so the loader needs the file to exist even for
# `--version`, which never calls into it. The stub only satisfies the imports.

$ErrorActionPreference = 'Stop'

$ggmlCuda = Join-Path $Bin 'ggml-cuda.dll'
if (-not (Test-Path $ggmlCuda)) { Write-Output 'ggml-cuda.dll not found; skipping nvcuda stub'; exit 0 }
if (Test-Path (Join-Path $Bin 'nvcuda.dll')) { Write-Output 'nvcuda.dll already present; skipping'; exit 0 }

$Dumpbin = (Get-Command dumpbin.exe -ErrorAction Stop).Source
$imports = & $Dumpbin /nologo /IMPORTS $ggmlCuda 2>&1

$current = $null
$funcs = New-Object System.Collections.Generic.List[string]
foreach ($line in $imports) {
    if ($line -match '^\s{2,}([A-Za-z0-9_.-]+\.dll)\s*$') { $current = $Matches[1]; continue }
    if ($current -eq 'nvcuda.dll' -and $line -match '^\s+[0-9A-Fa-f]+\s+([A-Za-z0-9_]+)\s*$') {
        $funcs.Add($Matches[1])
    }
}

if ($funcs.Count -eq 0) { Write-Output 'ggml-cuda.dll does not import nvcuda.dll; skipping'; exit 0 }

$cPath = Join-Path $Bin 'nvcuda_stub.c'
$outPath = Join-Path $Bin 'nvcuda.dll'
$body = ($funcs | ForEach-Object { "__declspec(dllexport) void $_ (void) {}" }) -join "`n"
Set-Content -Path $cPath -Value $body -Encoding ascii

& cl.exe /nologo /LD /O2 $cPath /link "/OUT:$outPath" /MACHINE:X64 2>&1
if ($LASTEXITCODE -ne 0) { throw 'cl.exe failed to build the nvcuda stub' }

Remove-Item $cPath -Force -ErrorAction SilentlyContinue
Get-ChildItem $Bin -Filter 'nvcuda_stub*' -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
Write-Output "Built stub nvcuda.dll with $($funcs.Count) exports"