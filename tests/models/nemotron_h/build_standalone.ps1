# tests/models/nemotron_h/build_standalone.ps1 - build and run the Mamba2 core parity test OUTSIDE the repo build.
#
# Nothing is written into the repository: objects and executables go to -OutDir (default under $env:TEMP).  The
# script uses the Windows dev toolchain kept in build-independent/dev (MSVC cl.exe + CUDA 13 nvcc) so the test can
# be reproduced without configuring the full Stralith CMake build.  For the CMake hooks see README.md here.
#
#   pwsh tests/models/nemotron_h/build_standalone.ps1                 # CPU reference + CUDA parity, no bench
#   pwsh tests/models/nemotron_h/build_standalone.ps1 -Bench         # ... plus the full-geometry micro-benchmark
#   pwsh tests/models/nemotron_h/build_standalone.ps1 -CpuOnly       # CPU-only build (no CUDA headers needed)
param(
    [string]$DevRoot = (Join-Path $PSScriptRoot '..\..\..\build-independent\dev'),
    [string]$OutDir = (Join-Path $env:TEMP 'nemotron_mamba2_build'),
    [switch]$CpuOnly,
    [switch]$Bench
)

$ErrorActionPreference = 'Stop'
$dev = (Resolve-Path -LiteralPath $DevRoot).Path
$kits = Join-Path $dev 'sdk'
$vc = Get-ChildItem (Join-Path $dev 'VC\Tools\MSVC') -Directory | Sort-Object Name -Descending | Select-Object -First 1
$sdk = Get-ChildItem (Join-Path $kits 'Include') -Directory | Sort-Object Name -Descending | Select-Object -First 1
$cuda = Join-Path $dev 'cuda'
$ver = $sdk.Name
if (-not $vc -or -not $sdk) { throw "dev toolchain not found under $dev" }

$env:Path = (Join-Path $dev 'tools\bin') + ';' + (Join-Path $vc.FullName 'bin\Hostx64\x64') + ';' +
            (Join-Path $kits "bin\$ver\x64") + ';' + (Join-Path $cuda 'bin') + ';' + (Join-Path $cuda 'bin\x64') + ';' + $env:Path
$env:INCLUDE = (Join-Path $vc.FullName 'include') + ';' + (Join-Path $kits "Include\$ver\ucrt") + ';' +
               (Join-Path $kits "Include\$ver\shared") + ';' + (Join-Path $kits "Include\$ver\um") + ';' +
               (Join-Path $cuda 'include') + ';' + (Join-Path $cuda 'include\cccl')
$env:LIB = (Join-Path $vc.FullName 'lib\x64') + ';' + (Join-Path $kits "Lib\$ver\ucrt\x64") + ';' +
           (Join-Path $kits "Lib\$ver\um\x64") + ';' + (Join-Path $cuda 'lib\x64')
$env:CUDA_PATH = $cuda

$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..')).Path
$k = Join-Path $root 'src\models\nemotron_h\kernels'
$t = Join-Path $root 'tests\models\nemotron_h'
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

function Invoke-Checked([string]$exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "$exe failed with exit code $LASTEXITCODE" }
}

Push-Location $OutDir
try {
    # host reference + CPU-only test
    Invoke-Checked 'cl.exe' @('/nologo', '/std:c++17', '/O2', '/EHsc', '/W4', "/I$k", '/c', "$k\mamba2_reference.cpp",
                               "/Fo$OutDir\mamba2_reference.obj")
    Invoke-Checked 'cl.exe' @('/nologo', '/std:c++17', '/O2', '/EHsc', '/W4', "/I$k", "/I$t", '/c', "$t\mamba2_parity.cpp",
                               "/Fo$OutDir\mamba2_parity_cpu.obj")
    Invoke-Checked 'link.exe' @('/nologo', "/OUT:$OutDir\mamba2_parity_cpu.exe", "$OutDir\mamba2_parity_cpu.obj",
                                "$OutDir\mamba2_reference.obj")
    & "$OutDir\mamba2_parity_cpu.exe"
    if ($LASTEXITCODE -ne 0) { throw "CPU parity test failed with exit code $LASTEXITCODE" }

    if (-not $CpuOnly) {
        # CUDA kernels + CUDA-enabled test
        if (-not (Test-Path (Join-Path $cuda 'bin\nvcc.exe'))) { throw "nvcc not found under $cuda" }
        Invoke-Checked 'nvcc.exe' @('-std=c++17', '-O2', '-arch=sm_120', '-Xcompiler', '/W4 /EHsc', "-I$k", '-c',
                                    "$k\mamba2.cu", '-o', "$OutDir\mamba2.obj")
        Invoke-Checked 'cl.exe' @('/nologo', '/std:c++17', '/O2', '/EHsc', '/W4', '/DMAMBA2_PARITY_CUDA', "/I$k", "/I$t",
                                  '/c', "$t\mamba2_parity.cpp", "/Fo$OutDir\mamba2_parity_cuda.obj")
        Invoke-Checked 'nvcc.exe' @('-arch=sm_120', '-o', "$OutDir\mamba2_parity_cuda.exe", "$OutDir\mamba2_parity_cuda.obj",
                                    "$OutDir\mamba2_reference.obj", "$OutDir\mamba2.obj")
        if ($Bench) { & "$OutDir\mamba2_parity_cuda.exe" --bench } else { & "$OutDir\mamba2_parity_cuda.exe" }
        if ($LASTEXITCODE -ne 0) { throw "CUDA parity test failed with exit code $LASTEXITCODE" }
    }
    Write-Host "artifacts are in $OutDir (outside the repository)"
} finally {
    Pop-Location
}
