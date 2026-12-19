param([ValidateRange(1,12)][int]$Jobs=7)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/.."
try {
    if (!(Test-Path .venv/Scripts/python.exe)) {
        & "$env:USERPROFILE/.local/bin/uv.exe" sync --frozen --no-dev --python 3.12
        if ($LASTEXITCODE) {throw 'uv sync failed'}
    }
    & "$PSScriptRoot/toolchain.ps1" {
        New-Item -ItemType Directory -Force build-independent/main | Out-Null
        if (!(Test-Path build-independent/main/cccl/cub/cub.cuh)) {
            Copy-Item -LiteralPath "$env:CUDA_PATH/include/cccl" -Destination build-independent/main/cccl -Recurse -Force
        }
        cmake.exe -S . -B build-independent/main -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DSTRALITH_PYTHON_ENV=OFF -DBUILD_TESTING=OFF -DSTRALITH_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120 "-DPython3_EXECUTABLE=$PWD/.venv/Scripts/python.exe" -DSTRALITH_LOCAL=ON
        if ($LASTEXITCODE) {throw 'configure failed'}
        cmake.exe --build build-independent/main --parallel $Jobs --target stralith stralith-vision stralith-bench
        if ($LASTEXITCODE) {throw 'build failed'}
    }
} finally { Pop-Location }
