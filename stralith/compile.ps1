param([ValidateRange(1,12)][int]$Jobs=7)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/.."
try {
    if (!(Test-Path .venv/Scripts/python.exe)) {
        & "$env:USERPROFILE/.local/bin/uv.exe" sync --frozen --no-dev --python 3.12
        if ($LASTEXITCODE) {throw 'uv sync failed'}
    }
    & G:/Basalt/experiments/mxfp8/with-dev.ps1 {
        New-Item -ItemType Directory -Force build-local | Out-Null
        if (!(Test-Path build-local/cccl/cub/cub.cuh)) {
            Copy-Item -LiteralPath "$env:CUDA_PATH/include/cccl" -Destination build-local/cccl -Recurse -Force
        }
        cmake.exe -S . -B build-local -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=OFF -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120 "-DPython3_EXECUTABLE=$PWD/.venv/Scripts/python.exe" -DSTRALITH_LOCAL=ON
        if ($LASTEXITCODE) {throw 'configure failed'}
        cmake.exe --build build-local --parallel $Jobs --target basalt basalt-vision basalt-bench
        if ($LASTEXITCODE) {throw 'build failed'}
        foreach ($name in 'cudart64_13.dll','cublas64_13.dll','cublasLt64_13.dll') {
            $dll = Get-Command $name -CommandType Application | Select-Object -First 1
            Copy-Item -LiteralPath $dll.Source -Destination bin -Force
        }
    }
} finally { Pop-Location }
