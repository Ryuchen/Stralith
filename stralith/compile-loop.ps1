param([ValidateRange(1,12)][int]$Jobs=7)
$ErrorActionPreference='Stop'
$rev='8220aeb66458df70e1ebe563a994609d6fd36035'
Push-Location "$PSScriptRoot/.."
try {
    $dir="$PWD/build-independent/loop-8220aeb6"
    $src="$dir/src"
    $out="$dir/out"
    git cat-file -e "$rev^{commit}" 2>$null
    if ($LASTEXITCODE) {
        git fetch --no-tags https://github.com/Ryuchen/Stralith.git refs/tags/v0.7.3-loop.8220aeb6
        if ($LASTEXITCODE) {throw 'Loop source unavailable'}
        $fetched=git rev-parse --verify 'FETCH_HEAD^{commit}'
        if ($LASTEXITCODE -or $fetched -ne $rev) {throw 'Unexpected Loop source revision'}
    }
    New-Item -ItemType Directory -Force $src | Out-Null
    git archive --format=tar --output="$dir/loop.tar" $rev
    if ($LASTEXITCODE) {throw 'git archive failed'}
    tar.exe -xf "$dir/loop.tar" -C $src
    if ($LASTEXITCODE) {throw 'source extraction failed'}
    Add-Content "$src/CMakeLists.txt" 'set_property(SOURCE src/kernels/cuda/head_topk.cu src/kernels/cuda/sampler.cu src/models/qwen4exp/kernels/qsa_topk_part.cu APPEND PROPERTY COMPILE_OPTIONS "-I${CMAKE_BINARY_DIR}/../cccl")'
    & "$PSScriptRoot/toolchain.ps1" {
        if (!(Test-Path "$dir/cccl/cub/cub.cuh")) {
            Copy-Item -LiteralPath "$env:CUDA_PATH/include/cccl" -Destination "$dir/cccl" -Recurse -Force
        }
        cmake.exe -S $src -B $out -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120 "-DPython3_EXECUTABLE=$PWD/.venv/Scripts/python.exe"
        if ($LASTEXITCODE) {throw 'Loop configure failed'}
        $tests=@('loop_schedule_test','loop_checkpoint_test','qwen4exp_loop_session_test','loop_kernels_parity','dec_commit_parity')
        cmake.exe --build $out --parallel $Jobs --target basalt @tests
        if ($LASTEXITCODE) {throw 'Loop build failed'}
        ctest.exe --test-dir $out --output-on-failure --no-tests=error -R '^(loop_schedule_test|loop_checkpoint_test|qwen4exp_loop_session_test|loop_kernels_parity|dec_commit_parity_loop)$'
        if ($LASTEXITCODE) {throw 'Loop checks failed'}
        Copy-Item -LiteralPath "$src/bin/basalt.exe" -Destination bin/stralith-loop.exe -Force
    }
} finally { Pop-Location }
