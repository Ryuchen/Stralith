# Run in a child PowerShell so the build settings stay local.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$build = if ($env:STRALITH_BUILD_HOME) { $env:STRALITH_BUILD_HOME } else { Join-Path $env:LOCALAPPDATA 'Stralith\launcher-build' }
$llvm = Join-Path $build 'llvm-mingw-20261202-ucrt-x86_64\bin'
$toolchain = 'stable-x86_64-pc-windows-gnu'
if ((Test-Path -LiteralPath "$build\rustup\toolchains\$toolchain") -and
    (Test-Path -LiteralPath "$llvm\x86_64-w64-mingw32-gcc.exe") -and
    (Test-Path -LiteralPath "$build\shaders\quad_vs.cso")) {
    $env:RUSTUP_HOME = "$build\rustup"
    $env:CARGO_HOME = "$build\cargo"
    $env:CARGO_TARGET_DIR = "$build\target"
    $env:RUSTUP_TOOLCHAIN = $toolchain
    $env:Path = "$llvm;$build\cargo\bin;$env:Path"
    $env:CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER = "$llvm\x86_64-w64-mingw32-gcc.exe"
    $env:RUSTFLAGS = '-Clink-self-contained=yes'
    $env:RUST_MIN_STACK = '33554432'
    $env:CC = 'x86_64-w64-mingw32-clang'
    $env:CXX = 'x86_64-w64-mingw32-clang++'
    $env:AR = 'llvm-ar'
    # Precompiled from the HLSL in the pinned gpui-pre-d3d11 0.3.16 crate.
    $env:GPUI_SHADERS_DIR = "$build\shaders"
}
cargo build --locked --release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cargo test --locked --release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$target = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { 'target' }
Copy-Item -LiteralPath "$target\release\stralith-launcher.exe" -Destination "$root\Stralith-Launcher.exe"
