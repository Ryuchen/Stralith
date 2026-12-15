param([Parameter(Mandatory)][scriptblock]$Command)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../build-independent'))
$dev = Join-Path $root 'dev'
$kits = "$dev/sdk"
$ver = '10.0.22621.0'
$vc = "$dev/VC/Tools/MSVC/14.44.35207"
$cuda = "$dev/cuda"
foreach ($path in "$dev/tools/bin/cmake.exe","$dev/tools/bin/ninja.exe","$vc/bin/Hostx64/x64/cl.exe",
                  "$kits/Include/$ver/um/Windows.h","$cuda/bin/nvcc.exe","$cuda/include/cccl/cub/cub.cuh") {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing portable toolchain component: $path" }
}

# Windows x86-64 hashes from NVIDIA's redistrib_13.0.1.json.
function Install-StralithCudaPackage($id, $version, $sha, $archive) {
    $name = "$id-windows-x86_64-$version-archive"
    $zip = Join-Path $root $archive
    if (!(Test-Path -LiteralPath $zip)) {
        $url = "https://developer.download.nvidia.com/compute/cuda/redist/$id/windows-x86_64/$name.zip"
        curl.exe --fail --location --retry 3 --output "$zip.partial" $url
        if ($LASTEXITCODE -or (Get-FileHash "$zip.partial").Hash -ne $sha) { throw "Download failed: $id" }
        Move-Item -LiteralPath "$zip.partial" -Destination $zip
    }
    if ((Get-FileHash -LiteralPath $zip).Hash -ne $sha) { throw "Invalid SHA-256: $zip" }
    $package = [IO.Compression.ZipFile]::OpenRead($zip)
    try {
        foreach ($entry in $package.Entries) {
            if (!$entry.FullName.StartsWith("$name/") -or !$entry.Name) { continue }
            $rel = $entry.FullName.Substring($name.Length+1)
            if ($rel -eq 'LICENSE') { $dest = "$dev/licenses/$id/LICENSE" }
            elseif ($rel -match '^(include/|lib/x64/|bin/x64/)') { $dest = "$cuda/$rel" }
            else { continue }
            if (Test-Path -LiteralPath $dest -PathType Leaf) {
                $stream = $entry.Open()
                try { $expected = (Get-FileHash -InputStream $stream).Hash } finally { $stream.Dispose() }
                if ((Get-FileHash -LiteralPath $dest).Hash -eq $expected) { continue }
            }
            [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($dest)) | Out-Null
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dest, $true)
        }
    } finally { $package.Dispose() }
}

Install-StralithCudaPackage cuda_cudart 13.0.88 48b1a445cbc2b2b468f872bc698a751d763ef5c06bc03ce559af1bc7e23f9345 cudart-official.zip
Install-StralithCudaPackage libcublas 13.0.2.14 b03fd06fb14fa33e27fc441433fe74ccee9738b62c62a08d39960cb0ce9f1d14 blas-official.zip
$vars = @{
    Path="$dev/tools/bin;$vc/bin/Hostx64/x64;$kits/bin/$ver/x64;$cuda/bin;$cuda/bin/x64;$env:Path"
    INCLUDE="$vc/include;$kits/Include/$ver/ucrt;$kits/Include/$ver/shared;$kits/Include/$ver/um;$cuda/include;$cuda/include/cccl"
    LIB="$vc/lib/x64;$kits/Lib/$ver/ucrt/x64;$kits/Lib/$ver/um/x64;$cuda/lib/x64"
    CUDA_PATH=$cuda
    CUDACXX="$cuda/bin/nvcc.exe"
    VCINSTALLDIR="$dev/VC/"
    VCToolsInstallDir="$vc/"
    WindowsSdkDir="$kits/"
    WindowsSDKVersion="$ver/"
    VSCMD_ARG_TGT_ARCH='x64'
    VSCMD_ARG_HOST_ARCH='x64'
    NVCC_PREPEND_FLAGS='--use-local-env'
}
$before = @{}
try {
    foreach ($key in $vars.Keys) {
        $before[$key] = [Environment]::GetEnvironmentVariable($key,'Process')
        [Environment]::SetEnvironmentVariable($key,$vars[$key].Replace('/','\'),'Process')
    }
    & $Command
    foreach ($name in 'cudart64_13.dll','cublas64_13.dll','cublasLt64_13.dll') {
        $target = "$PSScriptRoot/../bin/$name"
        if (!(Test-Path $target) -or (Get-FileHash $target).Hash -ne (Get-FileHash "$cuda/bin/x64/$name").Hash) {
            Copy-Item -LiteralPath "$cuda/bin/x64/$name" -Destination $target -Force
        }
    }
} finally {
    foreach ($key in $before.Keys) { [Environment]::SetEnvironmentVariable($key,$before[$key],'Process') }
}
