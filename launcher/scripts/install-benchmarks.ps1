# Fetch only the question banks. The launcher never downloads or runs evaluation code.
[CmdletBinding()]
param([string]$SourceDirectory)
$ErrorActionPreference = "Stop"
$revision = "ac72c2f80a8d4d4888c8d7765382e117b39c8361"
$hashes = @{
    arc_challenge = "70FF7886FE1A1D4A9339E3DFCB4FBED97FB02D07706C1ACF1FCF7DE79AE2B3BD"
    gsm8k_test = "752ADC99F23132275139F1F7BE57126B08735A55DAF0C56859EE6DF70ABAFBAC"
    cmmlu_test = "84D296DD9DFAA0885E5840D4B84DCE38FFA27C0FE7C3BEE5AEDE66BE25BA8455"
    mmlu_test = "903179CA496C3A80683685A3E4BCEC761D2826DF64682892CDE15DEF955F6E7D"
}
$root = Join-Path $env:LOCALAPPDATA "Stralith/benchmarks"
New-Item -ItemType Directory -Force -Path $root | Out-Null
foreach ($name in $hashes.Keys) {
    $file = "$name.jsonl"
    $dst = Join-Path $root $file
    if ((Test-Path -LiteralPath $dst) -and (Get-FileHash -LiteralPath $dst).Hash -eq $hashes[$name]) { continue }
    $tmp = Join-Path $root ([IO.Path]::GetRandomFileName())
    try {
        if ($SourceDirectory) {
            Copy-Item -LiteralPath (Join-Path $SourceDirectory $file) -Destination $tmp
        } else {
            Invoke-WebRequest "https://raw.githubusercontent.com/jundot/omlx/$revision/omlx/eval/data/$file" -OutFile $tmp
        }
        if ((Get-FileHash -LiteralPath $tmp).Hash -ne $hashes[$name]) { throw "Checksum mismatch for $file" }
        Move-Item -LiteralPath $tmp -Destination $dst -Force
        Write-Output "Installed $dst"
    } finally {
        if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp }
    }
}
