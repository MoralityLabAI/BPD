param(
    [Parameter(Mandatory=$true)][ValidateSet('train','evaluation')][string]$Phase,
    [Parameter(Mandatory=$true)][string]$OldWorkspace
)
$ErrorActionPreference = 'Stop'
$sprint = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$work = Join-Path $sprint 'work/swl-local'
$inputRows = Join-Path $work "inputs-$Phase.jsonl"
$trace = Join-Path $work "sq-$Phase.lens"
if (Test-Path -LiteralPath $trace) { throw "Refusing to overwrite $trace" }
if ($Phase -eq 'evaluation') {
    foreach ($file in @('frozen/frozen.json','feature-selection.json','capture-train-calibration-manifest.json')) {
        if (-not (Test-Path -LiteralPath (Join-Path $sprint "outputs/swl01/local/$file"))) { throw "Missing $file" }
    }
}
$rows = Get-Content -LiteralPath $inputRows | ForEach-Object { $_ | ConvertFrom-Json }
$rows | ForEach-Object { $_.input_ids -join ',' } | Set-Content -LiteralPath (Join-Path $work "sq-$Phase.tokens") -Encoding ascii
function To-WslPath([string]$WindowsPath) {
    $path = $WindowsPath.Replace('\','/')
    return '/mnt/' + $path.Substring(0,1).ToLower() + $path.Substring(2)
}
$linuxWork = To-WslPath $work
$linuxOld = To-WslPath (Resolve-Path -LiteralPath $OldWorkspace).Path
$binary = "$linuxOld/work/squid-batch-build/bin/squid5090"
$runArgs = @('-d','Ubuntu-24.04','-u','root','--','env','-u','SQUID_OVERLAY','-u','SQUID_EXPERT_TRACE',
    'LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/wsl/lib',"SQUID_LENS_TRACE=$linuxWork/sq-$Phase.lens",
    $binary,'batch-generate','/opt/squid5080/model','--tokens-file',"$linuxWork/sq-$Phase.tokens",
    '--mode','nvfp4','--embed-host','--ctx','1024','--kv','fp8','--mtp','0','--temp','0','--seed','7124','--max-tokens','1')
$watch = [Diagnostics.Stopwatch]::StartNew()
& wsl.exe @runArgs *> (Join-Path $work "sq-$Phase.log")
$exitCode = $LASTEXITCODE
[ordered]@{exit_code=$exitCode; seconds=$watch.Elapsed.TotalSeconds; phase=$Phase; args=$runArgs} |
    ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $work "sq-$Phase-run.json") -Encoding utf8
exit $exitCode
