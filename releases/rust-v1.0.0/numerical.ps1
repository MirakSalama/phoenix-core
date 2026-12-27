param([Parameter(Mandatory)][string]$Model)
$ErrorActionPreference='Stop'
$env:PHOENIX_MODEL=& "$PSScriptRoot/check.ps1" -Model $Model
$t=@(Get-ChildItem "$PSScriptRoot/out/host/release/deps/phoenix_core-*.exe" | Where-Object {(& $_.FullName --list|Out-String) -match 'paired_trace:'})
if($t.Count -ne 1){throw 'Need one clean worker test build'}
& $t[0].FullName --ignored --test-threads=1 --nocapture attention_ paired_
if($LASTEXITCODE){throw 'NPU numerical gate failed'}
