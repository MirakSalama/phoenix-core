param([Parameter(Mandatory)][string]$Iron,[switch]$Built)
$ErrorActionPreference='Stop'
if(!$IsWindows -or ![Environment]::Is64BitProcess){throw 'Use Windows x64 PowerShell 7'}
foreach($cmd in 'rustc','cargo','python'){ $null=Get-Command $cmd -ErrorAction Stop }
if(!((rustc -Vv | Out-String) -match 'host: x86_64-pc-windows-msvc')){throw 'Require MSVC x64 Rust host'}
function Confirm-FileDigest([string]$File,[string]$Expected){
 if(!(Test-Path -LiteralPath $File -PathType Leaf) -or (Get-FileHash -LiteralPath $File).Hash -ne $Expected){throw "Missing or mismatched prerequisite $File"}
}
$compiler=Get-Content "$PSScriptRoot/compiler.json" -Raw|ConvertFrom-Json -AsHashtable
foreach($key in $compiler.Keys){Confirm-FileDigest (Join-Path $Iron $key) $compiler[$key]}
$ref=Get-Content "$PSScriptRoot/expected.json" -Raw|ConvertFrom-Json -AsHashtable
if($Built){
 foreach($path in "$PSScriptRoot/core/dev/core2/dense-prefill","$PSScriptRoot/run/program/dev/core2/dense-prefill"){
  $m=Get-Content "$path/streams.json" -Raw|ConvertFrom-Json -AsHashtable
  if($m.tag -cne $ref.tag -or ($m.signature -join ',') -cne ($ref.signature -join ',') -or $m.streams.Count -ne 21){throw 'A3 contract mismatch'}
  foreach($k in $ref.streams.Keys){
   if($ref.streams[$k] -ne $m.streams[$k]){throw "Stream metadata mismatch $k"}
   Confirm-FileDigest "$path/$k.bin" $ref.streams[$k]
  }
  Confirm-FileDigest "$path/layer.xclbin" $m.binary
  if($digest -and $digest -ne $m.binary){throw 'Staged image differs from compiled image'}
  $digest=$m.binary
 }
 Confirm-FileDigest "$PSScriptRoot/run/phoenix-core.exe" (Get-FileHash "$PSScriptRoot/out/host/release/phoenix-core.exe").Hash
 Write-Output "A3 program signature and 21 streams match. Local XCLBIN $digest"
}
Write-Output 'Build prerequisite fingerprints OK. Validate on this host before use.'
