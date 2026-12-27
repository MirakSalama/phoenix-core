param([Parameter(Mandatory)][string]$Model)
$ErrorActionPreference='Stop'
if(![Environment]::Is64BitProcess -or !$IsWindows -or $PSVersionTable.PSVersion.Major -lt 7){throw 'Use PowerShell 7 x64 on Windows'}
$smi="$env:SystemRoot/System32/AMD/xrt-smi.exe"
if(!(Test-Path $smi)){throw 'Missing AMD XRT diagnostics'}
$x=& $smi --version|Out-String
if($x -notmatch '15e6319be8de1e76a6150111a3861729e988fdb5' -or $x -notmatch '1\.5\.5\.391'){throw 'Need verified XRT 2.21 and firmware 1.5.5.391'}
$x=& $smi examine --report platform --report aie-partitions|Out-String
if($x -notmatch 'Power Mode\s*:\s*Performance' -or $x -notmatch 'NPU Phoenix' -or $x -notmatch 'No hardware contexts running'){throw 'Require idle NPU Phoenix in Performance mode'}
$f=Get-Item -LiteralPath $Model
$files=if($f.PSIsContainer){Get-ChildItem -LiteralPath $f.FullName -Filter '*.gguf' -File -Recurse}else{$f}
foreach($g in $files){
 if($g.Length -eq 491400032 -and (Get-FileHash -LiteralPath $g.FullName).Hash -eq '74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db'){return $g.FullName}
}
throw 'Missing exact Qwen2.5 0.5B Instruct Q4_K_M GGUF. Check SHA-256.'
