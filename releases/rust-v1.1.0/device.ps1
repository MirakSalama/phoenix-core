param([Parameter(Mandatory)][string]$Iron,[Parameter(Mandatory)][string]$Scratch)
$Scratch=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Scratch)
if($Scratch -match "\s" -or (Test-Path $Scratch)){throw "Peano requires a new scratch directory without spaces"}
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$toolchain=(Resolve-Path $Iron).Path
Set-Location $PSScriptRoot
$site="$toolchain/mlir-aie/ironenv/Lib/site-packages"
$env:MLIR_AIE_INSTALL_DIR="$site/mlir_aie"
$env:PEANO_INSTALL_DIR="$site/llvm-aie"
$env:XRT_ROOT="$toolchain/xrt_sdk/xrt"
$env:PYTHONPATH="$site;$site/mlir_aie/python;$env:XRT_ROOT/python"
$env:PYTHONNOUSERSITE='1'
$env:PATH="$toolchain/python313;$toolchain/python313/Library/bin;$env:MLIR_AIE_INSTALL_DIR/bin;$env:MLIR_AIE_INSTALL_DIR/lib;$env:XRT_ROOT;$env:XRT_ROOT/lib;$env:SystemRoot/System32/AMD;$env:PATH"
$env:NPU_CACHE_HOME=$Scratch
$env:NPU2='0'
foreach($file in "$toolchain/python313/python.exe","$site/mlir_aie-1.4.3.dist-info/METADATA","$site/llvm-aie/bin/clang.exe","$env:XRT_ROOT/lib/xrt_coreutil.lib"){
 if(!(Test-Path $file)){throw "Missing build prerequisite $file"}
}
if((Test-Path core/dev)){throw 'Use a fresh source directory, with no compiler cache or generated programs'}
$vs=Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio/Installer/vswhere.exe'
$dev=& $vs -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find 'Common7/Tools/Launch-VsDevShell.ps1'|Select-Object -First 1
if(!$dev){throw 'MSVC x64 tools required'}
& $dev -Arch amd64 -HostArch amd64 -SkipAutomaticLocation|Out-Null
Set-Location "$PSScriptRoot/core"
& "$toolchain/python313/python.exe" -Bu dense_b/build.py
$src='dev/core2/dense-b'
$ref=Get-Content ../expected.json -Raw|ConvertFrom-Json
$m=Get-Content "$src/streams.json" -Raw|ConvertFrom-Json
if($ref.tag -cne $m.tag -or ($ref.signature -join ',') -cne ($m.signature -join ',') -or $m.streams.psobject.properties.Name.Count -ne 22){throw 'Different A3 source or device configuration'}
foreach($item in $ref.streams.psobject.properties){
 if($m.streams.($item.Name) -ne $item.Value -or (Get-FileHash "$src/$($item.Name).bin").Hash -ne $item.Value){throw "Different instruction stream $($item.Name)"}
}
if((Get-FileHash "$src/layer.xclbin").Hash -ne $m.binary){throw 'Invalid local xclbin'}
Rename-Item -LiteralPath $src -NewName dense-prefill
"22 streams and 3 CDOs match Fusion. Local image $($m.binary)"
