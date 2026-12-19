param([ValidateSet('wide8','eight','sixteen','twenty','all')][string]$Step='all')
$ErrorActionPreference='Stop'
$toolchain=(Resolve-Path "$PSScriptRoot/../../cache/iron").Path
$site="$toolchain/mlir-aie/ironenv/Lib/site-packages"
$env:MLIR_AIE_INSTALL_DIR="$site/mlir_aie"
$env:PEANO_INSTALL_DIR="$site/llvm-aie"
$env:XRT_ROOT="$toolchain/xrt_sdk/xrt"
$env:PYTHONPATH="$site;$site/mlir_aie/python;$env:XRT_ROOT/python"
$env:PATH="$toolchain/python313;$toolchain/python313/Library/bin;$env:MLIR_AIE_INSTALL_DIR/bin;$env:MLIR_AIE_INSTALL_DIR/lib;$env:XRT_ROOT;$env:XRT_ROOT/lib;C:/Windows/System32/AMD;$env:PATH"
$env:NPU_CACHE_HOME=Join-Path (Resolve-Path "$PSScriptRoot/../../..").Path "cache-npu-experiments/214_lfm2_vl"
$env:NPU2='0'
$vswhere=Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio/Installer/vswhere.exe'
$devShell=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find 'Common7/Tools/Launch-VsDevShell.ps1' | Select-Object -First 1
& $devShell -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Null
foreach ($target in 'wide8','eight','sixteen','twenty') {
    if ($Step -ne 'all' -and $target -ne $Step) {continue}
    & "$toolchain/python313/python.exe" -B "$PSScriptRoot/chains.py" $target *> "$PSScriptRoot/$target.log"
    if ($LASTEXITCODE -ne 0) {Get-Content "$PSScriptRoot/$target.log" -Tail 9; exit $LASTEXITCODE}
    Get-Content "$PSScriptRoot/$target.log" -Tail 2
}



