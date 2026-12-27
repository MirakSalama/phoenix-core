param([Parameter(Mandatory)][string]$Xrt,[switch]$Check,[switch]$Online)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$env:XRT_ROOT=(Resolve-Path $Xrt).Path
$vs=Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio/Installer/vswhere.exe'
$dev=& $vs -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find 'Common7/Tools/Launch-VsDevShell.ps1'|Select-Object -First 1
if(!$dev){throw 'Install MSVC x64 Build Tools first'}
& $dev -Arch amd64 -HostArch amd64 -SkipAutomaticLocation|Out-Null
& "$PSScriptRoot/currency.ps1"
Set-Location "$PSScriptRoot/core/execution"
if(!(Test-Path "$env:XRT_ROOT/lib/xrt_coreutil.lib")){throw 'Provide the Windows XRT SDK root'}
$prog='../dev/core2/dense-prefill'
$m=Get-Content "$prog/streams.json" -Raw | ConvertFrom-Json
$ref=Get-Content ../../expected.json -Raw|ConvertFrom-Json
if(($ref.signature -join ',') -cne ($m.signature -join ',') -or $m.tag -cne $ref.tag -or (Get-FileHash "$prog/layer.xclbin").Hash -ne $m.binary -or $m.streams.psobject.properties.Name.Count -ne 22){throw 'Rebuild the device programs first'}
foreach($k in $ref.streams.psobject.properties){
 if($m.streams.($k.Name) -ne $k.Value -or (Get-FileHash "$prog/$($k.Name).bin").Hash -ne $k.Value){throw "Invalid stream $($k.Name)"}
}
$env:CARGO_INCREMENTAL='0'
$env:CARGO_BUILD_JOBS='4'
$env:CARGO_ENCODED_RUSTFLAGS=@("--remap-path-prefix=$PSScriptRoot=source","--remap-path-prefix=$env:USERPROFILE=local",'-C','link-arg=/DEBUG:NONE','-C','link-arg=/Brepro') -join [char]31
$target="$PSScriptRoot/out/host"
$opts=@('--locked','--release','--target-dir',$target,'--features','portable,dense-prefill,incremental-text','--bin','phoenix-core')
if(!$Online){$opts+='--offline'}
if($Check){ & cargo check @opts --tests;exit $LASTEXITCODE }
if(Test-Path ../../run){throw 'Keep existing validation intact. Use a fresh tree.'}
& cargo test @opts --lib
& cargo build @opts
foreach($r in '../../run',"$target/release/deps"){
 $p="$r/program/dev/core2"
 $null=New-Item -ItemType Directory -Force $p
 Copy-Item $prog $p -Recurse
}
Copy-Item "$target/release/phoenix-core.exe" ../../run/
Get-FileHash ../../run/phoenix-core.exe
