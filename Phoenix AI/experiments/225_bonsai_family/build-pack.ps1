$ErrorActionPreference='Stop'
$vswhere=Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio/Installer/vswhere.exe'
$dev=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find 'Common7/Tools/Launch-VsDevShell.ps1'|Select-Object -First 1
& $dev -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Null
Set-Location $PSScriptRoot
& cl.exe /nologo /LD /MT /O2 /EHsc /std:c++17 pack.cpp /link /out:pack.dll
if($LASTEXITCODE){throw 'Repacker compile failed'}
