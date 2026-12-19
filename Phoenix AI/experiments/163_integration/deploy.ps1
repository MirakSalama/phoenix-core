$ErrorActionPreference='Stop'
$exp=Split-Path $PSScriptRoot
. "$exp/122_bionic_combined/runtime/roots.ps1"
$name="phoenix-lfm3-int8-win-x86_64-avx2-0.7.1"
$dest=Join-Path (Get-PhoenixBackendRoot) $name
if(Test-Path -LiteralPath $dest){throw 'Existing pack preserved'}
$src=Join-Path $PSScriptRoot $name
function Confirm-Copy($from,$to){
    if((Get-FileHash -LiteralPath $from).Hash -ne (Get-FileHash -LiteralPath $to).Hash){throw "Mismatch $from"}
}
$portable=Get-Content "$src/portable.txt" -First 1
foreach($f in @('lfm3_x8_chat.py','phoenix_batch.py') + @(Get-ChildItem "$exp/lfm3_int8" -File |ForEach-Object {"lfm3_int8/$($_.Name)"})){
    Confirm-Copy "$exp/$f" "$portable/experiments/$f"
}
if((Get-Content "$PSScriptRoot/local.log" -Tail 1) -ne 'stream pass'){throw 'Missing validation'}
$stage=Join-Path (Split-Path $dest -Parent | Split-Path -Parent) ("stage-"+[guid]::NewGuid())
Copy-Item -LiteralPath $src -Destination $stage -Recurse
$files=Get-ChildItem $src -File -Recurse
foreach($f in $files){Confirm-Copy $f.FullName (Join-Path $stage $f.FullName.Substring($src.Length+1))}
[IO.Directory]::Move($stage,$dest)
Write-Output "Verified portable files and $($files.Count) Bionic files. Side-by-side copy complete."
