# Adapted from Phoenix Core Phase D. Use only local .NET globalization data.
# Fail on platform drift. Never silently substitute a different vocabulary.
$ErrorActionPreference='Stop'
$dest=Join-Path $PSScriptRoot 'core/dense_b/currency_names.json'
$pin='3346be039a6f366cdd0dbff714bd3f48ff0a5358d306af2b749bc7bdd90cb554'
if(Test-Path -LiteralPath $dest){
 if((Get-FileHash -LiteralPath $dest).Hash -ne $pin){throw 'Unexpected local currency map. Use an empty tree.'}
 return
}
# Offline spelling and code pairs only. Do not include any country keys.
$items = [Globalization.CultureInfo]::GetCultures('SpecificCultures') | ForEach-Object {
    try { [Globalization.RegionInfo]::new($_.Name) } catch [ArgumentException] { }
}
$codes = [ordered]@{}
$items | Group-Object CurrencyEnglishName | Sort-Object Name | ForEach-Object {
    $symbols = @($_.Group.ISOCurrencySymbol | Sort-Object -Unique)
    if ($symbols.Count -eq 1 -and $symbols[0] -cmatch '^[A-Z]{3}$' -and $symbols[0] -ne 'XXX') {
        $codes[$_.Name.ToLowerInvariant()] = $symbols[0]
    }
}
$json=($codes | ConvertTo-Json) + [Environment]::NewLine
$bytes=[Text.Encoding]::UTF8.GetBytes($json)
$actual=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes))
if($actual -ne $pin){throw 'Region data differs from DP1. Check Windows locale and PowerShell version. Do not substitute a table.'}
$out=[IO.File]::Open($dest,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write)
try { $out.Write($bytes) } finally { $out.Dispose() }
