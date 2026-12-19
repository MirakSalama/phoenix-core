# Start the OpenAI-compatible NPU server for opencode.
# Usage:
#   .\start.ps1                 # LFM2.5 230M, port 8645
#   .\start.ps1 -Model 350m     # or lfm3 / gemma4
param(
    [ValidateSet('auto', '230m', '350m', 'lfm3', 'gemma4')]
    [string]$Model = '230m',
    [int]$Port = 8645,
    [string]$PhoenixHome = 'D:\Dev\NPU_usage\Phoenix AI'
)
$ErrorActionPreference = 'Stop'
$python = Join-Path $PhoenixHome 'dist\Phoenix-AI-Portable-win-x64\App\runtime\python\python.exe'
& $python -B -X utf8 (Join-Path $PSScriptRoot 'server.py') --model $Model --port $Port
exit $LASTEXITCODE
