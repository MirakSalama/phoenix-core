@echo off
setlocal
set "PHOENIX_CORE_HOME=%~dp0."
if not exist "%~dp0dev\winui\PhoenixAI.exe" (
    echo Build the Phoenix AI preview first.
    exit /b 1
)
start "" /D "%~dp0dev\winui" "%~dp0dev\winui\PhoenixAI.exe"
endlocal
