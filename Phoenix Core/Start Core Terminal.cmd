@echo off
setlocal
if not defined PHOENIX_CORE_PORT if not exist "%~dp0..\Phoenix AI\dist\Phoenix-AI-Portable-win-x64\App\phoenix-core-1.0" set "PHOENIX_CORE_PORT=8645"
if not defined PHOENIX_CORE_D1 set "PHOENIX_CORE_D1=1"
set "PHOENIX_MAX_AUTONOMY=guided"
python -B "%~dp0..\Phoenix AI\apps\phoenix_terminal\cli.py" %*
exit /b %ERRORLEVEL%
