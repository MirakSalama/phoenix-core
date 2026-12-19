@echo off
setlocal
if not defined PHOENIX_CORE_PORT set "PHOENIX_CORE_PORT=8645"
set "PHOENIX_CORE_D1=0"
set "PHOENIX_MAX_AUTONOMY=guided"
python -B "%~dp0..\Phoenix AI\apps\phoenix_terminal\cli.py" %*
exit /b %ERRORLEVEL%
