@echo off
setlocal
set "PYTHONPATH=%~dp0..\src"
"%~dp0..\.venv\Scripts\python.exe" -m multicam.four_camera %*
exit /b %ERRORLEVEL%
