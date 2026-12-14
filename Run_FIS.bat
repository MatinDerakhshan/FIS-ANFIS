@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
py -m fis_anfis.run_fis
echo.
echo FIS application has stopped. Press any key to close this window.
pause >nul
