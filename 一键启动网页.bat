@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0engine\sgs.ps1" open-4090 %*
if errorlevel 1 (
  echo Failed to start the web app. Check the error above.
  pause
  exit /b 1
)
