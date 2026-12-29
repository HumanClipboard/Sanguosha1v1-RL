@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
python "%~dp0record_match.py" %*
echo.
pause
