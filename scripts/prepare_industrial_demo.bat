@echo off
setlocal
cd /d "%~dp0\.."
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" scripts\prepare_industrial_demo.py
) else (
  py -3.10 scripts\prepare_industrial_demo.py
)
if errorlevel 1 exit /b 1
pause
