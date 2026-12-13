@echo off
setlocal
cd /d "%~dp0\.."
if exist ".venv\Scripts\python.exe" (".venv\Scripts\python.exe" scripts\export_panel_marts.py) else (py -3.10 scripts\export_panel_marts.py)
if errorlevel 1 exit /b 1
pause
