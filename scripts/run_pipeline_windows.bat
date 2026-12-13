@echo off
setlocal
cd /d "%~dp0\.."
if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. Run: powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
  exit /b 1
)
call .venv\Scripts\activate.bat
python -m retail_forecast run-all
if errorlevel 1 (
  echo Pipeline failed. Review the error above and logs.
  exit /b 1
)
echo Pipeline completed. Models, reports and Power BI CSV marts are ready.
pause
