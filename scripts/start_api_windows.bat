@echo off
setlocal
cd /d "%~dp0\.."
if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. Run scripts\setup_windows.ps1 first.
  exit /b 1
)
for /f "tokens=1,* delims==" %%A in ('findstr /b "RF_API_KEY=" .env 2^>nul') do set "RF_API_KEY=%%B"
if "%RF_API_KEY%"=="" (
  echo RF_API_KEY is missing. Run setup_windows.ps1 again or configure .env.
  exit /b 1
)
call .venv\Scripts\activate.bat
uvicorn --factory retail_forecast.api.app:create_app --reload --host 127.0.0.1 --port 8000
