@echo off
setlocal
cd /d "%~dp0\.."
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m streamlit run dashboard\app.py
) else (
  py -3.10 -m streamlit run dashboard\app.py
)
