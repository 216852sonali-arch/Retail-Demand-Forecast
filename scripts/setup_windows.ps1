$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    throw 'Python Launcher not found. Install Python 3.10 or 3.11 and enable the Python Launcher.'
}
py -3.10 --version
if (-not (Test-Path '.venv')) { py -3.10 -m venv .venv }
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
& $python -m pip install --upgrade pip
& $python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements/dev.txt
& $python -m pip install -e .

if (-not (Test-Path '.env')) {
    $apiKey = & $python -c "import secrets; print(secrets.token_urlsafe(36))"
    $airflowFernet = & $python -c "import base64,secrets; print(base64.urlsafe_b64encode(secrets.token_bytes(32)).decode())"
    $airflowSecret = & $python -c "import secrets; print(secrets.token_urlsafe(48))"
    $postgresPassword = & $python -c "import secrets; print(secrets.token_urlsafe(32))"
    $airflowPassword = & $python -c "import secrets; print(secrets.token_urlsafe(32))"
    @(
      "RF_API_KEY=$apiKey", 'RF_LOG_LEVEL=INFO', 'RF_CORS_ORIGINS=', 'RF_ALLOW_INSECURE_DEV=false',
      'AIRFLOW_UID=50000', "AIRFLOW_FERNET_KEY=$airflowFernet", "AIRFLOW_SECRET_KEY=$airflowSecret",
      'AIRFLOW_ADMIN_USER=admin', "AIRFLOW_ADMIN_PASSWORD=$airflowPassword", "POSTGRES_PASSWORD=$postgresPassword"
    ) | Set-Content -Encoding ascii '.env'
    Write-Host 'Created .env with random API and Airflow/Postgres secrets.' -ForegroundColor Green
}
Write-Host 'Setup complete. Next run scripts\run_pipeline_windows.bat' -ForegroundColor Green
