# Retail Demand Forecasting & Inventory Optimization
**XGBoost · LSTM · Airflow · FastAPI · Power BI**

End-to-end, production-style system that forecasts retail unit demand, turns the forecast into inventory
decisions (safety stock, reorder point, order-up-to level), serves it in real time over a REST API and publishes an
executive Power BI model — all orchestrated and automated.

## Requirements traceability

| Requirement | Where it is implemented | How to see / verify it |
|---|---|---|
| Demand forecasting system using **XGBoost** | `src/retail_forecast/models/xgb_model.py` | `retail-forecast train`; `tests/test_models_smoke.py` |
| … and **LSTM** | `models/lstm_model.py`, `models/sequences.py` (PyTorch, 56-day look-back, 7-day multi-horizon) | same; per-horizon WAPE in `reports/metrics.json` |
| **Engineered lag, rolling-window and seasonal features** | `features/engineering.py` (lags 7/14/21/28, rolling mean/std/min/max over 7/14/28/56, momentum/volatility, calendar + Fourier seasonality, holidays, SNAP, price) — [feature list](docs/data_dictionary.md) | `tests/test_features.py` (parity + no-leakage) |
| **Improve prediction accuracy** (measurably) | naive baselines, chronological split, rolling-origin back-test, ensemble, WAPE uplift vs naive, promotion gate | `reports/metrics.json`, Power BI page 2 |
| **Automated ETL workflows** | `pipelines/etl.py` + `data/validation.py`; **Airflow** DAGs in `orchestration/dags/` (daily refresh, weekly retrain) | `docker compose up`, Airflow UI :8080 |
| **Real-time predictions via FastAPI REST APIs** | `api/app.py` — `POST/GET /v1/forecast`, `POST /v1/inventory/recommendation`, `/health/*`, `/metrics` | OpenAPI docs at `/docs`; `tests/test_api.py` |
| **Executive Power BI dashboards for inventory planning** | `powerbi/` (star-schema marts, DAX, Power Query, theme, 5-page report spec) + `pipelines/bi_export.py` | `data/marts/*.csv` |
| Inventory optimization | `inventory/policy.py`, `inventory/simulation.py` | `tests/test_inventory.py`, Power BI pages 3–4 |
| Industrial IT standard | typed config, structured logging, CI, Docker (non-root, health checks), registry + gate, API auth, tests, runbook, model card — see below | `docs/` |

## Quick start (local)

### Windows 10/11 (PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1
.\scripts\run_pipeline_windows.bat
```
Then start the API in a second terminal with `.\scripts\start_api_windows.bat`. Open http://127.0.0.1:8000/docs. Run tests with `.\scripts\test_windows.bat`. The setup script creates a virtual environment, installs CPU PyTorch and dependencies, and generates a local `.env` containing a random API key.

### macOS / Linux
```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements/dev.txt && pip install -e .
retail-forecast run-all
uvicorn --factory retail_forecast.api.app:create_app --reload --port 8000
pytest -v
```
The repository ships a **real 1,885-day sample** (`data/sample/daily_sales_sample.csv`, store CA_1 / FOODS, derived from the M5 data),
so the whole pipeline runs out of the box. To use the full Kaggle M5 files set `etl.source_type: m5` and put them in `data/raw/m5/`;
for production feeds drop daily CSVs (`date,sales[,avg_price]`) into `data/raw/incoming/` — ETL upserts them idempotently.

## Docker (API + Airflow + Postgres)
```bash
cp .env.example .env   # replace every CHANGE_ME value with strong random secrets
# On Windows, the setup_windows.ps1 script generates a complete .env automatically.
docker compose build
docker compose --profile tools run --rm pipeline                 # one-off bootstrap: ETL + train + marts
docker compose up -d                                             # API :8000, Airflow :8080
```
Airflow DAGs (unpause them in the UI): `retail_demand_daily` (05:00: ETL → quality gate → Power BI marts → API reload) and
`retail_demand_retrain` (Mon 03:00: ETL → quality gate → train → promotion gate → marts → API reload).

## API
```bash
curl -s -X POST localhost:8000/v1/forecast -H "X-API-Key: $RF_API_KEY" -H "Content-Type: application/json" \
     -d '{"start_date":"2016-04-25","horizon_days":7,"model":"auto"}'
```
```jsonc
{ "model":"ensemble", "run_id":"run_2026…", "history_end_date":"2016-04-24", "total_forecast":20831.4,
  "forecasts":[{"date":"2016-04-25","forecast":2961.0,"lower":2650.3,"upper":3190.8,"is_future":true,
                "store_closed":false,"snap_day":false,"holiday":null,"components":{"xgboost":2970.1,"lstm":2949.8}}, …] }
```
```bash
curl -s -X POST localhost:8000/v1/inventory/recommendation -H "X-API-Key: $RF_API_KEY" -H "Content-Type: application/json" \
     -d '{"on_hand":6000,"on_order":0,"service_level":0.97}'
```
Other endpoints: `GET /v1/forecast` (query form for BI tools), `GET /v1/model`, `GET /health/live|ready`, `GET /metrics` (Prometheus), `POST /admin/reload`.
Auth is an `X-API-Key` header (`RF_API_KEY`). Protected endpoints fail closed with HTTP 503 when no key is configured; only set `RF_ALLOW_INSECURE_DEV=true` for an isolated local test. Never enable that option in shared or deployed environments. Responses carry `X-Request-ID`.
> The numbers in the example above are illustrative. Real values depend on the model you train.

## Power BI
`make export-bi` (also run by Airflow) writes the star schema to `data/marts/`. Follow [`powerbi/README.md`](powerbi/README.md): paste the Power Query
blocks, create the relationships, paste the DAX measures, apply the theme, build the five pages from `powerbi/report_spec.md`.
Demo tables built from baseline forecasts are included in this download (git-ignored) so you can start before training (`model_run_id = baseline_only`).

## Methodology in brief
* **No leakage by construction** — history features for day *t* only see data ≤ *t − 7*; closure days (Dec 25) are cleaned causally and excluded from targets/metrics.
* **Same code for training and serving** (`compute_features`), with a parity test.
* **Chronological evaluation**: train / validation (early stopping, model selection) / untouched test; plus a rolling-origin back-test; baselines (seasonal naive, 4-week mean) always reported. Primary KPI: **WAPE**.
* **Intervals**: empirical 80 % residual quantiles, coverage measured on the test window.
* **Inventory**: periodic-review base-stock policy, `safety stock = z·σ`, EOQ reference, and a lost-sales **policy simulation** that quantifies fill rate / stock-outs / inventory vs a naive forecast.
* Details: [architecture](docs/architecture.md) · [model card](docs/model_card.md) · [data dictionary](docs/data_dictionary.md) · [runbook](docs/runbook.md)

## Configuration
`configs/config.yaml` is the single source of truth. Override anything with env vars: `RF__MODELS__LSTM__ENABLED=false`, `RF__INVENTORY__SERVICE_LEVEL=0.98`, …
Business assumptions in the `inventory:` section (unit cost, order cost, holding rate, margin, lead time) are **placeholders** — replace them with real figures.

## Project layout
```
configs/            central YAML config            orchestration/dags/  Airflow DAGs
src/retail_forecast data · features · models · forecasting · inventory · pipelines · api · cli
tests/              unit + integration tests       powerbi/             DAX, M, theme, report spec
docker/             API & Airflow images           docs/                architecture, model card, runbook
data/{sample,raw,processed,marts}   models/registry   reports/
```

## Quality gates
`ruff` lint · `pytest` with coverage · end-to-end pipeline on the sample data · Airflow DAG import test · Docker image builds (`.github/workflows/ci.yml`), pre-commit hooks, non-root read-only API container with health checks, structured JSON logs, pinned version ranges, no pickled models.

## What changed vs. v1
v1 trained LightGBM, served a Streamlit/FastAPI demo and had no LSTM, orchestration or BI layer. v2 adds the LSTM, Airflow, Power BI assets and inventory optimisation, and fixes correctness issues: train/serve feature skew (the API fabricated lag/price features and used an unsaved label encoder), multi-day forecasts that silently reused stale lags, validation data used for both early stopping and reporting, a threshold-based `is_closed` feature leaking the target, hard-coded relative paths, a Docker health check that needed `curl` in a slim image, pickled models, and unverified accuracy claims in the README. See [CHANGELOG](CHANGELOG.md).

## Known limitations
Single aggregated series (no SKU-level intermittency or stock-out censoring); cost parameters are placeholders; the `.pbix` file itself must be authored in Power BI Desktop from the provided specification; intervals beyond day 7 use a heuristic widening; Airflow is exercised by Docker orchestration but is not installed by the local Windows setup. See the [model card](docs/model_card.md) and [implementation gap register](docs/implementation_gaps.md).

## Industrial multi-store / multi-SKU extension

This repository now includes an additive panel forecasting and Streamlit decision-support layer. See [`docs/industrial/IMPLEMENTATION_GUIDE.md`](docs/industrial/IMPLEMENTATION_GUIDE.md) for setup, API contracts, assumptions and production gates.

Quick start (Windows, existing environment):

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[ml,api,dev,dashboard]"
.\scripts\prepare_industrial_demo.bat
.\scripts\start_dashboard_windows.bat
```

The extension exposes authenticated `/v1/panel/catalog`, `/v1/panel/forecast` and `/v1/panel/inventory/recommendation` endpoints after the demo panel model is generated. The included multi-store/SKU data is synthetic and must not be represented as actual retail data or used for live purchasing. The original single-series API and pipeline remain available.


## Dataset profiling and quality

The industrial demo includes a Dataset Quality dashboard page and generated reports in `docs/reports/`. Run `python scripts/profile_dataset.py` to regenerate the Markdown/JSON report and store/SKU distribution CSVs. The report documents synthetic-data provenance, column definitions, missing values, duplicate keys, IQR outlier candidates, stockouts, store/SKU distributions, split dates and quality checks. It clearly separates the synthetic panel from the M5-derived historical sample.
