# Retail Intelligence Platform — Industrial Upgrade (Option A)

## What changed

This is an additive upgrade. The original single-series pipeline, promoted XGBoost/LSTM/ensemble bundle, `/v1/forecast`, `/v1/inventory/recommendation`, tests and Power BI marts remain in place.

New capabilities:

- Global store/SKU panel dataset with 8 stores × 12 SKUs × 420 days (40,320 rows).
- Global XGBoost panel model (HistGradientBoosting fallback if XGBoost is unavailable).
- Strict final-28-day time holdout, with MAE and WAPE metadata.
- Recursive store/SKU forecasts with date, model inputs, and indicative lower/upper bands.
- Inventory policy supporting supplier lead time, review period, service level, on-order stock, MOQ and pack size.
- Streamlit application with Executive Overview, Demand Forecasting, Inventory Optimization, Business Analytics and Dataset Quality.
- Automated dataset profiler: provenance/licensing notes, full panel data dictionary, missing values, duplicate business keys, IQR outlier candidates, stockout analysis, store/SKU distributions, chronological split guidance and quality checks.
- Downloadable Markdown/JSON quality report plus store/SKU distribution CSVs under `docs/reports/`.
- Additive API endpoints: `GET /v1/panel/catalog`, `POST /v1/panel/forecast`, `POST /v1/panel/inventory/recommendation`.
- PostgreSQL reference schema for stores, products, sales, inventory snapshots, purchase orders, promotions, forecast runs and monitoring.

## Important data truth

The included panel dataset is **synthetic demonstration data**. It deliberately contains a ground-truth demand column and censored observed sales so the stockout problem can be demonstrated safely. Real systems do not normally observe true demand during stockouts. Do not train a production model against `true_demand_demo_only` from a real source because it will not exist. Replace it with an approved lost-sales estimation process or use availability-aware censored-demand methods.

The demo model's test WAPE is a software validation metric on generated data, not a claim about actual retailer performance. Forecast bounds use an illustrative ±18% band and are not statistically calibrated prediction intervals. Replace them with SKU/store/horizon-specific residual calibration before business use.

The current panel forecast holds the last observed price and assumes no future promotion. Integrate the promotion/pricing calendar to model planned interventions. Cold-start SKUs/stores are not yet handled beyond validation errors; add category/store hierarchy fallbacks before production rollout.

## Setup (Windows PowerShell)

From the project root, in the existing `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[ml,api,dev,dashboard]"
.\scripts\prepare_industrial_demo.bat
.\scripts\start_dashboard_windows.bat
```

The first command adds optional packages without uninstalling existing packages. Keep your current `.env`; the panel endpoints use the existing `RF_API_KEY` authentication.

Open Streamlit at `http://localhost:8501`. Keep the existing FastAPI process running separately on port 8000.

## Dataset quality and provenance

Run `python scripts/profile_dataset.py` to regenerate the profiler outputs, or run `scripts\prepare_industrial_demo.bat` to regenerate synthetic data, retrain the panel model and refresh the report. The dashboard includes a Dataset Quality page. The report distinguishes the synthetic store/SKU panel from the separate M5-derived historical sample and warns that generated unconstrained demand/lost-sales fields are demo-only. It reports both a recommended chronological 70/15/15 split and the actual trainer split; the current panel trainer uses a final 28-day test holdout and has no separate validation set.

## Panel API

All `/v1/panel/*` endpoints require `x-api-key` with the same `RF_API_KEY` value as the original API.

### Catalog

`GET http://localhost:8000/v1/panel/catalog`

### Forecast

`POST http://localhost:8000/v1/panel/forecast`

```json
{
  "store_id": "ST01",
  "product_id": "SKU001",
  "horizon_days": 7
}
```

### Inventory recommendation

`POST http://localhost:8000/v1/panel/inventory/recommendation`

```json
{
  "store_id": "ST01",
  "product_id": "SKU001",
  "horizon_days": 14,
  "on_hand": 40,
  "on_order": 10,
  "lead_time_days": 3,
  "review_period_days": 1,
  "service_level": 0.95,
  "unit_cost": 3.25,
  "order_cost": 25,
  "annual_holding_rate": 0.22,
  "moq": 6,
  "pack_size": 6
}
```

The forecast horizon must cover `lead_time_days + review_period_days`.

## Validation

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The original Airflow DAG test remains dependent on Airflow being installed. This add-on does not claim the Airflow scheduler has been deployed or verified.

## Remaining production gates (do not skip)

1. Replace synthetic data with authorized ERP/POS/WMS feeds and data contracts.
2. Build true multi-series historical backtests using rolling-origin splits and compare against seasonal-naive baselines by store, SKU, category and horizon.
3. Develop stockout-aware labels using availability, inventory snapshots, replenishment and lost-sales estimation; validate against business-approved labels.
4. Calibrate prediction intervals from out-of-fold residuals and monitor coverage by horizon and segment.
5. Integrate future price, promotion, holiday, assortment, supplier and lead-time data.
6. Add hierarchical reconciliation (SKU → category → store → region) and cold-start fallbacks.
7. Connect live inventory and purchase orders; validate MOQ, pack size, shelf capacity, expiry and supplier calendars.
8. Add forecast feedback ingestion, WAPE/bias/coverage/drift alerts, model approval, rollback and retraining controls.
9. Deploy PostgreSQL schema after security review; add migrations, least-privilege roles, backups and retention.
10. Deploy Airflow in a real environment with retries, idempotency, secrets, alerting and scheduler health checks.
11. Author and validate the `.pbix` in Power BI Desktop against governed marts. The repository still supplies report specifications and exports, not a finished PBIX file.
12. Load test API/dashboard, run security review, monitor latency/error rates and perform user acceptance testing before production use.

This release is a more complete engineering demonstration, not a certified production system or a substitute for a retailer's operational validation.
