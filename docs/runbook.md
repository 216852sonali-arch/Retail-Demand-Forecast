# Operations runbook

| Symptom | Likely cause | Action |
|---|---|---|
| DAG `extract_transform_load` fails with *data quality failed* | gap / duplicate / negative values / stale feed | read `data/processed/_manifest.json` or the task log; fix the feed in `data/raw/incoming/` and re-run. The previous `daily_sales.csv` is untouched (writes are atomic, validation precedes load). |
| `train_and_register` ends with "not promoted" | candidate did not beat naive by 5 % or is > 2 % worse than production | expected safety behaviour; production keeps serving. Inspect `reports/metrics.json`; adjust features/params or the gate thresholds in `configs/config.yaml`. |
| API `/health/ready` = 503 | no promoted model, missing `data/processed`, or torch missing | `retail-forecast run-all`; check `error` in the response; the API retries on `POST /admin/reload`. If only the LSTM fails to load, XGBoost still serves. |
| API 422 "start_date must be >= …" / "exceeds the 90-day limit" | request outside the supported window | request dates within `history_end_date + max_days_ahead`. For old data re-run ETL with fresh feeds. |
| API 401 | missing/incorrect `X-API-Key` | set `RF_API_KEY` and send the header |
| Power BI shows `baseline_only` | no model promoted yet | run `retail-forecast train` then `export-bi` |
| Forecast accuracy degrades | drift, new promotion calendar, price change | check Power BI page 2 (bias by weekday, coverage), retrain, review features |
| Two runs collide | parallel DAGs | writers take `data/processed/.pipeline.lock`; the second waits (up to 1 h) |

## Rollback
`models/registry/production.json` is a pointer. To roll back:
```bash
echo '{"run_id": "run_<previous_id>"}' > models/registry/production.json
retail-forecast reload-api --url http://localhost:8000
```

## Secrets
`RF_API_KEY`, Airflow secret/fernet keys and DB password come from `.env` (never committed). Rotate by editing `.env` and `docker compose up -d`.

## SLOs (suggested)
API p95 latency < 300 ms for 28-day forecasts; availability 99.5 %; daily marts ready by 06:00; weekly WAPE within 10 % of the stored test WAPE.
