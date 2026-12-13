# Changelog

## 2.0.0
### Added
- PyTorch **LSTM** multi-horizon forecaster, XGBoost wrapper with level-normalised target, convex **ensemble**, empirical prediction intervals.
- Leak-free **lag / rolling-window / seasonal** feature pipeline with 7-day information gap and train/serve parity test.
- **Airflow** DAGs (daily refresh, weekly retrain), CLI (`retail-forecast`), pipeline file lock.
- Production ETL: pluggable sources (`daily_csv`, `m5`), data-quality framework, idempotent upsert, manifest with SHA-256.
- **FastAPI** v1 API: forecasts (POST/GET), inventory recommendation, model info, health probes, Prometheus metrics, API-key auth, request IDs, hot reload.
- **Inventory optimisation** (safety stock, reorder point, order-up-to, EOQ) and lost-sales policy simulation.
- **Power BI** star-schema export, DAX measures, Power Query, theme and report spec.
- Model registry with champion/challenger promotion gate and rollback pointer.
- Tests, CI, pre-commit, Docker (multi-stage, non-root), docker-compose with Airflow + Postgres, docs (architecture, model card, data dictionary, runbook).
### Changed
- Config via `configs/config.yaml` + env overrides (no hard-coded relative paths).
- Rule-based calendar (validated against real M5 events) replaces per-run label encoders.
### Removed
- LightGBM models, Streamlit dashboard (replaced by Power BI), pickled model files, unverified performance claims.
### Breaking
- API moved to `/v1/*` with a new request/response schema; model artefacts are no longer `.pkl`.

## 1.0.0
Initial EDA, LightGBM/XGBoost baselines, FastAPI + Streamlit demo.
