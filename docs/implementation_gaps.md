# Implementation and production-readiness register

## Implemented in this repository

- Original single-series XGBoost/LSTM/ensemble pipeline, API, inventory policy, evaluation and Power BI export remain intact.
- Additive multi-store / multi-SKU panel demonstration: 8 stores × 12 SKUs × 420 dates, global XGBoost model, temporal holdout, recursive forecasting and authenticated panel API.
- Streamlit decision-support UI: executive overview, demand forecasting, inventory optimization and business analytics.
- Inventory recommendation inputs include on-hand, on-order, lead time, review period, service level, unit cost, ordering cost, holding rate, MOQ and pack size.
- PostgreSQL reference schema and Power BI-ready panel marts.
- Automated tests cover panel data structure, features and inventory policy.

## Still required before a real production deployment

1. **Real data integration:** Replace synthetic data with governed POS, ERP, WMS, inventory snapshots, purchase orders, supplier and promotion feeds. The supplied 40,320-row dataset is synthetic and clearly labelled.
2. **Stockout-aware demand:** The synthetic demo contains true demand only to illustrate censored sales. Real deployments need validated availability-aware methods or approved lost-sales labels; sales alone do not reveal unconstrained demand.
3. **Model validation:** Run rolling-origin panel backtests across stores, SKUs, categories and horizons; compare seasonal baselines; report WAPE, bias, MAE, service impact and segment-level uncertainty.
4. **Prediction intervals:** Demo panel bounds are illustrative ±18% bands, not calibrated 80% intervals. Calibrate with out-of-fold residuals by horizon/segment and monitor empirical coverage.
5. **Commercial features:** Integrate future promotions, price changes, assortment, holidays, supplier calendars, lead-time distributions, MOQ, pack sizes, shelf capacity and perishability.
6. **Cold-start and hierarchy:** Add category/store/region fallback models and hierarchical forecast reconciliation for new or sparse series.
7. **Inventory execution:** Connect purchase orders and live stock from ERP/WMS; validate recommendation quantities against supplier constraints and approval workflows.
8. **Monitoring and retraining:** Add actuals ingestion, data quality checks, WAPE/bias/coverage/drift alerts, retraining approval, model registry promotion and rollback.
9. **Orchestration:** Deploy and validate Airflow scheduler, retries, idempotency, secrets, persistent storage and alerting. The DAG test remains skipped if Airflow is not installed.
10. **Power BI:** The project exports panel marts and provides report specs/DAX/Power Query. A finished `.pbix` still needs to be authored and validated in Power BI Desktop.
11. **Security and operations:** Add database migrations, least-privilege roles, secret management, backups, retention, API rate limits, load testing, vulnerability review and user acceptance testing.

This is a tested engineering demonstration with a production-oriented architecture, not a certified production system. Do not use synthetic outputs for live purchasing decisions or describe demo metrics as retailer performance.
