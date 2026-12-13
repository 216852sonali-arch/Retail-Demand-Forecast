# Architecture

```mermaid
flowchart LR
  subgraph Sources
    A[Daily POS feed<br/>data/raw/incoming/*.csv] --> E
    M[Kaggle M5 files<br/>optional] --> E
  end
  subgraph Airflow["Airflow (orchestration)"]
    E[ETL<br/>extract · validate · transform · load] --> Q[Data-quality gate]
    Q --> T[Train XGBoost + LSTM<br/>backtest · ensemble · intervals]
    T --> G{Promotion gate}
    G -- pass --> R[(Model registry<br/>models/registry)]
    Q --> X[Export Power BI marts]
    R --> X
    X --> RL[Reload API]
  end
  E --> P[(data/processed<br/>daily_sales.csv)]
  P --> API
  R --> API[FastAPI service<br/>/v1/forecast · /v1/inventory/recommendation]
  X --> MART[(data/marts<br/>star schema CSVs)]
  MART --> PBI[Power BI<br/>executive dashboard]
  API -. live what-if .-> PBI
  API --> Apps[Planners / ERP / apps]
```

## Layers
| Layer | Module | Responsibility |
|---|---|---|
| Ingestion | `data/ingest.py` | `daily_csv` (incremental feeds) and `m5` (Kaggle) adapters → canonical frame |
| Data quality | `data/validation.py` | schema, duplicates, gaps, negatives, outliers, freshness; *errors fail the run, warnings are reported* |
| ETL | `pipelines/etl.py` | idempotent upsert into `data/processed/daily_sales.csv`, closure handling, causal cleaning, manifest + SHA-256 |
| Features | `features/engineering.py` | lag / rolling-window / seasonal / holiday / SNAP / price features, one function for train **and** serve |
| Models | `models/` | XGBoost (level-normalised target), LSTM (PyTorch, 7-day multi-horizon), ensemble, intervals, registry |
| Forecasting | `forecasting/service.py` | block-recursive multi-step forecasting shared by API and BI export |
| Inventory | `inventory/` | safety stock, reorder point, order-up-to, EOQ, policy simulation |
| Serving | `api/` | FastAPI app: auth, validation, metrics, health, hot reload |
| BI | `pipelines/bi_export.py`, `powerbi/` | star-schema marts + DAX/M/theme/report spec |
| Orchestration | `orchestration/dags/` | daily refresh DAG + weekly retrain DAG (CLI-driven) |

## Key design decisions
1. **Information gap instead of naive lags.** All history features for day *t* use data ≤ *t−7*. A forecast made today is valid for the next 7 days with *no* recursion, evaluation is honest, and longer horizons are produced by block-recursive filling.
2. **One feature function for training and serving** (`compute_features`). A parity test rebuilds features from a short history tail + future skeleton and asserts equality with the training matrix.
3. **Rule-based calendar** (holidays, SNAP, closures). Verified against 18 distinct real M5 events (all years) and 100 % of SNAP flags. No external calendar service needed for future dates.
4. **Level-normalised XGBoost target** (`sales / rolling_mean_28`) so trend growth does not require tree extrapolation.
5. **LSTM compared like-for-like.** XGBoost day *t* uses info ≤ *t−7*; the LSTM's 7th-horizon output (origin *t−7*) has the identical information set, so the two models are compared and blended on equal terms.
6. **Honest model selection.** Train → early stopping on validation; *champion chosen on validation*; metrics reported on an untouched test window; production artefacts are refit on all data with the iteration/epoch count found earlier.
7. **Champion/challenger promotion gate** (`promotion` config): the candidate must beat seasonal-naive by ≥ 5 % WAPE and may not be > 2 % worse than the current production model, otherwise production is left untouched.
8. **No pickle.** XGBoost native JSON, PyTorch `state_dict` loaded with `weights_only=True`, JSON metadata.
9. **CLI as the single contract.** Airflow tasks are `BashOperator`s calling `retail-forecast <cmd>` inside an isolated virtualenv, so there is no dependency clash with Airflow and local runs are identical to scheduled ones.
10. **Writers are serialised** with a file lock so overlapping DAG runs cannot corrupt shared data.

## Scaling notes
The sample is a single store/category daily aggregate (1,885 days). To go multi-store / multi-SKU: add `store_id`/`item_id` to the processed schema, switch ETL storage to Parquet/warehouse tables, train a global model with ID features (or per-segment models), and run the DAG with dynamic task mapping. The service, registry, gate, and BI schema are already shaped for this (`model_run_id`, star schema keys).
