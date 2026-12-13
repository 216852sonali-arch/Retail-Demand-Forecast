# Data dictionary

## Input feed (`data/raw/incoming/*.csv`, or `data/sample/daily_sales_sample.csv`)
| Column | Type | Required | Description |
|---|---|---|---|
| `date` | date (YYYY-MM-DD) | ✔ | calendar day |
| `sales` | number ≥ 0 | ✔ | total units sold that day |
| `avg_price` | number > 0 | – | mean shelf price (forward/back-filled if missing) |
| `snap_CA` / `snap_ca` | 0/1 | – | cross-checked against the CA SNAP rule (days 1–10) |
| `event_name_1`, `event_name_2` | text | – | informational only (BI) |

Later files override earlier ones for the same date (late corrections). The merged series must be gap-free.

## Processed store (`data/processed/daily_sales.csv`)
`date, sales, sales_clean, avg_price, is_closed, snap_ca, event_name_1, event_name_2`
* `is_closed` = 1 when `sales < etl.closure_sales_threshold` (store closed, e.g. Dec 25).
* `sales_clean` = sales with closure days replaced by the value 7 days earlier (causal; used for lags/rolling windows).

## Feature groups (`features/engineering.py`)
| Group | Columns |
|---|---|
| Lags | `lag_7/14/21/28` and `lag_*_ratio` (÷ 28-day level) |
| Rolling window (ending t−7) | `rolling_mean_{7,14,28,56}`, `rolling_std_*`, `rolling_min_28`, `rolling_max_28` |
| Derived | `same_dow_mean`, `same_dow_std`, `momentum_7_28`, `volatility_28` |
| Seasonal / calendar | `day_of_week`, `day_of_month`, `month`, `quarter`, `week_of_year`, `is_weekend`, month start/end, `days_to_month_end`, sin/cos of dow & month, annual Fourier `doy_sin/cos{1,2}` |
| Events | `snap_ca`, `snap_day_index`, `is_holiday`, `is_major_holiday`, `is_super_bowl`, `is_pre_holiday`, `days_to_next_holiday`, `days_since_last_holiday`, `is_store_closed` |
| Price | `avg_price`, `price_pct_change_7` |

## Power BI marts
See `powerbi/data_model.md`.

## Model registry layout
```
models/registry/
  production.json                 # pointer to the promoted run (atomic swap)
  runs/run_YYYYMMDDTHHMMSS/
    metadata.json                 # metrics, params, splits, library versions, data hash, intervals, weights
    xgboost/model.json
    lstm/model.pt, config.json
    predictions.csv  feature_importance.csv  backtest_folds.csv
```
