# Report specification — "Retail Demand & Inventory Planning"

Canvas 16:9, theme `theme.json`, page header strip with **Data through** (`[Data Through (date)]`), **Model** (`[Serving Model Name]`) and **Run** (`[Model Run Id]`).
Global slicers (synced): `dim_date[year_month]` (between slider), `dim_date[is_holiday]`.

## Page 1 — Executive Overview
| Visual | Fields | Notes |
|---|---|---|
| KPI cards (4) | `[Units Sold]`, `[Units YoY %]`, `[Forecast Accuracy %]`, `[Sim Fill Rate %]` | accuracy card: conditional colour from `[Accuracy Status]` |
| Line + band | X `dim_date[date]`; `[Units Sold]` vs `[Future Forecast Units]` with `[Future Lower Units]`/`[Future Upper Units]` | actual vs next-28-day forecast with 80% interval |
| Card | `[Next 7 Days Forecast]` | headline planning number |
| Column | `[Avg Daily Units]` by `dim_date[day_name]` | weekly seasonality |
| Table | holiday names with `[Avg Daily Units]` where `is_holiday = 1` | demand lift on events |

## Page 2 — Forecast Accuracy
* Matrix: rows `fact_forecast[model_name]`, columns `fact_forecast[record_type]` (backtest_val / backtest_test), values `[WAPE %]`, `[MAPE %]`, `[Bias %]`, `[Interval Coverage %]`.
* Clustered bar: `dim_model_metrics[model_name]` × `wape` (legend `split`) — shows the ML models vs `seasonal_naive` / `seasonal_mean_4w`.
* Card: `[WAPE Uplift vs Naive]` (the headline "accuracy improvement").
* Line: `[Backtest Actual Units]` vs `[Backtest Forecast Units]` by `dim_date[date]`, slicer on `model_name`.
* Column: `[Bias %]` by `dim_date[day_name]` (systematic weekday over/under-forecast).
* Line: `backtest_folds[xgboost_wape]` vs `[seasonal_naive_wape]` by fold (stability; present after training).
* Bar: top 15 `feature_importance[feature]` by `importance` (drivers: lags, rolling windows, seasonality).

## Page 3 — Inventory Planning (what-if)
* Slicers (single select): `'Service Level'[Service Level]`, `'On Hand'[On Hand]`, `'On Order'[On Order]`.
* Cards: `[Expected Demand (lead+review)]`, `[Safety Stock (what-if)]`, `[Order-Up-To Level]`, **`[Recommended Order Units]`**, `[Days of Cover]`, `[Stockout Risk Flag]` (red/amber/green rules: HIGH/MEDIUM/LOW).
* Combo chart by `dim_date[date]` (next 28 days): columns `[Plan Daily Forecast]`, line `[Order-Up-To Level]`.
* Table: date, forecast, `[Safety Stock (what-if)]`, `[Order-Up-To Level]`, `[Recommended Order Value]`.
* Tooltip page: assumptions (lead time, review period, unit cost from `fact_inventory_plan`).

## Page 4 — Policy Simulation (value of forecasting)
* Clustered column by `kpi_inventory_policy[policy]`: `fill_rate_pct`, `stockout_days`, `avg_on_hand_units`, `total_cost`.
* Line by date, legend `policy`: `[Sim Avg On Hand]` — inventory carried by each policy.
* Line by date, legend `policy`: `[Sim Lost Units]` — unmet demand.
* Cards: `[Sim Inventory Turns (annualised)]`, `[Total Policy Cost]`.
* Footnote: *simulation on the held-out test period; lost-sales model; cost parameters are placeholders in `configs/config.yaml`.*

## Page 5 — Model & Data Health
* Table: `dim_model_metrics` (all columns), conditional bars on `wape`.
* Cards: `[Data Through (date)]`, `[Model Run Id]`, `[Serving Model Name]`.
* Optional: `LiveForecast` table to demonstrate the real-time API (compare to `fact_forecast` future rows).

## Interactions & polish
* Drill-through from any date to a day detail page (forecast, interval, holiday, SNAP flag, plan).
* Bookmarks: *Executive*, *Planner*; sync slicers across pages; alt-text on all visuals; set tab order for accessibility.
* Row-level security (if multiple stores are added later): role on `dim_store[store_id] = USERPRINCIPALNAME()` mapping.
