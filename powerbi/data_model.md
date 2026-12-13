# Data model (star schema)

```mermaid
erDiagram
  dim_date ||--o{ fact_sales_daily : date_key
  dim_date ||--o{ fact_forecast : date_key
  dim_date ||--o{ fact_inventory_plan : date_key
  dim_date ||--o{ fact_inventory_simulation : date_key
  dim_model_metrics }o--o{ fact_forecast : "model_run_id + model_name"
  kpi_inventory_policy }o--o{ fact_inventory_simulation : policy
```

| Table | Grain | Key columns |
|---|---|---|
| `dim_date` | 1 row / day (history + forecast horizon) | `date_key` (yyyymmdd), `date`, `year`, `month_name`, `week_of_year`, `day_name`, `is_holiday`, `holiday_name`, `is_snap_day`, `is_store_closed`, `year_month` |
| `fact_sales_daily` | day | `units_sold`, `units_sold_clean`, `avg_price`, `est_revenue`, `is_closed` |
| `fact_forecast` | day × model × record_type | `model_name`, `is_serving_model`, `record_type` (`backtest_val` / `backtest_test` / `future`), `actual_units`, `forecast_units`, `lower_units`, `upper_units`, `abs_error`, `pct_error`, `signed_error` |
| `fact_inventory_plan` | future day | `forecast_units`, `mu_protection_units`, `sigma_protection_units`, `safety_stock_units`, `order_up_to_units`, `lead_time_days`, `service_level_assumed` |
| `fact_inventory_simulation` | day × policy (test period) | `policy`, `demand`, `sales`, `lost_sales`, `on_hand_end`, `order_qty` |
| `kpi_inventory_policy` | policy | `fill_rate_pct`, `stockout_days`, `avg_on_hand_units`, `holding_cost`, `lost_margin_cost`, `ordering_cost`, `total_cost` |
| `dim_model_metrics` | model × split | `mae`, `rmse`, `mape`, `smape`, `wape`, `bias_pct`, `n` |
| `feature_importance` *(after training)* | feature | `importance` |
| `backtest_folds` *(after training)* | fold | `xgboost_wape`, `seasonal_naive_wape`, dates |

## Relationships
* `dim_date[date_key]` 1 → ∞ `fact_sales_daily[date_key]`, `fact_forecast[date_key]`, `fact_inventory_plan[date_key]`, `fact_inventory_simulation[date_key]` (single direction).
* `fact_inventory_simulation[policy]` ∞ → 1 `kpi_inventory_policy[policy]` (optional, for drill-through).
* `dim_model_metrics` is used stand-alone (a matrix of model × split); no relationship is required.
* Hide the `*_key` columns and numeric columns used only by measures.

Row counts to expect with the sample data: `dim_date` ≈ 1,950; `fact_sales_daily` 1,885; `fact_forecast` ≈ 1,140 after training (all models) ; `fact_inventory_plan` 28.
