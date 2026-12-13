# Model card — Retail demand forecaster

**Intended use** Short-term (1–28 days) unit-demand forecasts for replenishment planning of one store/category series; inventory recommendations derived from the forecast. *Not* intended for price optimisation, new-product forecasting, or intermittent SKU-level demand without retraining.

**Data** Daily units for store CA_1, category FOODS (derived from the public Kaggle *M5 Forecasting – Accuracy* data), 2011-02-26 → 2016-04-24 (1,885 days). Features use only information available ≥ 7 days before the forecast day.

**Models**
| Model | Details |
|---|---|
| Baselines | seasonal-naive (same weekday last week); 4-week same-weekday mean |
| XGBoost | ≈ 50 features: 4 lags, rolling mean/std (7/14/28/56), min/max-28, momentum & volatility ratios, calendar + annual Fourier terms, holidays (proximity), SNAP, price; target = sales / 28-day level |
| LSTM | 2-layer LSTM, 56-day look-back of [sales ratio, price ratio, calendar covariates], future covariates for the 7 target days, 7-step output, masked Huber loss, early stopping |
| Ensemble | convex blend of XGBoost and LSTM, weight chosen on the validation window |

**Evaluation protocol** chronological split (last 112 days = test, preceding 112 = validation), rolling-origin back-test (5 × 28 days, XGBoost) *before* the test window, metrics MAE / RMSE / MAPE / sMAPE / **WAPE** / bias, 80 % empirical prediction-interval coverage. Store-closure days (Dec 25) are excluded from training targets and metrics.

**Results** Written to `reports/metrics.json` (and the registry `metadata.json`) by every training run; Power BI page 2 visualises them. On this data the seasonal-naive benchmark on the held-out test window is **WAPE 9.74 %** and the 4-week-mean benchmark **8.39 %** (measured with this repository's code); the ML models must beat naive by ≥ 5 % to be promoted.

**Limitations**
* One aggregated series: SKU-level intermittency, substitution, stock-outs (censored demand) and promotions are not modelled; the price feature is a coarse average.
* Closure days are inferred (`sales < 500`) and holidays are rule-based approximations (e.g., Super Bowl = first Sunday of February).
* Intervals are empirical from validation residuals, widened by √(blocks) beyond day 7 (heuristic, not calibrated).
* Safety-stock maths assumes independent daily errors and a stationary error ratio.
* The LSTM is not covered by the rolling-origin back-test (cost); its stability is judged on val/test only.

**Monitoring recommendations** track weekly WAPE and bias against the stored baseline, interval coverage (target 80 %), feature drift (price, level), and data freshness; retrain weekly (DAG) or on drift alarms.

**Ethics / risk** No personal data. A poor forecast causes over/under-stocking (cost, waste of perishables); human planners should keep override authority.
