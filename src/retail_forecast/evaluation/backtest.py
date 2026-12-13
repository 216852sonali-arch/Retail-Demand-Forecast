"""Rolling-origin (expanding window) backtest - the honest stability check for time series."""

from __future__ import annotations

import pandas as pd

from retail_forecast.models.baselines import baseline_predictions
from retail_forecast.models.metrics import wape, mape
from retail_forecast.models.xgb_model import XGBForecaster


def rolling_origin_backtest(tf: pd.DataFrame, make_model, cutoff_end: pd.Timestamp,
                            n_folds: int, fold_days: int) -> pd.DataFrame:
    """Folds lie strictly before ``cutoff_end`` (the held-out test start), so the test set is never touched.

    ``make_model`` returns an unfitted :class:`XGBForecaster` using a fixed iteration count.
    """
    rows = []
    open_ = tf[tf["is_closed"] == 0]
    for k in range(n_folds):
        start = cutoff_end - pd.Timedelta(days=(n_folds - k) * fold_days)
        end = start + pd.Timedelta(days=fold_days)
        train = open_[open_["date"] < start]
        test = open_[(open_["date"] >= start) & (open_["date"] < end)]
        if len(train) < 200 or test.empty:
            continue
        model: XGBForecaster = make_model().fit(train, train["sales"])
        pred = model.predict(test)
        naive = baseline_predictions(test)["seasonal_naive"]
        rows.append({"fold": k + 1, "train_end": str((start - pd.Timedelta(days=1)).date()),
                     "test_start": str(start.date()), "test_end": str((end - pd.Timedelta(days=1)).date()),
                     "n_test": len(test), "xgboost_wape": wape(test["sales"], pred),
                     "xgboost_mape": mape(test["sales"], pred),
                     "seasonal_naive_wape": wape(test["sales"], naive)})
    return pd.DataFrame(rows)
