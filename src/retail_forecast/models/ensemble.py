from __future__ import annotations

import numpy as np

from retail_forecast.models.metrics import wape


def blend(xgb_pred, lstm_pred, w_xgb: float):
    return w_xgb * np.asarray(xgb_pred, float) + (1 - w_xgb) * np.asarray(lstm_pred, float)


def fit_weight(y, xgb_pred, lstm_pred, step: float = 0.05) -> float:
    """Pick the XGBoost weight in [0,1] minimising validation WAPE."""
    best_w, best = 1.0, float("inf")
    for w in np.arange(0.0, 1.0 + 1e-9, step):
        score = wape(y, blend(xgb_pred, lstm_pred, float(w)))
        if score < best:
            best, best_w = score, float(round(w, 4))
    return best_w
