"""Empirical prediction intervals from out-of-sample relative residuals."""

from __future__ import annotations

import numpy as np


def fit_relative_quantiles(y, yhat, coverage: float = 0.8) -> dict[str, float]:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = np.isfinite(y) & np.isfinite(yhat) & (yhat > 0)
    rel = (y[m] - yhat[m]) / yhat[m]
    alpha = (1 - coverage) / 2
    return {
        "coverage": coverage,
        "q_lo": float(np.quantile(rel, alpha)),
        "q_hi": float(np.quantile(rel, 1 - alpha)),
        "rel_std": float(np.std(rel, ddof=1)),
        "n": int(m.sum()),
    }


def apply_interval(yhat, q: dict[str, float], widen: float = 1.0):
    yhat = np.asarray(yhat, float)
    lo = yhat * (1 + q["q_lo"] * widen)
    hi = yhat * (1 + q["q_hi"] * widen)
    return np.maximum(lo, 0.0), np.maximum(hi, 0.0)
