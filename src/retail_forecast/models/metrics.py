"""Forecast accuracy metrics. All functions ignore non-finite pairs."""

from __future__ import annotations

import numpy as np


def _clean(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    yt, yp = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    m = np.isfinite(yt) & np.isfinite(yp)
    return yt[m], yp[m]


def mae(y, p) -> float:
    y, p = _clean(y, p)
    return float(np.mean(np.abs(y - p)))


def rmse(y, p) -> float:
    y, p = _clean(y, p)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mape(y, p) -> float:
    """Percent; observations with y == 0 are excluded."""
    y, p = _clean(y, p)
    m = y != 0
    return float(np.mean(np.abs((y[m] - p[m]) / y[m])) * 100)


def smape(y, p) -> float:
    y, p = _clean(y, p)
    denom = (np.abs(y) + np.abs(p)) / 2
    m = denom != 0
    return float(np.mean(np.abs(y[m] - p[m]) / denom[m]) * 100)


def wape(y, p) -> float:
    """Weighted APE (sum|err| / sum|actual|) in percent - the preferred supply-chain KPI."""
    y, p = _clean(y, p)
    return float(np.sum(np.abs(y - p)) / np.sum(np.abs(y)) * 100)


def bias(y, p) -> float:
    """Signed % bias: positive = over-forecast."""
    y, p = _clean(y, p)
    return float((np.sum(p) - np.sum(y)) / np.sum(y) * 100)


def coverage(y, lo, hi) -> float:
    y, lo, hi = (np.asarray(a, dtype=float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)) * 100)


def evaluate(y, p) -> dict[str, float]:
    return {"mae": mae(y, p), "rmse": rmse(y, p), "mape": mape(y, p),
            "smape": smape(y, p), "wape": wape(y, p), "bias_pct": bias(y, p), "n": int(len(_clean(y, p)[0]))}
