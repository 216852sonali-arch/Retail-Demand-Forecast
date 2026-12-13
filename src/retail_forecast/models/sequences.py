"""Sliding-window tensors for the LSTM (numpy only, shared by training and serving).

A window ends at *origin* ``o`` (last observed day). Past input = ``lookback`` days of
[sales/level, price/level_price - 1, covariates]. Future input = covariates of days
``o+1 .. o+horizon`` (calendar facts known in advance). Target = sales / level - 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from retail_forecast.data.calendar import calendar_features

COVARIATES = ["dow_sin", "dow_cos", "month_sin", "month_cos", "doy_sin1", "doy_cos1",
              "snap_ca", "is_holiday", "is_major_holiday", "is_pre_holiday", "is_store_closed",
              "days_to_next_holiday", "days_since_last_holiday"]
_SCALED = {"days_to_next_holiday": 14.0, "days_since_last_holiday": 14.0}


@dataclass
class Windows:
    x_past: np.ndarray    # (N, L, 2 + C)
    x_future: np.ndarray  # (N, H, C)
    y: np.ndarray         # (N, H) target ratio (sales/level - 1); NaN where unknown
    level: np.ndarray     # (N,)
    mask: np.ndarray      # (N, H) 1 where target is observed and the store is open
    origins: np.ndarray   # (N,) positional index of origin row
    target_dates: np.ndarray  # (N, H) datetime64


def covariate_frame(dates) -> pd.DataFrame:
    cf = calendar_features(dates)[COVARIATES].astype(float)
    for col, div in _SCALED.items():
        cf[col] = cf[col] / div
    return cf


def build_windows(frame: pd.DataFrame, lookback: int, horizon: int,
                  origins: np.ndarray | None = None) -> Windows:
    """``frame``: continuous daily rows with date, sales_clean, avg_price and optionally
    ``sales`` / ``is_closed`` (targets). Rows after the last observation may have NaN sales."""
    f = frame.sort_values("date").reset_index(drop=True)
    n = len(f)
    cov = covariate_frame(f["date"]).to_numpy(np.float32)
    s = f["sales_clean"].to_numpy(float)
    price = f["avg_price"].to_numpy(float)
    target_sales = f["sales"].to_numpy(float) if "sales" in f else np.full(n, np.nan)
    closed = f["is_closed"].to_numpy(float) if "is_closed" in f else np.zeros(n)
    dates = f["date"].to_numpy("datetime64[ns]")

    if origins is None:
        origins = np.arange(lookback - 1, n - horizon)
    origins = np.asarray(origins, dtype=int)

    n_samples, n_cov = len(origins), cov.shape[1]
    x_past = np.zeros((n_samples, lookback, 2 + n_cov), np.float32)
    x_future = np.zeros((n_samples, horizon, n_cov), np.float32)
    y = np.full((n_samples, horizon), np.nan, np.float32)
    mask = np.zeros((n_samples, horizon), np.float32)
    level = np.zeros(n_samples, np.float64)
    tdates = np.empty((n_samples, horizon), dtype="datetime64[ns]")
    for i, o in enumerate(origins):
        lo = o - lookback + 1
        if lo < 0:
            raise ValueError("origin has less than `lookback` days of history")
        w_sales, w_price = s[lo:o + 1], price[lo:o + 1]
        lvl = float(np.nanmean(w_sales))
        plvl = float(np.nanmean(w_price)) or 1.0
        x_past[i, :, 0] = w_sales / lvl - 1.0
        x_past[i, :, 1] = w_price / plvl - 1.0
        x_past[i, :, 2:] = cov[lo:o + 1]
        hi = min(o + 1 + horizon, n)
        k = hi - (o + 1)
        x_future[i, :k] = cov[o + 1:hi]
        tdates[i, :k] = dates[o + 1:hi]
        if k < horizon:  # serving beyond the frame end is not allowed
            raise ValueError("frame does not extend `horizon` days past the origin")
        tgt = target_sales[o + 1:hi]
        ok = np.isfinite(tgt) & (closed[o + 1:hi] == 0)
        y[i, ok] = tgt[ok] / lvl - 1.0
        mask[i, ok] = 1.0
        level[i] = lvl
    return Windows(x_past, x_future, y, level, mask, origins, tdates)


def ratio_to_sales(pred_ratio: np.ndarray, level: np.ndarray) -> np.ndarray:
    return np.maximum((1.0 + pred_ratio) * level[:, None], 0.0)
