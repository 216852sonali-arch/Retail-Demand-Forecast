"""Feature engineering: lag, rolling-window and seasonal features.

Leakage guard
-------------
Every history-derived feature for day *t* uses only observations up to ``t - min_lag``
(default 7 days). A forecast issued at origin *o* can therefore cover days ``o+1 .. o+7``
without recursion, and longer horizons are produced by block-recursive filling.

The *same* function (:func:`compute_features`) is used for training and for serving,
which removes train/serve skew by construction (see ``tests/test_features.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from retail_forecast.config import Config
from retail_forecast.data.calendar import calendar_features

CALENDAR_FEATURES = [
    "day_of_week", "day_of_month", "month", "quarter", "week_of_year", "is_weekend",
    "is_month_start", "is_month_end", "days_to_month_end", "dow_sin", "dow_cos",
    "month_sin", "month_cos", "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2",
    "snap_ca", "snap_day_index", "is_holiday", "is_major_holiday", "is_super_bowl",
    "is_pre_holiday", "days_to_next_holiday", "days_since_last_holiday", "is_store_closed",
]


@dataclass(frozen=True)
class FeatureSpec:
    min_lag: int = 7
    lags: tuple[int, ...] = (7, 14, 21, 28)
    windows: tuple[int, ...] = (7, 14, 28, 56)
    level_column: str = "rolling_mean_28"

    def __post_init__(self) -> None:
        if min(self.lags) < self.min_lag:
            raise ValueError("all lags must be >= min_lag (would leak the forecast horizon)")
        if self.level_column not in self.history_columns():
            raise ValueError(f"level_column {self.level_column} is not a generated feature")

    @classmethod
    def from_config(cls, cfg: Config) -> FeatureSpec:
        f = cfg.section("features")
        return cls(int(f["min_lag"]), tuple(f["lags"]), tuple(f["rolling_windows"]), f["level_column"])

    @property
    def warmup(self) -> int:
        """Rows of history required before the first fully-populated feature row."""
        return max(max(self.lags), self.min_lag + max(self.windows) - 1)

    def history_columns(self) -> list[str]:
        cols = [f"lag_{k}" for k in self.lags]
        cols += [f"lag_{k}_ratio" for k in self.lags]
        for w in self.windows:
            cols += [f"rolling_mean_{w}", f"rolling_std_{w}"]
        cols += ["rolling_min_28", "rolling_max_28"] if 28 in self.windows else []
        cols += ["same_dow_mean", "same_dow_std", "momentum_7_28", "volatility_28"]
        cols += ["avg_price", "price_pct_change_7"]
        return cols

    def feature_columns(self) -> list[str]:
        return CALENDAR_FEATURES + self.history_columns()


def compute_features(frame: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """Compute features for every row of a *continuous daily* frame.

    Required columns: ``date``, ``sales_clean`` (NaN allowed for future rows), ``avg_price``.
    Returns a frame with ``date`` + all feature columns (NaN where history is insufficient).
    """
    f = frame.sort_values("date").reset_index(drop=True)
    if len(f) > 1:
        steps = f["date"].diff().dropna().dt.days
        if not (steps == 1).all():
            raise ValueError("compute_features requires a continuous daily frame")
    s = f["sales_clean"].astype(float)
    out = calendar_features(f["date"]).drop(columns=["holiday_name"])

    base = s.shift(spec.min_lag)  # everything below sees data <= t - min_lag
    for k in spec.lags:
        out[f"lag_{k}"] = s.shift(k)
    for w in spec.windows:
        roll = base.rolling(w, min_periods=w)
        out[f"rolling_mean_{w}"] = roll.mean()
        out[f"rolling_std_{w}"] = roll.std()
    if 28 in spec.windows:
        r28 = base.rolling(28, min_periods=28)
        out["rolling_min_28"] = r28.min()
        out["rolling_max_28"] = r28.max()
    level = out[spec.level_column]
    for k in spec.lags:
        out[f"lag_{k}_ratio"] = out[f"lag_{k}"] / level
    lag_cols = [f"lag_{k}" for k in spec.lags]
    out["same_dow_mean"] = out[lag_cols].mean(axis=1, skipna=False)
    out["same_dow_std"] = out[lag_cols].std(axis=1, skipna=False)
    out["momentum_7_28"] = out["rolling_mean_7"] / out["rolling_mean_28"] if 28 in spec.windows else np.nan
    out["volatility_28"] = out["rolling_std_28"] / out["rolling_mean_28"] if 28 in spec.windows else np.nan
    price = f["avg_price"].astype(float)
    out["avg_price"] = price
    out["price_pct_change_7"] = price / price.shift(7) - 1.0
    return out[["date"] + spec.feature_columns()]


def build_training_frame(processed: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """Features + target for model training/evaluation.

    Columns: date, features..., sales (target), sales_clean, is_closed, level
    Rows lacking a full history window are dropped.
    """
    df = processed.sort_values("date").reset_index(drop=True)
    feats = compute_features(df[["date", "sales_clean", "avg_price"]], spec)
    feats["sales"] = df["sales"].to_numpy()
    feats["sales_clean"] = df["sales_clean"].to_numpy()
    feats["is_closed"] = df["is_closed"].to_numpy()
    feats["level"] = feats[spec.level_column]
    required = [f"lag_{k}" for k in spec.lags] + [f"rolling_mean_{w}" for w in spec.windows]
    feats = feats.dropna(subset=required + ["price_pct_change_7"]).reset_index(drop=True)
    return feats
