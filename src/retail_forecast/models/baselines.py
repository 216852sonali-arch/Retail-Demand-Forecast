"""Naive benchmarks every ML model must beat."""

from __future__ import annotations

import pandas as pd


def baseline_predictions(feats: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "seasonal_naive": feats["lag_7"],           # same weekday last week
        "seasonal_mean_4w": feats["same_dow_mean"],  # mean of same weekday, last 4 weeks
    }
