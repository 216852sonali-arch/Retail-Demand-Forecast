import numpy as np
import pandas as pd
import pytest

from retail_forecast.features.engineering import FeatureSpec, build_training_frame, compute_features


def test_no_nans_in_training_frame_and_feature_count(processed, spec):
    tf = build_training_frame(processed, spec)
    assert tf[spec.feature_columns()].notna().all().all()
    assert len(tf) == len(processed) - spec.warmup
    assert len(set(spec.feature_columns())) == len(spec.feature_columns())


def test_spec_rejects_leaky_lags():
    with pytest.raises(ValueError):
        FeatureSpec(min_lag=7, lags=(1, 7))


def test_train_serve_parity(processed, spec):
    """Serving builds features from a short history tail + NaN future rows; must equal training features."""
    full = compute_features(processed[["date", "sales_clean", "avg_price"]], spec).set_index("date")
    for target in pd.to_datetime(["2013-06-14", "2015-11-26", "2016-03-01"]):
        hist = processed[processed["date"] <= target - pd.Timedelta(days=spec.min_lag)]
        fut_dates = pd.date_range(hist["date"].max() + pd.Timedelta(days=1), target)
        price = processed.set_index("date")["avg_price"].loc[fut_dates].to_numpy()
        frame = pd.concat([hist[["date", "sales_clean", "avg_price"]].tail(spec.warmup + 14),
                           pd.DataFrame({"date": fut_dates, "sales_clean": np.nan, "avg_price": price})])
        part = compute_features(frame, spec).set_index("date")
        np.testing.assert_allclose(part.loc[target].to_numpy(float), full.loc[target].to_numpy(float), equal_nan=True)


def test_no_leakage_from_last_min_lag_days(processed, spec):
    """Perturbing sales on days t-6..t (inside the information gap) must not change features of day t."""
    t = len(processed) - 40
    a = compute_features(processed[["date", "sales_clean", "avg_price"]], spec)
    p2 = processed.copy()
    p2.loc[t - spec.min_lag + 1:, "sales_clean"] *= 3.0
    b = compute_features(p2[["date", "sales_clean", "avg_price"]], spec)
    pd.testing.assert_series_equal(a.drop(columns="date").iloc[t], b.drop(columns="date").iloc[t])


def test_non_continuous_frame_rejected(processed, spec):
    with pytest.raises(ValueError):
        compute_features(processed.drop(index=100)[["date", "sales_clean", "avg_price"]], spec)
