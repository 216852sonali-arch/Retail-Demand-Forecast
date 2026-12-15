import pandas as pd
import pytest

from retail_forecast.data.validation import DataQualityError, validate_daily_frame


def _frame(n=60):
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n), "sales": range(1000, 1000 + n),
                         "avg_price": 3.0})


def test_clean_frame_passes():
    assert validate_daily_frame(_frame(), "t", min_rows=30).ok


def test_gap_duplicate_negative_detected():
    df = _frame()
    gap = df.drop(index=10)
    assert "continuous_daily" in [c.name for c in validate_daily_frame(gap, "t").errors]
    dup = pd.concat([df, df.iloc[[3]]])
    assert "unique_dates" in [c.name for c in validate_daily_frame(dup, "t").errors]
    neg = df.copy()
    neg.loc[5, "sales"] = -1
    assert "sales_non_negative" in [c.name for c in validate_daily_frame(neg, "t").errors]


def test_missing_columns_and_raise():
    rep = validate_daily_frame(pd.DataFrame({"date": ["2020-01-01"]}), "t")
    with pytest.raises(DataQualityError):
        rep.raise_for_errors()


def test_staleness_check():
    rep = validate_daily_frame(_frame(), "t", max_staleness_days=3, today=pd.Timestamp("2021-01-01"))
    assert "freshness" in [c.name for c in rep.errors]


def test_outlier_warning_not_error():
    df = _frame(100)
    df.loc[50, "sales"] = 10_000_000
    rep = validate_daily_frame(df, "t")
    assert rep.ok and any(c.name == "no_extreme_outliers" for c in rep.warnings)
