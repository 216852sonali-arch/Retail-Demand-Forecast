import json

import pandas as pd
import pytest

from retail_forecast.data.validation import DataQualityError
from retail_forecast.pipelines.etl import causal_clean, load_processed, run_etl


def test_etl_produces_valid_processed_store(cfg):
    m = run_etl(cfg)
    df = load_processed(cfg)
    assert m["rows"] == len(df) == 1885 and m["closure_days"] == 5
    assert df["sales_clean"].notna().all() and (df.loc[df["is_closed"] == 1, "sales_clean"] > 0).all()
    manifest = json.loads((cfg.path("paths.processed_dir") / "_manifest.json").read_text())
    assert manifest["quality"]["processed"]["ok"]


def test_etl_is_idempotent(cfg):
    a, b = run_etl(cfg), run_etl(cfg)
    assert a["sha256"] == b["sha256"]


def test_incremental_append_and_late_correction(cfg):
    run_etl(cfg)
    base = load_processed(cfg)
    incoming = cfg.root / "data/raw/incoming"
    incoming.mkdir(parents=True)
    last = base["date"].max()
    new = pd.DataFrame({"date": pd.date_range(last - pd.Timedelta(days=1), periods=4),
                        "sales": [111, 3000, 3100, 3200], "avg_price": 3.3})
    new.to_csv(incoming / "feed_1.csv", index=False)
    m = run_etl(cfg)
    df = load_processed(cfg)
    assert m["rows"] == len(base) + 2
    assert df.loc[df["date"] == last - pd.Timedelta(days=1), "sales"].item() == 111  # later feed wins


def test_gap_in_feed_fails_pipeline(cfg):
    run_etl(cfg)
    incoming = cfg.root / "data/raw/incoming"
    incoming.mkdir(parents=True)
    last = load_processed(cfg)["date"].max()
    pd.DataFrame({"date": [last + pd.Timedelta(days=5)], "sales": [3000], "avg_price": 3.3}).to_csv(
        incoming / "gap.csv", index=False)
    with pytest.raises(DataQualityError):
        run_etl(cfg)


def test_causal_clean_uses_only_past():
    s = pd.Series([10, 20, 30, 40, 50, 60, 70, 0, 80, 90], dtype=float)
    closed = (s == 0).astype(int)
    out = causal_clean(s, closed)
    assert out[7] == 10  # one week earlier, never the future value 80
