"""Extract: read the raw feed into a canonical daily frame.

Canonical columns: date, sales, [avg_price, snap_ca, event_name_1, event_name_2]
"""

from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

from retail_forecast.logging_utils import get_logger

log = get_logger(__name__)
CANONICAL = ["date", "sales", "avg_price", "snap_ca", "event_name_1", "event_name_2"]


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: c.strip().lower() for c in df.columns})
    df = df.rename(columns={"snap": "snap_ca"})
    for col in CANONICAL:
        if col not in df.columns:
            df[col] = pd.NA if col.startswith("event") else float("nan")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df[CANONICAL]


def read_daily_csv(globs: list[str], root: Path) -> pd.DataFrame:
    files: list[str] = []
    for pattern in globs:
        p = pattern if Path(pattern).is_absolute() else str(root / pattern)
        files.extend(sorted(glob.glob(p)))
    if not files:
        raise FileNotFoundError(f"No input files matched: {globs}")
    frames = []
    for f in files:
        part = pd.read_csv(f)
        part = _normalise(part)
        part["_source"] = Path(f).name
        frames.append(part)
        log.info("extracted file", extra={"file": f, "rows": len(part)})
    return pd.concat(frames, ignore_index=True)


def read_m5(m5_dir: Path, store_id: str, category: str) -> pd.DataFrame:
    """Aggregate the Kaggle M5 files to one row per day for a store/category.

    Avoids the memory-hungry melt: sums the wide ``d_*`` columns directly.
    """
    sales_path, cal_path, price_path = (m5_dir / n for n in
                                        ("sales_train_validation.csv", "calendar.csv", "sell_prices.csv"))
    for p in (sales_path, cal_path, price_path):
        if not p.exists():
            raise FileNotFoundError(f"M5 file not found: {p}")
    state = store_id.split("_")[0]
    sales = pd.read_csv(sales_path)
    sales = sales[(sales["store_id"] == store_id) & (sales["cat_id"] == category)]
    if sales.empty:
        raise ValueError(f"No rows for store={store_id} category={category}")
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    daily = sales[day_cols].sum(axis=0).rename("sales").rename_axis("d").reset_index()

    cal = pd.read_csv(cal_path)
    snap_col = f"snap_{state}"
    daily = daily.merge(
        cal[["d", "date", "wm_yr_wk", "event_name_1", "event_name_2", snap_col]], on="d", how="left")
    prices = pd.read_csv(price_path)
    prices = prices[(prices["store_id"] == store_id) & (prices["item_id"].isin(sales["item_id"]))]
    weekly = prices.groupby("wm_yr_wk")["sell_price"].mean().rename("avg_price").reset_index()
    daily = daily.merge(weekly, on="wm_yr_wk", how="left").rename(columns={snap_col: "snap_ca"})
    return _normalise(daily)
