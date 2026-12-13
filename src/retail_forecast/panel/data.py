from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

STORES = [f"ST{i:02d}" for i in range(1, 9)]
PRODUCTS = [f"SKU{i:03d}" for i in range(1, 13)]


def generate_demo_panel(output: str | Path, days: int = 420, seed: int = 42) -> pd.DataFrame:
    """Create deterministic *synthetic* store/SKU data with censored sales during stockouts."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end="2025-12-31", periods=days, freq="D")
    rows: list[dict] = []
    for si, store in enumerate(STORES):
        store_factor = 0.75 + si * 0.075
        for pi, sku in enumerate(PRODUCTS):
            base = 9 + (pi % 5) * 5 + (si % 3) * 2
            price = round(4.5 + pi * 1.15 + (si % 2) * 0.4, 2)
            on_hand = float(base * 5)
            sales_hist: list[float] = []
            for idx, dt in enumerate(dates):
                weekly = 1.0 + 0.22 * np.sin(2 * np.pi * dt.dayofweek / 7 + pi * 0.2)
                annual = 1.0 + 0.12 * np.sin(2 * np.pi * dt.dayofyear / 365.25)
                trend = 1.0 + 0.00035 * idx
                promo = int(rng.random() < 0.075)
                price_factor = 1.0 - 0.015 * (price - 8)
                demand = max(0.0, base * store_factor * weekly * annual * trend * price_factor * (1.32 if promo else 1.0) + rng.normal(0, max(1.2, base * .14)))
                demand = int(round(demand))
                # Simulated intermittent supply shortage. True demand is retained for training/evaluation;
                # observed sales are censored at available inventory.
                if idx > 0 and rng.random() < 0.025:
                    on_hand = float(rng.integers(0, max(2, base * 2)))
                available = max(0, int(on_hand))
                sold = min(demand, available)
                stockout = int(sold < demand)
                lost = demand - sold
                on_hand = max(0.0, on_hand - sold)
                # Simple replenishment receipt with a 2-5 day simulated delay.
                if on_hand < base * 2 and rng.random() < 0.55:
                    on_hand += float(base * rng.integers(3, 7))
                sales_hist.append(float(sold))
                rows.append({"date": dt, "store_id": store, "product_id": sku, "units_sold": sold,
                             "true_demand_demo_only": demand, "inventory_on_hand": available,
                             "stockout_flag": stockout, "estimated_lost_sales_demo_only": lost,
                             "unit_price": price, "promotion_flag": promo, "supplier_lead_time_days": 2 + (pi % 4),
                             "unit_cost": round(price * (0.42 + (pi % 3) * .04), 2),
                             "category": ["Grocery", "Beverage", "Household", "Personal Care"][pi % 4]})
    df = pd.DataFrame(rows)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    return df


def add_panel_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.sort_values(["store_id", "product_id", "date"]).copy()
    grouped = data.groupby(["store_id", "product_id"], sort=False)["units_sold"]
    for lag in (1, 7, 14, 28):
        data[f"lag_{lag}"] = grouped.shift(lag)
    shifted = grouped.shift(1)
    for window in (7, 28):
        data[f"rolling_mean_{window}"] = shifted.groupby([data.store_id, data.product_id]).transform(
            lambda s: s.rolling(window, min_periods=2).mean())
    data["day_of_week"] = data.date.dt.dayofweek
    data["day_of_month"] = data.date.dt.day
    data["week_of_year"] = data.date.dt.isocalendar().week.astype(int)
    data["month"] = data.date.dt.month
    data["is_weekend"] = (data.day_of_week >= 5).astype(int)
    data["store_code"] = data.store_id.str.replace("ST", "", regex=False).astype(int)
    data["product_code"] = data.product_id.str.replace("SKU", "", regex=False).astype(int)
    data["price"] = data.unit_price
    data["promotion"] = data.promotion_flag.astype(int)
    return data

FEATURES = ["store_code", "product_code", "day_of_week", "day_of_month", "week_of_year", "month",
            "is_weekend", "price", "promotion", "lag_1", "lag_7", "lag_14", "lag_28",
            "rolling_mean_7", "rolling_mean_28"]
