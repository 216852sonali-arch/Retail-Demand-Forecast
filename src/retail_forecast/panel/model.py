from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from retail_forecast.panel.data import FEATURES, add_panel_features


def train_panel_model(csv_path: str | Path, model_path: str | Path, metadata_path: str | Path) -> dict:
    raw = pd.read_csv(csv_path, parse_dates=["date"])
    feat = add_panel_features(raw).dropna(subset=FEATURES + ["true_demand_demo_only"]).copy()
    # Strict time split: the final 28 days are held out for every store/SKU.
    cutoff = feat.date.max() - pd.Timedelta(days=28)
    train, test = feat[feat.date <= cutoff], feat[feat.date > cutoff]
    try:
        from xgboost import XGBRegressor
        model = XGBRegressor(n_estimators=220, max_depth=7, learning_rate=0.045, subsample=.85,
                             colsample_bytree=.9, objective="reg:squarederror", n_jobs=4,
                             random_state=42, tree_method="hist")
        model_name = "XGBoost global panel model"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor
        model = HistGradientBoostingRegressor(max_iter=180, learning_rate=.07, max_leaf_nodes=25, random_state=42)
        model_name = "HistGradientBoosting global panel fallback"
    model.fit(train[FEATURES], train["true_demand_demo_only"])
    pred = np.maximum(0, model.predict(test[FEATURES]))
    mae = float(mean_absolute_error(test.true_demand_demo_only, pred))
    wape = float(np.abs(test.true_demand_demo_only.to_numpy() - pred).sum() / max(test.true_demand_demo_only.sum(), 1) * 100)
    bundle = {"model": model, "features": FEATURES, "model_name": model_name,
              "trained_through": str(train.date.max().date()), "test_start": str(test.date.min().date()),
              "test_end": str(test.date.max().date()), "test_mae": mae, "test_wape_pct": wape,
              "training_rows": int(len(train)), "test_rows": int(len(test)),
              "data_notice": "Synthetic demonstration data; not a real retail benchmark."}
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    Path(metadata_path).write_text(json.dumps({k: v for k, v in bundle.items() if k not in {"model", "features"}}, indent=2))
    return bundle


class PanelForecaster:
    def __init__(self, csv_path: str | Path, model_path: str | Path):
        self.raw = pd.read_csv(csv_path, parse_dates=["date"])
        self.bundle = joblib.load(model_path)
        self.model = self.bundle["model"]

    def catalog(self) -> dict:
        return {"stores": sorted(self.raw.store_id.unique().tolist()),
                "products": sorted(self.raw.product_id.unique().tolist()),
                "history_start": str(self.raw.date.min().date()), "history_end": str(self.raw.date.max().date()),
                "synthetic_demo_data": True}

    def forecast(self, store_id: str, product_id: str, horizon_days: int = 7) -> pd.DataFrame:
        if store_id not in set(self.raw.store_id) or product_id not in set(self.raw.product_id):
            raise ValueError("Unknown store_id or product_id. Query /v1/panel/catalog for valid identifiers.")
        if not 1 <= horizon_days <= 28:
            raise ValueError("horizon_days must be between 1 and 28")
        hist = self.raw[(self.raw.store_id == store_id) & (self.raw.product_id == product_id)].sort_values("date").copy()
        last_date = hist.date.max()
        # Recursive forecast: predictions feed subsequent lag features. Promotions default to zero and
        # price is held at the last observed value unless a future pricing feed is integrated.
        rows = hist.to_dict("records")
        output = []
        for step in range(1, horizon_days + 1):
            dt = last_date + pd.Timedelta(days=step)
            sales = [float(r["units_sold"]) for r in rows]
            price = float(hist.unit_price.iloc[-1])
            feat = {"store_code": int(store_id.replace("ST", "")), "product_code": int(product_id.replace("SKU", "")),
                    "day_of_week": dt.dayofweek, "day_of_month": dt.day,
                    "week_of_year": int(dt.isocalendar().week), "month": dt.month,
                    "is_weekend": int(dt.dayofweek >= 5), "price": price, "promotion": 0,
                    "lag_1": sales[-1], "lag_7": sales[-7], "lag_14": sales[-14], "lag_28": sales[-28],
                    "rolling_mean_7": float(np.mean(sales[-7:])), "rolling_mean_28": float(np.mean(sales[-28:]))}
            prediction = max(0.0, float(self.model.predict(pd.DataFrame([feat])[FEATURES])[0]))
            output.append({"date": dt.date().isoformat(), "store_id": store_id, "product_id": product_id,
                           "forecast_units": round(prediction, 2), "lower_indicative": round(max(0, prediction * .82), 2),
                           "upper_indicative": round(prediction * 1.18, 2), "assumed_promotion": False,
                           "price_assumption": price})
            rows.append({"units_sold": prediction})
        return pd.DataFrame(output)
