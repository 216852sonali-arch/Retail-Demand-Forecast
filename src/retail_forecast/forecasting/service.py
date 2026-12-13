"""Framework-free forecasting service shared by the API, the BI export and tests.

Multi-step strategy: targets are produced in blocks of ``horizon`` (7) days. Features for a
day only need data <= t-7, so a block never depends on itself; blocks beyond the last
observation are filled with the model's own forecasts before the next block is computed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from retail_forecast.config import Config
from retail_forecast.data.calendar import calendar_features
from retail_forecast.features.engineering import FeatureSpec, compute_features
from retail_forecast.logging_utils import get_logger
from retail_forecast.models.ensemble import blend
from retail_forecast.models.intervals import apply_interval
from retail_forecast.models.registry import ModelRegistry
from retail_forecast.models.sequences import build_windows

log = get_logger(__name__)
MODEL_NAMES = ("xgboost", "lstm", "ensemble")


class ForecastError(ValueError):
    """Invalid forecast request (maps to HTTP 422)."""


class ModelUnavailable(RuntimeError):
    """A requested model is not loaded (maps to HTTP 503/422)."""


@dataclass
class ModelBundle:
    run_id: str
    metadata: dict[str, Any]
    spec: FeatureSpec
    xgb: Any | None = None
    lstm: Any | None = None
    ensemble_weight: float = 0.5
    intervals: dict[str, float] = field(default_factory=dict)
    serving_model: str = "xgboost"
    lookback: int = 56
    horizon: int = 7

    def available(self) -> list[str]:
        names = []
        if self.xgb is not None:
            names.append("xgboost")
        if self.lstm is not None:
            names.append("lstm")
        if self.xgb is not None and self.lstm is not None:
            names.append("ensemble")
        return names


def load_bundle(cfg: Config, run_id: str | None = None) -> ModelBundle:
    """Load a run (default: the promoted production run) from the registry."""
    reg = ModelRegistry(cfg.path("paths.registry_dir"))
    run_id = run_id or reg.production_run_id()
    if run_id is None:
        raise ModelUnavailable("No production model promoted yet - run `retail-forecast train`")
    meta = reg.read_metadata(run_id)
    run_dir = reg.run_dir(run_id)
    spec = FeatureSpec(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in meta["feature_spec"].items()})
    bundle = ModelBundle(
        run_id=run_id, metadata=meta, spec=spec, ensemble_weight=meta.get("ensemble_weight", 0.5),
        intervals=meta["intervals"], serving_model=meta["serving_model"],
        lookback=meta.get("lstm", {}).get("hp", {}).get("lookback_days", 56),
        horizon=meta.get("lstm", {}).get("hp", {}).get("horizon_days", 7))
    if (run_dir / "xgboost").exists():
        from retail_forecast.models.xgb_model import XGBForecaster

        bundle.xgb = XGBForecaster.load(run_dir / "xgboost", meta["feature_columns"], spec.level_column)
    if (run_dir / "lstm").exists():
        try:
            from retail_forecast.models.lstm_model import LSTMForecaster

            bundle.lstm = LSTMForecaster.load(run_dir / "lstm")
        except RuntimeError as exc:  # torch missing: degrade gracefully, XGBoost still serves
            log.warning("LSTM unavailable, serving without it", extra={"error": str(exc)})
    if bundle.serving_model not in bundle.available():
        bundle.serving_model = "xgboost" if bundle.xgb is not None else (bundle.available() or ["none"])[0]
    return bundle


class ForecastService:
    def __init__(self, history: pd.DataFrame, bundle: ModelBundle, max_days_ahead: int = 90,
                 max_horizon_days: int = 28):
        h = history.sort_values("date").reset_index(drop=True)
        required = {"date", "sales", "sales_clean", "avg_price", "is_closed"}
        if not required <= set(h.columns):
            raise ValueError(f"history is missing columns {required - set(h.columns)}")
        self.history, self.bundle = h, bundle
        self.max_days_ahead, self.max_horizon_days = max_days_ahead, max_horizon_days

    @property
    def last_date(self) -> pd.Timestamp:
        return self.history["date"].max()

    @property
    def first_forecastable(self) -> pd.Timestamp:
        need = max(self.bundle.spec.warmup, self.bundle.lookback) + 1
        return self.history["date"].min() + pd.Timedelta(days=need)

    # ------------------------------------------------------------------ helpers
    def _skeleton(self, start: pd.Timestamp, end: pd.Timestamp, avg_price: float | None) -> pd.DataFrame:
        b = self.bundle
        need = max(b.spec.warmup, b.lookback) + 14
        tail_from = min(start, self.last_date + pd.Timedelta(days=1)) - pd.Timedelta(days=need)
        hist = self.history[self.history["date"] >= tail_from][["date", "sales", "sales_clean", "avg_price", "is_closed"]]
        stop = max(end, self.last_date) + pd.Timedelta(days=b.horizon)
        fut_dates = pd.date_range(self.last_date + pd.Timedelta(days=1), stop, freq="D")
        price = float(avg_price) if avg_price is not None else float(self.history["avg_price"].iloc[-1])
        fut = pd.DataFrame({"date": fut_dates, "sales": np.nan, "sales_clean": np.nan,
                            "avg_price": price, "is_closed": 0})
        return pd.concat([hist, fut], ignore_index=True)

    def _predict_block(self, frame: pd.DataFrame, pos: np.ndarray, models: list[str]) -> dict[str, np.ndarray]:
        b = self.bundle
        out: dict[str, np.ndarray] = {}
        if "xgboost" in models or "ensemble" in models:
            feats = compute_features(frame[["date", "sales_clean", "avg_price"]], b.spec)
            X = feats.iloc[pos]
            if X[b.spec.level_column].isna().any():
                raise ForecastError("insufficient history to build features for this date range")
            out["xgboost"] = b.xgb.predict(X)
        if "lstm" in models or "ensemble" in models:
            origin = int(pos[0]) - 1
            w = build_windows(frame[["date", "sales_clean", "avg_price"]], b.lookback, b.horizon, np.array([origin]))
            out["lstm"] = b.lstm.predict(w)[0][: len(pos)]
        if "ensemble" in models:
            out["ensemble"] = blend(out["xgboost"], out["lstm"], b.ensemble_weight)
        return out

    # ------------------------------------------------------------------ public
    def forecast(self, start_date, horizon_days: int, model: str | None = None,
                 avg_price: float | None = None) -> dict[str, Any]:
        b = self.bundle
        model = model or "auto"
        if model == "auto":
            model = b.serving_model
        if model not in MODEL_NAMES:
            raise ForecastError(f"unknown model '{model}', choose from {list(MODEL_NAMES)} or 'auto'")
        if model not in b.available():
            raise ModelUnavailable(f"model '{model}' is not loaded; available: {b.available()}")
        if not 1 <= horizon_days <= self.max_horizon_days:
            raise ForecastError(f"horizon_days must be within 1..{self.max_horizon_days}")
        start = pd.Timestamp(start_date).normalize()
        end = start + pd.Timedelta(days=horizon_days - 1)
        if start < self.first_forecastable:
            raise ForecastError(f"start_date must be >= {self.first_forecastable.date()} (not enough history)")
        if end > self.last_date + pd.Timedelta(days=self.max_days_ahead):
            raise ForecastError(f"end date exceeds the {self.max_days_ahead}-day limit beyond "
                                f"the last observation ({self.last_date.date()})")
        if avg_price is not None and avg_price <= 0:
            raise ForecastError("avg_price must be positive")

        frame = self._skeleton(start, end, avg_price)
        dates = frame["date"]
        cal = calendar_features(frame["date"]).set_index("date")
        compute = [model] if model != "ensemble" else ["ensemble"]
        records: list[dict[str, Any]] = []
        # roll forward from the first unobserved day so a far-future start has no unfilled gap
        cursor = min(start, self.last_date + pd.Timedelta(days=1))
        while cursor <= end:
            block_end = min(cursor + pd.Timedelta(days=b.horizon - 1), end)
            pos = np.flatnonzero(((dates >= cursor) & (dates <= block_end)).to_numpy())
            preds = self._predict_block(frame, pos, compute if model != "ensemble" else ["ensemble"])
            chosen = preds[model]
            for j, p in enumerate(pos):
                d = frame.at[p, "date"]
                closed = bool(cal.at[d, "is_store_closed"])
                value = 0.0 if closed else float(chosen[j])
                if d > self.last_date:  # recursive fill; closed days carry last week's level forward
                    fill = frame.at[p - 7, "sales_clean"] if closed else value
                    frame.at[p, "sales_clean"] = fill
                    days_ahead = (d - self.last_date).days
                    widen = math.sqrt(max(1, math.ceil(days_ahead / b.horizon)))
                else:
                    widen = 1.0
                if d < start:
                    continue  # warm-up block rows (gap between last observation and start_date)
                lo, hi = apply_interval(np.array([value]), b.intervals, widen)
                hol = cal.at[d, "holiday_name"]
                records.append({
                    "date": d.date().isoformat(), "forecast": round(value, 1),
                    "lower": round(float(lo[0]), 1), "upper": round(float(hi[0]), 1),
                    "is_future": bool(d > self.last_date), "store_closed": closed,
                    "snap_day": bool(cal.at[d, "snap_ca"]), "holiday": None if pd.isna(hol) else str(hol),
                    "components": {k: round(0.0 if closed else float(v[j]), 1) for k, v in preds.items()},
                })
            cursor = block_end + pd.Timedelta(days=1)
        return {"model": model, "run_id": b.run_id, "history_end_date": self.last_date.date().isoformat(),
                "interval_coverage": b.intervals.get("coverage"), "forecasts": records}
