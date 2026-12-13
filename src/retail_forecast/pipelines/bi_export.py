"""Export a Power BI-ready star schema (CSV) to ``data/marts``.

Tables: dim_date, fact_sales_daily, fact_forecast, fact_inventory_plan,
        fact_inventory_simulation, kpi_inventory_policy, dim_model_metrics,
        feature_importance, backtest_folds, _manifest.json
If no production model exists the export falls back to baseline forecasts
(``model_run_id = 'baseline_only'``) so the dashboard can still be built and demoed.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from retail_forecast.config import Config
from retail_forecast.data.calendar import calendar_features
from retail_forecast.features.engineering import FeatureSpec, build_training_frame
from retail_forecast.forecasting.service import ForecastService, load_bundle
from retail_forecast.inventory.policy import InventoryParams
from retail_forecast.inventory.simulation import simulate_base_stock
from retail_forecast.logging_utils import get_logger
from retail_forecast.models.baselines import baseline_predictions
from retail_forecast.models.intervals import fit_relative_quantiles
from retail_forecast.models.metrics import evaluate
from retail_forecast.models.registry import ModelRegistry
from retail_forecast.pipelines.etl import load_processed

log = get_logger(__name__)


def _key(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.strftime("%Y%m%d").astype(int)


def _write(df: pd.DataFrame, path) -> None:
    df.to_csv(path, index=False, lineterminator="\n", float_format="%.4f")


def baseline_future(proc: pd.DataFrame, days: int) -> pd.DataFrame:
    """Same-weekday 4-week mean, rolled forward recursively (fallback when no model is promoted)."""
    s = proc.set_index("date")["sales_clean"].astype(float)
    out = {}
    for i in range(1, days + 1):
        d = s.index.max() + pd.Timedelta(days=1)
        v = float(np.mean([s.loc[d - pd.Timedelta(days=7 * k)] for k in (1, 2, 3, 4)]))
        s.loc[d] = v
        out[d] = v
    return pd.DataFrame({"date": list(out), "forecast": list(out.values())})


def _closed_to_zero(dates: pd.Series, values: pd.Series) -> pd.Series:
    closed = calendar_features(dates)["is_store_closed"].to_numpy().astype(bool)
    return values.where(~closed, 0.0)


def export_marts(cfg: Config) -> dict:
    out = cfg.path("paths.marts_dir")
    out.mkdir(parents=True, exist_ok=True)
    proc = load_processed(cfg)
    spec = FeatureSpec.from_config(cfg)
    params = InventoryParams.from_config(cfg)
    P = params.protection_days
    future_days = int(cfg.get("forecast.future_days"))
    reg = ModelRegistry(cfg.path("paths.registry_dir"))
    run_id = reg.production_run_id()
    meta = reg.read_metadata(run_id) if run_id else None

    # ---------------------------------------------------------------- backtest predictions (val + test)
    if meta:
        pred = pd.read_csv(reg.run_dir(run_id) / "predictions.csv", parse_dates=["date"])
        serving = meta["serving_model"]
        model_cols = [c for c in pred.columns if c not in ("date", "split", "actual")]
    else:
        tf = build_training_frame(proc, spec)
        tf = tf[tf["is_closed"] == 0]
        n_test, n_val = int(cfg.get("split.test_days")), int(cfg.get("split.val_days"))
        tf = tf.iloc[-(n_test + n_val):].copy()
        splits = ["val"] * (len(tf) - n_test) + ["test"] * n_test
        pred = pd.DataFrame({"date": tf["date"].to_numpy(), "split": splits, "actual": tf["sales"].to_numpy()})
        for k, v in baseline_predictions(tf).items():
            pred[k] = v.to_numpy()
        serving, model_cols = "seasonal_mean_4w", ["seasonal_naive", "seasonal_mean_4w"]
        run_id = "baseline_only"
        meta = None

    # relative error std per model on validation (drives safety stock)
    rel_std = {}
    val = pred[pred["split"] == "val"]
    for m in model_cols:
        v = val.dropna(subset=[m])
        rel_std[m] = fit_relative_quantiles(v["actual"], v[m], 0.8)["rel_std"] if len(v) > 10 else 0.1

    # ---------------------------------------------------------------- future forecast
    fut_rows, plan_input = [], None
    if meta:
        bundle = load_bundle(cfg, run_id)
        svc = ForecastService(proc, bundle, int(cfg.get("forecast.max_days_ahead")), 60)
        start = svc.last_date + pd.Timedelta(days=1)
        res = svc.forecast(start, future_days + P, "auto")
        for r in res["forecasts"]:
            fut_rows.append({"date": r["date"], "forecast": r["forecast"], "lower": r["lower"], "upper": r["upper"]})
        plan_input = pd.DataFrame(fut_rows)
        plan_input["date"] = pd.to_datetime(plan_input["date"])
    else:
        fut = baseline_future(proc, future_days + P)
        fut["lower"], fut["upper"] = fut["forecast"] * 0.9, fut["forecast"] * 1.1
        plan_input = fut

    # ---------------------------------------------------------------- dim_date
    all_dates = pd.date_range(proc["date"].min(), plan_input["date"].max(), freq="D")
    cal = calendar_features(all_dates)
    dim_date = pd.DataFrame({
        "date_key": _key(cal["date"]), "date": cal["date"].dt.date, "year": cal["date"].dt.year,
        "quarter": cal["quarter"], "month": cal["month"], "month_name": cal["date"].dt.month_name(),
        "week_of_year": cal["week_of_year"], "day_of_week": cal["day_of_week"] + 1,
        "day_name": cal["date"].dt.day_name(), "is_weekend": cal["is_weekend"],
        "is_holiday": cal["is_holiday"], "holiday_name": cal["holiday_name"].fillna(""),
        "is_snap_day": cal["snap_ca"], "is_store_closed": cal["is_store_closed"],
        "year_month": cal["date"].dt.strftime("%Y-%m")})
    _write(dim_date, out / "dim_date.csv")

    # ---------------------------------------------------------------- fact_sales_daily
    fs = proc.copy()
    fact_sales = pd.DataFrame({
        "date_key": _key(fs["date"]), "units_sold": fs["sales"], "units_sold_clean": fs["sales_clean"],
        "avg_price": fs["avg_price"], "est_revenue": fs["sales"] * fs["avg_price"], "is_closed": fs["is_closed"]})
    _write(fact_sales, out / "fact_sales_daily.csv")

    # ---------------------------------------------------------------- fact_forecast (long)
    rows = []
    for m in model_cols:
        d = pred.dropna(subset=[m])
        q = fit_relative_quantiles(val.dropna(subset=[m])["actual"], val.dropna(subset=[m])[m], 0.8) if len(val) > 10 else {"q_lo": -.1, "q_hi": .1}
        rows.append(pd.DataFrame({
            "date_key": _key(d["date"]), "model_run_id": run_id, "model_name": m,
            "is_serving_model": int(m == serving), "record_type": "backtest_" + d["split"],
            "actual_units": d["actual"], "forecast_units": d[m],
            "lower_units": d[m] * (1 + q["q_lo"]), "upper_units": d[m] * (1 + q["q_hi"])}))
    fdf = plan_input.iloc[:future_days]
    rows.append(pd.DataFrame({
        "date_key": _key(fdf["date"]), "model_run_id": run_id, "model_name": serving, "is_serving_model": 1,
        "record_type": "future", "actual_units": np.nan, "forecast_units": fdf["forecast"],
        "lower_units": fdf["lower"], "upper_units": fdf["upper"]}))
    fact_fc = pd.concat(rows, ignore_index=True)
    fact_fc["abs_error"] = (fact_fc["actual_units"] - fact_fc["forecast_units"]).abs()
    fact_fc["pct_error"] = fact_fc["abs_error"] / fact_fc["actual_units"].where(fact_fc["actual_units"] > 0)
    fact_fc["signed_error"] = fact_fc["forecast_units"] - fact_fc["actual_units"]
    _write(fact_fc, out / "fact_forecast.csv")

    # ---------------------------------------------------------------- inventory plan (what-if friendly)
    rs = rel_std.get(serving, 0.1)
    f = plan_input["forecast"].to_numpy()
    plan = []
    for i in range(future_days):
        w = f[i + 1: i + 1 + P]
        plan.append({
            "date_key": int(plan_input["date"].iloc[i].strftime("%Y%m%d")), "model_run_id": run_id,
            "forecast_units": f[i], "protection_days": P,
            "mu_protection_units": float(w.sum()), "sigma_protection_units": float(np.sqrt(np.sum((rs * w) ** 2))),
            "rel_error_std": rs, "lead_time_days": params.lead_time_days,
            "review_period_days": params.review_period_days, "service_level_assumed": params.service_level,
            "unit_cost": params.unit_cost})
    plan = pd.DataFrame(plan)
    from retail_forecast.inventory.policy import z_score
    z = z_score(params.service_level)
    plan["safety_stock_units"] = z * plan["sigma_protection_units"]
    plan["order_up_to_units"] = plan["mu_protection_units"] + plan["safety_stock_units"]
    _write(plan, out / "fact_inventory_plan.csv")

    # ---------------------------------------------------------------- policy simulation on the test period
    test = pred[pred["split"] == "test"]
    full_idx = pd.date_range(test["date"].min(), test["date"].max(), freq="D")
    actual_map = proc.set_index("date")["sales"]
    sims, kpis = [], []
    for m in dict.fromkeys(["seasonal_naive", serving]):
        series = test.set_index("date")[m].reindex(full_idx)
        series = series.where(~calendar_features(full_idx)["is_store_closed"].to_numpy().astype(bool), 0.0).ffill()
        demand = actual_map.reindex(full_idx).to_numpy()
        sim, kpi = simulate_base_stock(full_idx, demand, series.to_numpy(), rel_std.get(m, rs), params, m)
        sims.append(sim)
        kpis.append(kpi)
    sim_df = pd.concat(sims, ignore_index=True)
    sim_df.insert(0, "date_key", _key(sim_df["date"]))
    _write(sim_df.drop(columns=["date"]), out / "fact_inventory_simulation.csv")
    _write(pd.DataFrame(kpis), out / "kpi_inventory_policy.csv")

    # ---------------------------------------------------------------- metrics + importance + folds
    mrows = []
    for m in model_cols:
        for sp in ("val", "test"):
            d = pred[(pred["split"] == sp)].dropna(subset=[m])
            if len(d):
                mrows.append({"model_run_id": run_id, "model_name": m, "split": sp,
                              "is_serving_model": int(m == serving), **evaluate(d["actual"], d[m])})
    _write(pd.DataFrame(mrows), out / "dim_model_metrics.csv")
    if meta:
        rd = reg.run_dir(run_id)
        for name in ("feature_importance", "backtest_folds"):
            p = rd / f"{name}.csv"
            if p.exists() and p.stat().st_size > 1:
                try:
                    _write(pd.read_csv(p), out / f"{name}.csv")
                except pd.errors.EmptyDataError:
                    pass

    manifest = {"exported_utc": datetime.now(timezone.utc).isoformat(), "model_run_id": run_id,
                "serving_model": serving, "history_end": str(proc["date"].max().date()),
                "future_days": future_days, "tables": sorted(p.name for p in out.glob("*.csv"))}
    (out / "_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("bi marts exported", extra={"run_id": run_id, "tables": len(manifest["tables"])})
    return manifest
