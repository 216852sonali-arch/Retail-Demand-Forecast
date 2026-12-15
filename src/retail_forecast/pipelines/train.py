"""Training pipeline: features -> baselines -> XGBoost + LSTM -> ensemble -> backtest -> registry."""

from __future__ import annotations

import json
import os
import platform
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from retail_forecast import __version__
from retail_forecast.config import Config
from retail_forecast.evaluation.backtest import rolling_origin_backtest
from retail_forecast.features.engineering import FeatureSpec, build_training_frame
from retail_forecast.logging_utils import get_logger
from retail_forecast.models import ensemble as ens
from retail_forecast.models.baselines import baseline_predictions
from retail_forecast.models.intervals import apply_interval, fit_relative_quantiles
from retail_forecast.models.metrics import coverage, evaluate
from retail_forecast.models.registry import ModelRegistry, promotion_decision
from retail_forecast.models.sequences import COVARIATES, build_windows
from retail_forecast.models.xgb_model import XGBForecaster
from retail_forecast.pipelines.etl import load_processed

log = get_logger(__name__)


def _lib_versions() -> dict[str, str]:
    out = {"python": platform.python_version(), "retail_forecast": __version__}
    for name in ("numpy", "pandas", "xgboost", "torch", "sklearn"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001 - optional libs
            pass
    return out


def _lstm_window_sets(proc: pd.DataFrame, lookback: int, horizon: int, val_start, test_start,
                      tf_dates: dict[str, np.ndarray]):
    """Training / early-stopping windows plus h=7-aligned evaluation windows."""
    dates = proc["date"].to_numpy("datetime64[ns]")
    n = len(proc)
    all_origins = np.arange(lookback - 1, n - horizon)
    first_t, last_t = dates[all_origins + 1], dates[all_origins + horizon]
    train_o = all_origins[last_t < np.datetime64(val_start)]
    val_o = all_origins[(first_t >= np.datetime64(val_start)) & (last_t < np.datetime64(test_start))]
    pos = {d: i for i, d in enumerate(dates)}
    eval_o = {}
    for split, ds in tf_dates.items():
        o = np.array([pos[d] - horizon for d in ds if pos[d] - horizon >= lookback - 1])
        eval_o[split] = o
    return all_origins, train_o, val_o, eval_o


def run_training(cfg: Config, promote: bool = True) -> dict:
    """Train, evaluate, register (and promote if the gate passes). A failed run leaves no half-written run dir."""
    registry = ModelRegistry(cfg.path("paths.registry_dir"))
    run_id, run_dir = registry.create_run()
    try:
        return _train(cfg, promote, registry, run_id, run_dir)
    except BaseException:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise


def _train(cfg: Config, promote: bool, registry: ModelRegistry, run_id: str, run_dir: Path) -> dict:
    seed = int(cfg.get("models.seed"))
    np.random.seed(seed)
    spec = FeatureSpec.from_config(cfg)
    proc = load_processed(cfg)
    tf = build_training_frame(proc, spec)
    feat_cols = spec.feature_columns()
    open_tf = tf[tf["is_closed"] == 0].reset_index(drop=True)

    test_days, val_days = int(cfg.get("split.test_days")), int(cfg.get("split.val_days"))
    test_start = tf["date"].iloc[-test_days]
    val_start = tf["date"].iloc[-(test_days + val_days)]
    splits = {
        "train": open_tf[open_tf["date"] < val_start],
        "val": open_tf[(open_tf["date"] >= val_start) & (open_tf["date"] < test_start)],
        "test": open_tf[open_tf["date"] >= test_start],
    }
    if min(len(splits["train"]), len(splits["val"]), len(splits["test"])) < 30:
        raise ValueError("not enough data for the configured train/val/test split")
    log.info("split", extra={k: len(v) for k, v in splits.items()})

    preds: dict[str, dict[str, pd.Series]] = {"val": {}, "test": {}}   # split -> model -> Series indexed by date
    for sp in ("val", "test"):
        for name, s in baseline_predictions(splits[sp]).items():
            preds[sp][name] = pd.Series(s.to_numpy(), index=splits[sp]["date"])

    # ---------------------------------------------------------------- XGBoost
    xgb = None
    xcfg = cfg.section("models.xgboost")
    if xcfg["enabled"]:
        xgb = XGBForecaster(xcfg["params"], feat_cols, spec.level_column, xcfg["early_stopping_rounds"])
        xgb.fit(splits["train"], splits["train"]["sales"], splits["val"], splits["val"]["sales"])
        for sp in ("val", "test"):
            preds[sp]["xgboost"] = pd.Series(xgb.predict(splits[sp]), index=splits[sp]["date"])
        log.info("xgboost trained", extra={"best_n_estimators": xgb.best_n_estimators})

    # ---------------------------------------------------------------- LSTM
    lstm, lcfg, lstm_horizon_wape = None, cfg.section("models.lstm"), None
    L, H = int(lcfg["lookback_days"]), int(lcfg["horizon_days"])
    if lcfg["enabled"]:
        from retail_forecast.models.lstm_model import LSTMForecaster

        wf = proc[["date", "sales", "sales_clean", "avg_price", "is_closed"]]
        all_o, train_o, val_o, eval_o = _lstm_window_sets(
            proc, L, H, val_start, test_start, {sp: splits[sp]["date"].to_numpy() for sp in ("val", "test")})
        w_train, w_val = build_windows(wf, L, H, train_o), build_windows(wf, L, H, val_o)
        lstm = LSTMForecaster(lcfg, input_size=2 + len(COVARIATES), n_cov=len(COVARIATES), seed=seed)
        lstm.fit(w_train, w_val)
        for sp in ("val", "test"):
            w = build_windows(wf, L, H, eval_o[sp])
            h_last = lstm.predict(w)[:, H - 1]          # forecast issued H days earlier -> same info as XGBoost
            tgt = pd.DatetimeIndex(w.target_dates[:, H - 1])
            s = pd.Series(h_last, index=tgt)
            preds[sp]["lstm"] = s.reindex(splits[sp]["date"])
        # per-horizon accuracy on test windows whose targets all lie in the test period
        tdates = proc["date"].to_numpy("datetime64[ns]")
        o_test = all_o[tdates[all_o + 1] >= np.datetime64(test_start)]
        wt = build_windows(wf, L, H, o_test)
        pt, mk = lstm.predict(wt), wt.mask.astype(bool)
        act = (wt.y + 1.0) * wt.level[:, None]
        lstm_horizon_wape = {f"h{h + 1}": float(np.abs(pt[:, h] - act[:, h])[mk[:, h]].sum()
                                                 / np.abs(act[:, h])[mk[:, h]].sum() * 100) for h in range(H)}

    # ---------------------------------------------------------------- ensemble + selection
    ens_w = None
    if xgb is not None and lstm is not None and cfg.get("models.ensemble.enabled"):
        v = pd.DataFrame({"y": splits["val"].set_index("date")["sales"], "x": preds["val"]["xgboost"],
                          "l": preds["val"]["lstm"]}).dropna()
        ens_w = ens.fit_weight(v["y"], v["x"], v["l"], float(cfg.get("models.ensemble.weight_grid_step")))
        for sp in ("val", "test"):
            preds[sp]["ensemble"] = pd.Series(
                ens.blend(preds[sp]["xgboost"], preds[sp]["lstm"], ens_w), index=preds[sp]["xgboost"].index)

    metrics: dict[str, dict[str, dict]] = {"val": {}, "test": {}}
    for sp in ("val", "test"):
        actual = splits[sp].set_index("date")["sales"]
        for name, p in preds[sp].items():
            metrics[sp][name] = evaluate(actual.loc[p.dropna().index], p.dropna())
    ml_models = [m for m in ("xgboost", "lstm", "ensemble") if m in metrics["val"]]
    if not ml_models:
        raise ValueError("no ML model enabled")
    serving = min(ml_models, key=lambda m: metrics["val"][m]["wape"])   # select on VALIDATION only
    log.info("model selected", extra={"serving_model": serving,
                                      **{m: round(metrics["val"][m]["wape"], 2) for m in ml_models}})

    # ---------------------------------------------------------------- intervals (validation residuals)
    yv = splits["val"].set_index("date")["sales"]
    pv = preds["val"][serving].dropna()
    q = fit_relative_quantiles(yv.loc[pv.index], pv, float(cfg.get("intervals.coverage")))
    yt, pt_ = splits["test"].set_index("date")["sales"], preds["test"][serving].dropna()
    lo, hi = apply_interval(pt_.to_numpy(), q)
    q["empirical_test_coverage_pct"] = coverage(yt.loc[pt_.index], lo, hi)

    # ---------------------------------------------------------------- backtest (XGBoost, before test period)
    folds = pd.DataFrame()
    if xgb is not None:
        fixed = dict(xcfg["params"], n_estimators=xgb.best_n_estimators)
        folds = rolling_origin_backtest(
            tf, lambda: XGBForecaster(fixed, feat_cols, spec.level_column), test_start,
            int(cfg.get("backtest.n_folds")), int(cfg.get("backtest.fold_days")))

    # ---------------------------------------------------------------- refit on all data for serving
    final_xgb, final_lstm = xgb, lstm
    if cfg.get("promotion.refit_on_full_data"):
        if xgb is not None:
            final_xgb = xgb.refit(open_tf, open_tf["sales"])
        if lstm is not None:
            from retail_forecast.models.lstm_model import LSTMForecaster

            wf = proc[["date", "sales", "sales_clean", "avg_price", "is_closed"]]
            full = build_windows(wf, L, H)
            final_lstm = LSTMForecaster(lcfg, 2 + len(COVARIATES), len(COVARIATES), seed).fit(
                full, None, epochs=lstm.best_epoch)
    if final_xgb is not None:
        final_xgb.save(run_dir / "xgboost")
    if final_lstm is not None:
        final_lstm.save(run_dir / "lstm")

    # ---------------------------------------------------------------- artifacts & metadata
    pred_df = pd.concat([
        pd.DataFrame({"split": sp, "actual": splits[sp].set_index("date")["sales"],
                      **{m: p for m, p in preds[sp].items()}}) for sp in ("val", "test")
    ]).rename_axis("date").reset_index()
    pred_df.to_csv(run_dir / "predictions.csv", index=False, lineterminator="\n")
    folds.to_csv(run_dir / "backtest_folds.csv", index=False, lineterminator="\n")
    if xgb is not None:
        xgb.feature_importance().to_csv(run_dir / "feature_importance.csv", index=False, lineterminator="\n")

    manifest_path = cfg.path("paths.processed_dir") / "_manifest.json"
    data_manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    meta = {
        "run_id": run_id, "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": os.environ.get("GIT_SHA", "unknown"), "libraries": _lib_versions(),
        "data": {"rows": data_manifest.get("rows"), "sha256": data_manifest.get("sha256"),
                 "date_min": str(proc["date"].min().date()), "date_max": str(proc["date"].max().date())},
        "splits": {"val_start": str(val_start.date()), "test_start": str(test_start.date()),
                   "n_train": len(splits["train"]), "n_val": len(splits["val"]), "n_test": len(splits["test"])},
        "feature_spec": asdict(spec), "feature_columns": feat_cols,
        "xgboost": ({"params": xcfg["params"], "best_n_estimators": xgb.best_n_estimators} if xgb else None),
        "lstm": ({"hp": lcfg, "best_epoch": lstm.best_epoch, "per_horizon_test_wape": lstm_horizon_wape}
                 if lstm else {}),
        "ensemble_weight": ens_w, "serving_model": serving, "intervals": q,
        "metrics": metrics, "refit_on_full_data": bool(cfg.get("promotion.refit_on_full_data")),
        "backtest_summary": ({"mean_xgboost_wape": float(folds["xgboost_wape"].mean()),
                              "mean_seasonal_naive_wape": float(folds["seasonal_naive_wape"].mean()),
                              "n_folds": int(len(folds))} if len(folds) else None),
    }
    if meta["lstm"] == {}:
        meta.pop("lstm")
    registry.write_metadata(run_id, meta)
    _write_reports(cfg, meta, pred_df, serving)
    _maybe_log_mlflow(cfg, meta, run_dir)

    # ---------------------------------------------------------------- promotion gate
    promoted, reason = False, "promotion disabled"
    if promote:
        promoted, reason = promotion_decision(
            meta, registry.production_metadata(), float(cfg.get("promotion.max_degradation_vs_production")),
            float(cfg.get("promotion.min_improvement_vs_baseline")))
        if promoted:
            registry.promote(run_id)
    log.info("training finished", extra={"run_id": run_id, "promoted": promoted, "reason": reason})
    return {"run_id": run_id, "promoted": promoted, "reason": reason, "serving_model": serving,
            "metrics": metrics, "intervals": q}


def _write_reports(cfg: Config, meta: dict, pred_df: pd.DataFrame, serving: str) -> None:
    rep_dir = cfg.path("paths.reports_dir")
    (rep_dir / "figures").mkdir(parents=True, exist_ok=True)
    (rep_dir / "metrics.json").write_text(json.dumps(
        {k: meta[k] for k in ("run_id", "serving_model", "metrics", "intervals", "splits", "backtest_summary")},
        indent=2, default=str), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        test = pred_df[pred_df["split"] == "test"]
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(test["date"], test["sales"], label="Actual", lw=1.2)
        ax.plot(test["date"], test[serving], label=f"Forecast ({serving})", lw=1.4)
        ax.plot(
            test["date"],
            test["seasonal_naive"],
            label="Seasonal naive",
            lw=0.9,
            alpha=0.6,
        )
        ax.set_title("Held-out test period: forecast vs actual")
        ax.set_ylabel("Units")
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            rep_dir / "figures" / "forecast_vs_actual.png",
            dpi=130,
        )
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001 - plotting must never fail training
        log.warning("plotting skipped", extra={"error": str(exc)})


def _maybe_log_mlflow(cfg: Config, meta: dict, run_dir: Path) -> None:
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    try:
        import mlflow

        mlflow.set_experiment("retail_demand_forecast")
        with mlflow.start_run(run_name=meta["run_id"]):
            mlflow.log_params({"serving_model": meta["serving_model"], "ensemble_weight": meta["ensemble_weight"]})
            for sp, models in meta["metrics"].items():
                for m, vals in models.items():
                    for k, v in vals.items():
                        mlflow.log_metric(f"{sp}_{m}_{k}", float(v))
            mlflow.log_artifacts(str(run_dir))
    except Exception as exc:  # noqa: BLE001
        log.warning("mlflow logging skipped", extra={"error": str(exc)})
