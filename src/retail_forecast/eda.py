"""Exploratory analysis on the processed daily series; figures go to ``reports/figures``."""

from __future__ import annotations

import json


from retail_forecast.config import Config
from retail_forecast.data.calendar import calendar_features
from retail_forecast.logging_utils import get_logger
from retail_forecast.pipelines.etl import load_processed

log = get_logger(__name__)


def run_eda(cfg: Config) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = load_processed(cfg)
    df = df[df["is_closed"] == 0].copy()
    cal = calendar_features(df["date"])
    df["snap"], df["dow"] = cal["snap_ca"].to_numpy(), cal["day_of_week"].to_numpy()
    fig_dir = cfg.path("paths.reports_dir") / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(df["date"], df["sales"], lw=0.7)
    ax.plot(
        df["date"],
        df["sales"].rolling(28).mean(),
        lw=1.6,
        label="28-day mean",
    )
    ax.set(title="Daily units sold", ylabel="Units")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_daily_sales.png", dpi=130)
    plt.close(fig)

    dow = df.groupby(df["date"].dt.dayofweek)["sales"].mean()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], dow.to_numpy())
    ax.set(title="Average units by day of week", ylabel="Units")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_day_of_week.png", dpi=130)
    plt.close(fig)

    snap = df.groupby("snap")["sales"].mean()
    summary = {
        "days": int(len(df)), "avg_daily_units": float(df["sales"].mean()),
        "snap_lift_pct": float((snap.get(1, float("nan")) / snap.get(0, float("nan")) - 1) * 100),
        "peak_dow": int(dow.idxmax()), "trough_dow": int(dow.idxmin()),
    }
    (cfg.path("paths.reports_dir") / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("eda complete", extra=summary)
    return summary
