"""ETL: extract -> validate -> transform -> validate -> load (idempotent upsert)."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from retail_forecast.config import Config
from retail_forecast.data import ingest
from retail_forecast.data.calendar import snap_ca_flag
from retail_forecast.data.validation import ValidationReport, validate_daily_frame
from retail_forecast.logging_utils import get_logger

log = get_logger(__name__)
PROCESSED_NAME = "daily_sales.csv"
PROCESSED_COLUMNS = ["date", "sales", "sales_clean", "avg_price", "is_closed",
                     "snap_ca", "event_name_1", "event_name_2"]


def causal_clean(sales: pd.Series, is_closed: pd.Series) -> pd.Series:
    """Replace closure days by the clean value one week earlier (never uses future data)."""
    clean = sales.astype(float).copy()
    clean[is_closed.astype(bool)] = np.nan
    vals = clean.to_numpy(copy=True)
    for i in np.flatnonzero(np.isnan(vals)):
        vals[i] = vals[i - 7] if i >= 7 and not np.isnan(vals[i - 7]) else np.nan
    out = pd.Series(vals, index=sales.index)
    return out.ffill().bfill()


def transform(raw: pd.DataFrame, existing: pd.DataFrame | None, closure_threshold: float) -> pd.DataFrame:
    df = raw.drop(columns=[c for c in raw.columns if c.startswith("_")]).copy()
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")
    df = df.dropna(subset=["date"])
    if existing is not None and len(existing):
        old = existing.copy()
        old["date"] = pd.to_datetime(old["date"])
        df = pd.concat([old[[c for c in df.columns if c in old.columns]], df], ignore_index=True)
    # later rows win (late-arriving corrections overwrite earlier loads)
    df = df.drop_duplicates(subset="date", keep="last").sort_values("date").reset_index(drop=True)
    df["avg_price"] = pd.to_numeric(df["avg_price"], errors="coerce").ffill().bfill()
    df["is_closed"] = (df["sales"] < closure_threshold).astype(int)
    df["sales_clean"] = causal_clean(df["sales"], df["is_closed"])
    df["snap_ca"] = pd.to_numeric(df["snap_ca"], errors="coerce")
    return df[PROCESSED_COLUMNS]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)


def load_processed(cfg: Config) -> pd.DataFrame:
    path = cfg.path("paths.processed_dir") / PROCESSED_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `retail-forecast etl` first")
    return pd.read_csv(path, parse_dates=["date"])


def run_etl(cfg: Config) -> dict:
    started = datetime.now(timezone.utc)
    out_dir = cfg.path("paths.processed_dir")
    out_path = out_dir / PROCESSED_NAME

    # 1. extract
    src = cfg.get("etl.source_type")
    if src == "m5":
        raw = ingest.read_m5(cfg.path("etl.m5_dir"), cfg.get("project.store_id"), cfg.get("project.category"))
    elif src == "daily_csv":
        raw = ingest.read_daily_csv(cfg.get("etl.daily_csv_globs"), cfg.root)
    else:
        raise ValueError(f"Unknown etl.source_type: {src}")
    log.info("extract complete", extra={"rows": len(raw), "source": src})

    # 2. validate raw (per-file gaps are allowed: merge happens next)
    raw_rep = validate_daily_frame(
        raw.drop_duplicates("date", keep="last").sort_values("date"), "raw",
        min_rows=1, require_continuous=False, outlier_robust_z=cfg.get("etl.outlier_robust_z"))
    raw_rep.raise_for_errors()

    # 3. transform + idempotent upsert into the processed store
    existing = pd.read_csv(out_path, parse_dates=["date"]) if out_path.exists() else None
    processed = transform(raw, existing, cfg.get("etl.closure_sales_threshold"))

    # 4. validate processed (strict)
    rep = validate_daily_frame(
        processed, "processed", min_rows=cfg.get("etl.min_rows"), require_continuous=True,
        max_staleness_days=cfg.get("etl.max_staleness_days"), outlier_robust_z=cfg.get("etl.outlier_robust_z"))
    snap_src = processed["snap_ca"].dropna()
    if len(snap_src) and cfg.get("project.state") == "CA":
        rule = snap_ca_flag(pd.DatetimeIndex(processed.loc[snap_src.index, "date"]))
        mismatch = float((rule != snap_src.to_numpy()).mean())
        rep.add("snap_matches_ca_rule", mismatch <= cfg.get("etl.snap_mismatch_warn_ratio"), "warning",
                f"{mismatch:.2%} of days differ from the CA SNAP rule used by the model")
    rep.raise_for_errors()

    # 5. load
    _atomic_write_csv(processed, out_path)
    manifest = {
        "run_started_utc": started.isoformat(),
        "run_finished_utc": datetime.now(timezone.utc).isoformat(),
        "source_type": src,
        "rows": int(len(processed)),
        "date_min": str(processed["date"].min().date()),
        "date_max": str(processed["date"].max().date()),
        "closure_days": int(processed["is_closed"].sum()),
        "sha256": _sha256(out_path),
        "quality": {"raw": raw_rep.to_dict(), "processed": rep.to_dict()},
    }
    (out_dir / "_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("etl complete", extra={k: manifest[k] for k in ("rows", "date_min", "date_max")})
    return manifest


def validate_only(cfg: Config) -> ValidationReport:
    df = load_processed(cfg)
    return validate_daily_frame(df, "processed", min_rows=cfg.get("etl.min_rows"),
                                max_staleness_days=cfg.get("etl.max_staleness_days"))
