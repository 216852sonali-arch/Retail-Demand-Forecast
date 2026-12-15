
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DICTIONARY = {
    "date": ("datetime", "Business date for the store-SKU observation."),
    "store_id": ("string/category", "Synthetic store identifier (ST01-ST08)."),
    "product_id": ("string/category", "Synthetic SKU identifier (SKU001-SKU012)."),
    "units_sold": (
        "integer",
        "Observed units sold; capped by available inventory during simulated stockouts.",
    ),
    "true_demand_demo_only": (
        "integer",
        "Synthetic unconstrained demand known only because this generator creates it; "
        "never available as a normal real-retailer field.",
    ),
    "inventory_on_hand": (
        "integer",
        "Simulated available inventory at the start of the day.",
    ),
    "stockout_flag": (
        "0/1 integer",
        "1 when observed sales are lower than generated unconstrained demand.",
    ),
    "estimated_lost_sales_demo_only": (
        "integer",
        "Synthetic difference between generated demand and observed sales; "
        "ground truth for this demo only.",
    ),
    "unit_price": (
        "float",
        "Synthetic selling price per unit; held constant per store-SKU in this generator.",
    ),
    "promotion_flag": ("0/1 integer", "Synthetic promotion indicator."),
    "supplier_lead_time_days": ("integer", "Synthetic supplier lead time in days."),
    "unit_cost": ("float", "Synthetic unit acquisition cost."),
    "category": (
        "string/category",
        "Synthetic product category assigned by SKU index.",
    ),
}


def profile(path: Path, out_dir: Path) -> dict:
    df = pd.read_csv(path)

    required = [
        "date",
        "store_id",
        "product_id",
        "units_sold",
        "inventory_on_hand",
        "stockout_flag",
    ]

    missing_cols = [column for column in required if column not in df.columns]

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    rows = len(df)
    key_cols = ["date", "store_id", "product_id"]

    duplicate_rows = int(df.duplicated(key_cols).sum())
    missing = df.isna().sum().astype(int)

    numeric = df.select_dtypes(include="number").columns.tolist()
    numeric_stats = {}

    for col in numeric:
        # Binary indicators are categorical flags, not continuous outlier candidates.
        non_null = df[col].dropna()

        if non_null.nunique() <= 2 and set(non_null.unique()).issubset({0, 1}):
            continue

        series = df[col].dropna()

        if not len(series):
            continue

        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        numeric_stats[col] = {
            "min": float(series.min()),
            "p25": float(q1),
            "median": float(series.median()),
            "p75": float(q3),
            "max": float(series.max()),
            "iqr_outlier_count": int(
                ((series < lower) | (series > upper)).sum()
            ),
            "iqr_lower_fence": float(lower),
            "iqr_upper_fence": float(upper),
        }

    stockout = df["stockout_flag"].fillna(0).astype(float)

    by_store = (
        df.groupby("store_id", dropna=False)
        .agg(
            rows=("units_sold", "size"),
            units_sold=("units_sold", "sum"),
            avg_daily_units=("units_sold", "mean"),
            stockout_rate=("stockout_flag", "mean"),
        )
        .reset_index()
    )

    by_sku = (
        df.groupby("product_id", dropna=False)
        .agg(
            rows=("units_sold", "size"),
            units_sold=("units_sold", "sum"),
            avg_daily_units=("units_sold", "mean"),
            stockout_rate=("stockout_flag", "mean"),
        )
        .reset_index()
    )

    dates = df["date"].dropna().sort_values().drop_duplicates()

    # Suggested chronological profiling split; distinct from the current
    # model's final-28-day holdout.
    n_dates = len(dates)

    train_end_i = max(0, int(np.floor(n_dates * 0.70)) - 1)
    val_end_i = max(train_end_i, int(np.floor(n_dates * 0.85)) - 1)

    split = {
        "recommended_chronological_70_15_15": {
            "train_start": (
                str(dates.iloc[0].date()) if n_dates else None
            ),
            "train_end": (
                str(dates.iloc[train_end_i].date()) if n_dates else None
            ),
            "validation_start": (
                str(dates.iloc[train_end_i + 1].date())
                if n_dates and train_end_i + 1 < n_dates
                else None
            ),
            "validation_end": (
                str(dates.iloc[val_end_i].date()) if n_dates else None
            ),
            "test_start": (
                str(dates.iloc[val_end_i + 1].date())
                if n_dates and val_end_i + 1 < n_dates
                else None
            ),
            "test_end": (
                str(dates.iloc[-1].date()) if n_dates else None
            ),
            "note": (
                "Recommended profile split only. Current panel trainer uses "
                "a final 28-day test holdout and does not yet create a "
                "separate validation set."
            ),
        }
    }

    stockout_rows = int((stockout == 1).sum())

    from retail_forecast.panel.data import FEATURES

    leakage_columns = {
        "true_demand_demo_only",
        "estimated_lost_sales_demo_only",
        "units_sold",
    }

    leakage_features = sorted(set(FEATURES) & leakage_columns)

    expected_rows = int(
        df.store_id.nunique()
        * df.product_id.nunique()
        * df.date.nunique()
    )

    missing_grid_rows = max(0, expected_rows - rows)

    negative_sales = int(
        (pd.to_numeric(df["units_sold"], errors="coerce") < 0).sum()
    )

    invalid_prices = (
        int(
            (
                pd.to_numeric(
                    df.get(
                        "unit_price",
                        pd.Series(index=df.index, dtype=float),
                    ),
                    errors="coerce",
                )
                <= 0
            ).sum()
        )
        if "unit_price" in df
        else 0
    )

    lost = pd.to_numeric(
        df.get(
            "estimated_lost_sales_demo_only",
            pd.Series(0, index=df.index),
        ),
        errors="coerce",
    ).fillna(0)

    observed = pd.to_numeric(
        df["units_sold"],
        errors="coerce",
    ).fillna(0)

    null_key_rows = int(df[key_cols].isna().any(axis=1).sum())

    checks = [
        (
            "Required columns present",
            not missing_cols,
            f"Missing: {missing_cols}",
        ),
        (
            "No null business keys",
            null_key_rows == 0,
            f"Rows with null key: {null_key_rows}",
        ),
        (
            "No duplicate date-store-SKU keys",
            duplicate_rows == 0,
            f"Duplicate keys: {duplicate_rows}",
        ),
        (
            "No missing values",
            int(missing.sum()) == 0,
            f"Total null cells: {int(missing.sum())}",
        ),
        (
            "Non-negative sales",
            bool((observed >= 0).all()),
            f"Negative sales rows: {negative_sales}",
        ),
        (
            "Positive unit prices",
            invalid_prices == 0,
            f"Invalid/non-positive price rows: {invalid_prices}",
        ),
        (
            "Complete store-SKU-date grid",
            missing_grid_rows == 0,
            (
                f"Expected grid rows: {expected_rows}; "
                f"missing rows: {missing_grid_rows}"
            ),
        ),
        (
            "No target leakage in configured features",
            len(leakage_features) == 0,
            (
                "Forbidden target/observed-sales fields in feature list: "
                f"{leakage_features}"
            ),
        ),
        (
            "Valid stockout flag",
            bool(df["stockout_flag"].dropna().isin([0, 1]).all()),
            "Expected values: 0 or 1",
        ),
        (
            "Date parse success",
            int(df["date"].isna().sum()) == 0,
            f"Invalid dates: {int(df['date'].isna().sum())}",
        ),
    ]

    report = {
        "dataset": {
            "file": (
                str(path.relative_to(ROOT))
                if path.is_relative_to(ROOT)
                else path.name
            ),
            "rows": rows,
            "columns": len(df.columns),
            "date_start": (
                str(df.date.min().date())
                if df.date.notna().any()
                else None
            ),
            "date_end": (
                str(df.date.max().date())
                if df.date.notna().any()
                else None
            ),
            "unique_dates": n_dates,
            "stores": int(df.store_id.nunique()),
            "skus": int(df.product_id.nunique()),
            "grain": "one row per date × store_id × product_id",
        },
        "provenance_and_license": {
            "panel_data": (
                "Synthetic data generated by "
                "src/retail_forecast/panel/data.py using NumPy random "
                "generator seed=42; not collected from a retailer."
            ),
            "generation_parameters": (
                "8 stores × 12 SKUs × 420 days; deterministic seed 42; "
                "weekly/annual seasonality, trend, price effect, random "
                "promotions, noise, simulated inventory depletion and "
                "replenishment."
            ),
            "original_series": (
                "The separate historical single-series sample is "
                "M5-derived / Walmart-style public competition data as "
                "documented in the project. Check the original Kaggle M5 "
                "competition terms and the exact source file provenance "
                "before redistribution; do not imply this synthetic "
                "panel is Walmart data."
            ),
            "license_caution": (
                "No third-party license is asserted for the generated "
                "panel. Confirm repository code license and source "
                "dataset terms before public redistribution."
            ),
        },
        "data_dictionary": {
            column: {
                "type": DICTIONARY.get(
                    column,
                    (
                        "unknown",
                        "Not documented; review source schema.",
                    ),
                )[0],
                "description": DICTIONARY.get(
                    column,
                    (
                        "unknown",
                        "Not documented; review source schema.",
                    ),
                )[1],
            }
            for column in df.columns
        },
        "missing_values": {
            column: int(value)
            for column, value in missing.items()
        },
        "duplicate_business_keys": duplicate_rows,
        "numeric_outlier_analysis_iqr": numeric_stats,
        "stockout_analysis": {
            "stockout_rows": stockout_rows,
            "stockout_rate": (
                float(stockout.mean()) if rows else 0.0
            ),
            "estimated_lost_units_demo_only": int(lost.sum()),
            "observed_units_sold": int(observed.sum()),
            "interpretation": (
                "Synthetic ground truth only. Real retailers generally "
                "do not observe unconstrained demand during stockouts; "
                "use availability-aware estimation."
            ),
        },
        "store_sales_distribution": by_store.to_dict(orient="records"),
        "sku_sales_distribution": by_sku.to_dict(orient="records"),
        "date_splits": split,
        "feature_leakage_audit": {
            "configured_features": FEATURES,
            "forbidden_fields_checked": sorted(leakage_columns),
            "leakage_features_found": leakage_features,
            "passed": len(leakage_features) == 0,
        },
        "quality_checks": [
            {
                "check": name,
                "passed": bool(ok),
                "detail": detail,
            }
            for name, ok, detail in checks
        ],
        "limitations": [
            (
                "IQR flags are review candidates, not automatic errors; "
                "seasonal peaks and promotions can be legitimate."
            ),
            (
                "No independent external source validation is possible "
                "for synthetic data."
            ),
            (
                "The current panel trainer has train/test only; validation "
                "dates above are a recommended three-way split, not a "
                "claim that the current model used them."
            ),
            (
                "No leakage-free production lost-sales label is available "
                "in real data by default."
            ),
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)

    (
        out_dir / "dataset_quality_report.json"
    ).write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )

    by_store.to_csv(
        out_dir / "store_sales_distribution.csv",
        index=False,
    )

    by_sku.to_csv(
        out_dir / "sku_sales_distribution.csv",
        index=False,
    )

    lines = [
        "# Dataset Profiling & Data Quality Report",
        "",
        f"Generated from `{report['dataset']['file']}`",
        "",
        "## Dataset overview",
        f"- Rows: {rows:,}",
        f"- Columns: {len(df.columns)}",
        f"- Grain: {report['dataset']['grain']}",
        (
            f"- Date range: {report['dataset']['date_start']} "
            f"to {report['dataset']['date_end']}"
        ),
        (
            f"- Stores / SKUs: {report['dataset']['stores']} "
            f"/ {report['dataset']['skus']}"
        ),
        "",
        "## Source and licensing",
        (
            "- Multi-store panel: deterministic synthetic data generated "
            "by this repository; it is not real retailer, Walmart, POS "
            "or ERP data."
        ),
        (
            "- Original single-series sample: M5-derived; review the "
            "original Kaggle M5 competition terms and exact file "
            "provenance before redistribution."
        ),
        (
            "- The generated panel has no third-party data license "
            "asserted here; verify the repository code license separately."
        ),
        "",
        "## Data dictionary",
        "| Column | Type | Description |",
        "|---|---|---|",
    ]

    for column in df.columns:
        column_type, description = DICTIONARY.get(
            column,
            (
                "unknown",
                "Not documented; review source schema.",
            ),
        )

        lines.append(
            f"| `{column}` | {column_type} | {description} |"
        )

    lines += [
        "",
        "## Missing values and duplicates",
        "| Column | Missing values |",
        "|---|---:|",
    ]

    lines.extend(
        f"| `{column}` | {int(value)} |"
        for column, value in missing.items()
    )

    lines += [
        "",
        (
            f"- Duplicate `(date, store_id, product_id)` keys: "
            f"**{duplicate_rows:,}**."
        ),
        "",
        "## Outlier review (IQR rule)",
        (
            "IQR flags are candidates for investigation, not automatic "
            "deletion. Promotion and seasonal peaks may be valid."
        ),
        "| Numeric column | IQR outlier rows | Lower fence | Upper fence |",
        "|---|---:|---:|---:|",
    ]

    for column, values in numeric_stats.items():
        lines.append(
            f"| `{column}` | {values['iqr_outlier_count']:,} "
            f"| {values['iqr_lower_fence']:.2f} "
            f"| {values['iqr_upper_fence']:.2f} |"
        )

    lines += [
        "",
        "## Stockout analysis",
        (
            f"- Stockout rows: {stockout_rows:,} / {rows:,} "
            f"({stockout.mean() * 100:.2f}% if any rows)."
        ),
        f"- Synthetic estimated lost units: {int(lost.sum()):,}.",
        (
            "- `true_demand_demo_only` and "
            "`estimated_lost_sales_demo_only` are generator-known "
            "synthetic truth, not fields available in ordinary real "
            "POS feeds."
        ),
        "",
        "## Store-wise sales distribution",
        "| Store | Rows | Units sold | Avg daily units | Stockout rate |",
        "|---|---:|---:|---:|---:|",
    ]

    for row in by_store.itertuples(index=False):
        lines.append(
            f"| {row.store_id} | {row.rows:,} "
            f"| {row.units_sold:,.0f} "
            f"| {row.avg_daily_units:.2f} "
            f"| {row.stockout_rate:.2%} |"
        )

    lines += [
        "",
        "## SKU-wise sales distribution",
        "| SKU | Rows | Units sold | Avg daily units | Stockout rate |",
        "|---|---:|---:|---:|---:|",
    ]

    for row in by_sku.itertuples(index=False):
        lines.append(
            f"| {row.product_id} | {row.rows:,} "
            f"| {row.units_sold:,.0f} "
            f"| {row.avg_daily_units:.2f} "
            f"| {row.stockout_rate:.2%} |"
        )

    lines += [
        "",
        "## Train / validation / test date ranges",
        "**Recommended 70/15/15 chronological profile split:**",
    ]

    for key, value in split["recommended_chronological_70_15_15"].items():
        lines.append(f"- {key}: {value}")

    lines += [
        "",
        "**Current model split:** training through `trained_through` "
        "as recorded in model metadata; final 28 days are test. "
        "The current trainer has no separate validation period. "
        "Do not describe the recommended split as the split used "
        "for reported model metrics.",
        "",
        "## Data quality checks",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]

    for check in report["quality_checks"]:
        result = "PASS" if check["passed"] else "FAIL"

        lines.append(
            f"| {check['check']} | {result} | {check['detail']} |"
        )

    lines += [
        "",
        "## Limitations and interpretation",
    ]

    lines.extend(
        f"- {limitation}"
        for limitation in report["limitations"]
    )

    (
        out_dir / "dataset_quality_report.md"
    ).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Profile the synthetic store-SKU panel dataset."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data/industrial_demo/store_sku_daily.csv",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "docs/reports",
    )

    args = parser.parse_args()
    result = profile(args.input, args.output_dir)

    print(
        f"Profiled {result['dataset']['rows']:,} rows; "
        f"report: {args.output_dir / 'dataset_quality_report.md'}"
    )
