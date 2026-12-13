
"""Data-quality checks for the daily sales feed.

Errors fail the pipeline; warnings are reported without stopping it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd


class DataQualityError(RuntimeError):
    """Raised when a dataset fails one or more error-level checks."""


@dataclass
class Check:
    name: str
    passed: bool
    severity: str  # "error" | "warning"
    detail: str = ""


@dataclass
class ValidationReport:
    stage: str
    checks: list[Check] = field(default_factory=list)

    def add(
        self,
        name: str,
        passed: bool,
        severity: str = "error",
        detail: str = "",
    ) -> None:
        self.checks.append(
            Check(name, bool(passed), severity, detail)
        )

    @property
    def errors(self) -> list[Check]:
        return [
            check for check in self.checks
            if not check.passed and check.severity == "error"
        ]

    @property
    def warnings(self) -> list[Check]:
        return [
            check for check in self.checks
            if not check.passed and check.severity == "warning"
        ]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "ok": self.ok,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "checks": [asdict(check) for check in self.checks],
        }

    def raise_for_errors(self) -> None:
        if not self.ok:
            messages = "; ".join(
                f"{check.name}: {check.detail}"
                for check in self.errors
            )
            raise DataQualityError(
                f"[{self.stage}] data quality failed -> {messages}"
            )


def validate_daily_frame(
    df: pd.DataFrame,
    stage: str,
    *,
    min_rows: int = 1,
    require_continuous: bool = True,
    max_staleness_days: int | None = None,
    outlier_robust_z: float = 8.0,
    today: pd.Timestamp | None = None,
) -> ValidationReport:
    """Validate a daily sales DataFrame and return a structured report."""

    rep = ValidationReport(stage)

    # 1. Required columns
    required_columns = ("date", "sales")
    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    rep.add(
        "required_columns",
        not missing,
        detail=(
            "All required columns are present"
            if not missing
            else f"Missing required columns: {missing}"
        ),
    )

    if missing:
        return rep

    # 2. Date validation
    dates = pd.to_datetime(df["date"], errors="coerce")

    bad_dates = int(dates.isna().sum())

    rep.add(
        "date_parseable",
        bad_dates == 0,
        detail=(
            "All dates are valid"
            if bad_dates == 0
            else f"{bad_dates} invalid or missing dates found"
        ),
    )

    # 3. Minimum row count
    rep.add(
        "min_rows",
        len(df) >= min_rows,
        detail=(
            f"{len(df)} rows (minimum required: {min_rows})"
        ),
    )

    valid_dates = dates.dropna()

    # 4. Duplicate dates
    duplicate_count = int(valid_dates.duplicated().sum())

    rep.add(
        "unique_dates",
        duplicate_count == 0,
        detail=(
            "All dates are unique"
            if duplicate_count == 0
            else f"{duplicate_count} duplicate dates found"
        ),
    )

    # 5. Date ordering
    dates_sorted = bool(valid_dates.is_monotonic_increasing)

    rep.add(
        "sorted_dates",
        dates_sorted,
        detail=(
            "Dates are sorted in ascending order"
            if dates_sorted
            else "Dates are not sorted in ascending order"
        ),
    )

    # 6. Continuous daily dates
    if len(valid_dates) > 1 and require_continuous:
        expected_dates = pd.date_range(
            start=valid_dates.min(),
            end=valid_dates.max(),
            freq="D",
        )

        missing_dates = expected_dates.difference(
            pd.DatetimeIndex(valid_dates)
        )

        gap_count = len(missing_dates)

        first_missing = (
            missing_dates[0].date()
            if gap_count > 0
            else None
        )

        rep.add(
            "continuous_daily",
            gap_count == 0,
            detail=(
                "Daily date sequence is continuous"
                if gap_count == 0
                else (
                    f"{gap_count} missing days; "
                    f"first missing date: {first_missing}"
                )
            ),
        )

    # 7. Sales numeric and null validation
    sales = pd.to_numeric(df["sales"], errors="coerce")

    invalid_sales_count = int(sales.isna().sum())

    rep.add(
        "sales_numeric_not_null",
        invalid_sales_count == 0,
        detail=(
            "All sales values are numeric and non-null"
            if invalid_sales_count == 0
            else (
                f"{invalid_sales_count} null or non-numeric "
                "sales values found"
            )
        ),
    )

    # 8. Sales finite-value validation
    finite_sales = pd.Series(
        np.isfinite(sales.to_numpy(dtype=float)),
        index=sales.index,
    )

    non_finite_count = int((~finite_sales & sales.notna()).sum())

    rep.add(
        "sales_finite",
        non_finite_count == 0,
        detail=(
            "All sales values are finite"
            if non_finite_count == 0
            else f"{non_finite_count} infinite sales values found"
        ),
    )

    # 9. Non-negative sales validation
    valid_sales = sales.dropna()

    negative_count = int((valid_sales < 0).sum())

    rep.add(
        "sales_non_negative",
        negative_count == 0,
        detail=(
            "All sales values are non-negative"
            if negative_count == 0
            else f"{negative_count} negative sales values found"
        ),
    )

    # 10. Price validation
    if "avg_price" in df.columns:
        price = pd.to_numeric(
            df["avg_price"],
            errors="coerce",
        )

        valid_prices = price.dropna()

        positive_prices = bool(
            len(valid_prices) > 0
            and (valid_prices > 0).all()
            and np.isfinite(valid_prices.to_numpy(dtype=float)).all()
        )

        rep.add(
            "price_positive",
            positive_prices,
            severity="warning",
            detail=(
                "All available prices are positive and finite"
                if positive_prices
                else "Missing, non-positive, or non-finite prices found"
            ),
        )

        null_ratio = (
            float(price.isna().mean())
            if len(price) > 0
            else 1.0
        )

        rep.add(
            "price_null_ratio",
            null_ratio <= 0.05,
            severity="warning",
            detail=(
                f"{null_ratio:.1%} null prices "
                "(within the 5% limit)"
                if null_ratio <= 0.05
                else (
                    f"{null_ratio:.1%} null prices "
                    "(exceeds the 5% limit)"
                )
            ),
        )

    # 11. Extreme sales outlier detection
    finite_valid_sales = sales[
        sales.notna() & finite_sales
    ]

    positive_sales = finite_valid_sales[
        finite_valid_sales > 0
    ]

    if len(positive_sales) > 30:
        median = float(positive_sales.median())

        mad = float(
            (positive_sales - median).abs().median()
        )

        # Avoid division by zero when the median absolute
        # deviation is zero.
        if mad == 0:
            robust_z = pd.Series(
                np.where(
                    positive_sales == median,
                    0.0,
                    np.inf,
                ),
                index=positive_sales.index,
            )
        else:
            robust_z = (
                (positive_sales - median).abs()
                / (1.4826 * mad)
            )

        outlier_count = int(
            (robust_z > outlier_robust_z).sum()
        )

        rep.add(
            "no_extreme_outliers",
            outlier_count == 0,
            severity="warning",
            detail=(
                "No extreme sales outliers detected"
                if outlier_count == 0
                else (
                    f"{outlier_count} extreme outliers found "
                    f"(robust z > {outlier_robust_z})"
                )
            ),
        )

    # 12. Data freshness validation
    if max_staleness_days is not None and len(valid_dates):
        reference_date = (
            today if today is not None
            else pd.Timestamp.now(tz=None)
        ).normalize()

        age_days = (
            reference_date - valid_dates.max()
        ).days

        rep.add(
            "freshness",
            age_days <= max_staleness_days,
            detail=(
                f"Latest date {valid_dates.max().date()} "
                f"is {age_days} days old "
                f"(maximum allowed: {max_staleness_days})"
            ),
        )

    return rep
