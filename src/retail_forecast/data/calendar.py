"""Deterministic retail calendar: US holidays, CA SNAP schedule, seasonal encodings.

Rule-based on purpose: the *same* function produces features for training and for
serving, so there is no train/serve skew and future dates need no external lookup.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

MAJOR_HOLIDAYS = frozenset(
    {"NewYear", "Easter", "MemorialDay", "IndependenceDay", "LaborDay",
     "Thanksgiving", "BlackFriday", "ChristmasEve", "Christmas"}
)
FIXED = {
    "NewYear": (1, 1), "ValentinesDay": (2, 14), "StPatricksDay": (3, 17),
    "CincoDeMayo": (5, 5), "IndependenceDay": (7, 4), "Halloween": (10, 31),
    "VeteransDay": (11, 11), "ChristmasEve": (12, 24), "Christmas": (12, 25),
    "NewYearsEve": (12, 31),
}
# name -> (month, weekday Mon=0, n);  n=-1 means "last"
NTH = {
    "MartinLutherKingDay": (1, 0, 3), "SuperBowl": (2, 6, 1),  # approximation: 1st Sunday in Feb
    "PresidentsDay": (2, 0, 3), "MothersDay": (5, 6, 2), "MemorialDay": (5, 0, -1),
    "FathersDay": (6, 6, 3), "LaborDay": (9, 0, 1), "ColumbusDay": (10, 0, 2),
    "Thanksgiving": (11, 3, 4),
}
CLOSED_DAYS = ((12, 25),)  # store closed
PROXIMITY_CAP = 14


def nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    if n > 0:
        first = date(year, month, 1)
        offset = (weekday - first.weekday()) % 7
        return first + timedelta(days=offset + 7 * (n - 1))
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def easter_sunday(year: int) -> date:
    """Anonymous Gregorian algorithm (Meeus/Jones/Butcher)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    el = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * el) // 451
    month = (h + el - 7 * m + 114) // 31
    day = (h + el - 7 * m + 114) % 31 + 1
    return date(year, month, day)


def holidays_for_year(year: int) -> dict[date, str]:
    out: dict[date, str] = {date(year, m, d): name for name, (m, d) in FIXED.items()}
    for name, (m, wd, n) in NTH.items():
        out[nth_weekday(year, m, wd, n)] = name
    out[easter_sunday(year)] = "Easter"
    out[nth_weekday(year, 11, 3, 4) + timedelta(days=1)] = "BlackFriday"
    return out


def holiday_table(start: date, end: date) -> pd.DataFrame:
    rows: dict[date, str] = {}
    for y in range(start.year - 1, end.year + 2):
        rows.update(holidays_for_year(y))
    df = pd.DataFrame({"date": pd.to_datetime(list(rows)), "holiday_name": list(rows.values())})
    return df.sort_values("date").reset_index(drop=True)


def snap_ca_flag(dates: pd.DatetimeIndex) -> np.ndarray:
    """California SNAP/EBT benefits are issued on days 1-10 of each month."""
    return (dates.day <= 10).astype(int)


def calendar_features(dates: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
    """Seasonal + calendar features. Fully determined by the date (known in advance)."""
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    out = pd.DataFrame({"date": idx})
    dow, dom, month = idx.dayofweek, idx.day, idx.month
    out["day_of_week"] = dow
    out["day_of_month"] = dom
    out["month"] = month
    out["quarter"] = idx.quarter
    out["week_of_year"] = idx.isocalendar().week.to_numpy().astype(int)
    out["is_weekend"] = (dow >= 5).astype(int)
    out["is_month_start"] = idx.is_month_start.astype(int)
    out["is_month_end"] = idx.is_month_end.astype(int)
    out["days_to_month_end"] = idx.days_in_month - dom
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    out["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    doy = idx.dayofyear.to_numpy()
    for k in (1, 2):  # annual Fourier terms
        out[f"doy_sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        out[f"doy_cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    out["snap_ca"] = snap_ca_flag(idx)
    out["snap_day_index"] = np.where(dom <= 10, dom, 0)

    if len(idx) == 0:
        return out
    hol = holiday_table(idx.min().date(), idx.max().date())
    hol_dates = hol["date"].to_numpy()
    name_by_date = dict(zip(hol["date"], hol["holiday_name"]))
    names = [name_by_date.get(d) for d in idx]
    out["holiday_name"] = names
    out["is_holiday"] = [int(n is not None) for n in names]
    out["is_major_holiday"] = [int(n in MAJOR_HOLIDAYS) for n in names]
    out["is_super_bowl"] = [int(n == "SuperBowl") for n in names]
    day_vals = idx.to_numpy()
    nxt = np.searchsorted(hol_dates, day_vals, side="right")  # first holiday strictly after
    prv = np.searchsorted(hol_dates, day_vals, side="left") - 1  # last holiday strictly before
    to_next = (hol_dates[np.clip(nxt, 0, len(hol_dates) - 1)] - day_vals) / np.timedelta64(1, "D")
    since = (day_vals - hol_dates[np.clip(prv, 0, len(hol_dates) - 1)]) / np.timedelta64(1, "D")
    out["days_to_next_holiday"] = np.minimum(to_next, PROXIMITY_CAP).astype(int)
    out["days_since_last_holiday"] = np.minimum(since, PROXIMITY_CAP).astype(int)
    out["is_pre_holiday"] = (out["days_to_next_holiday"] == 1).astype(int)
    closed = np.zeros(len(idx), dtype=bool)
    for m, d in CLOSED_DAYS:
        closed |= (month == m) & (dom == d)
    out["is_store_closed"] = closed.astype(int)
    return out
