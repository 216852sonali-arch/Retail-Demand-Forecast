import pandas as pd

from retail_forecast.data.calendar import calendar_features, easter_sunday, nth_weekday

M5_NAMES = {"Mother's day": "MothersDay", "Father's day": "FathersDay", "Cinco De Mayo": "CincoDeMayo"}


def test_known_dates():
    assert easter_sunday(2016).isoformat() == "2016-03-27"
    assert easter_sunday(2024).isoformat() == "2024-03-31"
    assert nth_weekday(2015, 11, 3, 4).isoformat() == "2015-11-26"   # Thanksgiving 2015
    assert nth_weekday(2016, 5, 0, -1).isoformat() == "2016-05-30"   # Memorial Day 2016


def test_rule_calendar_matches_real_m5_events(processed):
    cf = calendar_features(processed["date"])
    mine = dict(zip(cf["date"], cf["holiday_name"]))
    ev = processed.dropna(subset=["event_name_1"])
    checked = 0
    for name, grp in ev.groupby(ev["event_name_1"].replace(M5_NAMES)):
        if name in set(cf["holiday_name"].dropna()):
            assert all(mine.get(d) == name for d in grp["date"]), name
            checked += 1
    assert checked >= 15


def test_snap_rule_matches_source(processed):
    cf = calendar_features(processed["date"])
    assert (cf["snap_ca"].to_numpy() == processed["snap_ca"].to_numpy()).all()


def test_store_closed_only_on_christmas(processed):
    cf = calendar_features(processed["date"])
    closed = cf.loc[cf["is_store_closed"] == 1, "date"]
    assert set(closed.dt.strftime("%m-%d")) == {"12-25"}
    assert (processed.loc[processed["is_closed"] == 1, "date"].isin(closed)).all()


def test_proximity_features_bounded():
    cf = calendar_features(pd.date_range("2016-01-01", "2016-12-31"))
    assert cf["days_to_next_holiday"].between(0, 14).all()
    assert cf["days_since_last_holiday"].between(0, 14).all()
    assert cf.loc[cf["date"] == "2016-11-23", "is_pre_holiday"].item() == 1  # day before Thanksgiving
