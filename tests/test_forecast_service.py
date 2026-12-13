import pytest

from retail_forecast.forecasting.service import ForecastError, ModelUnavailable


def test_blocks_are_consistent_and_complete(service):
    short = service.forecast("2016-04-25", 7)["forecasts"]
    long = service.forecast("2016-04-25", 28)["forecasts"]
    assert [f["forecast"] for f in long[:7]] == [f["forecast"] for f in short]
    assert len(long) == 28 and all(f["is_future"] for f in long)
    assert all(f["lower"] <= f["forecast"] <= f["upper"] for f in long)


def test_far_future_start_has_no_unfilled_gap(service):
    out = service.forecast("2016-06-20", 5, "ensemble")["forecasts"]
    assert len(out) == 5 and all(f["forecast"] > 0 for f in out)


def test_intervals_widen_with_horizon(service):
    f = service.forecast("2016-04-25", 28)["forecasts"]
    assert (f[-1]["upper"] - f[-1]["lower"]) / f[-1]["forecast"] > (f[0]["upper"] - f[0]["lower"]) / f[0]["forecast"]


def test_in_history_dates_flagged_not_future(service):
    f = service.forecast("2016-04-10", 3)["forecasts"]
    assert not any(x["is_future"] for x in f)


def test_christmas_closed_and_recursion_stays_sane(service):
    f = service.forecast("2016-12-19", 14)["forecasts"]
    xmas = next(x for x in f if x["date"] == "2016-12-25")
    assert xmas["store_closed"] and xmas["forecast"] == 0
    after = next(x for x in f if x["date"] == "2017-01-01")
    assert after["forecast"] > 1000          # closure did not poison the lags


@pytest.mark.parametrize("args", [("2010-01-01", 3), ("2016-04-25", 99), ("2030-01-01", 3), ("2016-04-25", 0)])
def test_invalid_requests_raise(service, args):
    with pytest.raises(ForecastError):
        service.forecast(*args)


def test_unknown_or_unavailable_model(service):
    with pytest.raises(ForecastError):
        service.forecast("2016-04-25", 3, "prophet")
    service.bundle.lstm = None
    with pytest.raises(ModelUnavailable):
        service.forecast("2016-04-25", 3, "lstm")
