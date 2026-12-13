import numpy as np
import pytest

from retail_forecast.models import ensemble, intervals, metrics


def test_metrics_known_values():
    y, p = np.array([100.0, 200.0, 300.0]), np.array([110.0, 190.0, 330.0])
    assert metrics.mae(y, p) == pytest.approx(50 / 3)
    assert metrics.wape(y, p) == pytest.approx(50 / 600 * 100)
    assert metrics.bias(y, p) == pytest.approx(30 / 600 * 100)
    assert metrics.mape(np.array([0.0, 100.0]), np.array([5.0, 110.0])) == pytest.approx(10.0)  # zeros excluded


def test_interval_quantiles_cover_residuals():
    rng = np.random.default_rng(0)
    yhat = rng.uniform(2000, 4000, 2000)
    y = yhat * (1 + rng.normal(0, 0.07, 2000))
    q = intervals.fit_relative_quantiles(y, yhat, 0.8)
    lo, hi = intervals.apply_interval(yhat, q)
    assert metrics.coverage(y, lo, hi) == pytest.approx(80, abs=2)


def test_ensemble_weight_prefers_better_model():
    y = np.arange(100, 200.0)
    assert ensemble.fit_weight(y, y, y * 1.5) == 1.0
    assert ensemble.fit_weight(y, y * 1.5, y) == 0.0
