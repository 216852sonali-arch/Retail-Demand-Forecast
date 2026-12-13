import numpy as np
import pytest

from retail_forecast.inventory.policy import InventoryParams, eoq, recommend, z_score
from retail_forecast.inventory.simulation import simulate_base_stock


def test_z_score_known_values():
    assert z_score(0.95) == pytest.approx(1.6449, abs=1e-3)
    with pytest.raises(ValueError):
        z_score(1.0)


def test_params_validation():
    with pytest.raises(ValueError):
        InventoryParams(lead_time_days=6, review_period_days=3)


def test_recommendation_math():
    p = InventoryParams(lead_time_days=2, review_period_days=1, service_level=0.95)
    r = recommend([1000, 1000, 1000], 0.1, on_hand=500, on_order=0, params=p)
    sigma = np.sqrt(3) * 100
    assert r["mu_protection"] == 3000
    assert r["safety_stock"] == pytest.approx(z_score(0.95) * sigma)
    assert r["recommended_order_qty"] == pytest.approx(3000 + r["safety_stock"] - 500)
    assert r["below_reorder_point"] if "below_reorder_point" in r else r["stockout_risk_flag"]
    # enough stock -> no order
    assert recommend([1000] * 3, 0.1, 9000, 0, p)["recommended_order_qty"] == 0


def test_higher_service_level_means_more_safety_stock():
    lo = recommend([1000] * 3, 0.1, 0, 0, InventoryParams(service_level=0.90))["safety_stock"]
    hi = recommend([1000] * 3, 0.1, 0, 0, InventoryParams(service_level=0.99))["safety_stock"]
    assert hi > lo


def test_eoq_formula():
    p = InventoryParams(unit_cost=2.0, order_cost=50.0, holding_cost_rate=0.25)
    assert eoq(10_000, p) == pytest.approx(np.sqrt(2 * 10_000 * 50 / 0.5))


def test_simulation_service_level_tradeoff_and_conservation():
    rng = np.random.default_rng(1)
    base = 3000 + 500 * np.sin(np.arange(200) * 2 * np.pi / 7)
    demand = base * (1 + rng.normal(0, 0.07, 200))
    dates = np.arange(200)
    res = {}
    for sl in (0.80, 0.99):
        sim, kpi = simulate_base_stock(dates, demand, base, 0.07, InventoryParams(service_level=sl), f"sl{sl}")
        res[sl] = kpi
        assert np.allclose(sim["sales"] + sim["lost_sales"], sim["demand"])
        assert (sim["on_hand_end"] >= -1e-9).all()
    assert res[0.99]["fill_rate_pct"] > res[0.80]["fill_rate_pct"]
    assert res[0.99]["avg_on_hand_units"] > res[0.80]["avg_on_hand_units"]
