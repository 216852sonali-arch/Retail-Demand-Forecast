"""Back-test an inventory policy on historical demand (lost-sales, periodic review)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from retail_forecast.inventory.policy import InventoryParams, z_score


def simulate_base_stock(dates, demand, forecast, rel_std: float, params: InventoryParams,
                        policy_name: str) -> tuple[pd.DataFrame, dict[str, float]]:
    """Order at end of each day t up to S_t = sum(f[t+1..t+P]) + z*sigma_P.
    Orders placed at end of day t arrive at the start of day t+1+L. Unmet demand is lost.

    ``forecast[t]`` must be a forecast for day t that was available at the end of day t-1-... i.e. the
    models' 7-day-ahead forecasts (valid because P <= 7).
    """
    demand, forecast = np.asarray(demand, float), np.asarray(forecast, float)
    n, P, L = len(demand), params.protection_days, params.lead_time_days
    z = z_score(params.service_level)
    steps = n - P
    if steps <= 0:
        raise ValueError("series too short for simulation")
    on_hand = float(forecast[:P].sum() + z * np.sqrt(np.sum((rel_std * forecast[:P]) ** 2)))
    arrivals = np.zeros(n + L + 2)
    rows = []
    for t in range(steps):
        on_hand += arrivals[t]
        sold = min(on_hand, demand[t])
        lost = demand[t] - sold
        on_hand -= sold
        window = forecast[t + 1: t + 1 + P]
        sigma = float(np.sqrt(np.sum((rel_std * window) ** 2)))
        target = float(window.sum() + z * sigma)
        pipeline = float(arrivals[t + 1:].sum())
        qty = max(0.0, target - (on_hand + pipeline))
        arrivals[t + 1 + L] += qty
        rows.append({"date": dates[t], "policy": policy_name, "demand": demand[t], "sales": sold,
                     "lost_sales": lost, "on_hand_end": on_hand, "order_qty": qty, "order_up_to": target})
    sim = pd.DataFrame(rows)
    total_d = sim["demand"].sum()
    kpi = {
        "policy": policy_name,
        "fill_rate_pct": float(sim["sales"].sum() / total_d * 100),
        "stockout_days": int((sim["lost_sales"] > 0).sum()),
        "stockout_day_rate_pct": float((sim["lost_sales"] > 0).mean() * 100),
        "avg_on_hand_units": float(sim["on_hand_end"].mean()),
        "holding_cost": float(sim["on_hand_end"].sum() * params.holding_cost_per_unit_day),
        "lost_margin_cost": float(sim["lost_sales"].sum() * params.stockout_margin_per_unit),
        "orders_placed": int((sim["order_qty"] > 0).sum()),
        "ordering_cost": float((sim["order_qty"] > 0).sum() * params.order_cost),
        "days": int(len(sim)),
    }
    kpi["total_cost"] = kpi["holding_cost"] + kpi["lost_margin_cost"] + kpi["ordering_cost"]
    return sim, kpi
