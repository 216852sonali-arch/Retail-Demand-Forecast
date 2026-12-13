from __future__ import annotations
from statistics import NormalDist
import math
import pandas as pd


def recommend_inventory(forecast: pd.DataFrame, on_hand: float, on_order: float, lead_time_days: int,
                        review_period_days: int = 1, service_level: float = .95, unit_cost: float = 1.0,
                        order_cost: float = 25.0, annual_holding_rate: float = .22,
                        moq: int = 1, pack_size: int = 1) -> dict:
    if on_hand < 0 or on_order < 0 or lead_time_days < 0 or review_period_days < 1:
        raise ValueError("Inventory values must be non-negative and review_period_days must be >= 1")
    if not .5 <= service_level < 1:
        raise ValueError("service_level must be in [0.5, 1)")
    protection = lead_time_days + review_period_days
    if protection > len(forecast):
        raise ValueError(f"Forecast horizon must cover lead_time_days + review_period_days ({protection}).")
    demand = forecast.forecast_units.to_numpy(dtype=float)[:protection]
    mean_demand = float(demand.sum())
    # Forecast uncertainty proxy for demo only; replace with calibrated residuals by SKU/store in production.
    sigma = float((demand ** 2).sum() ** .5 * .18)
    z = NormalDist().inv_cdf(service_level)
    safety = z * sigma
    reorder_point = float(demand[:max(lead_time_days, 1)].sum() + z * (demand[:max(lead_time_days, 1)] ** 2).sum() ** .5 * .18)
    order_up_to = mean_demand + safety
    position = on_hand + on_order
    raw_qty = max(0, order_up_to - position)
    if raw_qty > 0:
        raw_qty = max(raw_qty, moq)
        raw_qty = math.ceil(raw_qty / max(1, pack_size)) * max(1, pack_size)
    avg_daily = float(demand.mean()) if len(demand) else 0
    annual_demand = avg_daily * 365
    eoq = math.sqrt(2 * annual_demand * order_cost / max(unit_cost * annual_holding_rate, 1e-9)) if annual_demand else 0
    return {"expected_protection_demand": round(mean_demand, 2), "safety_stock": round(safety, 2),
            "reorder_point": round(reorder_point, 2), "order_up_to_level": round(order_up_to, 2),
            "inventory_position": round(position, 2), "recommended_order_qty": int(raw_qty),
            "days_of_cover": round(on_hand / avg_daily, 2) if avg_daily else None,
            "stockout_risk": bool(position < reorder_point), "eoq_reference": round(eoq, 2),
            "protection_days": protection, "service_level": service_level,
            "assumptions": ["Forecast residual proxy of 18%; calibrate from production backtests.",
                            "Demand forecast assumes no future promotion and latest observed price.",
                            "MOQ/pack size and costs are illustrative unless replaced with supplier/finance data."]}
