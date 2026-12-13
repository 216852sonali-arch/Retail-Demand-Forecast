"""Inventory optimisation: periodic-review (R, S) base-stock policy driven by the demand forecast.

For protection interval P = lead time L + review period R (days):
    mu_P      = sum of forecast demand over the P days after the order point
    sigma_P   = sqrt(sum_t (rel_std * f_t)^2)       # forecast-error std, heteroscedastic
    SS        = z * sigma_P                          # safety stock, z = Phi^-1(service level)
    S         = mu_P + SS                            # order-up-to level
    ROP       = mu_L + z * sigma_L                   # continuous-review equivalent
    EOQ       = sqrt(2 * D * K / h)                  # economic order quantity
    order qty = max(0, S - (on_hand + on_order))
Assumption: daily forecast errors are independent (conservative corrections: raise service_level).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from retail_forecast.config import Config


def z_score(service_level: float) -> float:
    if not 0.5 <= service_level < 1.0:
        raise ValueError("service_level must be in [0.5, 1)")
    return NormalDist().inv_cdf(service_level)


@dataclass(frozen=True)
class InventoryParams:
    lead_time_days: int = 2
    review_period_days: int = 1
    service_level: float = 0.95
    unit_cost: float = 2.30
    order_cost: float = 75.0
    holding_cost_rate: float = 0.22
    stockout_margin_per_unit: float = 0.98

    def __post_init__(self) -> None:
        if self.lead_time_days < 0 or self.review_period_days < 1:
            raise ValueError("lead_time_days >= 0 and review_period_days >= 1 required")
        if self.lead_time_days + self.review_period_days > 7:
            raise ValueError("lead_time + review_period must be <= 7 days (forecast information horizon)")
        z_score(self.service_level)

    @property
    def protection_days(self) -> int:
        return self.lead_time_days + self.review_period_days

    @property
    def holding_cost_per_unit_day(self) -> float:
        return self.unit_cost * self.holding_cost_rate / 365.0

    @classmethod
    def from_config(cls, cfg: Config, **overrides) -> InventoryParams:
        vals = {**cfg.section("inventory"), **{k: v for k, v in overrides.items() if v is not None}}
        return cls(**vals)


def protection_stats(forecasts, rel_std: float, params: InventoryParams) -> dict[str, float]:
    """Stats over the next ``protection_days`` of forecasts (array starting at day t+1)."""
    f = np.asarray(forecasts, float)[: params.protection_days]
    if len(f) < params.protection_days:
        raise ValueError(f"need {params.protection_days} forecast days, got {len(f)}")
    z = z_score(params.service_level)
    sigma = float(np.sqrt(np.sum((rel_std * f) ** 2)))
    lt = f[: max(params.lead_time_days, 1)]
    sigma_lt = float(np.sqrt(np.sum((rel_std * lt) ** 2)))
    mu = float(f.sum())
    return {"z": z, "mu_protection": mu, "sigma_protection": sigma, "safety_stock": z * sigma,
            "order_up_to": mu + z * sigma, "reorder_point": float(lt.sum()) + z * sigma_lt}


def eoq(annual_demand: float, params: InventoryParams) -> float:
    h = params.unit_cost * params.holding_cost_rate
    if annual_demand <= 0 or h <= 0:
        return 0.0
    return math.sqrt(2.0 * annual_demand * params.order_cost / h)


def recommend(forecasts, rel_std: float, on_hand: float, on_order: float,
              params: InventoryParams) -> dict[str, float]:
    st = protection_stats(forecasts, rel_std, params)
    position = on_hand + on_order
    f = np.asarray(forecasts, float)
    avg_daily = float(f.mean())
    order_qty = max(0.0, st["order_up_to"] - position)
    return {
        **st,
        "inventory_position": position,
        "recommended_order_qty": order_qty,
        "days_of_cover": on_hand / avg_daily if avg_daily > 0 else float("inf"),
        "stockout_risk_flag": bool(position < st["reorder_point"]),
        "eoq_reference": eoq(avg_daily * 365.0, params),
    }
