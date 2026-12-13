"""Pydantic v2 request/response contracts for the public API."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelChoice = Literal["auto", "xgboost", "lstm", "ensemble"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class ForecastRequest(_Strict):
    start_date: date = Field(description="First day to forecast (YYYY-MM-DD).")
    horizon_days: int = Field(7, ge=1, le=28, description="Number of consecutive days to forecast.")
    model: ModelChoice = Field("auto", description="'auto' uses the champion chosen at training time.")
    avg_price: float | None = Field(None, gt=0, description="Planned average item price; default = last observed.")

    model_config = ConfigDict(extra="forbid", protected_namespaces=(), json_schema_extra={
        "example": {"start_date": "2016-04-25", "horizon_days": 7, "model": "auto"}})


class ForecastPoint(BaseModel):
    date: date
    forecast: float = Field(description="Expected units sold.")
    lower: float
    upper: float
    is_future: bool = Field(description="False when the date lies inside the historical record (in-sample).")
    store_closed: bool
    snap_day: bool
    holiday: str | None = None
    components: dict[str, float] = Field(default_factory=dict, description="Per-model forecasts.")


class ForecastResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model: str
    run_id: str
    history_end_date: date
    interval_coverage: float | None
    total_forecast: float
    generated_at: datetime
    forecasts: list[ForecastPoint]


class InventoryRequest(_Strict):
    on_hand: float = Field(ge=0, description="Units physically on hand at end of day before start_date.")
    on_order: float = Field(0, ge=0, description="Units already ordered but not yet received.")
    start_date: date | None = Field(None, description="Default: day after the last observation.")
    lead_time_days: int | None = Field(None, ge=0, le=6)
    review_period_days: int | None = Field(None, ge=1, le=7)
    service_level: float | None = Field(None, ge=0.5, le=0.999)
    model: ModelChoice = "auto"
    avg_price: float | None = Field(None, gt=0)

    @model_validator(mode="after")
    def _protection_window(self) -> InventoryRequest:
        lt, rp = self.lead_time_days, self.review_period_days
        if lt is not None and rp is not None and lt + rp > 7:
            raise ValueError("lead_time_days + review_period_days must be <= 7")
        return self


class InventoryResponse(BaseModel):
    run_id: str
    start_date: date
    protection_days: int
    service_level: float
    expected_demand_units: float
    safety_stock_units: float
    reorder_point_units: float
    order_up_to_units: float
    inventory_position_units: float
    recommended_order_units: float
    days_of_cover: float
    below_reorder_point: bool
    eoq_reference_units: float


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    run_id: str
    serving_model: str
    available_models: list[str]
    history_end_date: date
    created_utc: str | None
    test_metrics: dict[str, dict[str, float]]
    intervals: dict[str, float]

class PanelForecastRequest(_Strict):
    store_id: str = Field(min_length=1, max_length=64, examples=["ST01"])
    product_id: str = Field(min_length=1, max_length=64, examples=["SKU001"])
    horizon_days: int = Field(7, ge=1, le=28)


class PanelInventoryRequest(PanelForecastRequest):
    horizon_days: int = Field(14, ge=1, le=28)
    on_hand: float = Field(ge=0)
    on_order: float = Field(0, ge=0)
    lead_time_days: int = Field(ge=0, le=27)
    review_period_days: int = Field(1, ge=1, le=28)
    service_level: float = Field(.95, ge=.5, lt=1)
    unit_cost: float = Field(1, gt=0)
    order_cost: float = Field(25, ge=0)
    annual_holding_rate: float = Field(.22, gt=0, le=5)
    moq: int = Field(1, ge=1)
    pack_size: int = Field(1, ge=1)

    @model_validator(mode="after")
    def _protection_window(self):
        if self.lead_time_days + self.review_period_days > self.horizon_days:
            raise ValueError("horizon_days must cover lead_time_days + review_period_days")
        return self
