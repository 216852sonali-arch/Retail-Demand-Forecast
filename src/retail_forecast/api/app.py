"""FastAPI service for real-time demand forecasts and inventory recommendations.

Run:  uvicorn --factory retail_forecast.api.app:create_app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from retail_forecast import __version__
from retail_forecast.api.schemas import (
    ForecastRequest, ForecastResponse, InventoryRequest, InventoryResponse, ModelChoice, ModelInfo,
    PanelForecastRequest, PanelInventoryRequest)
from retail_forecast.api.security import require_api_key
from retail_forecast.config import Config, load_config
from retail_forecast.forecasting.service import ForecastError, ForecastService, ModelUnavailable, load_bundle
from retail_forecast.inventory.policy import InventoryParams, recommend
from retail_forecast.logging_utils import get_logger, setup_logging
from retail_forecast.pipelines.etl import load_processed
from retail_forecast.panel.model import PanelForecaster
from retail_forecast.panel.inventory import recommend_inventory as recommend_panel_inventory

log = get_logger("retail_forecast.api")

try:  # optional dependency: /metrics is disabled without it
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

    REQUESTS = Counter("rf_http_requests_total", "HTTP requests", ["method", "path", "status"])
    LATENCY = Histogram("rf_http_request_seconds", "Request latency", ["method", "path"])
    FORECASTS = Counter("rf_forecast_days_total", "Forecast days served", ["model"])
except ImportError:  # pragma: no cover
    REQUESTS = LATENCY = FORECASTS = None


class ServiceHolder:
    """Holds the live :class:`ForecastService`; supports atomic hot-reload."""

    def __init__(self, cfg: Config, service: ForecastService | None = None):
        self.cfg, self.service, self.load_error = cfg, service, None
        self._lock = threading.Lock()

    def load(self) -> None:
        try:
            svc = ForecastService(load_processed(self.cfg), load_bundle(self.cfg),
                                  int(self.cfg.get("forecast.max_days_ahead")),
                                  int(self.cfg.get("forecast.max_horizon_days")))
        except Exception as exc:  # noqa: BLE001 - surfaced via /health/ready
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.error("model load failed", extra={"error": self.load_error})
            raise
        with self._lock:
            self.service, self.load_error = svc, None
        log.info("model loaded", extra={"run_id": svc.bundle.run_id, "serving_model": svc.bundle.serving_model})


def get_service(request: Request) -> ForecastService:
    svc = request.app.state.holder.service
    if svc is None:
        raise HTTPException(status_code=503, detail="model not loaded: " + str(request.app.state.holder.load_error))
    return svc


def create_app(cfg: Config | None = None, service: ForecastService | None = None) -> FastAPI:
    cfg = cfg or load_config()
    setup_logging(os.environ.get("RF_LOG_LEVEL", "INFO"), json_logs=os.environ.get("RF_TEXT_LOGS") != "1")
    holder = ServiceHolder(cfg, service)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if holder.service is None:
            try:
                holder.load()
            except Exception:  # noqa: BLE001 - keep serving /health so orchestrators can see why
                pass
        panel_data = cfg.root / "data" / "industrial_demo" / "store_sku_daily.csv"
        panel_model = cfg.root / "models" / "panel" / "global_panel_model.joblib"
        if panel_data.exists() and panel_model.exists():
            try:
                app.state.panel_forecaster = PanelForecaster(panel_data, panel_model)
            except Exception as exc:  # noqa: BLE001
                log.exception("panel model load failed", extra={"error": str(exc)})
        if not app.state.api_key and not app.state.allow_insecure_dev:
            log.error("RF_API_KEY is not set: protected endpoints will reject requests")
        elif not app.state.api_key:
            log.warning("RF_ALLOW_INSECURE_DEV is enabled: API authentication is DISABLED")
        yield

    app = FastAPI(title="Retail Demand Forecast API", version=__version__, lifespan=lifespan,
                  description="Real-time demand forecasts (XGBoost / LSTM / ensemble) and inventory recommendations.")
    app.state.holder = holder
    app.state.panel_forecaster = None
    app.state.api_key = os.environ.get("RF_API_KEY") or None
    app.state.allow_insecure_dev = os.environ.get("RF_ALLOW_INSECURE_DEV", "false").lower() in {"1", "true", "yes"}

    origins = [o.strip() for o in os.environ.get("RF_CORS_ORIGINS", "").split(",") if o.strip()]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                           allow_headers=["X-API-Key", "Content-Type"])

    @app.middleware("http")
    async def observability(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = rid
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001
            log.exception("unhandled error", extra={"request_id": rid, "path": request.url.path})
            response = JSONResponse({"detail": "internal server error", "request_id": rid}, status_code=500)
        elapsed = time.perf_counter() - t0
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        response.headers["X-Request-ID"] = rid
        response.headers["X-Content-Type-Options"] = "nosniff"
        if REQUESTS is not None:
            REQUESTS.labels(request.method, path, str(response.status_code)).inc()
            LATENCY.labels(request.method, path).observe(elapsed)
        log.info("request", extra={"request_id": rid, "method": request.method, "path": request.url.path,
                                   "status": response.status_code, "ms": round(elapsed * 1000, 1)})
        return response

    @app.exception_handler(ForecastError)
    async def _forecast_error(request: Request, exc: ForecastError):
        return JSONResponse({"detail": str(exc), "request_id": getattr(request.state, "request_id", None)},
                            status_code=422)

    @app.exception_handler(ModelUnavailable)
    async def _model_unavailable(request: Request, exc: ModelUnavailable):
        return JSONResponse({"detail": str(exc), "request_id": getattr(request.state, "request_id", None)},
                            status_code=503)

    # ------------------------------------------------------------------ health / ops
    @app.get("/health/live", tags=["ops"])
    def live() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/health/ready", tags=["ops"])
    def ready(request: Request):
        svc = request.app.state.holder.service
        if svc is None:
            return JSONResponse({"status": "not_ready", "error": request.app.state.holder.load_error},
                                status_code=503)
        return {"status": "ready", "run_id": svc.bundle.run_id, "models": svc.bundle.available(),
                "history_end_date": svc.last_date.date().isoformat()}

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        if REQUESTS is None:
            raise HTTPException(status_code=404, detail="prometheus_client not installed")
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # ------------------------------------------------------------------ v1
    v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)], tags=["forecast"])

    def _forecast(svc: ForecastService, start: date, horizon: int, model: str, price: float | None) -> ForecastResponse:
        res = svc.forecast(start, horizon, model, price)
        if FORECASTS is not None:
            FORECASTS.labels(res["model"]).inc(len(res["forecasts"]))
        return ForecastResponse(
            model=res["model"], run_id=res["run_id"], history_end_date=res["history_end_date"],
            interval_coverage=res["interval_coverage"], generated_at=datetime.now(timezone.utc),
            total_forecast=round(sum(f["forecast"] for f in res["forecasts"]), 1), forecasts=res["forecasts"])

    @v1.post("/forecast", response_model=ForecastResponse)
    def forecast_post(req: ForecastRequest, svc: ForecastService = Depends(get_service)):
        return _forecast(svc, req.start_date, req.horizon_days, req.model, req.avg_price)

    @v1.get("/forecast", response_model=ForecastResponse, summary="Forecast (GET form, e.g. for BI tools)")
    def forecast_get(start_date: date, horizon_days: int = Query(7, ge=1, le=28), model: ModelChoice = "auto",
                     avg_price: float | None = Query(None, gt=0), svc: ForecastService = Depends(get_service)):
        return _forecast(svc, start_date, horizon_days, model, avg_price)

    @v1.post("/inventory/recommendation", response_model=InventoryResponse)
    def inventory(req: InventoryRequest, svc: ForecastService = Depends(get_service)):
        try:
            params = InventoryParams.from_config(
                cfg, lead_time_days=req.lead_time_days, review_period_days=req.review_period_days,
                service_level=req.service_level)
        except ValueError as exc:
            raise ForecastError(str(exc)) from exc
        start = req.start_date or (svc.last_date + timedelta(days=1)).date()
        res = svc.forecast(start, params.protection_days, req.model, req.avg_price)
        units = [f["forecast"] for f in res["forecasts"]]
        rel_std = float(svc.bundle.intervals.get("rel_std", 0.1))
        rec = recommend(units, rel_std, req.on_hand, req.on_order, params)
        return InventoryResponse(
            run_id=res["run_id"], start_date=start, protection_days=params.protection_days,
            service_level=params.service_level, expected_demand_units=round(rec["mu_protection"], 1),
            safety_stock_units=round(rec["safety_stock"], 1), reorder_point_units=round(rec["reorder_point"], 1),
            order_up_to_units=round(rec["order_up_to"], 1),
            inventory_position_units=round(rec["inventory_position"], 1),
            recommended_order_units=round(rec["recommended_order_qty"], 1),
            days_of_cover=round(min(rec["days_of_cover"], 9999.0), 2),
            below_reorder_point=rec["stockout_risk_flag"], eoq_reference_units=round(rec["eoq_reference"], 1))

    @v1.get("/model", response_model=ModelInfo)
    def model_info(svc: ForecastService = Depends(get_service)):
        meta = svc.bundle.metadata
        test = {m: {k: float(v) for k, v in vals.items()} for m, vals in meta.get("metrics", {}).get("test", {}).items()}
        return ModelInfo(run_id=svc.bundle.run_id, serving_model=svc.bundle.serving_model,
                         available_models=svc.bundle.available(), history_end_date=svc.last_date.date(),
                         created_utc=meta.get("created_utc"), test_metrics=test,
                         intervals={k: float(v) for k, v in svc.bundle.intervals.items()})

    app.include_router(v1)

    # Multi-store / multi-SKU panel endpoints are additive; the original single-series API remains intact.
    panel = APIRouter(prefix="/v1/panel", dependencies=[Depends(require_api_key)], tags=["multi-store / multi-SKU"])

    def get_panel(request: Request):
        service = request.app.state.panel_forecaster
        if service is None:
            raise HTTPException(status_code=503, detail="Panel model unavailable. Run scripts/prepare_industrial_demo.py first.")
        return service

    @panel.get("/catalog")
    def panel_catalog(service=Depends(get_panel)):
        return service.catalog()

    @panel.post("/forecast")
    def panel_forecast(payload: PanelForecastRequest, service=Depends(get_panel)):
        try:
            store_id = payload.store_id
            product_id = payload.product_id
            horizon = payload.horizon_days
            result = service.forecast(store_id, product_id, horizon)
        except KeyError as exc:
            raise HTTPException(status_code=422, detail=f"Missing required field: {exc.args[0]}") from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"model": service.bundle["model_name"], "data_notice": service.bundle["data_notice"],
                "forecasts": result.to_dict(orient="records")}

    @panel.post("/inventory/recommendation")
    def panel_inventory(payload: PanelInventoryRequest, service=Depends(get_panel)):
        try:
            forecast = service.forecast(payload.store_id, payload.product_id, payload.horizon_days)
            result = recommend_panel_inventory(
                forecast, payload.on_hand, payload.on_order, payload.lead_time_days, payload.review_period_days,
                payload.service_level, payload.unit_cost, payload.order_cost, payload.annual_holding_rate,
                payload.moq, payload.pack_size)
        except KeyError as exc:
            raise HTTPException(status_code=422, detail=f"Missing required field: {exc.args[0]}") from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"store_id": payload.store_id, "product_id": payload.product_id, **result}

    app.include_router(panel)

    admin = APIRouter(prefix="/admin", dependencies=[Depends(require_api_key)], tags=["admin"])

    @admin.post("/reload")
    def reload_models(request: Request):
        try:
            request.app.state.holder.load()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"reload failed: {exc}") from exc
        svc = request.app.state.holder.service
        return {"status": "reloaded", "run_id": svc.bundle.run_id}

    app.include_router(admin)
    return app
