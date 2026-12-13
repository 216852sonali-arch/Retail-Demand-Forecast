import pandas as pd
import pytest

from retail_forecast.models.registry import ModelRegistry, promotion_decision
from retail_forecast.pipelines.bi_export import export_marts


def _meta(model_wape, naive_wape=10.0, model="xgboost"):
    return {"serving_model": model, "metrics": {"test": {model: {"wape": model_wape},
                                                          "seasonal_naive": {"wape": naive_wape}}}}


def test_promotion_gate():
    ok, _ = promotion_decision(_meta(6.0), None, 0.02, 0.05)
    assert ok
    ok, why = promotion_decision(_meta(9.8), None, 0.02, 0.05)
    assert not ok and "seasonal-naive" in why
    assert promotion_decision(_meta(6.1), _meta(6.0), 0.02, 0.05)[0]
    assert not promotion_decision(_meta(6.5), _meta(6.0), 0.02, 0.05)[0]


def test_registry_atomic_promote(tmp_path):
    reg = ModelRegistry(tmp_path)
    rid, _ = reg.create_run("run_a")
    with pytest.raises(FileNotFoundError):
        reg.promote(rid)  # no metadata yet
    reg.write_metadata(rid, {"x": 1})
    reg.promote(rid)
    assert reg.production_run_id() == "run_a" and reg.read_metadata("run_a") == {"x": 1}


def test_bi_export_baseline_fallback_star_schema(cfg, processed):
    m = export_marts(cfg)
    out = cfg.path("paths.marts_dir")
    assert m["model_run_id"] == "baseline_only"
    dim = pd.read_csv(out / "dim_date.csv")
    for table in ("fact_sales_daily", "fact_forecast", "fact_inventory_plan", "fact_inventory_simulation"):
        fact = pd.read_csv(out / f"{table}.csv")
        assert set(fact["date_key"]) <= set(dim["date_key"]), table      # referential integrity
    assert dim["date_key"].is_unique
    kpi = pd.read_csv(out / "kpi_inventory_policy.csv")
    assert kpi["fill_rate_pct"].between(0, 100).all()
    fc = pd.read_csv(out / "fact_forecast.csv")
    assert (fc["record_type"] == "future").sum() == cfg.get("forecast.future_days")
