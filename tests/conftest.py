from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_forecast.config import Config  # noqa: E402
from retail_forecast.features.engineering import FeatureSpec  # noqa: E402
from retail_forecast.forecasting.service import ForecastService, ModelBundle  # noqa: E402
from retail_forecast.pipelines.etl import load_processed, run_etl  # noqa: E402


@pytest.fixture()
def cfg(tmp_path) -> Config:
    """An isolated project root containing the real config and the real sample data."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "data" / "sample").mkdir(parents=True)
    shutil.copy(ROOT / "data/sample/daily_sales_sample.csv", tmp_path / "data/sample/")
    data = yaml.safe_load((ROOT / "configs/config.yaml").read_text())
    return Config(data, tmp_path)


@pytest.fixture()
def processed(cfg) -> pd.DataFrame:
    run_etl(cfg)
    return load_processed(cfg)


@pytest.fixture()
def spec(cfg) -> FeatureSpec:
    return FeatureSpec.from_config(cfg)


class StubXGB:
    """Deterministic stand-in: same-weekday mean with a SNAP uplift."""

    def predict(self, X):
        return X["same_dow_mean"].to_numpy() * np.where(X["snap_ca"] == 1, 1.05, 1.0)


class StubLSTM:
    def predict(self, w):
        return np.repeat(w.level[:, None], w.y.shape[1], axis=1)


@pytest.fixture()
def service(processed, spec) -> ForecastService:
    bundle = ModelBundle("test_run", {"metrics": {"test": {}}}, spec, StubXGB(), StubLSTM(), 0.5,
                         {"coverage": 0.8, "q_lo": -0.1, "q_hi": 0.1, "rel_std": 0.07}, "xgboost")
    return ForecastService(processed, bundle, max_days_ahead=400)
