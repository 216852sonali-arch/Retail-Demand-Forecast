"""Real-library smoke tests: skipped automatically when xgboost / torch are not installed."""

import numpy as np
import pytest

from retail_forecast.features.engineering import build_training_frame
from retail_forecast.models.sequences import COVARIATES, build_windows


def test_xgboost_fit_predict_roundtrip(processed, spec, tmp_path):
    pytest.importorskip("xgboost")
    from retail_forecast.models.xgb_model import XGBForecaster

    tf = build_training_frame(processed, spec)
    tf = tf[tf["is_closed"] == 0]
    tr, va = tf.iloc[:-150], tf.iloc[-150:]
    m = XGBForecaster({"n_estimators": 60, "max_depth": 3, "learning_rate": 0.1, "random_state": 1,
                       "tree_method": "hist"}, spec.feature_columns(), spec.level_column, 10)
    m.fit(tr, tr["sales"], va, va["sales"])
    p = m.predict(va)
    assert np.isfinite(p).all() and (p >= 0).all()
    m.save(tmp_path)
    m2 = XGBForecaster.load(tmp_path, spec.feature_columns(), spec.level_column)
    np.testing.assert_allclose(m2.predict(va), p, rtol=1e-5)
    assert not m.feature_importance().empty


def test_lstm_fit_predict_roundtrip(processed, tmp_path):
    pytest.importorskip("torch")
    from retail_forecast.models.lstm_model import LSTMForecaster

    hp = {"horizon_days": 7, "hidden_size": 8, "num_layers": 1, "dropout": 0.0, "batch_size": 64,
          "learning_rate": 0.01, "weight_decay": 0.0, "max_epochs": 3, "patience": 2, "huber_delta": 0.1,
          "grad_clip": 1.0, "num_threads": 1}
    w = build_windows(processed, 28, 7)
    m = LSTMForecaster(hp, 2 + len(COVARIATES), len(COVARIATES), seed=0).fit(w, w)
    p = m.predict(w)
    assert p.shape == (len(w.origins), 7) and np.isfinite(p).all()
    m.save(tmp_path)
    np.testing.assert_allclose(LSTMForecaster.load(tmp_path).predict(w), p, rtol=1e-4, atol=1e-3)
