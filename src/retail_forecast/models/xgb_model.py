"""XGBoost demand model with a scale-free (level-normalised) target."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class XGBForecaster:
    """Predicts ``sales / level`` and rescales, so trend growth does not need extrapolation.

    ``level`` is a history-derived feature column (e.g. ``rolling_mean_28``).
    """

    FILENAME = "model.json"

    def __init__(self, params: dict[str, Any], feature_columns: list[str], level_column: str,
                 early_stopping_rounds: int | None = None):
        self.params = dict(params)
        self.feature_columns = list(feature_columns)
        self.level_column = level_column
        self.early_stopping_rounds = early_stopping_rounds
        self.model = None
        self.best_n_estimators: int | None = None

    def _new_model(self, **override: Any):
        from xgboost import XGBRegressor  # lazy: keeps non-ML tooling importable

        return XGBRegressor(**{**self.params, **override})

    def fit(self, X: pd.DataFrame, y: pd.Series, X_val: pd.DataFrame | None = None,
            y_val: pd.Series | None = None) -> XGBForecaster:
        target = y.to_numpy(float) / X[self.level_column].to_numpy(float)
        if X_val is not None and y_val is not None and self.early_stopping_rounds:
            target_val = y_val.to_numpy(float) / X_val[self.level_column].to_numpy(float)
            self.model = self._new_model(early_stopping_rounds=self.early_stopping_rounds)
            self.model.fit(X[self.feature_columns], target,
                           eval_set=[(X_val[self.feature_columns], target_val)], verbose=False)
            self.best_n_estimators = int(self.model.best_iteration) + 1
        else:
            self.model = self._new_model()
            self.model.fit(X[self.feature_columns], target, verbose=False)
            self.best_n_estimators = int(self.params.get("n_estimators", 100))
        return self

    def refit(self, X: pd.DataFrame, y: pd.Series) -> XGBForecaster:
        """Refit on all data with the iteration count found by early stopping."""
        fresh = XGBForecaster(self.params, self.feature_columns, self.level_column)
        fresh.params["n_estimators"] = self.best_n_estimators or self.params["n_estimators"]
        return fresh.fit(X, y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        ratio = self.model.predict(X[self.feature_columns])
        return np.maximum(ratio * X[self.level_column].to_numpy(float), 0.0)

    def feature_importance(self) -> pd.DataFrame:
        imp = pd.DataFrame({"feature": self.feature_columns,
                            "importance": np.asarray(self.model.feature_importances_, dtype=float)})
        return imp.sort_values("importance", ascending=False).reset_index(drop=True)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(directory / self.FILENAME))

    @classmethod
    def load(cls, directory: Path, feature_columns: list[str], level_column: str,
             params: dict[str, Any] | None = None) -> XGBForecaster:
        obj = cls(params or {}, feature_columns, level_column)
        obj.model = obj._new_model()
        obj.model.load_model(str(directory / cls.FILENAME))
        return obj
