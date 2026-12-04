"""Shared model wrapper classes safe for joblib serialization across scripts and API."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class BlendClassifier(BaseEstimator, ClassifierMixin):
    """Weighted probability blend of calibrated base estimators."""

    def __init__(self, models: list[tuple[str, object, float]]) -> None:
        self.models = models
        self.classes_ = np.array([0, 1])

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> "BlendClassifier":
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        total_w = sum(w for _, _, w in self.models)
        prob_pos = np.zeros(len(X), dtype=float)
        for _, model, w in self.models:
            prob_pos += (w / total_w) * model.predict_proba(X)[:, 1]
        prob_pos = np.clip(prob_pos, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - prob_pos, prob_pos])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
