"""Preprocessing transforms with a uniform fit/transform interface."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler as _SklearnScaler


class StandardScaler:
    """Z-score standardization: (X - mu) / sigma."""

    def __init__(self) -> None:
        self._inner = _SklearnScaler()

    def fit(self, X: np.ndarray) -> StandardScaler:
        self._inner.fit(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self._inner.transform(X)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self._inner.fit_transform(X)


class RowScaler:
    """Row-wise Lp normalisation: X / ||x_i||.

    Note: fit() stores per-row norms from the training set. When transform()
    is called on a test set with a different number of rows, this will fail.
    z-score (StandardScaler) is the safer default.
    """

    def __init__(self, order: int = 2) -> None:
        self.order = order

    def fit(self, X: np.ndarray) -> RowScaler:
        self.row_sums = np.linalg.norm(X, ord=self.order, axis=1)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X / self.row_sums[:, np.newaxis]

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.transform(X)


def make_preprocessor(kind: str):
    """Factory: returns a scaler object with fit/transform/fit_transform."""
    if kind == "z-score":
        return StandardScaler()
    if kind == "row-norm":
        return RowScaler()
    if kind == "none":
        return None
    raise ValueError(f"Unknown preprocess type: {kind!r}")
