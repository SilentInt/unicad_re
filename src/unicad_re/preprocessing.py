"""Preprocessing transforms with a uniform fit/transform interface."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler as _SklearnScaler


class StandardScaler:
    """Z-score standardization: (X - mu) / sigma."""

    def __init__(self) -> None:
        self._inner = _SklearnScaler()

    def fit(self, X: NDArray[np.floating]) -> StandardScaler:
        self._inner.fit(X)
        return self

    def transform(self, X: NDArray[np.floating]) -> NDArray[np.floating]:
        return np.asarray(self._inner.transform(X), dtype=np.float64)

    def fit_transform(self, X: NDArray[np.floating]) -> NDArray[np.floating]:
        return np.asarray(self._inner.fit_transform(X), dtype=np.float64)


class RowScaler:
    """Row-wise Lp normalisation: X / ||x_i||.

    Note: fit() stores per-row norms from the training set. When transform()
    is called on a test set with a different number of rows, this will fail.
    z-score (StandardScaler) is the safer default.
    """

    def __init__(self, order: int = 2) -> None:
        self.order = order

    def fit(self, X: NDArray[np.floating]) -> RowScaler:
        self.row_sums = np.linalg.norm(X, ord=self.order, axis=1)
        return self

    def transform(self, X: NDArray[np.floating]) -> NDArray[np.floating]:
        result: NDArray[np.floating] = X / self.row_sums[:, np.newaxis]
        return result

    def fit_transform(self, X: NDArray[np.floating]) -> NDArray[np.floating]:
        self.fit(X)
        return self.transform(X)


def make_preprocessor(
    kind: str,
) -> StandardScaler | RowScaler | None:
    """Factory: returns a scaler object with fit/transform/fit_transform."""
    if kind == "z-score":
        return StandardScaler()
    if kind == "row-norm":
        return RowScaler()
    if kind == "none":
        return None
    raise ValueError(f"Unknown preprocess type: {kind!r}")
