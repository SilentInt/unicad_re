"""ADBench-compatible adapter for Galaxy.

Wraps the Galaxy model to match the ADBench interface:
    __init__(seed, model_name)
    fit(X_train, y_train)
    predict_score(X_test)
"""

from __future__ import annotations

import numpy as np

from unicad_re.config import GalaxyConfig
from unicad_re.galaxy import Galaxy


class GalaxyADBench:
    """ADBench-compatible wrapper around Galaxy.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.
    model_name : str
        Model name identifier (used by ADBench for result tracking).
    **kwargs
        Additional keyword arguments forwarded to GalaxyConfig.
        E.g. n_clusters=5, score_type="scalar", device="cpu".
    """

    model_name: str = "Galaxy"

    def __init__(
        self, seed: int = 42, model_name: str = "Galaxy", **kwargs: object
    ) -> None:
        self.seed = seed
        self.model_name = model_name
        self.kwargs = kwargs
        self.model: Galaxy | None = None

    def fit(
        self, X_train: np.ndarray, y_train: np.ndarray | None = None
    ) -> GalaxyADBench:
        """Train the Galaxy model.

        y_train is accepted but ignored (unsupervised model).
        """
        cfg = GalaxyConfig(seed=self.seed, **self.kwargs)  # type: ignore[arg-type]
        self.model = Galaxy(cfg)
        self.model.fit(X_train, y_train)
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores. Higher = more anomalous."""
        assert self.model is not None, "Must call fit() before predict_score()"
        return self.model.predict_score(X)
