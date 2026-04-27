"""Galaxy: gravitational clustering-based anomaly detection.

Four-stage pipeline:
1. Preprocess: z-score or row-norm
2. Autoencoder pretraining: learn latent representation
3. Iterative EM: exclude outliers -> update network -> update prototypes
4. GOF scoring: anomaly score = 1 / gravitational force

Usage
-----
>>> from unicad_re import Galaxy, GalaxyConfig
>>> cfg = GalaxyConfig(n_clusters=10, device="auto")
>>> model = Galaxy(cfg)
>>> model.fit(X_train)                # np.ndarray, shape (n, d)
>>> scores = model.predict(X_test)    # returns np.ndarray, shape (m,)
"""

from __future__ import annotations

import numpy as np
import torch

from unicad_re.config import GalaxyConfig
from unicad_re.em import GalaxyEM
from unicad_re.gof import GOFScorer
from unicad_re.model import Autoencoder, pretrain_autoencoder
from unicad_re.preprocessing import make_preprocessor


class Galaxy:
    """Top-level Galaxy model."""

    def __init__(self, config: GalaxyConfig | None = None) -> None:
        self.cfg = config or GalaxyConfig()
        self._set_seeds()
        self.scaler = make_preprocessor(self.cfg.preprocess)
        self.ae: Autoencoder | None = None
        self.em: GalaxyEM | None = None
        self.scorer = GOFScorer(device=self.cfg.torch_device)

    # ------------------------------------------------------------------
    # Public API (matches ADBench interface: fit / predict_score)
    # ------------------------------------------------------------------
    def fit(self, X_train: np.ndarray, y_train: np.ndarray | None = None) -> Galaxy:
        """Train on X_train of shape (n_samples, n_features)."""
        dev = self.cfg.torch_device

        # Stage 1: Preprocess
        if self.scaler is not None:
            self.scaler.fit(X_train)
            X_train = self.scaler.transform(X_train)

        # Stage 2: Build and pretrain autoencoder
        n_features = X_train.shape[1]
        self.ae = Autoencoder(n_features, self.cfg.hidden_dim, self.cfg.latent_dim)

        X_tensor = torch.as_tensor(X_train, dtype=torch.float32)
        if self.cfg.pretrain:
            self.ae = pretrain_autoencoder(
                self.ae,
                X_tensor,
                epochs=self.cfg.pretrain_epochs,
                lr=self.cfg.pretrain_lr,
                batch_size=self.cfg.pretrain_batch_size,
                scheduler_step=self.cfg.pretrain_lr_scheduler_step,
                scheduler_gamma=self.cfg.pretrain_lr_scheduler_gamma,
                device=dev,
            )

        # Stage 3: EM iterations (pass original data, not embedding)
        self.em = GalaxyEM(self.ae, self.cfg)
        self.em.fit(X_tensor.to(dev))

        # Keep the trained autoencoder in sync
        self.ae = self.em.rep_model

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores for X of shape (n_samples, n_features).

        Higher score = more anomalous.
        """
        if self.em is None:
            raise RuntimeError("Galaxy must be fit before predict")
        if self.ae is None:
            raise RuntimeError("Galaxy must be fit before predict")

        dev = self.cfg.torch_device

        # Preprocess (use training statistics, do NOT re-fit)
        if self.scaler is not None:
            X = self.scaler.transform(X)

        # Encode to latent space
        X_tensor = torch.as_tensor(X, dtype=torch.float32).to(dev)
        self.ae = self.ae.to(dev)
        self.ae.eval()
        with torch.no_grad():
            Z = self.ae.encoder(X_tensor)

        # Stage 4: GOF scoring (pass only means — covars/weights default to
        # ones/proportional, matching the original implementation. Passing SMM
        # diag-covars causes det_covars underflow in 128-dim latent space.)
        assert self.em.means is not None
        return self.scorer.get_score(
            Z,
            self.em.means,
            score_type=self.cfg.score_type,
        )

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """Alias for predict() — matches ADBench interface."""
        return self.predict(X)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _set_seeds(self) -> None:
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.cfg.seed)
