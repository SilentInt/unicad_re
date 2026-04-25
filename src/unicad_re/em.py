"""Galaxy EM: iterative exclude -> update-network -> update-prototypes.

This is the core algorithm of the Galaxy model. Each EM round:
1. Exclude outliers: remove top-l% points by GOF score (from full data X)
2. Update network: fine-tune autoencoder with gravity + reconstruction loss
3. Update prototypes: re-fit SMM on clean embeddings

The gravity loss follows the original paper formula directly:
    force(x_i, mu_c) = w_c / (pi * sqrt(det Sigma_c) * (1 + d_maha^2))

Scalar loss:  -sum_i log(sum_c force_ic)
Vector loss:  -sum_i log(||sum_c vec_f_ic||)
"""

from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.optim import Adam

from unicad_re.config import GalaxyConfig
from unicad_re.gof import GOFScorer
from unicad_re.model import Autoencoder
from unicad_re.smm import SMM

warnings.filterwarnings("ignore")


class GalaxyEM:
    """Core EM loop for the Galaxy model."""

    def __init__(self, autoencoder: Autoencoder, config: GalaxyConfig) -> None:
        self.rep_model = autoencoder.to(config.torch_device)
        self.cfg = config
        self.device = config.torch_device
        self.k = config.n_clusters
        self.l = config.outlier_ratio
        self.iters = config.em_iters
        self.recon_term = config.recon_term
        self.score_type = config.score_type
        self.gravity_version = config.gravity_version
        self.abla_clust = config.abla_clust
        self.seed = config.seed

        if self.abla_clust is None:
            self.smm = SMM(
                n_components=self.k,
                covariance_type="diag",
                n_iter=config.smm_max_iter,
                tol=config.smm_tol,
                random_state=self.seed,
                params="wmc",
                init_params="wmcd",
            )

        self.scorer = GOFScorer(device=self.device)

        # Cluster parameters (populated during fit)
        self.means: Tensor | None = None
        self.weights: Tensor | None = None
        self.covars: Tensor | None = None
        self.det_covars: Tensor | None = None  # float64 to avoid underflow

    def fit(self, X: Tensor) -> GalaxyEM:
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X).to(self.device)
        elif X.device != self.device:
            X = X.to(self.device)

        # Initial clustering on full data
        self.update_prototypes(X)

        for _ in range(self.iters):
            # Step A: Exclude outliers from full data X
            X_i = self._exclude_outlier_set(X)
            assert not torch.isnan(X_i).any(), "NaN in filtered data"

            # Step B: Fine-tune network on clean data
            self.update_network(X_i)

            # Step C: Re-fit SMM on clean embeddings
            self.update_prototypes(X_i)

        return self

    def _exclude_outlier_set(self, X: Tensor) -> Tensor:
        """Remove top-l% outliers by GOF score.

        Always operates on the full data X (not the filtered X_i from
        previous round), because the encoder has changed and previously
        excluded points may no longer be outliers.
        """
        assert self.means is not None, "Prototypes not initialised"
        Z = self.rep_model.encoder(X)
        score = self.scorer.get_score(
            Z,
            self.means,
            self.covars,
            self.weights,
            score_type=self.score_type,
        )
        threshold = np.percentile(score, 100 * (1 - self.l))
        X_i = X[score <= threshold]
        if X_i.shape[0] == 0:
            return X
        return X_i

    def update_network(self, X: Tensor) -> None:
        """Fine-tune autoencoder with reconstruction + gravity loss.

        Gravity loss follows the original paper formula:
            force = w / (pi * sqrt(det Sigma) * (1 + maha^2))
        """
        assert self.means is not None, "Prototypes not initialised"
        assert self.covars is not None, "Prototypes not initialised"
        assert self.weights is not None, "Prototypes not initialised"
        assert self.det_covars is not None, "Prototypes not initialised"

        optimizer = Adam(self.rep_model.parameters(), lr=self.cfg.finetune_lr)

        for _ in range(self.cfg.finetune_steps):
            self.rep_model.train()
            embed, x_hat = self.rep_model(X)

            # Part 1: Reconstruction loss
            if self.recon_term:
                loss = F.mse_loss(x_hat, X, reduction="sum")
            else:
                loss = torch.tensor(0.0, device=X.device)

            # Part 2: Gravity loss (original paper formula)
            # det_covars is cached from SMM (float64) to avoid underflow
            maha = self._mahalanobis_distance_mix_diag(
                embed, self.means, self.covars
            )  # (n, k)
            braces = 1.0 + maha  # (n, k)
            denom = torch.pi * torch.sqrt(self.det_covars) * braces  # (n, k)
            forces = self.weights / denom  # (n, k)

            if self.gravity_version == "scalar":
                # Scalar: -sum_i log(sum_c force_ic)
                scalar_loss = -forces.sum(dim=1).log().sum()
                loss = loss + scalar_loss
            elif self.gravity_version == "vector":
                # Vector: -sum_i log(||sum_c vec_f_ic||)
                unit_vec = F.normalize(
                    self.means.unsqueeze(0) - embed.unsqueeze(1),
                    p=2,
                    dim=-1,
                )  # (n, k, d)
                force_vec = (forces.unsqueeze(2) * unit_vec).sum(dim=1)  # (n, d)
                vector_loss = -torch.norm(force_vec, dim=-1).log().sum()
                loss = loss + vector_loss
            else:
                raise ValueError(f"Unknown gravity_version: {self.gravity_version!r}")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    def update_prototypes(self, X: Tensor) -> None:
        """Re-fit SMM on encoder embeddings to get new cluster prototypes."""
        Z = self.rep_model.encoder(X)
        Z_np = Z.cpu().detach().numpy()

        if np.isnan(Z_np).any():
            return

        self.smm.fit(Z_np)

        if self.abla_clust is not None:
            return

        means_np = self.smm.means_
        weights_np = self.smm.weights_
        covars_np = self.smm.covars_

        if (
            np.isnan(means_np).any()
            or np.isnan(weights_np).any()
            or np.isnan(covars_np).any()
        ):
            return

        self.means = torch.from_numpy(means_np).to(self.device)
        self.weights = torch.from_numpy(weights_np).to(self.device)
        self.covars = torch.from_numpy(covars_np).to(self.device)

        # Cache det_covars in float64 (from original SMM output) to prevent
        # underflow when latent_dim is large (product of 128 small values)
        det_covars_np = np.prod(covars_np, axis=1)  # float64
        self.det_covars = torch.from_numpy(det_covars_np).to(self.device)

    @staticmethod
    def _mahalanobis_distance_mix_diag(
        X: Tensor, means: Tensor, covars: Tensor
    ) -> Tensor:
        """Diagonal Mahalanobis distance squared: (n, k).

        d^2(x_i, mu_c) = sum_j (x_ij - mu_cj)^2 / sigma_cj^2
        """
        centred_X = X.unsqueeze(1) - means.unsqueeze(0)  # (n, k, d)
        inv_cov = 1.0 / covars  # (k, d)
        result = (centred_X * inv_cov.unsqueeze(0) * centred_X).sum(dim=-1)  # (n, k)
        return result
