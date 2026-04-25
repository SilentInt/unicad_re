"""Gravitational Outlier Factor (GOF) scoring.

Anomaly score = inverse of gravitational force from cluster centres.

Force formula (from the paper):
    force(x_i, mu_c) = w_c / (pi * sqrt(det Sigma_c) * (1 + d_maha^2))

Scoring:
    scalar:  score(x_i) = 1 / sum_c force(x_i, mu_c)
    vector:  score(x_i) = 1 / || sum_c vec_f(x_i, mu_c) ||
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def get_dcfod_score(feat: Tensor | np.ndarray, means: Tensor, device: str = "cpu") -> np.ndarray:
    """DCFOD scoring: normalised distance to nearest cluster centre."""
    feat = torch.as_tensor(feat, dtype=torch.float32).to(device)
    xe = feat.unsqueeze(1) - means
    dist_to_centers = (xe * xe).sum(dim=2)
    dist = torch.sqrt(dist_to_centers)

    outlier_score, position = torch.min(dist, dim=1)
    for i in range(dist.shape[1]):
        pos = [j for j in range(len(outlier_score)) if position[j] == i]
        if len(pos) > 0:
            max_dist = outlier_score[pos].max()
            outlier_score[pos] = outlier_score[pos] / max_dist

    return outlier_score.cpu().detach().numpy()


class GOFScorer:
    """Score anomalies by the inverse of gravitational force."""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = device

    def get_score(
        self,
        feat: Tensor | np.ndarray,
        means: Tensor | np.ndarray,
        covars: Tensor | np.ndarray | None = None,
        weights: Tensor | np.ndarray | None = None,
        *,
        score_type: str = "vector",
    ) -> np.ndarray:
        """Compute GOF anomaly scores.

        Parameters
        ----------
        feat : (n, d)   Latent-space features.
        means : (k, d)  Cluster centres.
        covars : (k, d)  Diagonal covariances. Defaults to ones.
        weights : (k,)   Mixture weights. Defaults to proportional to cluster sizes.
        score_type : "scalar" | "vector"

        Returns
        -------
        scores : (n,) ndarray   Higher = more anomalous.
        """
        feat = torch.as_tensor(feat, dtype=torch.float32).to(self.device)
        means = torch.as_tensor(means, dtype=torch.float32).to(self.device)

        if covars is None:
            covars = torch.ones(means.shape[0], feat.shape[1], device=self.device)
        else:
            covars = torch.as_tensor(covars, dtype=torch.float32).to(self.device)

        maha = self._mahalanobis_distance_mix_diag(feat, means, covars)

        if weights is None:
            _, indices = torch.min(maha, dim=1)
            weights = F.one_hot(indices.long(), num_classes=means.shape[0]).float().sum(dim=0) / feat.shape[0]
        weights = torch.as_tensor(weights, dtype=torch.float32).reshape(1, -1).to(self.device)

        # Gravitational force computation (original paper formula):
        #   force = w / (pi * sqrt(det(Sigma)) * (1 + maha^2))
        # Compute det_covars in float64 to avoid underflow when latent_dim
        # is large (product of 128 small values underflows in float32)
        covars_np = covars.cpu().numpy().astype(np.float64)
        det_covars = torch.from_numpy(
            np.prod(covars_np, axis=1)
        ).to(self.device)                                              # (k,)
        braces = 1.0 + maha                                          # (n, k)
        denom = torch.pi * torch.sqrt(det_covars) * braces           # (n, k)
        forces = weights / denom                                      # (n, k)

        # Direction vectors (from data point toward cluster centre)
        delta = means.unsqueeze(0) - feat.unsqueeze(1)               # (n, k, d)
        unit_vec = F.normalize(delta, p=2, dim=-1)                   # (n, k, d)
        vec_forces = forces.unsqueeze(2) * unit_vec                  # (n, k, d)

        if score_type == "scalar":
            # score = 1 / (sum of force magnitudes)
            score = 1.0 / forces.sum(dim=1)
        elif score_type == "vector":
            # score = 1 / (norm of resultant force vector)
            score = 1.0 / torch.norm(vec_forces.sum(dim=1), dim=-1)
        else:
            raise ValueError(f"Unknown score_type: {score_type!r}")

        return score.cpu().detach().numpy()

    @staticmethod
    def _mahalanobis_distance_mix_diag(X: Tensor, means: Tensor, covars: Tensor) -> Tensor:
        """Diagonal Mahalanobis distance squared: (n, k).

        d^2(x_i, mu_c) = sum_j (x_ij - mu_cj)^2 / sigma_cj^2
        """
        centred_X = X.unsqueeze(1) - means.unsqueeze(0)              # (n, k, d)
        inv_cov = 1.0 / covars                                       # (k, d)
        result = (centred_X * inv_cov.unsqueeze(0) * centred_X).sum(dim=-1)  # (n, k)
        return result
