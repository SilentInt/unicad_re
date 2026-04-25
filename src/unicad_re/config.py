"""Configuration for the Galaxy anomaly detection model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass
class GalaxyConfig:
    """All tunable parameters for Galaxy in one place.

    Defaults match the original UniCAD paper / code.
    """

    # Clustering
    n_clusters: int = 10
    outlier_ratio: float = 0.01           # top-l% excluded per EM round

    # Autoencoder architecture
    latent_dim: int = 128
    hidden_dim: int = 128

    # Pretraining
    pretrain: bool = True
    pretrain_epochs: int = 200
    pretrain_lr: float = 3e-3
    pretrain_batch_size: int = 1024
    pretrain_lr_scheduler_step: int = 100
    pretrain_lr_scheduler_gamma: float = 0.1

    # EM fine-tuning
    em_iters: int = 3
    finetune_steps: int = 100             # gradient steps per EM round
    finetune_lr: float = 3e-4
    recon_term: bool = True               # include MSE reconstruction loss
    gravity_version: Literal["scalar", "vector"] = "scalar"  # gravity loss version in EM

    # Scoring
    score_type: Literal["scalar", "vector"] = "vector"

    # Preprocessing
    preprocess: Literal["z-score", "row-norm", "none"] = "z-score"

    # SMM fitting
    smm_max_iter: int = 100
    smm_tol: float = 1e-3

    # Ablation
    abla_clust: str | None = None         # override clustering method

    # Reproducibility & hardware
    seed: int = 42
    device: str = "auto"                  # "auto" | "cpu" | "cuda"

    # ---------- derived (set in __post_init__) ----------
    torch_device: torch.device = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.torch_device = _resolve_device(self.device)
