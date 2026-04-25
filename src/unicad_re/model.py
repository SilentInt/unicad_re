"""Autoencoder for representation learning.

Architecture (matching the original paper):
    Encoder: Linear(d, hidden) -> ReLU -> Linear(hidden, latent)
    Decoder: Linear(latent, hidden) -> ReLU -> Linear(hidden, d)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, TensorDataset


class Encoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(in_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = F.relu(self.linear1(x))
        x = self.linear2(x)
        return x


class Decoder(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(latent_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = F.relu(self.linear1(x))
        x = self.linear2(x)
        return x


class Autoencoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.encoder = Encoder(in_dim, hidden_dim, latent_dim)
        self.decoder = Decoder(latent_dim, hidden_dim, in_dim)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return z, x_hat


def pretrain_autoencoder(
    model: Autoencoder,
    X: torch.Tensor,
    *,
    epochs: int = 200,
    lr: float = 3e-3,
    batch_size: int = 1024,
    scheduler_step: int = 100,
    scheduler_gamma: float = 0.1,
    device: torch.device | None = None,
) -> Autoencoder:
    """Pretrain autoencoder with MSE(sum) reconstruction loss.

    Uses Adam + StepLR(step=100, gamma=0.1), matching the original paper.
    """
    dev = device or torch.device("cpu")
    model = model.to(dev)
    dataset = TensorDataset(X.to(dev))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = StepLR(optimizer, step_size=scheduler_step, gamma=scheduler_gamma)

    model.train()
    for _ in range(epochs):
        for (batch,) in loader:
            _, x_hat = model(batch)
            loss = F.mse_loss(x_hat, batch, reduction="sum")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

    return model


def estimate_alpha(feature: Tensor, cluster_center: Tensor, std: float = 3) -> Tensor:
    """Estimate distance threshold alpha from log-distance statistics.

    Takes pairwise L2 distances between features and cluster centres,
    then computes alpha = exp(mean(log d) - std * std(log d)).
    """
    dists = torch.pairwise_distance(
        feature.unsqueeze(1),
        cluster_center.unsqueeze(0),
        p=2,
    )
    log_dists = torch.log(dists)
    m = torch.mean(log_dists, dim=0)
    s = torch.std(log_dists, dim=0)
    return torch.exp(m - s * std).detach()
