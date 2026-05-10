"""Projection head and distance-based classifier for metric learning."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """MLP that projects embeddings onto a unit hypersphere."""

    def __init__(self, input_dim: int, proj_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class DistanceClassifier(nn.Module):
    """Converts distances to probabilities via learnable sigmoid."""

    def __init__(self, kappa_init: float = 5.0, c_init: float = 1.0) -> None:
        super().__init__()
        self.kappa = nn.Parameter(torch.tensor(kappa_init))
        self.c = nn.Parameter(torch.tensor(c_init))

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.kappa * (self.c - distances))
