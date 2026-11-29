"""PyTorch MLP classifier for hand gesture recognition from normalized 21-point landmarks."""
from __future__ import annotations

import torch
from torch import nn

from .data import FEATURE_DIM, GESTURE_CLASSES


class GestureMLP(nn.Module):
    """Compact 3-layer MLP trained from scratch on invariant hand-landmark features."""

    def __init__(self, input_dim: int = FEATURE_DIM, num_classes: int = len(GESTURE_CLASSES),
                 hidden_dims: tuple[int, int] = (128, 64), dropout: float = 0.25) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        h1, h2 = int(hidden_dims[0]), int(hidden_dims[1])
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(h2, self.num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"Expected (N, {self.input_dim}) gesture feature tensor, got {tuple(features.shape)}.")
        return self.net(features)
