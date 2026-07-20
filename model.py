"""
Baseline DeepESD-style CNN for statistical downscaling (pure PyTorch).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DeepESD(nn.Module):
    """
    Simple convolutional downscaling model.

    Parameters
    ----------
    n_predictors : int
        Number of input predictor channels.
    n_outputs : int
        Number of output grid points (lat * lon).
    hidden_filters : tuple[int, int, int], optional
        Convolution layer output channels.
    """

    def __init__(
        self,
        n_predictors: int,
        n_outputs: int,
        hidden_filters: tuple[int, int, int] = (50, 25, 1),
    ) -> None:
        super().__init__()
        f1, f2, f3 = hidden_filters
        self.conv_1 = nn.Conv2d(n_predictors, f1, kernel_size=3, padding=1)
        self.conv_2 = nn.Conv2d(f1, f2, kernel_size=3, padding=1)
        self.conv_3 = nn.Conv2d(f2, f3, kernel_size=3, padding=1)
        self.out = nn.Linear(16 * 16 * f3, n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv_1(x))
        x = torch.relu(self.conv_2(x))
        x = torch.relu(self.conv_3(x))
        x = torch.flatten(x, start_dim=1)
        return self.out(x)
