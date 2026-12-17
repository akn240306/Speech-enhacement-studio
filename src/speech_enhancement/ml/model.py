"""Tiny fully connected mask predictor; không tính STFT bên trong model."""

from __future__ import annotations

import torch
from torch import nn

from .config import FeatureConfig, ModelConfig


class TinyMaskMLP(nn.Module):
    def __init__(self, features: FeatureConfig, model: ModelConfig) -> None:
        super().__init__()
        self.input_size = features.input_size
        self.n_bins = features.n_bins
        layers: list[nn.Module] = []
        previous = self.input_size
        for width in model.hidden_sizes:
            layers.extend((nn.Linear(previous, width), nn.ReLU()))
            previous = width
        layers.extend((nn.Linear(previous, self.n_bins), nn.Sigmoid()))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.input_size:
            raise ValueError(f"Model expects shape (B, {self.input_size}).")
        if features.dtype != torch.float32 or features.device.type != "cpu":
            raise ValueError("M6 baseline expects float32 CPU tensors.")
        return self.network(features)
