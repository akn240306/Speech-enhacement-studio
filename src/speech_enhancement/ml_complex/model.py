"""Real-valued MLP with a linear head for real and imaginary mask components."""

import torch
from torch import nn

from .config import HIDDEN_SIZES, INPUT_WIDTH, OUTPUT_WIDTH


def check_batch(values: torch.Tensor, width: int, name: str) -> None:
    if values.ndim != 2 or values.shape[1] != width or not len(values):
        raise ValueError(f"{name} expects nonempty shape (B, {width}).")
    if values.dtype != torch.float32 or values.device.type != "cpu":
        raise ValueError(f"{name} expects float32 CPU tensors.")
    if not torch.isfinite(values).all():
        raise ValueError(f"{name} contains nonfinite values.")


class ComplexMaskMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        first, second = HIDDEN_SIZES
        self.network = nn.Sequential(
            nn.Linear(INPUT_WIDTH, first), nn.ReLU(),
            nn.Linear(first, second), nn.ReLU(),
            nn.Linear(second, OUTPUT_WIDTH),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        check_batch(features, INPUT_WIDTH, "Complex model input")
        predicted = self.network(features)
        check_batch(predicted, OUTPUT_WIDTH, "Complex model output")
        return predicted
