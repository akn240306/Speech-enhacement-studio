"""Cấu hình M6 tường minh, dùng chung cho training và inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path

from ..transforms.stft import STFTConfig


def positive_int(value: int, name: str, *, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def positive_float(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")


@dataclass(frozen=True)
class FeatureConfig:
    stft: STFTConfig = field(default_factory=STFTConfig)
    context_radius: int = 2
    log_floor: float = 1e-7
    std_floor: float = 1e-4

    def __post_init__(self) -> None:
        if not isinstance(self.stft, STFTConfig):
            raise TypeError("stft must be STFTConfig.")
        positive_int(self.context_radius, "context_radius", minimum=0)
        if self.context_radius > 32:
            raise ValueError("context_radius exceeds the small-model limit of 32.")
        positive_float(self.log_floor, "log_floor")
        positive_float(self.std_floor, "std_floor")

    @property
    def n_bins(self) -> int:
        return self.stft.n_fft // 2 + 1

    @property
    def input_size(self) -> int:
        return self.n_bins * (2 * self.context_radius + 1)

    def to_dict(self) -> dict[str, object]:
        return {"stft": self.stft.to_dict(), "context_radius": self.context_radius,
                "log_floor": self.log_floor, "std_floor": self.std_floor}

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> FeatureConfig:
        values = dict(values)
        saved = dict(values.pop("stft", {}))
        numeric = {key: saved.pop(key) for key in ("sample_rate", "n_fft", "win_length", "hop_length") if key in saved}
        stft = STFTConfig(**numeric)
        # Không chấp nhận checkpoint ghi window/scaling khác rồi âm thầm bỏ qua.
        if any(key not in stft.to_dict() or value != stft.to_dict()[key] for key, value in saved.items()):
            raise ValueError("Unsupported saved STFT convention.")
        return cls(stft=stft, **values)


@dataclass(frozen=True)
class ModelConfig:
    hidden_sizes: tuple[int, ...] = (128, 128)

    def __post_init__(self) -> None:
        object.__setattr__(self, "hidden_sizes", tuple(self.hidden_sizes))
        if not 1 <= len(self.hidden_sizes) <= 2:
            raise ValueError("Tiny MLP needs one or two hidden layers.")
        for width in self.hidden_sizes:
            positive_int(width, "hidden layer width")
            if width > 1024:
                raise ValueError("Hidden layer exceeds the tiny-model limit.")


@dataclass(frozen=True)
class TrainingConfig:
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    seed: int = 0
    epochs: int = 10
    batch_size: int = 256
    learning_rate: float = 1e-3
    patience: int = 3
    max_seconds: float = 900.0
    num_threads: int = 4

    def __post_init__(self) -> None:
        if not isinstance(self.features, FeatureConfig) or not isinstance(self.model, ModelConfig):
            raise TypeError("Invalid feature/model configuration.")
        positive_int(self.seed, "seed", minimum=0)
        for name in ("epochs", "batch_size", "patience", "num_threads"):
            positive_int(getattr(self, name), name)
        positive_float(self.learning_rate, "learning_rate")
        positive_float(self.max_seconds, "max_seconds")

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "features": self.features.to_dict()}

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> TrainingConfig:
        values = dict(values)
        features = FeatureConfig.from_dict(values.pop("features", {}))
        model = ModelConfig(**values.pop("model", {}))
        return cls(features=features, model=model, **values)

    @classmethod
    def from_json(cls, path: Path) -> TrainingConfig:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
