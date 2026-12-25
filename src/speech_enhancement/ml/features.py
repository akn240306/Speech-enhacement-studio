"""Noisy log-magnitude -> context; paired components -> STFT IRM target.

Module này dùng NumPy/shared STFT, không cần PyTorch. Target là adaptation
của IRM beta=0.5 sang STFT, không phải tái lập toàn bộ model/paper năm 2014.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ..transforms.stft import STFTResult
from .config import FeatureConfig


def log_magnitude(result: STFTResult, config: FeatureConfig) -> NDArray[np.float32]:
    if result.config != config.stft:
        raise ValueError("Feature/STFT conventions do not match.")
    # Shape STFT là (F,T); ML dùng (T,F), mỗi hàng là một frame.
    return np.log(np.maximum(np.abs(result.spectrum).T, config.log_floor)).astype(np.float32)


def ideal_ratio_mask(clean: STFTResult, noise: STFTResult) -> NDArray[np.float32]:
    if (clean.config != noise.config or clean.original_length != noise.original_length
            or clean.spectrum.shape != noise.spectrum.shape):
        raise ValueError("Clean/noise STFT must be aligned with matching conventions.")
    speech_power = np.abs(clean.spectrum) ** 2
    noise_power = np.abs(noise.spectrum) ** 2
    total = speech_power + noise_power
    ratio = np.zeros_like(total)
    # Cả speech/noise bằng 0 -> target 0. Không dùng 0/0 rồi chữa NaN.
    np.divide(speech_power, total, out=ratio, where=total > 0)
    return np.sqrt(ratio).T.astype(np.float32)


@dataclass(frozen=True, eq=False)
class FrameRecord:
    case_id: str
    split: str
    features: NDArray[np.float32]
    targets: NDArray[np.float32]

    def __post_init__(self) -> None:
        if not self.case_id or self.split not in {"train", "validation"}:
            raise ValueError("M6 development accepts only train/validation records.")
        for array in (self.features, self.targets):
            if (not isinstance(array, np.ndarray) or array.dtype != np.float32
                    or array.ndim != 2 or min(array.shape) < 1 or not np.isfinite(array).all()):
                raise ValueError("Frame arrays must be finite nonempty float32 (T,F).")
        if self.features.shape != self.targets.shape:
            raise ValueError("Feature/target frame shapes do not match.")
        if np.any((self.targets < 0) | (self.targets > 1)):
            raise ValueError("IRM targets must lie in [0,1].")
        self.features.setflags(write=False)
        self.targets.setflags(write=False)


class _FeatureRecord(Protocol):
    case_id: str
    split: str
    features: NDArray[np.float32]


@dataclass(frozen=True, eq=False)
class FeatureNormalizer:
    mean: NDArray[np.float32]
    std: NDArray[np.float32]
    fit_case_ids: tuple[str, ...]
    n_frames: int

    def __post_init__(self) -> None:
        for name in ("mean", "std"):
            value = np.asarray(getattr(self, name), dtype=np.float32).copy()
            if value.ndim != 1 or not value.size or not np.isfinite(value).all():
                raise ValueError("Normalizer arrays must be finite frequency vectors.")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if self.mean.shape != self.std.shape or np.any(self.std <= 0):
            raise ValueError("Normalizer mean/std shapes or scale are invalid.")
        object.__setattr__(self, "fit_case_ids", tuple(self.fit_case_ids))
        if not self.fit_case_ids or len(set(self.fit_case_ids)) != len(self.fit_case_ids) or self.n_frames < 1:
            raise ValueError("Normalizer needs unique training IDs and a positive frame count.")

    @classmethod
    def fit(cls, records: Sequence[FrameRecord], config: FeatureConfig) -> FeatureNormalizer:
        return cls._fit(records, config.n_bins, config.std_floor)

    @classmethod
    def _fit(cls, records: Sequence[_FeatureRecord], width: int, std_floor: float) -> FeatureNormalizer:
        if not records or any(record.split != "train" for record in records):
            raise ValueError("Fit normalization using training records only.")
        count = 0
        mean = np.zeros(width, dtype=np.float64)
        m2 = np.zeros(width, dtype=np.float64)
        for record in records:
            x = record.features.astype(np.float64)
            if x.shape[1] != width:
                raise ValueError("Normalizer frequency bins mismatch.")
            # Merge Welford: ổn định hơn E[x^2]-E[x]^2 khi variance gần 0.
            block_mean = x.mean(axis=0)
            block_m2 = np.sum((x - block_mean) ** 2, axis=0)
            delta = block_mean - mean
            total = count + x.shape[0]
            m2 += block_m2 + delta**2 * count * x.shape[0] / total
            mean += delta * x.shape[0] / total
            count = total
        std = np.maximum(np.sqrt(m2 / count), std_floor)
        return cls(mean.astype(np.float32), std.astype(np.float32), tuple(r.case_id for r in records), count)

    def apply(self, features: NDArray[np.float32]) -> NDArray[np.float32]:
        if features.ndim != 2 or features.shape[1] != self.mean.size:
            raise ValueError("Normalizer input frequency bins mismatch.")
        result = ((features.astype(np.float64) - self.mean) / self.std).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("Normalized features contain nonfinite values.")
        return result

    def to_dict(self) -> dict[str, object]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(),
                "fit_case_ids": list(self.fit_case_ids), "n_frames": self.n_frames}

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> FeatureNormalizer:
        return cls(**values)


def context_windows(
    features: NDArray[np.float32], centers: NDArray[np.int64], radius: int
) -> NDArray[np.float32]:
    """Return (B, (2r+1)*F), ordered oldest frame -> newest frame.

    Clip indices để lặp frame biên. Hàm chỉ nhận một recording, nên context
    không thể lấy lẫn recording kế tiếp. Chỉ tạo windows của minibatch hiện tại.
    """
    if (features.ndim != 2 or min(features.shape) < 1 or features.dtype != np.float32
            or centers.ndim != 1 or centers.dtype.kind not in "iu" or not centers.size
            or np.any(centers < 0) or np.any(centers >= features.shape[0])
            or isinstance(radius, bool) or not isinstance(radius, int) or radius < 0):
        raise ValueError("Invalid context features/centers/radius.")
    indices = np.clip(centers[:, None] + np.arange(-radius, radius + 1), 0, len(features) - 1)
    windows = features[indices].reshape(len(centers), -1)
    if not np.isfinite(windows).all():
        raise ValueError("Context features contain nonfinite values.")
    return windows
