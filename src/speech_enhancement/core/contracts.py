"""Contract v0.1: waveform vào/ra, không phụ thuộc representation của thuật toán."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


def validate_sample_rate(sample_rate: int) -> int:
    """Validate a positive integer sample rate and return a Python int."""
    # bool cũng là subclass của int trong Python, nhưng True không phải 1 Hz.
    if isinstance(sample_rate, (bool, np.bool_)) or not isinstance(
        sample_rate, (int, np.integer)
    ):
        raise TypeError("sample_rate must be a positive integer in Hz.")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be greater than zero.")
    return int(sample_rate)


def _validate_samples(samples: NDArray[np.float32]) -> None:
    if not isinstance(samples, np.ndarray):
        raise TypeError("samples must be a NumPy array.")
    if samples.dtype != np.dtype("float32"):
        raise TypeError("samples must have dtype float32.")
    if samples.ndim != 1:
        raise ValueError("samples must be mono with shape (N,).")
    if samples.size == 0:
        raise ValueError("samples must contain at least one sample.")
    if not np.isfinite(samples).all():
        raise ValueError("samples must not contain NaN or infinity.")


@dataclass(frozen=True, eq=False)
class AudioBuffer:
    """Mono float32 waveform with an explicit sample rate.

    frozen prevents field reassignment, but the array itself remains mutable.
    Treat samples as read-only at API boundaries; processing must not mutate it.
    Equality is deliberately not generated: NumPy arrays need explicit comparison.
    """

    samples: NDArray[np.float32]
    sample_rate: int

    def __post_init__(self) -> None:
        _validate_samples(self.samples)
        object.__setattr__(self, "sample_rate", validate_sample_rate(self.sample_rate))

    @property
    def n_samples(self) -> int:
        return int(self.samples.size)

    @property
    def duration_seconds(self) -> float:
        return self.n_samples / self.sample_rate


def validate_audio_buffer(audio: AudioBuffer) -> None:
    """Revalidate at a public boundary, including arrays changed by a caller."""
    if not isinstance(audio, AudioBuffer):
        raise TypeError("audio must be an AudioBuffer.")
    # Kiểm tra lại vì caller vẫn có thể đã sửa các phần tử sau khi tạo buffer.
    _validate_samples(audio.samples)
    validate_sample_rate(audio.sample_rate)


@dataclass(frozen=True, eq=False)
class EnhancementResult:
    """Waveform result and JSON-compatible diagnostics; timing stays external."""

    audio: AudioBuffer
    method_id: str
    diagnostics: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_audio_buffer(self.audio)
        if not isinstance(self.method_id, str):
            raise TypeError("method_id must be a string.")
        if not self.method_id.strip():
            raise ValueError("method_id must not be empty.")
        if not isinstance(self.diagnostics, Mapping):
            raise TypeError("diagnostics must be a mapping.")
        if not all(isinstance(key, str) for key in self.diagnostics):
            raise TypeError("diagnostics keys must be strings.")

        # Sao chép mapping ngoài cùng để không dùng chung dictionary do caller giữ.
        diagnostics = dict(self.diagnostics)
        # allow_nan=False ngăn JSON chứa NaN/Infinity không hợp lệ.
        json.dumps(diagnostics, allow_nan=False)
        object.__setattr__(self, "diagnostics", diagnostics)


class Denoiser(Protocol):
    """Shared inference interface; clean/ground-truth noise are not arguments."""

    def enhance(
        self,
        audio: AudioBuffer,
        *,
        noise_reference: AudioBuffer | None = None,
    ) -> EnhancementResult:
        ...
