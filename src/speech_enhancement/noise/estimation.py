"""Estimate magnitude-scaled STFT power, not a power-per-Hz PSD.

Các hàm ở đây chỉ nhận STFT của noisy audio và optional observed profile.
Không có clean speech hoặc ground-truth noise trong inference API.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..transforms.stft import STFTConfig, STFTResult


@dataclass(frozen=True)
class NoiseEstimationConfig:
    """Automatic selection settings; manual mode uses every complete frame."""

    low_energy_fraction: float = 0.2
    min_valid_frames: int = 5

    def __post_init__(self) -> None:
        fraction = self.low_energy_fraction
        if isinstance(fraction, (bool, np.bool_)) or not isinstance(fraction, Real):
            raise TypeError("low_energy_fraction must be a real number.")
        if not np.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("low_energy_fraction must be finite and in (0, 1].")
        count = self.min_valid_frames
        if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)):
            raise TypeError("min_valid_frames must be an integer.")
        if count < 1:
            raise ValueError("min_valid_frames must be at least 1.")
        object.__setattr__(self, "low_energy_fraction", float(fraction))
        object.__setattr__(self, "min_valid_frames", int(count))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, eq=False)
class NoiseEstimate:
    """Internal estimate: power shape (frequency,), plus selection provenance.

frame_indices là chỉ số cột trong STFT nguồn của estimator: noisy audio ở
automatic mode, observed profile ở manual mode. Không phải frame labels.
"""

    power: NDArray[np.float64]
    stft_config: STFTConfig
    mode: Literal["automatic", "manual"]
    n_valid_frames: int
    frame_indices: tuple[int, ...]

    @property
    def n_selected_frames(self) -> int:
        return len(self.frame_indices)

    def to_diagnostics(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "status": "estimated",
            "power_convention": "magnitude_scaled_stft_squared_not_psd_per_hz",
            "n_valid_frames": self.n_valid_frames,
            "n_selected_frames": self.n_selected_frames,
            "selected_frame_indices": list(self.frame_indices),
        }


def _power_and_complete_frames(
    result: STFTResult,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    if not isinstance(result, STFTResult):
        raise TypeError("Expected an STFTResult.")
    spectrum = result.spectrum
    expected_shape = (result.config.n_fft // 2 + 1, result.times.size)
    # Frozen dataclass không ngăn caller sửa array: kiểm tra lại ở API boundary.
    if not np.iscomplexobj(spectrum) or spectrum.shape != expected_shape:
        raise ValueError("STFT spectrum must be complex with the original shape.")
    if not np.isfinite(spectrum).all():
        raise ValueError("STFT spectrum must be finite.")
    try:
        with np.errstate(over="raise", invalid="raise"):
            power = np.abs(spectrum.astype(np.complex128)) ** 2
    except FloatingPointError as error:
        raise ValueError("STFT power cannot be represented as finite float64.") from error
    return power, np.flatnonzero(result.valid_frame_mask)


def estimate_noise_power(
    noisy: STFTResult,
    *,
    noise_reference: STFTResult | None = None,
    config: NoiseEstimationConfig | None = None,
) -> NoiseEstimate:
    """Average power over observed-profile or low-energy complete frames.

Automatic: require min_valid_frames, select ceil(fraction * frame count).
Manual: require at least one complete frame, use all of them. Both spectra
must use exactly the same STFT configuration; no implicit resampling/scaling.
"""
    config = NoiseEstimationConfig() if config is None else config
    if not isinstance(config, NoiseEstimationConfig):
        raise TypeError("config must be a NoiseEstimationConfig.")
    noisy_power, noisy_indices = _power_and_complete_frames(noisy)
    if noise_reference is not None:
        power, valid_indices = _power_and_complete_frames(noise_reference)
        if noisy.config != noise_reference.config:
            raise ValueError("Noisy audio and noise reference STFT configurations must match.")
        if valid_indices.size == 0:
            raise ValueError("Manual noise reference needs at least one complete frame.")
        selected = valid_indices
        mode = "manual"
    else:
        power, valid_indices = noisy_power, noisy_indices
        if valid_indices.size < config.min_valid_frames:
            raise ValueError(
                f"Automatic noise estimation needs at least {config.min_valid_frames} "
                f"complete frames; got {valid_indices.size}. Provide a manual noise reference."
            )
        # One-sided FFT bỏ nửa phổ âm. Theo Parseval, nhân đôi các bins có
        # đối tác âm; riêng DC và Nyquist (FFT chẵn) không được nhân đôi.
        # Tổng này tỉ lệ với energy của windowed waveform, đủ để xếp hạng.
        weights = np.full(power.shape[0], 2.0)
        weights[0] = 1.0
        if noisy.config.n_fft % 2 == 0:
            weights[-1] = 1.0
        energies = weights @ power[:, valid_indices]
        count = math.ceil(config.low_energy_fraction * valid_indices.size)
        # Stable sort: nếu cùng energy thì chọn frame xuất hiện trước.
        order = np.argsort(energies, kind="stable")[:count]
        selected = np.sort(valid_indices[order])
        mode = "automatic"

    # axis=1 là chiều time: (frequency, selected frames) -> (frequency,).
    estimate = np.mean(power[:, selected], axis=1, dtype=np.float64)
    if not np.isfinite(estimate).all():
        raise ValueError("Estimated noise power must be finite.")
    estimate.setflags(write=False)
    return NoiseEstimate(
        estimate, noisy.config, mode, int(valid_indices.size),
        tuple(int(index) for index in selected),
    )
