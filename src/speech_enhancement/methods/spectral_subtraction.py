"""Power-domain spectral subtraction with a noisy-power-relative floor."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real

import numpy as np
from numpy.typing import NDArray

from ..core.contracts import AudioBuffer, EnhancementResult, validate_audio_buffer
from ..noise.estimation import NoiseEstimationConfig, estimate_noise_power
from ..transforms.stft import STFTConfig, istft, stft
from .gain_smoothing import temporal_gain_smoothing, validate_temporal_smoothing


def _validate_parameters(alpha: float, beta: float) -> None:
    for name, value in (("alpha", alpha), ("beta", beta)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")
    if alpha < 0:
        raise ValueError("alpha must be nonnegative.")
    if not 0 <= beta <= 1:
        raise ValueError("beta must be in [0, 1].")


@dataclass(frozen=True)
class SpectralSubtractionConfig:
    """alpha: subtraction strength; beta: floor as a fraction of noisy POWER."""

    stft: STFTConfig = field(default_factory=STFTConfig)
    noise: NoiseEstimationConfig = field(default_factory=NoiseEstimationConfig)
    alpha: float = 1.0
    beta: float = 0.02
    temporal_smoothing: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.stft, STFTConfig):
            raise TypeError("stft must be an STFTConfig.")
        if not isinstance(self.noise, NoiseEstimationConfig):
            raise TypeError("noise must be a NoiseEstimationConfig.")
        _validate_parameters(self.alpha, self.beta)
        object.__setattr__(self, "alpha", float(self.alpha))
        object.__setattr__(self, "beta", float(self.beta))
        object.__setattr__(self, "temporal_smoothing", validate_temporal_smoothing(self.temporal_smoothing))

    def to_dict(self) -> dict[str, object]:
        return {
            "alpha": self.alpha, "beta": self.beta,
            "temporal_smoothing": self.temporal_smoothing,
            "subtraction_domain": "power", "floor_reference": "noisy_power",
            "stft": self.stft.to_dict(), "noise_estimation": self.noise.to_dict(),
        }


def spectral_subtraction_gain(
    noisy_power: NDArray[np.float64],
    noise_power: NDArray[np.float64],
    *,
    alpha: float = 1.0,
    beta: float = 0.02,
) -> NDArray[np.float64]:
    """Return amplitude gain (F, T) from noisy (F, T) and noise (F,) power.

P_out = max(P_noisy - alpha * P_noise, beta * P_noisy).
Gain bằng sqrt(P_out / P_noisy), không phải tỉ lệ power trực tiếp.
"""
    _validate_parameters(alpha, beta)
    for name, values in (("noisy_power", noisy_power), ("noise_power", noise_power)):
        if not isinstance(values, np.ndarray) or values.dtype.kind not in "fiu":
            raise TypeError(f"{name} must be a real numeric NumPy array.")
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"{name} must be finite and nonnegative.")
    if noisy_power.ndim != 2 or 0 in noisy_power.shape:
        raise ValueError("noisy_power must have nonempty shape (frequency, frame).")
    if noise_power.shape != (noisy_power.shape[0],):
        raise ValueError("noise_power must have shape (frequency,).")
    observed = noisy_power.astype(np.float64)
    noise = noise_power.astype(np.float64)
    try:
        with np.errstate(over="raise", invalid="raise"):
            # [:, None] thêm trục time để cùng noise spectrum áp cho mọi frame.
            output_power = np.maximum(
                observed - alpha * noise[:, None], beta * observed,
            )
    except FloatingPointError as error:
        raise ValueError("Subtraction parameters/power overflow float64.") from error

    gain = np.zeros_like(observed)
    # Không cộng epsilon vào mọi ô: ô power=0 được gán gain=0 một cách tường minh.
    np.divide(output_power, observed, out=gain, where=observed > 0)
    np.sqrt(gain, out=gain)
    return gain


class SpectralSubtractionDenoiser:
    """Stateless recording-level denoiser implementing Denoiser.enhance()."""

    method_id = "spectral_subtraction"

    def __init__(self, config: SpectralSubtractionConfig | None = None) -> None:
        self.config = SpectralSubtractionConfig() if config is None else config
        if not isinstance(self.config, SpectralSubtractionConfig):
            raise TypeError("config must be a SpectralSubtractionConfig.")

    def enhance(
        self, audio: AudioBuffer, *, noise_reference: AudioBuffer | None = None,
    ) -> EnhancementResult:
        validate_audio_buffer(audio)
        config = self.config
        if audio.sample_rate != config.stft.sample_rate:
            raise ValueError("Audio and configured sample rates must match; resample explicitly.")
        reference_stft = None
        if noise_reference is not None:
            validate_audio_buffer(noise_reference)
            if noise_reference.sample_rate != audio.sample_rate:
                raise ValueError("Audio and noise reference sample rates must match.")
            reference_stft = stft(noise_reference, config.stft)
            if not reference_stft.valid_frame_mask.any():
                raise ValueError("Manual noise reference needs at least one complete frame.")

        mode = "manual" if noise_reference is not None else "automatic"
        diagnostics: dict[str, object] = {
            "configuration": config.to_dict(), "warnings": [],
        }
        if not np.any(audio.samples):
            # Silence một mẫu cũng hợp lệ. Không cần giả tạo noise estimate từ
            # zero padding, và output dùng array mới để không alias input.
            diagnostics["noise_estimation"] = {
                "mode": mode, "status": "skipped_silent_input", "n_selected_frames": 0,
            }
            return EnhancementResult(
                AudioBuffer(audio.samples.copy(), audio.sample_rate),
                self.method_id, diagnostics,
            )

        transformed = stft(audio, config.stft)
        # Mọi estimate là biến cục bộ của lần gọi: recording sau không dùng
        # noise estimate của recording trước. Không lưu noise state vào self.
        estimate = estimate_noise_power(
            transformed, noise_reference=reference_stft, config=config.noise,
        )
        gain = spectral_subtraction_gain(
            np.abs(transformed.spectrum) ** 2, estimate.power,
            alpha=config.alpha, beta=config.beta,
        )
        if config.temporal_smoothing:
            gain = temporal_gain_smoothing(gain, config.temporal_smoothing)
        # Gain thực, không âm: giảm magnitude và giữ phase noisy ở ô còn khác 0.
        # Giữ cả frame biên cho reconstruction; chỉ estimator bỏ frame padding.
        output = istft(transformed, spectrum=gain * transformed.spectrum)
        diagnostics["noise_estimation"] = estimate.to_diagnostics()
        diagnostics["warnings"] = [
            "Low-energy frames are not guaranteed noise-only; selection is biased "
            "and assumes noise-dominant pauses with approximately stationary noise."
        ] if mode == "automatic" else [
            "Manual profile must match noise conditions and amplitude scale; "
            "speech contamination cannot be ruled out automatically."
        ]
        return EnhancementResult(output, self.method_id, diagnostics)
