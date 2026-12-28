"""Practical STFT Wiener gain using estimated signal/noise power.

Đây là plug-in approximation: thay true spectra bằng các ước lượng từ noisy
audio/profile. Không bảo đảm tính tối ưu của Wiener lý tưởng trên speech thật.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Real

import numpy as np
from numpy.typing import NDArray

from ..core.contracts import AudioBuffer, EnhancementResult, validate_audio_buffer
from ..noise.estimation import NoiseEstimationConfig, estimate_noise_power
from ..transforms.stft import STFTConfig, istft, stft
from .gain_smoothing import temporal_gain_smoothing, validate_temporal_smoothing


DEFAULT_GAIN_FLOOR = math.sqrt(0.02)


def _validate_gain_floor(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError("gain_floor must be a real number.")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError("gain_floor must be finite and in [0, 1].") from error
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("gain_floor must be finite and in [0, 1].")
    return value


@dataclass(frozen=True)
class WienerConfig:
    """Instantaneous power estimate, amplitude floor and optional gain EMA."""

    stft: STFTConfig = field(default_factory=STFTConfig)
    noise: NoiseEstimationConfig = field(default_factory=NoiseEstimationConfig)
    gain_floor: float = DEFAULT_GAIN_FLOOR
    temporal_smoothing: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.stft, STFTConfig):
            raise TypeError("stft must be an STFTConfig.")
        if not isinstance(self.noise, NoiseEstimationConfig):
            raise TypeError("noise must be a NoiseEstimationConfig.")
        object.__setattr__(self, "gain_floor", _validate_gain_floor(self.gain_floor))
        object.__setattr__(self, "temporal_smoothing", validate_temporal_smoothing(self.temporal_smoothing))

    def to_dict(self) -> dict[str, object]:
        return {
            "gain_floor": self.gain_floor, "gain_floor_domain": "amplitude",
            "speech_power_estimator": "nonnegative_noisy_minus_noise",
            "temporal_smoothing": self.temporal_smoothing,
            "power_convention": "magnitude_scaled_stft_squared_not_psd_per_hz",
            "stft": self.stft.to_dict(), "noise_estimation": self.noise.to_dict(),
        }


def wiener_gain(
    noisy_power: NDArray[np.float64],
    noise_power: NDArray[np.float64],
    *,
    gain_floor: float = DEFAULT_GAIN_FLOOR,
) -> NDArray[np.float64]:
    """Return amplitude gain (F, T) for noisy (F, T) and noise (F,) power.

    P_signal_hat = max(P_noisy - P_noise, 0).
    G_raw = P_signal_hat / (P_signal_hat + P_noise).
    Apply amplitude floor only at positive noisy power; zero-power cells use 0.
    """
    gain_floor = _validate_gain_floor(gain_floor)
    for name, values in (("noisy_power", noisy_power), ("noise_power", noise_power)):
        if not isinstance(values, np.ndarray) or values.dtype.kind not in "fiu":
            raise TypeError(f"{name} must be a real numeric NumPy array.")
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"{name} must be finite and nonnegative.")
    if noisy_power.ndim != 2 or 0 in noisy_power.shape:
        raise ValueError("noisy_power must have nonempty shape (frequency, frame).")
    if noise_power.shape != (noisy_power.shape[0],):
        raise ValueError("noise_power must have shape (frequency,).")
    try:
        with np.errstate(over="raise", invalid="raise"):
            observed = noisy_power.astype(np.float64)
            noise = noise_power.astype(np.float64)[:, None]
    except FloatingPointError as error:
        raise ValueError("Power must be representable as finite float64.") from error
    if not np.isfinite(observed).all() or not np.isfinite(noise).all():
        raise ValueError("Power must be representable as finite float64.")

    # Noise shape (F, 1) broadcast qua time, không cần nhân bản thành (F, T).
    speech_power = np.maximum(observed - noise, 0.0)
    # max(P_noisy, P_noise) == P_signal_hat + P_noise. Cách viết này tránh
    # cộng hai số power rất lớn, và giữ đúng công thức cả khi noisy < noise.
    denominator = np.maximum(observed, noise)
    gain = np.zeros_like(observed)
    np.divide(speech_power, denominator, out=gain, where=denominator > 0)
    # Đây đã là amplitude gain của Wiener: KHÔNG lấy sqrt như M2.
    # Không cộng epsilon cố định; các ô noisy power=0 tiếp tục có gain=0.
    np.maximum(gain, gain_floor, out=gain, where=observed > 0)
    return gain


class WienerDenoiser:
    """Waveform strategy; all recording-specific estimates stay local to enhance."""

    method_id = "wiener"

    def __init__(self, config: WienerConfig | None = None) -> None:
        self.config = WienerConfig() if config is None else config
        if not isinstance(self.config, WienerConfig):
            raise TypeError("config must be a WienerConfig.")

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
            # Silence không cần estimate; copy để output không alias input.
            # Profile được cung cấp vẫn phải hợp lệ, giống policy M2.
            diagnostics["noise_estimation"] = {
                "mode": mode, "status": "skipped_silent_input", "n_selected_frames": 0,
            }
            return EnhancementResult(
                AudioBuffer(audio.samples.copy(), audio.sample_rate),
                self.method_id, diagnostics,
            )

        transformed = stft(audio, config.stft)
        # Dùng chung estimator M2; không dùng clean reference hay lưu estimate
        # vào self. Hai recordings gọi cùng instance vẫn được xử lý độc lập.
        estimate = estimate_noise_power(
            transformed, noise_reference=reference_stft, config=config.noise,
        )
        gain = wiener_gain(
            np.abs(transformed.spectrum) ** 2, estimate.power,
            gain_floor=config.gain_floor,
        )
        if config.temporal_smoothing:
            gain = temporal_gain_smoothing(gain, config.temporal_smoothing)
        # Nhân gain vào complex spectrum giữ noisy phase ở các ô output khác 0.
        output = istft(transformed, spectrum=gain * transformed.spectrum)
        diagnostics["noise_estimation"] = estimate.to_diagnostics()
        diagnostics["warnings"] = [
            "Instantaneous estimated powers and a gain floor give a practical "
            "Wiener approximation; optimality and improved speech quality are not guaranteed.",
            (
                "Low-energy frames are not guaranteed noise-only; selection is biased "
                "and assumes noise-dominant pauses with approximately stationary noise."
                if mode == "automatic" else
                "Manual profile must match noise conditions and amplitude scale; "
                "speech contamination cannot be ruled out automatically."
            ),
        ]
        return EnhancementResult(output, self.method_id, diagnostics)
