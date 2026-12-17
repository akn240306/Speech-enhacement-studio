"""Trộn waveform ở whole-clip SNR, không dùng script mixer của dataset."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..core.contracts import AudioBuffer, validate_audio_buffer


def _power(samples: np.ndarray) -> float:
    # float64 tránh mất độ chính xác khi bình phương/cộng nhiều mẫu float32.
    return float(np.mean(np.square(samples.astype(np.float64))))


def component_snr_db(clean: AudioBuffer, noise: AudioBuffer) -> float:
    """Kiểm tra SNR của mixer; không phải metric đánh giá denoiser.

    Công suất tính trên TOÀN đoạn, kể cả khoảng nghỉ; không trừ mean, không VAD,
    không thêm epsilon để biến nguồn im lặng thành một SNR có vẻ hợp lệ.
    """
    for audio in (clean, noise):
        validate_audio_buffer(audio)
    if clean.sample_rate != noise.sample_rate or clean.n_samples != noise.n_samples:
        raise ValueError("Clean and noise must have the same sample rate and length.")
    speech_power, noise_power = _power(clean.samples), _power(noise.samples)
    if speech_power == 0 or noise_power == 0:
        raise ValueError("SNR mixing requires nonzero clean and noise power.")
    return 10 * (math.log10(speech_power) - math.log10(noise_power))


@dataclass(frozen=True, eq=False)
class MixedAudio:
    clean: AudioBuffer
    noise: AudioBuffer
    noisy: AudioBuffer
    requested_snr_db: float
    measured_snr_db: float
    noise_scale: float
    common_gain: float


def mix_at_snr(
    clean: AudioBuffer, noise: AudioBuffer, snr_db: float, *, peak_limit: float = 0.95
) -> MixedAudio:
    """Return independent float32 buffers satisfying noisy = clean + noise.

    Hệ số noise a = sqrt(P_clean / P_noise) * 10**(-SNR/20).
    Sau đó cùng một gain g <= 1 áp dụng cho cả hai thành phần, giữ SNR.
    Mức SNR hỗ trợ [-40, 40] dB để kiểm tra residual float32 vẫn có ý nghĩa.
    """
    component_snr_db(clean, noise)  # Validate shape/rate/power trước khi tính.
    if isinstance(snr_db, (bool, np.bool_)) or not isinstance(snr_db, (int, float)):
        raise TypeError("snr_db must be a real number.")
    if not math.isfinite(snr_db) or not -40 <= snr_db <= 40:
        raise ValueError("snr_db must be finite and within [-40, 40] dB.")
    if isinstance(peak_limit, bool) or not isinstance(peak_limit, (int, float)):
        raise TypeError("peak_limit must be a real number.")
    if not math.isfinite(peak_limit) or not 0 < peak_limit < 1:
        raise ValueError("peak_limit must be finite and between 0 and 1.")
    speech = clean.samples.astype(np.float64)
    noise_scale = math.sqrt(_power(clean.samples) / _power(noise.samples)) * 10 ** (-snr_db / 20)
    scaled_noise = noise.samples.astype(np.float64) * noise_scale
    # Giới hạn peak của cả 3 buffers; không clip hoặc normalize từng buffer riêng.
    peak = max(float(np.max(np.abs(a))) for a in (speech, scaled_noise, speech + scaled_noise))
    common_gain = min(1.0, peak_limit / peak)
    speech32 = (speech * common_gain).astype(np.float32)
    noise32 = (scaled_noise * common_gain).astype(np.float32)
    noisy32 = speech32 + noise32
    outputs = [AudioBuffer(a, clean.sample_rate) for a in (speech32, noise32, noisy32)]
    measured = component_snr_db(outputs[0], outputs[1])
    if abs(measured - snr_db) > 1e-4:
        raise ValueError("Float32 conversion cannot preserve the requested SNR.")
    for audio in outputs:
        audio.samples.setflags(write=False)
    return MixedAudio(*outputs, float(snr_db), measured, noise_scale, common_gain)
