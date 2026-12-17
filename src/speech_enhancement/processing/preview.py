"""Bounded display data computed in a worker; never modify export/inference audio."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from ..core.contracts import AudioBuffer, validate_audio_buffer
from ..transforms.stft import stft


@dataclass(frozen=True, eq=False)
class AudioPreview:
    waveform_times: NDArray[np.float64]
    waveform_values: NDArray[np.float64]
    spectrum_times: NDArray[np.float64]
    frequencies: NDArray[np.float64]
    magnitude_db: NDArray[np.float64]
    duration: float
    sample_rate: int
    waveform_group_size: int
    spectrum_group_size: int


def prepare_preview(audio: AudioBuffer, *, max_points: int = 20000, max_frames: int = 1200) -> AudioPreview:
    validate_audio_buffer(audio)
    if max_points < 2 or max_frames < 1:
        raise ValueError("Preview limits must be at least 2 points and 1 frame.")
    step = max(1, math.ceil(audio.n_samples / (max_points // 2)))
    values = audio.samples.astype(np.float64)
    if step == 1:
        times = np.arange(audio.n_samples) / audio.sample_rate
    else:
        starts = np.arange(0, audio.n_samples, step)
        ends = np.minimum(starts + step, audio.n_samples)
        # Min/max envelope giữ các peaks; lấy mỗi mẫu thứ k có thể bỏ mất spike.
        lows = np.minimum.reduceat(values, starts)
        highs = np.maximum.reduceat(values, starts)
        values = np.column_stack((lows, highs)).ravel()
        times = np.repeat((starts + ends - 1) / (2 * audio.sample_rate), 2)

    transformed = stft(audio)
    power = np.abs(transformed.spectrum) ** 2
    group = max(1, math.ceil(power.shape[1] / max_frames))
    starts = np.arange(0, power.shape[1], group)
    counts = np.minimum(group, power.shape[1] - starts)
    # Gộp bằng mean POWER rồi đổi sang dB, không lấy mean của các giá trị dB.
    average_power = np.add.reduceat(power, starts, axis=1) / counts[None, :]
    spectrum_times = np.add.reduceat(transformed.times, starts) / counts
    db = 10 * np.log10(np.maximum(average_power, np.finfo(np.float64).tiny))
    return AudioPreview(times, values, spectrum_times, transformed.frequencies,
                        np.maximum(db, -100), audio.duration_seconds, audio.sample_rate, step, group)
