"""WAV I/O and explicit preprocessing without peak normalization."""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly
import soundfile as sf

from .core.contracts import AudioBuffer, validate_audio_buffer, validate_sample_rate


def to_mono(samples: NDArray[np.float32]) -> NDArray[np.float32]:
    """Copy mono data or average channels in shape (samples, channels).

    Opposite-phase channels can cancel. This is an explicit mean policy, not
    an automatic choice of the best channel or an amplitude normalization.
    """
    if not isinstance(samples, np.ndarray) or samples.dtype != np.dtype("float32"):
        raise TypeError("samples must be a float32 NumPy array.")
    if samples.ndim not in (1, 2) or samples.size == 0:
        raise ValueError("samples must have nonempty shape (N,) or (N, channels).")
    if not np.isfinite(samples).all():
        raise ValueError("samples must not contain NaN or infinity.")
    if samples.ndim == 1:
        return samples.copy()

    # Tính trung bình bằng float64 rồi trở về float32 để giảm sai số cộng kênh.
    return samples.mean(axis=1, dtype=np.float64).astype(np.float32)


def resample_audio(audio: AudioBuffer, target_sample_rate: int = 16000) -> AudioBuffer:
    """Resample using a low-pass FIR/polyphase filter, with zero extension.

    Output length is ceil(N * target_rate / source_rate). Boundary transients
    depend on zero extension; no gain normalization is applied afterward.
    """
    validate_audio_buffer(audio)
    target_sample_rate = validate_sample_rate(target_sample_rate)
    if audio.sample_rate == target_sample_rate:
        return AudioBuffer(audio.samples.copy(), audio.sample_rate)

    divisor = gcd(audio.sample_rate, target_sample_rate)
    up = target_sample_rate // divisor
    down = audio.sample_rate // divisor
    # Không dùng samples[::down]: cần lọc chống aliasing trước khi bỏ mẫu.
    resampled = resample_poly(
        audio.samples.astype(np.float64),
        up,
        down,
        window=("kaiser", 5.0),
        padtype="constant",
        cval=0.0,
    )
    if not np.isfinite(resampled).all() or np.max(np.abs(resampled)) > np.finfo(np.float32).max:
        raise ValueError("Resampled values cannot be represented as finite float32.")
    return AudioBuffer(resampled.astype(np.float32), target_sample_rate)


def load_wav(
    path: str | Path, *, target_sample_rate: int | None = 16000
) -> AudioBuffer:
    """Read a WAV-family file, average channels and optionally resample.

    target_sample_rate=None preserves the recording's original sample rate.
    PCM decoding follows SoundFile's float conversion; no peak normalization.
    """
    if target_sample_rate is not None:
        validate_sample_rate(target_sample_rate)
    with sf.SoundFile(str(path), mode="r") as stream:
        if stream.format not in {"WAV", "WAVEX", "RF64"}:
            raise ValueError("Input must be a WAV-family audio file.")
        sample_rate = stream.samplerate
        # Luôn lấy (N, channels), kể cả mono, để conversion có một quy ước rõ ràng.
        samples = stream.read(dtype="float32", always_2d=True)
    audio = AudioBuffer(to_mono(samples), sample_rate)
    return audio if target_sample_rate is None else resample_audio(audio, target_sample_rate)


def save_wav(path: str | Path, audio: AudioBuffer) -> Path:
    """Write a new float32 WAV file; never overwrite an existing path."""
    validate_audio_buffer(audio)
    destination = Path(path)
    if destination.suffix.lower() != ".wav":
        raise ValueError("Output path must have a .wav extension.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # 'xb' tạo file theo chế độ exclusive: tồn tại rồi thì lỗi ngay, tránh
    # khoảng đua giữa việc kiểm tra exists() và SoundFile mở file để ghi.
    with destination.open("xb") as output:
        sf.write(
            output,
            audio.samples,
            audio.sample_rate,
            format="WAV",
            subtype="FLOAT",
        )
    return destination
