"""Waveform orchestration và validation; không phụ thuộc Qt hoặc metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from ..audio import load_wav
from ..core.contracts import AudioBuffer, Denoiser, EnhancementResult, validate_audio_buffer
from .timing import measure_enhancement


@dataclass(frozen=True, eq=False)
class LoadedAudio:
    audio: AudioBuffer
    path: Path
    original_sample_rate: int
    original_channels: int


def load_for_studio(path: str | Path) -> LoadedAudio:
    """Explicit GUI input policy: WAV -> mono -> 16 kHz, without normalization."""
    path = Path(path).resolve()
    info = sf.info(path)
    return LoadedAudio(load_wav(path, target_sample_rate=16000), path, info.samplerate, info.channels)


def load_reference_for_studio(path: str | Path, noisy: AudioBuffer) -> LoadedAudio:
    """Chuẩn bị clean giống input GUI: mean channels rồi shared resampling.

    Đây là preprocessing công khai trước metric, không phải tự sửa alignment.
    Không crop/pad/shift hoặc peak-normalize để ép cặp khớp nhau. Cùng rate và
    length vẫn chưa chứng minh đúng recording/alignment; caller phải chọn đúng.
    """
    validate_audio_buffer(noisy)
    path = Path(path).resolve()
    info = sf.info(path)
    # Noisy đã được load_for_studio chuyển mono/16 kHz. Clean phải đi qua CÙNG
    # utility trước khi so length, nếu không cặp 44.1/48 kHz đúng cũng bị từ chối.
    audio = load_wav(path, target_sample_rate=noisy.sample_rate)
    if audio.n_samples != noisy.n_samples:
        difference = audio.n_samples - noisy.n_samples
        difference_ms = 1000 * difference / noisy.sample_rate
        raise ValueError(
            "Clean reference không khớp độ dài sau chuyển mono/resampling.\n"
            f"Input đã nạp: mono, {noisy.sample_rate:,} Hz, {noisy.n_samples:,} mẫu "
            f"({noisy.duration_seconds:.9f} s).\n"
            f"Clean gốc: {info.channels} kênh, {info.samplerate:,} Hz, {info.frames:,} mẫu "
            f"({info.duration:.9f} s).\n"
            f"Clean sau chuẩn bị: mono, {audio.sample_rate:,} Hz, {audio.n_samples:,} mẫu "
            f"({audio.duration_seconds:.9f} s).\n"
            f"Chênh lệch (clean - input): {difference:+d} mẫu ({difference_ms:+.6f} ms).\n"
            "Chọn đúng cặp và cùng đoạn thu. App không tự cắt, chèn mẫu hoặc dịch thời gian để ép khớp."
        )
    return LoadedAudio(audio, path, info.samplerate, info.channels)


def _private_copy(audio: AudioBuffer) -> AudioBuffer:
    samples = audio.samples.copy()
    samples.setflags(write=False)
    return AudioBuffer(samples, audio.sample_rate)


def enhance_audio(
    denoiser: Denoiser, audio: AudioBuffer, *, expected_method_id: str,
    noise_reference: AudioBuffer | None = None,
) -> EnhancementResult:
    """API cũ giữ nguyên: chỉ trả EnhancementResult, không thêm timing vào result."""
    result, _ = _enhance(denoiser, audio, expected_method_id=expected_method_id,
                         noise_reference=noise_reference, timed=False)
    return result


def enhance_audio_with_timing(
    denoiser: Denoiser, audio: AudioBuffer, *, expected_method_id: str,
    noise_reference: AudioBuffer | None = None,
) -> tuple[EnhancementResult, float]:
    """GUI và benchmark dùng cùng helper/boundary; constructor ở ngoài call này."""
    result, elapsed = _enhance(denoiser, audio, expected_method_id=expected_method_id,
                              noise_reference=noise_reference, timed=True)
    return result, elapsed


def _enhance(denoiser, audio, *, expected_method_id, noise_reference, timed):
    validate_audio_buffer(audio)
    if noise_reference is not None:
        validate_audio_buffer(noise_reference)
        if noise_reference.sample_rate != audio.sample_rate:
            raise ValueError("Input and noise reference sample rates must match.")
    # Frozen dataclass không khóa array. Bản sao riêng/read-only giúp một method
    # viết sai không phá input mà GUI đang giữ hoặc input của method kế tiếp.
    work = _private_copy(audio)
    profile = _private_copy(noise_reference) if noise_reference is not None else None
    if timed:
        result, elapsed = measure_enhancement(denoiser, work, noise_reference=profile)
    else:
        result, elapsed = denoiser.enhance(work, noise_reference=profile), None
    if not np.array_equal(work.samples, audio.samples):
        raise ValueError("Denoiser modified its input samples.")
    if profile is not None and not np.array_equal(profile.samples, noise_reference.samples):
        raise ValueError("Denoiser modified its noise reference.")
    if not isinstance(result, EnhancementResult):
        raise TypeError("Denoiser must return EnhancementResult.")
    validate_audio_buffer(result.audio)
    if result.method_id != expected_method_id:
        raise ValueError("Denoiser returned the wrong method ID.")
    if (result.audio.sample_rate, result.audio.n_samples) != (audio.sample_rate, audio.n_samples):
        raise ValueError("Denoiser output must preserve sample rate and sample count.")
    # Tách ownership output: cả Identity-like methods cũng không để GUI giữ
    # chính buffer private của inference. Alignment cần algorithm/impulse tests.
    return EnhancementResult(
        AudioBuffer(result.audio.samples.copy(), result.audio.sample_rate),
        result.method_id, result.diagnostics,
    ), elapsed
