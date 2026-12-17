"""Đo wall time của enhance; caller chuẩn bị copies/setup ngoài khoảng đo."""

import math
from time import perf_counter

from speech_enhancement.core.contracts import AudioBuffer, Denoiser, EnhancementResult


def measure_enhancement(
    denoiser: Denoiser,
    audio: AudioBuffer,
    *,
    noise_reference: AudioBuffer | None = None,
) -> tuple[EnhancementResult, float]:
    start = perf_counter()
    result = denoiser.enhance(audio, noise_reference=noise_reference)
    elapsed = perf_counter() - start
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Elapsed wall time must be finite and nonnegative.")
    return result, elapsed
