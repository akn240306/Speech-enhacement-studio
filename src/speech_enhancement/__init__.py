"""Speech Enhancement Studio: shared waveform contracts and audio processing."""

# Chỉ import core ở đây: Evaluation không cần nạp SciPy, Matplotlib hoặc ML.
from .core.contracts import AudioBuffer, Denoiser, EnhancementResult

__all__ = ["AudioBuffer", "Denoiser", "EnhancementResult"]
__version__ = "0.1.0"
