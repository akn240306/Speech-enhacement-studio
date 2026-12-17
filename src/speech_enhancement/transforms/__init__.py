"""Shared signal representations; denoisers may choose other representations."""

from .stft import STFTConfig, STFTResult, istft, stft

__all__ = ["STFTConfig", "STFTResult", "istft", "stft"]
