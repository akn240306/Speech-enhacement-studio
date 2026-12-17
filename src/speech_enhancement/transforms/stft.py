"""Explicit STFT conventions and length-preserving inverse reconstruction."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.signal import ShortTimeFFT, windows

from ..core.contracts import AudioBuffer, validate_audio_buffer, validate_sample_rate


@dataclass(frozen=True)
class STFTConfig:
    """Periodic Hann, one-sided magnitude scaling, phase_shift=0, zero padding."""

    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 512
    hop_length: int = 128

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample_rate", validate_sample_rate(self.sample_rate))
        for name in ("n_fft", "win_length", "hop_length"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be an integer.")
            object.__setattr__(self, name, int(value))
        if self.win_length < 2:
            raise ValueError("win_length must be at least 2.")
        if self.n_fft < self.win_length:
            raise ValueError("n_fft must be at least win_length.")
        if not 1 <= self.hop_length < self.win_length:
            raise ValueError("hop_length must be between 1 and win_length - 1.")

    def to_dict(self) -> dict[str, object]:
        """Include fixed conventions so saved experiments remain interpretable."""
        return {
            **asdict(self),
            "window": "hann_periodic",
            "fft_mode": "onesided",
            "scaling": "magnitude",
            "phase_shift": 0,
            "boundary_padding": "zeros",
            "detrend": None,
            "short_signal_padding": "right_to_win_length",
        }


def _make_transform(config: STFTConfig) -> ShortTimeFFT:
    if not isinstance(config, STFTConfig):
        raise TypeError("config must be an STFTConfig.")
    transform = ShortTimeFFT(
        windows.hann(config.win_length, sym=False),
        hop=config.hop_length,
        fs=config.sample_rate,
        mfft=config.n_fft,
        fft_mode="onesided",
        scale_to="magnitude",
        phase_shift=0,
    )
    if not transform.invertible:
        raise ValueError("The window/hop configuration is not invertible.")
    return transform


def _validate_spectrum(spectrum: np.ndarray, expected_shape: tuple[int, int]) -> None:
    if not isinstance(spectrum, np.ndarray) or not np.iscomplexobj(spectrum):
        raise TypeError("spectrum must be a complex NumPy array.")
    if spectrum.shape != expected_shape:
        raise ValueError(f"spectrum shape must be {expected_shape}, got {spectrum.shape}.")
    if not np.isfinite(spectrum).all():
        raise ValueError("spectrum must not contain NaN or infinity.")


@dataclass(frozen=True, eq=False)
class STFTResult:
    """Complex spectrum (frequency, frame), configuration and padding metadata."""

    spectrum: NDArray[np.complex128]
    config: STFTConfig
    original_length: int
    analysis_length: int

    def __post_init__(self) -> None:
        transform = _make_transform(self.config)
        for name in ("original_length", "analysis_length"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be an integer.")
            if value < 1:
                raise ValueError(f"{name} must be positive.")
        if self.analysis_length != max(self.original_length, self.config.win_length):
            raise ValueError("analysis_length does not match the short-signal padding policy.")
        _validate_spectrum(
            self.spectrum,
            (self.config.n_fft // 2 + 1, transform.p_num(self.analysis_length)),
        )

    @property
    def frequencies(self) -> NDArray[np.float64]:
        return np.fft.rfftfreq(self.config.n_fft, d=1 / self.config.sample_rate)

    @property
    def times(self) -> NDArray[np.float64]:
        # SciPy đặt tâm frame tại p * hop; p có thể âm ở biên trái.
        return _make_transform(self.config).t(self.analysis_length)

    @property
    def valid_frame_mask(self) -> NDArray[np.bool_]:
        """Frames wholly inside original audio; exclude all boundary padding."""
        transform = _make_transform(self.config)
        centers = (
            np.arange(self.spectrum.shape[1]) + transform.p_min
        ) * self.config.hop_length
        starts = centers - self.config.win_length // 2
        return (starts >= 0) & (starts + self.config.win_length <= self.original_length)


def stft(audio: AudioBuffer, config: STFTConfig | None = None) -> STFTResult:
    """Transform audio without resampling or mutating its samples.

    With config=None, use the input sample rate and default window/FFT/hop.
    Explicit config/input sample-rate mismatch is an error.
    """
    validate_audio_buffer(audio)
    config = STFTConfig(sample_rate=audio.sample_rate) if config is None else config
    transform = _make_transform(config)
    if config.sample_rate != audio.sample_rate:
        raise ValueError("Audio and STFTConfig sample rates must match; resample explicitly.")

    analysis_length = max(audio.n_samples, config.win_length)
    # SciPy STFT/iSTFT có minimum length. Ghi cả N gốc và N đã pad để khôi phục
    # một mẫu cũng đúng, thay vì giả rằng k1=1 được SciPy hỗ trợ trực tiếp.
    analysis = np.pad(
        audio.samples.astype(np.float64),
        (0, analysis_length - audio.n_samples),
        mode="constant",
    )
    spectrum = transform.stft(analysis, padding="zeros")
    return STFTResult(spectrum, config, audio.n_samples, analysis_length)


def istft(
    result: STFTResult, *, spectrum: NDArray[np.complex128] | None = None
) -> AudioBuffer:
    """Invert the original or a processed complex spectrum using saved metadata."""
    if not isinstance(result, STFTResult):
        raise TypeError("result must be an STFTResult.")
    transform = _make_transform(result.config)
    work = result.spectrum if spectrum is None else spectrum
    expected = (result.config.n_fft // 2 + 1, transform.p_num(result.analysis_length))
    _validate_spectrum(work, expected)
    reconstructed = transform.istft(work, k0=0, k1=result.analysis_length)
    # Chỉ bỏ các mẫu do wrapper thêm; không tự shift/crop để khớp clean reference.
    reconstructed = reconstructed[: result.original_length]
    if not np.isfinite(reconstructed).all() or np.max(np.abs(reconstructed)) > np.finfo(np.float32).max:
        raise ValueError("Reconstructed values cannot be represented as finite float32.")
    return AudioBuffer(reconstructed.astype(np.float32), result.config.sample_rate)
