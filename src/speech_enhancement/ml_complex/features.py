"""Separate the normalized inputs from the original spectra used by the loss."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..ml.features import FeatureNormalizer, log_magnitude
from ..transforms.stft import STFTResult
from .config import FEATURE_WIDTH, FEATURES, N_BINS


def complex_features(result: STFTResult) -> NDArray[np.float32]:
    """Return (T, 771) in log-magnitude / real / imaginary order."""
    spectrum = result.spectrum.T
    values = np.concatenate((log_magnitude(result, FEATURES), spectrum.real, spectrum.imag), axis=1)
    features = values.astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Complex features must be finite float32.")
    return features


@dataclass(frozen=True, eq=False)
class ComplexFrameRecord:
    case_id: str
    split: str
    features: NDArray[np.float32]
    noisy: NDArray[np.complex64]
    clean: NDArray[np.complex64]

    def __post_init__(self) -> None:
        if not self.case_id or self.split not in {"train", "validation"}:
            raise ValueError("Complex training accepts only train/validation records.")
        if (self.features.ndim != 2 or self.features.shape[1] != FEATURE_WIDTH
                or not len(self.features) or self.features.dtype != np.float32
                or not np.isfinite(self.features).all()):
            raise ValueError("Expected finite float32 features (T, 771).")
        for spectrum in (self.noisy, self.clean):
            if (spectrum.shape != (len(self.features), N_BINS)
                    or spectrum.dtype != np.complex64 or not np.isfinite(spectrum).all()):
                raise ValueError("Expected aligned finite complex64 spectra (T, 257).")
            if np.any(spectrum[:, (0, -1)].imag != 0):
                raise ValueError("DC and Nyquist coefficients must be real.")
        for values in (self.features, self.noisy, self.clean):
            values.setflags(write=False)


def fit_normalizer(records: list[ComplexFrameRecord]) -> FeatureNormalizer:
    return FeatureNormalizer._fit(records, FEATURE_WIDTH, FEATURES.std_floor)
