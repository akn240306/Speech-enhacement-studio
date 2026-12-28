"""Recording-local EMA for real amplitude gains on the shared STFT grid."""

import math
from numbers import Real

import numpy as np


def validate_temporal_smoothing(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError("temporal_smoothing must be a real number.")
    try:
        coefficient = float(value)
    except OverflowError as error:
        raise ValueError("temporal_smoothing must be finite and in [0, 1).") from error
    if not math.isfinite(coefficient) or not 0 <= coefficient < 1:
        raise ValueError("temporal_smoothing must be finite and in [0, 1).")
    return coefficient


def temporal_gain_smoothing(gain: np.ndarray, smoothing: float = 0.0) -> np.ndarray:
    """Return a new (frequency, frame) gain array, starting at the first raw gain.

    The recursion is independent for each frequency. Pass all STFT frames of
    one recording, including boundary frames, in their original order.
    """
    coefficient = validate_temporal_smoothing(smoothing)
    if not isinstance(gain, np.ndarray) or gain.dtype.kind not in "fiu":
        raise TypeError("gain must be a real numeric NumPy array.")
    if gain.ndim != 2 or 0 in gain.shape:
        raise ValueError("gain must have nonempty shape (frequency, frame).")
    if not np.isfinite(gain).all():
        raise ValueError("gain must be finite.")
    if coefficient == 0 or gain.shape[1] == 1:
        return gain.copy()

    # Integral inputs also need to represent fractional interpolated gains.
    smoothed = gain.astype(gain.dtype if gain.dtype.kind == "f" else np.float64)
    for frame in range(1, gain.shape[1]):
        smoothed[:, frame] = (
            coefficient * smoothed[:, frame - 1] + (1 - coefficient) * gain[:, frame]
        )
    return smoothed
