"""Waveform SNR: không chuẩn hóa, căn lại thời gian hoặc thêm epsilon ngầm."""

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from speech_enhancement.core.contracts import AudioBuffer, validate_audio_buffer


@dataclass(frozen=True)
class MetricValue:
    value: float | None
    status: str

    def __post_init__(self) -> None:
        statuses = {"finite", "undefined_reference", "positive_infinity",
                    "nonfinite_operand", "not_computed"}
        if self.status not in statuses:
            raise ValueError(f"Unknown metric status: {self.status}")
        if self.status == "finite":
            if isinstance(self.value, (bool, np.bool_)) or not isinstance(self.value, Real):
                raise TypeError("A finite metric requires a real number.")
            if not math.isfinite(self.value):
                raise ValueError("A finite metric must not contain NaN/Infinity.")
            object.__setattr__(self, "value", float(self.value))
        elif self.value is not None:
            raise ValueError("Nonfinite/not-computed metrics must use None plus a status.")


def snr_db(clean: AudioBuffer, observed: AudioBuffer) -> MetricValue:
    validate_audio_buffer(clean)
    validate_audio_buffer(observed)
    if (clean.sample_rate, clean.n_samples) != (
        observed.sample_rate, observed.n_samples
    ):
        raise ValueError("SNR requires matching sample rate and length.")

    # Đổi CẢ HAI operands trước subtraction, tránh tính sai số ở float32.
    reference = clean.samples.astype(np.float64)
    estimate = observed.samples.astype(np.float64)
    error = reference - estimate
    reference_energy = float(np.sum(reference * reference, dtype=np.float64))
    error_energy = float(np.sum(error * error, dtype=np.float64))
    if reference_energy == 0:
        return MetricValue(None, "undefined_reference")
    if error_energy == 0:
        return MetricValue(None, "positive_infinity")
    # Hiệu hai log tránh overflow của phép chia hai năng lượng rất chênh nhau.
    value = 10 * (math.log10(reference_energy) - math.log10(error_energy))
    return MetricValue(value, "finite")


def snr_improvement(input_snr: MetricValue, output_snr: MetricValue) -> MetricValue:
    if input_snr.status != "finite" or output_snr.status != "finite":
        return MetricValue(None, "nonfinite_operand")
    if input_snr.value is None or output_snr.value is None:
        raise ValueError("A finite metric must contain a value.")
    if not math.isfinite(input_snr.value) or not math.isfinite(output_snr.value):
        raise ValueError("Finite metrics must not contain NaN/Infinity.")
    return MetricValue(output_snr.value - input_snr.value, "finite")


def evaluate_enhancement(clean: AudioBuffer, noisy: AudioBuffer,
                         enhanced: AudioBuffer) -> dict[str, MetricValue]:
    """Dùng chung cho GUI/report; clean chỉ đi vào phép đo, không vào inference."""
    before, after = snr_db(clean, noisy), snr_db(clean, enhanced)
    return {"input_snr_db": before, "output_snr_db": after,
            "snr_improvement_db": snr_improvement(before, after)}
