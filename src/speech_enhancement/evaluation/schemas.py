"""Một case = một cặp audio; một row = một measured call, kể cả failure."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from speech_enhancement.core.contracts import AudioBuffer
from .metrics import MetricValue


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    noisy: AudioBuffer
    clean: AudioBuffer
    noise_reference: AudioBuffer | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkRow:
    case_id: str
    method_id: str
    run_index: int
    sample_rate: int | None
    n_samples: int | None
    method_config: dict[str, object]
    case_metadata: dict[str, object]
    input_snr_db: MetricValue
    output_snr_db: MetricValue
    snr_improvement_db: MetricValue
    elapsed_seconds: float | None
    status: str
    error: str | None = None
    output_waveform_sha256: str | None = None
