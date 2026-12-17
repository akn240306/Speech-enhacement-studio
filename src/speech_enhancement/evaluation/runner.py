"""Runner chỉ biết waveform contract, không import concrete DSP/neural methods."""

from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
import json
import math

import numpy as np

from speech_enhancement.core.contracts import (
    AudioBuffer, Denoiser, EnhancementResult, validate_audio_buffer,
)
from speech_enhancement.processing.timing import measure_enhancement
from .metrics import MetricValue, snr_db, snr_improvement
from .schemas import BenchmarkCase, BenchmarkRow


def json_snapshot(values: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(values, Mapping) or not all(isinstance(k, str) for k in values):
        raise TypeError("Metadata/config must be a mapping with string keys.")
    return json.loads(json.dumps(dict(values), allow_nan=False))


def private_copy(audio: AudioBuffer | None) -> AudioBuffer | None:
    if audio is None:
        return None
    return AudioBuffer(audio.samples.copy(), audio.sample_rate)


def validate_case(case: BenchmarkCase) -> None:
    validate_audio_buffer(case.noisy)
    validate_audio_buffer(case.clean)
    if (case.noisy.sample_rate, case.noisy.n_samples) != (
        case.clean.sample_rate, case.clean.n_samples
    ):
        raise ValueError("Clean/noisy rate and length must match; do not auto-fix.")
    if case.noise_reference is not None:
        validate_audio_buffer(case.noise_reference)
        if case.noise_reference.sample_rate != case.noisy.sample_rate:
            raise ValueError("Observed profile rate must match noisy rate.")
    json_snapshot(case.metadata)


def validate_result(result, method_id, case, input_copy, profile_copy) -> None:
    if not isinstance(result, EnhancementResult):
        raise TypeError("enhance must return EnhancementResult.")
    validate_audio_buffer(result.audio)
    if result.method_id != method_id:
        raise ValueError("Returned method ID does not match mapping key.")
    if (result.audio.sample_rate, result.audio.n_samples) != (
        case.noisy.sample_rate, case.noisy.n_samples
    ):
        raise ValueError("Output rate/length violates waveform contract.")
    if not np.array_equal(input_copy.samples, case.noisy.samples):
        raise ValueError("Method mutated its noisy input.")
    if profile_copy is not None and not np.array_equal(
        profile_copy.samples, case.noise_reference.samples
    ):
        raise ValueError("Method mutated its observed profile.")
    json_snapshot(result.diagnostics)


def waveform_sha256(audio: AudioBuffer) -> str:
    """Hash decoded float32 samples + rate, độc lập với WAV container metadata."""
    digest = sha256(str(audio.sample_rate).encode("ascii") + b"\0")
    digest.update(audio.samples.astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def run_benchmark(
    cases: Sequence[BenchmarkCase],
    denoisers: Mapping[str, Denoiser],
    *,
    method_configs: Mapping[str, Mapping[str, object]],
    warmup_runs: int = 0,
    measured_runs: int = 1,
    on_result: Callable[[BenchmarkCase, str, int, EnhancementResult], None] | None = None,
) -> list[BenchmarkRow]:
    for name, value, minimum in (
        ("warmup_runs", warmup_runs, 0), ("measured_runs", measured_runs, 1)
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if not isinstance(cases, Sequence) or any(not isinstance(c, BenchmarkCase) for c in cases):
        raise TypeError("cases must be a sequence of BenchmarkCase objects.")
    ids = [case.case_id for case in cases]
    if not ids or any(not isinstance(i, str) or not i.strip() for i in ids):
        raise ValueError("Cases require nonempty IDs and a nonempty case list.")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case IDs.")
    if not denoisers or set(denoisers) != set(method_configs):
        raise ValueError("Denoiser/config keys must match and not be empty.")
    if any(not isinstance(i, str) or not i.strip() for i in denoisers):
        raise ValueError("Method IDs must be nonempty strings.")
    configs = {key: json_snapshot(value) for key, value in method_configs.items()}
    missing = MetricValue(None, "not_computed")
    rows = []

    for case in cases:
        input_snr, case_error = missing, None
        rate, length, metadata = None, None, {}
        try:
            metadata = json_snapshot(case.metadata)
            validate_case(case)
            rate, length = case.noisy.sample_rate, case.noisy.n_samples
            input_snr = snr_db(case.clean, case.noisy)
        except (TypeError, ValueError, OverflowError) as error:
            case_error = f"{type(error).__name__}: {error}"

        for method_id, denoiser in denoisers.items():
            warmup_error = None
            if case_error is None:
                for index in range(warmup_runs):
                    x, profile = private_copy(case.noisy), private_copy(case.noise_reference)
                    try:
                        result = denoiser.enhance(x, noise_reference=profile)
                    except Exception as error:
                        warmup_error = ("error", f"warmup {index}: {type(error).__name__}: {error}")
                        break
                    try:
                        validate_result(result, method_id, case, x, profile)
                    except (TypeError, ValueError, OverflowError) as error:
                        warmup_error = ("invalid_output", f"warmup {index}: {error}")
                        break

            for run_index in range(measured_runs):
                output_snr, improvement = missing, missing
                elapsed, error_text, result, output_hash = None, case_error, None, None
                status = "invalid_input" if case_error else "ok"
                if warmup_error is not None:
                    status, error_text = warmup_error
                if status == "ok":
                    x, profile = private_copy(case.noisy), private_copy(case.noise_reference)
                    try:
                        result, elapsed = measure_enhancement(
                            denoiser, x, noise_reference=profile
                        )
                    except Exception as error:
                        status, error_text = "error", f"{type(error).__name__}: {error}"
                    else:
                        try:
                            if not math.isfinite(elapsed) or elapsed < 0:
                                raise ValueError("Invalid elapsed wall time.")
                            validate_result(result, method_id, case, x, profile)
                            output_snr = snr_db(case.clean, result.audio)
                            improvement = snr_improvement(input_snr, output_snr)
                            output_hash = waveform_sha256(result.audio)
                        except (TypeError, ValueError, OverflowError) as error:
                            status, error_text = "invalid_output", f"{type(error).__name__}: {error}"
                rows.append(BenchmarkRow(
                    case.case_id, method_id, run_index, rate, length,
                    json_snapshot(configs[method_id]), json_snapshot(metadata),
                    input_snr, output_snr, improvement, elapsed, status, error_text, output_hash,
                ))
                if status == "ok" and on_result is not None:
                    on_result(case, method_id, run_index, result)
    return rows
