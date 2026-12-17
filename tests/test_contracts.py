from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from speech_enhancement.core.contracts import (
    AudioBuffer, EnhancementResult, validate_audio_buffer,
)


def test_audio_duration_and_frozen_fields():
    audio = AudioBuffer(np.zeros(32000, dtype=np.float32), 16000)
    assert audio.n_samples == 32000
    assert audio.duration_seconds == 2.0
    with pytest.raises(FrozenInstanceError):
        audio.sample_rate = 8000


@pytest.mark.parametrize("samples, error", [
    ([0.0], TypeError),
    (np.zeros(3, dtype=np.float64), TypeError),
    (np.zeros((3, 1), dtype=np.float32), ValueError),
    (np.empty(0, dtype=np.float32), ValueError),
    (np.array([np.nan], dtype=np.float32), ValueError),
    (np.array([np.inf], dtype=np.float32), ValueError),
])
def test_invalid_audio_samples(samples, error):
    with pytest.raises(error):
        AudioBuffer(samples, 16000)


@pytest.mark.parametrize("rate, error", [
    (True, TypeError), (16000.0, TypeError), (0, ValueError), (-1, ValueError),
])
def test_invalid_sample_rate(rate, error):
    with pytest.raises(error):
        AudioBuffer(np.zeros(1, dtype=np.float32), rate)


def test_revalidation_catches_mutated_array():
    audio = AudioBuffer(np.zeros(1, dtype=np.float32), 16000)
    audio.samples[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_audio_buffer(audio)


def test_result_has_independent_default_diagnostics():
    audio = AudioBuffer(np.zeros(1, dtype=np.float32), 16000)
    first = EnhancementResult(audio, "identity")
    second = EnhancementResult(audio, "identity")
    first.diagnostics["warning"] = "example"
    assert second.diagnostics == {}


@pytest.mark.parametrize("diagnostics, error", [
    ({1: "bad key"}, TypeError), ({"value": object()}, TypeError),
    ({"value": float("nan")}, ValueError), ([], TypeError),
])
def test_result_diagnostics_must_be_json_compatible(diagnostics, error):
    audio = AudioBuffer(np.zeros(1, dtype=np.float32), 16000)
    with pytest.raises(error):
        EnhancementResult(audio, "identity", diagnostics)


def test_result_rejects_empty_method_id():
    with pytest.raises(ValueError):
        EnhancementResult(AudioBuffer(np.zeros(1, dtype=np.float32), 16000), " ")
