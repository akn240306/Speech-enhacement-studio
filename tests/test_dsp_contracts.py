"""Common inference checks: call both strategies with exactly the same logic.

Đây là contract/integration smoke tests, không phải Evaluation runner implementation.
"""

import inspect
import json

import numpy as np
import pytest

from speech_enhancement.core.contracts import AudioBuffer, Denoiser
from speech_enhancement.methods.spectral_subtraction import SpectralSubtractionDenoiser
from speech_enhancement.methods.wiener import WienerDenoiser


@pytest.fixture(params=[SpectralSubtractionDenoiser, WienerDenoiser], ids=["subtraction", "wiener"])
def denoiser(request) -> Denoiser:
    return request.param()


@pytest.mark.parametrize("n, mode, silent", [
    (1, "manual", False), (16001, "manual", False),
    (1024, "automatic", False), (16001, "automatic", False),
    (1, "automatic", True), (511, "manual", True),
])
def test_common_waveform_contract(denoiser, n, mode, silent):
    rng = np.random.default_rng(100)
    samples = np.zeros(n, dtype=np.float32) if silent else (0.2 * rng.standard_normal(n)).astype(np.float32)
    audio = AudioBuffer(samples, 16000)
    profile = (AudioBuffer((0.05 * rng.standard_normal(1600)).astype(np.float32), 16000)
               if mode == "manual" else None)
    original = audio.samples.copy()
    profile_original = profile.samples.copy() if profile is not None else None
    signature = inspect.signature(denoiser.enhance)
    assert list(signature.parameters) == ["audio", "noise_reference"]
    result = denoiser.enhance(audio, noise_reference=profile)
    assert result.method_id == denoiser.method_id
    assert result.audio.samples.shape == (n,) and result.audio.sample_rate == 16000
    assert result.audio.samples.dtype == np.float32 and np.isfinite(result.audio.samples).all()
    assert not np.shares_memory(result.audio.samples, audio.samples)
    np.testing.assert_array_equal(audio.samples, original)
    if profile is not None:
        np.testing.assert_array_equal(profile.samples, profile_original)
        assert not np.shares_memory(result.audio.samples, profile.samples)
    json.dumps(result.diagnostics, allow_nan=False)
    assert result.diagnostics["noise_estimation"]["mode"] == mode


@pytest.mark.parametrize("mode", ["automatic", "manual"])
def test_shared_call_loop_uses_identical_input_profile_and_noise_selection(mode):
    rng = np.random.default_rng(8)
    audio = AudioBuffer((0.2 * rng.standard_normal(1600)).astype(np.float32), 16000)
    profile = (AudioBuffer((0.05 * rng.standard_normal(1600)).astype(np.float32), 16000)
               if mode == "manual" else None)
    methods: dict[str, Denoiser] = {
        "spectral_subtraction": SpectralSubtractionDenoiser(), "wiener": WienerDenoiser(),
    }
    before = audio.samples.copy()
    results = {}
    for method_id, method in methods.items():
        # Không if/else theo thuật toán; runner của bạn thứ hai có thể gọi tương tự.
        results[method_id] = method.enhance(audio, noise_reference=profile)
        np.testing.assert_array_equal(audio.samples, before)
    first, second = results.values()
    assert first.diagnostics["noise_estimation"] == second.diagnostics["noise_estimation"]
    assert not np.array_equal(first.audio.samples, second.audio.samples)


@pytest.mark.parametrize("problem, message", [
    ("short", "manual noise reference"), ("rate", "sample rates"),
    ("profile_rate", "sample rates"), ("profile_short", "one complete frame"),
    ("mutated", "NaN"),
])
def test_common_invalid_input_policy(denoiser, problem, message):
    n = 896 if problem == "short" else 1600
    audio = AudioBuffer(np.ones(n, dtype=np.float32), 8000 if problem == "rate" else 16000)
    profile = None
    if problem.startswith("profile"):
        profile = AudioBuffer(np.zeros(511 if problem == "profile_short" else 1600, dtype=np.float32),
                              8000 if problem == "profile_rate" else 16000)
        # Profile vẫn phải validate kể cả noisy input là silence.
        audio.samples[:] = 0
    if problem == "mutated":
        audio.samples[0] = np.nan
    with pytest.raises(ValueError, match=message):
        denoiser.enhance(audio, noise_reference=profile)
