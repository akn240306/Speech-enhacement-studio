"""Unit/contract tests; clean references exist only inside synthetic checks."""

from dataclasses import replace
import json

import numpy as np
import pytest

from speech_enhancement.core.contracts import AudioBuffer, Denoiser
from speech_enhancement.methods.spectral_subtraction import (
    SpectralSubtractionConfig, SpectralSubtractionDenoiser, spectral_subtraction_gain,
)
from speech_enhancement.transforms.stft import STFTConfig, istft, stft


def test_gain_matches_hand_calculation_power_floor_and_zero_power():
    noisy = np.array([[0., 1., 4., 9.], [1., 4., 9., 16.]])
    noise = np.array([1., 2.])
    noisy_before, noise_before = noisy.copy(), noise.copy()
    gain = spectral_subtraction_gain(noisy, noise, alpha=2, beta=0.25)
    expected_output_power = np.array([[0., 0.25, 2., 7.], [0.25, 1., 5., 12.]])
    np.testing.assert_allclose(gain ** 2 * noisy, expected_output_power)
    assert gain[0, 0] == 0
    assert np.all((gain >= 0) & (gain <= 1))
    assert gain[0, 1] == 0.5  # floor=0.25 POWER -> gain=sqrt(0.25), không phải 0.25.
    np.testing.assert_array_equal(noisy, noisy_before)
    np.testing.assert_array_equal(noise, noise_before)


@pytest.mark.parametrize("alpha, beta", [(0., 0.), (1., 1.)])
def test_no_subtraction_or_unity_floor_is_identity_gain(alpha, beta):
    observed = np.array([[1., 4., 0.]])
    gain = spectral_subtraction_gain(observed, np.array([100.]), alpha=alpha, beta=beta)
    np.testing.assert_array_equal(gain, [[1., 1., 0.]])


def test_gain_preserves_complex_phase_where_gain_is_positive():
    spectrum = np.array([[1 + 2j, -2 + 1j], [-1 - 1j, 2 - 3j]])
    gain = spectral_subtraction_gain(np.abs(spectrum) ** 2, np.array([1., 2.]))
    processed = spectrum * gain
    np.testing.assert_allclose(np.angle(processed), np.angle(spectrum))


@pytest.mark.parametrize("n_samples", [1, 127, 511, 512, 513, 16001])
def test_manual_contract_length_nonmutation_and_finite_output(n_samples):
    rng = np.random.default_rng(10)
    audio = AudioBuffer((0.2 * rng.standard_normal(n_samples)).astype(np.float32), 16000)
    profile = AudioBuffer((0.05 * rng.standard_normal(1600)).astype(np.float32), 16000)
    before, profile_before = audio.samples.copy(), profile.samples.copy()
    # Protocol là structural typing: không bắt buộc method kế thừa một STFT base class.
    denoiser: Denoiser = SpectralSubtractionDenoiser()
    result = denoiser.enhance(audio, noise_reference=profile)
    assert result.method_id == "spectral_subtraction"
    assert result.audio.sample_rate == 16000
    assert result.audio.samples.dtype == np.float32
    assert result.audio.samples.shape == (n_samples,)
    assert np.isfinite(result.audio.samples).all()
    assert not np.shares_memory(result.audio.samples, audio.samples)
    assert result.diagnostics["noise_estimation"]["mode"] == "manual"
    assert "elapsed" not in result.diagnostics
    json.dumps(result.diagnostics, allow_nan=False)
    np.testing.assert_array_equal(audio.samples, before)
    np.testing.assert_array_equal(profile.samples, profile_before)


@pytest.mark.parametrize("n_samples", [1, 511, 1024, 16001])
def test_digital_silence_returns_independent_zeros_without_estimation(n_samples):
    audio = AudioBuffer(np.zeros(n_samples, dtype=np.float32), 16000)
    result = SpectralSubtractionDenoiser().enhance(audio)
    np.testing.assert_array_equal(result.audio.samples, audio.samples)
    assert not np.shares_memory(result.audio.samples, audio.samples)
    assert result.diagnostics["noise_estimation"]["status"] == "skipped_silent_input"


def test_automatic_short_input_errors_but_validates_supplied_profile_even_for_silence():
    denoiser = SpectralSubtractionDenoiser()
    with pytest.raises(ValueError, match="manual noise reference"):
        denoiser.enhance(AudioBuffer(np.ones(896, dtype=np.float32), 16000))
    with pytest.raises(ValueError, match="one complete frame"):
        denoiser.enhance(AudioBuffer(np.zeros(1, dtype=np.float32), 16000),
                         noise_reference=AudioBuffer(np.zeros(511, dtype=np.float32), 16000))


@pytest.mark.parametrize("bad_rate", ["audio", "profile"])
def test_sample_rate_mismatch_is_rejected(bad_rate):
    denoiser = SpectralSubtractionDenoiser()
    audio = AudioBuffer(np.zeros(1600, dtype=np.float32), 8000 if bad_rate == "audio" else 16000)
    profile = AudioBuffer(np.zeros(1600, dtype=np.float32), 8000)
    with pytest.raises(ValueError, match="sample rates"):
        denoiser.enhance(audio, noise_reference=profile)


def test_identity_setting_preserves_amplitude_above_one_and_alignment():
    audio = AudioBuffer(np.array([2.5, 0., 0., -1.5, 0.], dtype=np.float32), 16000)
    profile = AudioBuffer(np.ones(512, dtype=np.float32), 16000)
    config = SpectralSubtractionConfig(alpha=0)
    result = SpectralSubtractionDenoiser(config).enhance(audio, noise_reference=profile)
    np.testing.assert_allclose(result.audio.samples, audio.samples, atol=1e-6, rtol=0)


def test_manual_synthetic_interference_is_reduced_with_independent_profile():
    time = np.arange(32000) / 16000
    clean = 0.3 * np.sin(2 * np.pi * 500 * time)
    interference = 0.15 * np.sin(2 * np.pi * 2000 * time)
    noisy = AudioBuffer((clean + interference).astype(np.float32), 16000)
    # Bản quan sát riêng cùng môi trường: khác phase, không truyền chính noise
    # component của mixture như một oracle profile trong ordinary inference.
    observed = AudioBuffer((0.15 * np.sin(2 * np.pi * 2000 * time + 0.7)).astype(np.float32), 16000)
    result = SpectralSubtractionDenoiser().enhance(noisy, noise_reference=observed)
    middle = slice(512, -512)
    before_error = np.mean((noisy.samples[middle] - clean[middle]) ** 2)
    after_error = np.mean((result.audio.samples[middle] - clean[middle]) ** 2)
    assert after_error < before_error * 0.1
    assert result.audio.samples.max() > 0.2


def test_automatic_reduces_noise_in_pauses_on_a_fixed_synthetic_fixture():
    rng = np.random.default_rng(42)
    time = np.arange(32000) / 16000
    active = (time > 0.5) & (time < 1.5)
    samples = 0.3 * active * np.sin(2 * np.pi * 500 * time) + 0.05 * rng.standard_normal(time.size)
    audio = AudioBuffer(samples.astype(np.float32), 16000)
    before = audio.samples.copy()
    result = SpectralSubtractionDenoiser().enhance(audio)
    pause = slice(512, 7000)
    assert np.mean(result.audio.samples[pause] ** 2) < np.mean(audio.samples[pause] ** 2)
    assert result.diagnostics["noise_estimation"]["mode"] == "automatic"
    assert result.diagnostics["warnings"]
    np.testing.assert_array_equal(audio.samples, before)


def test_assumption_failure_continuous_clean_tone_is_mistaken_for_noise():
    time = np.arange(16000) / 16000
    audio = AudioBuffer((0.3 * np.sin(2 * np.pi * 500 * time)).astype(np.float32), 16000)
    result = SpectralSubtractionDenoiser().enhance(audio)
    # Negative example: không có noise-only pause, estimator chọn chính tone.
    # Đây là limitation được chủ động kiểm thử, không phải test khẳng định quality.
    assert np.std(result.audio.samples[512:-512]) < 0.2 * np.std(audio.samples[512:-512])
    assert result.diagnostics["warnings"]


def test_manual_zero_profile_is_identity_and_matches_existing_inverse():
    rng = np.random.default_rng(7)
    audio = AudioBuffer((0.1 * rng.standard_normal(16001)).astype(np.float32), 16000)
    profile = AudioBuffer(np.zeros(512, dtype=np.float32), 16000)
    result = SpectralSubtractionDenoiser().enhance(audio, noise_reference=profile)
    np.testing.assert_allclose(result.audio.samples, istft(stft(audio)).samples, atol=1e-6, rtol=0)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_common_input_profile_scaling_is_preserved_without_hidden_normalization(scale):
    rng = np.random.default_rng(19)
    noisy = (0.2 * rng.standard_normal(1600)).astype(np.float32)
    profile = (0.05 * rng.standard_normal(1600)).astype(np.float32)
    denoiser = SpectralSubtractionDenoiser()
    baseline = denoiser.enhance(AudioBuffer(noisy, 16000),
                               noise_reference=AudioBuffer(profile, 16000))
    scaled = denoiser.enhance(AudioBuffer((noisy * scale).astype(np.float32), 16000),
                             noise_reference=AudioBuffer((profile * scale).astype(np.float32), 16000))
    np.testing.assert_allclose(scaled.audio.samples.astype(np.float64) / scale,
                               baseline.audio.samples, atol=1e-6, rtol=1e-5)


def test_reusing_denoiser_does_not_carry_noise_state_between_recordings():
    rng = np.random.default_rng(81)
    first = AudioBuffer((0.8 * rng.standard_normal(1600)).astype(np.float32), 16000)
    second = AudioBuffer((0.01 * rng.standard_normal(1600)).astype(np.float32), 16000)
    denoiser = SpectralSubtractionDenoiser()
    denoiser.enhance(first)
    after_first = denoiser.enhance(second)
    fresh = SpectralSubtractionDenoiser().enhance(second)
    np.testing.assert_array_equal(after_first.audio.samples, fresh.audio.samples)
    assert after_first.diagnostics == fresh.diagnostics


def test_nondefault_stft_configuration():
    config = SpectralSubtractionConfig(stft=STFTConfig(sample_rate=8000, n_fft=256,
                                                     win_length=128, hop_length=32))
    audio = AudioBuffer(np.ones(1001, dtype=np.float32), 8000)
    result = SpectralSubtractionDenoiser(config).enhance(audio)
    assert result.audio.sample_rate == 8000 and result.audio.n_samples == 1001


@pytest.mark.parametrize("changes, error", [
    ({"alpha": -1}, ValueError), ({"alpha": np.inf}, ValueError),
    ({"alpha": True}, TypeError), ({"beta": -0.1}, ValueError),
    ({"beta": 1.1}, ValueError), ({"beta": np.nan}, ValueError),
    ({"stft": None}, TypeError), ({"noise": None}, TypeError),
])
def test_invalid_algorithm_config(changes, error):
    with pytest.raises(error):
        replace(SpectralSubtractionConfig(), **changes)


@pytest.mark.parametrize("observed, noise, error", [
    (np.ones(2), np.ones(2), ValueError),
    (np.ones((2, 3)), np.ones((2, 1)), ValueError),
    (np.ones((2, 3)), np.array([-1., 1.]), ValueError),
    (np.array([[np.nan]]), np.ones(1), ValueError),
    (np.ones((1, 1), dtype=complex), np.ones(1), TypeError),
])
def test_invalid_power_arrays(observed, noise, error):
    with pytest.raises(error):
        spectral_subtraction_gain(observed, noise)


def test_input_modified_to_nan_after_construction_is_revalidated():
    audio = AudioBuffer(np.zeros(1600, dtype=np.float32), 16000)
    audio.samples[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        SpectralSubtractionDenoiser().enhance(audio)


def test_extreme_parameter_overflow_is_an_explicit_error():
    with pytest.raises(ValueError, match="overflow"):
        spectral_subtraction_gain(np.ones((1, 1)), np.array([1e200]), alpha=1e200)
