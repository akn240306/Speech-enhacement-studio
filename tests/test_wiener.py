"""Independent reference calculations and synthetic behavior for M3 Wiener."""

from dataclasses import replace
import math

import numpy as np
import pytest

from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.methods.wiener import WienerConfig, WienerDenoiser, wiener_gain
from speech_enhancement.transforms.stft import STFTConfig


def test_gain_matches_hand_calculation_and_floor_is_amplitude():
    noisy = np.array([[0., 1., 4., 9.], [1., 4., 9., 16.]])
    noise = np.array([1., 2.])
    before, noise_before = noisy.copy(), noise.copy()
    gain = wiener_gain(noisy, noise, gain_floor=0.1)
    expected = np.array([[0., 0.1, 3 / 4, 8 / 9], [0.1, 1 / 2, 7 / 9, 7 / 8]])
    np.testing.assert_allclose(gain, expected)
    # P_noisy=4, P_noise=1: Wiener output power=4*(3/4)^2=2.25,
    # không phải P_signal_hat=3 của bước ước lượng.
    assert gain[0, 2] ** 2 * noisy[0, 2] == 2.25
    np.testing.assert_array_equal(noisy, before)
    np.testing.assert_array_equal(noise, noise_before)


def test_theoretical_scalar_mse_minimum_when_true_powers_are_known():
    # Reference toán học riêng: giả sử signal/noise không tương quan, powers 3/1.
    # Inference thực không nhận hai true powers này hoặc clean waveform.
    gain = float(wiener_gain(np.array([[4.]]), np.array([1.]), gain_floor=0)[0, 0])
    def expected_mse(value):
        return (value - 1) ** 2 * 3 + value ** 2 * 1
    assert gain == 0.75 and expected_mse(gain) == 0.75
    assert expected_mse(gain) < expected_mse(gain - 0.1)
    assert expected_mse(gain) < expected_mse(gain + 0.1)


def test_zero_noise_identity_and_zero_observed_cells():
    np.testing.assert_array_equal(
        wiener_gain(np.array([[0., 1., 4.]]), np.array([0.])), [[0., 1., 1.]],
    )
    np.testing.assert_array_equal(
        wiener_gain(np.array([[0., 1., 4.]]), np.array([100.]), gain_floor=0.2),
        [[0., 0.2, 0.2]],
    )


def test_default_floor_matches_m2_amplitude_floor():
    assert WienerConfig().gain_floor == math.sqrt(0.02)
    config = WienerConfig()
    assert config.to_dict()["gain_floor_domain"] == "amplitude"
    assert config.to_dict()["temporal_smoothing"] == "none"


def test_gain_bounds_monotonicity_and_phase():
    observed = np.array([[1., 2., 4., 8.]])
    gain = wiener_gain(observed, np.array([1.]), gain_floor=0)
    assert np.all((gain >= 0) & (gain <= 1)) and np.all(np.diff(gain[0]) >= 0)
    stronger_noise = wiener_gain(observed, np.array([2.]), gain_floor=0)
    assert np.all(stronger_noise <= gain)
    spectrum = np.array([[1 + 2j, -2 + 1j, 2 - 3j]])
    gain = wiener_gain(np.abs(spectrum) ** 2, np.array([1.]))
    np.testing.assert_allclose(np.angle(spectrum * gain), np.angle(spectrum))


def test_extreme_power_ratios_do_not_overflow_or_need_epsilon():
    observed = np.array([[0., 1e-300, 1e308], [1e308, 1e-300, 0.]])
    gain = wiener_gain(observed, np.array([1e308, 1e-300]), gain_floor=0)
    np.testing.assert_array_equal(gain, [[0., 0., 0.], [1., 0., 0.]])
    assert np.isfinite(gain).all()


@pytest.mark.parametrize("position", [0, -1])
def test_zero_profile_identity_preserves_impulse_alignment_and_amplitude(position):
    samples = np.zeros(513, dtype=np.float32)
    samples[position] = 2.5
    result = WienerDenoiser().enhance(
        AudioBuffer(samples, 16000),
        noise_reference=AudioBuffer(np.zeros(512, dtype=np.float32), 16000),
    )
    np.testing.assert_allclose(result.audio.samples, samples, atol=1e-6, rtol=0)
    assert np.argmax(np.abs(result.audio.samples)) == (0 if position == 0 else 512)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_input_and_profile_scaling_preserved(scale):
    rng = np.random.default_rng(19)
    samples = (0.2 * rng.standard_normal(1600)).astype(np.float32)
    profile = (0.05 * rng.standard_normal(1600)).astype(np.float32)
    denoiser = WienerDenoiser()
    baseline = denoiser.enhance(AudioBuffer(samples, 16000),
                               noise_reference=AudioBuffer(profile, 16000))
    scaled = denoiser.enhance(AudioBuffer((samples * scale).astype(np.float32), 16000),
                             noise_reference=AudioBuffer((profile * scale).astype(np.float32), 16000))
    np.testing.assert_allclose(scaled.audio.samples.astype(np.float64) / scale,
                               baseline.audio.samples, atol=1e-6, rtol=1e-5)


def test_recording_state_is_independent_after_a_manual_run():
    rng = np.random.default_rng(5)
    first = AudioBuffer((0.8 * rng.standard_normal(1600)).astype(np.float32), 16000)
    second = AudioBuffer((0.01 * rng.standard_normal(1600)).astype(np.float32), 16000)
    profile = AudioBuffer((0.5 * rng.standard_normal(1600)).astype(np.float32), 16000)
    reused = WienerDenoiser()
    reused.enhance(first, noise_reference=profile)
    actual, expected = reused.enhance(second), WienerDenoiser().enhance(second)
    np.testing.assert_array_equal(actual.audio.samples, expected.audio.samples)
    assert actual.diagnostics == expected.diagnostics


def test_synthetic_tonal_interference_with_separate_matching_observation():
    time = np.arange(32000) / 16000
    clean = 0.3 * np.sin(2 * np.pi * 500 * time)
    interference = 0.15 * np.sin(2 * np.pi * 2000 * time)
    noisy = AudioBuffer((clean + interference).astype(np.float32), 16000)
    observation = AudioBuffer((0.15 * np.sin(2 * np.pi * 2000 * time + 0.7)).astype(np.float32), 16000)
    enhanced = WienerDenoiser().enhance(noisy, noise_reference=observation).audio
    middle = slice(512, -512)
    before = np.mean((noisy.samples[middle] - clean[middle]) ** 2)
    after = np.mean((enhanced.samples[middle] - clean[middle]) ** 2)
    assert after < 0.1 * before


def test_automatic_reduces_pause_energy_in_fixed_synthetic_case():
    time = np.arange(32000) / 16000
    active = (time > 0.5) & (time < 1.5)
    samples = (0.3 * active * np.sin(2 * np.pi * 500 * time)
               + 0.05 * np.random.default_rng(42).standard_normal(time.size))
    noisy = AudioBuffer(samples.astype(np.float32), 16000)
    result = WienerDenoiser().enhance(noisy)
    pause = slice(512, 7000)
    assert np.mean(result.audio.samples[pause] ** 2) < np.mean(noisy.samples[pause] ** 2)


def test_continuous_clean_tone_demonstrates_automatic_assumption_failure():
    time = np.arange(16000) / 16000
    clean = AudioBuffer((0.3 * np.sin(2 * np.pi * 500 * time)).astype(np.float32), 16000)
    result = WienerDenoiser().enhance(clean)
    # Không có noise-dominant pause: low-energy selection chọn chính tone sạch.
    assert np.std(result.audio.samples[512:-512]) < 0.2 * np.std(clean.samples[512:-512])
    assert result.diagnostics["warnings"]


def test_nondefault_stft_configuration():
    config = WienerConfig(stft=STFTConfig(sample_rate=8000, n_fft=256,
                                         win_length=128, hop_length=32))
    result = WienerDenoiser(config).enhance(AudioBuffer(np.ones(1001, dtype=np.float32), 8000))
    assert result.audio.sample_rate == 8000 and result.audio.n_samples == 1001


@pytest.mark.parametrize("changes, error", [
    ({"gain_floor": -0.1}, ValueError), ({"gain_floor": 1.1}, ValueError),
    ({"gain_floor": np.nan}, ValueError), ({"gain_floor": np.inf}, ValueError),
    ({"gain_floor": True}, TypeError), ({"gain_floor": "0.1"}, TypeError),
    ({"stft": None}, TypeError), ({"noise": None}, TypeError),
])
def test_invalid_config(changes, error):
    with pytest.raises(error):
        replace(WienerConfig(), **changes)


@pytest.mark.parametrize("observed, noise, error", [
    (np.ones(2), np.ones(2), ValueError),
    (np.ones((2, 0)), np.ones(2), ValueError),
    (np.ones((2, 3)), np.ones((2, 1)), ValueError),
    (np.ones((2, 3)), np.array([-1., 1.]), ValueError),
    (np.array([[-1.]]), np.zeros(1), ValueError),
    (np.array([[np.nan]]), np.ones(1), ValueError),
    (np.ones((1, 1)), np.array([np.inf]), ValueError),
    (np.ones((1, 1), dtype=complex), np.ones(1), TypeError),
    (np.ones((1, 1), dtype=bool), np.ones(1), TypeError),
])
def test_invalid_power_arrays(observed, noise, error):
    with pytest.raises(error):
        wiener_gain(observed, noise)
