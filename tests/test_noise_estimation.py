"""Synthetic/reference checks; these fixtures are not ordinary inference inputs."""

from dataclasses import replace

import numpy as np
import pytest

from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.noise.estimation import NoiseEstimationConfig, estimate_noise_power
from speech_enhancement.transforms.stft import STFTConfig, stft


def small_transform(*, n_fft=4, win_length=4):
    config = STFTConfig(n_fft=n_fft, win_length=win_length, hop_length=2)
    return stft(AudioBuffer(np.ones(16, dtype=np.float32), 16000), config)


def test_manual_mean_matches_hand_calculation_and_ignores_padding():
    noisy = small_transform()
    profile = small_transform()
    indices = np.flatnonzero(profile.valid_frame_mask)
    # Padding có magnitude lớn cố ý: estimator phải loại nó, không lấy mean hết T.
    profile.spectrum[:] = 1000
    profile.spectrum[:, indices] = 0
    profile.spectrum[0, indices] = np.arange(1, indices.size + 1)
    before = profile.spectrum.copy()
    estimate = estimate_noise_power(noisy, noise_reference=profile)
    expected = np.zeros(3)
    expected[0] = sum(value ** 2 for value in range(1, indices.size + 1)) / indices.size
    np.testing.assert_allclose(estimate.power, expected)
    assert estimate.mode == "manual"
    assert estimate.frame_indices == tuple(indices)
    assert estimate.n_selected_frames == indices.size
    assert estimate.power.dtype == np.float64 and not estimate.power.flags.writeable
    np.testing.assert_array_equal(profile.spectrum, before)


def test_automatic_selection_ceil_stable_ties_and_mean():
    transformed = small_transform()
    indices = np.flatnonzero(transformed.valid_frame_mask)
    assert indices.size == 7
    transformed.spectrum[:] = 1000
    transformed.spectrum[:, indices] = 0
    transformed.spectrum[0, indices] = [3, 1, 2, 1, 4, 5, 6]
    estimate = estimate_noise_power(transformed)
    # ceil(20% * 7) = 2, chọn đúng hai DC frames magnitude 1.
    assert estimate.frame_indices == (int(indices[1]), int(indices[3]))
    np.testing.assert_allclose(estimate.power, [1, 0, 0])
    one = estimate_noise_power(transformed, config=NoiseEstimationConfig(0.1))
    assert one.frame_indices == (int(indices[1]),)


@pytest.mark.parametrize("n_fft, win_length", [(4, 4), (5, 4)])
def test_windowed_energy_ranking_weights_one_sided_bins(n_fft, win_length):
    transformed = small_transform(n_fft=n_fft, win_length=win_length)
    indices = np.flatnonzero(transformed.valid_frame_mask)
    transformed.spectrum[:] = 0
    transformed.spectrum[0, indices] = 10
    transformed.spectrum[:, indices[0]] = 0
    transformed.spectrum[0, indices[0]] = 1  # DC energy proportional to 1.
    transformed.spectrum[:, indices[1]] = 0
    transformed.spectrum[1, indices[1]] = 0.8  # ±frequency pair: 2 * 0.8**2 > 1.
    estimate = estimate_noise_power(transformed, config=NoiseEstimationConfig(0.1))
    assert estimate.frame_indices == (int(indices[0]),)


@pytest.mark.parametrize("n_fft, expected_position", [(4, 1), (5, 0)])
def test_nyquist_is_not_doubled_but_odd_fft_last_bin_is(n_fft, expected_position):
    transformed = small_transform(n_fft=n_fft)
    indices = np.flatnonzero(transformed.valid_frame_mask)
    transformed.spectrum[:] = 0
    transformed.spectrum[0, indices] = 10
    transformed.spectrum[:, indices[:2]] = 0
    transformed.spectrum[0, indices[0]] = 1
    transformed.spectrum[-1, indices[1]] = 0.8
    estimate = estimate_noise_power(transformed, config=NoiseEstimationConfig(0.1))
    assert estimate.frame_indices == (int(indices[expected_position]),)


def test_minimum_frame_policy_and_manual_short_noisy_input():
    short = stft(AudioBuffer(np.ones(511, dtype=np.float32), 16000))
    with pytest.raises(ValueError, match="manual noise reference"):
        estimate_noise_power(short)
    profile = stft(AudioBuffer(np.ones(512, dtype=np.float32), 16000))
    estimate = estimate_noise_power(short, noise_reference=profile)
    assert estimate.n_selected_frames == 1
    with pytest.raises(ValueError, match="one complete frame"):
        estimate_noise_power(profile, noise_reference=short)
    four = stft(AudioBuffer(np.ones(896, dtype=np.float32), 16000))
    five = stft(AudioBuffer(np.ones(1024, dtype=np.float32), 16000))
    with pytest.raises(ValueError, match="got 4"):
        estimate_noise_power(four)
    assert estimate_noise_power(five).n_selected_frames == 1


def test_silence_estimate_is_finite_and_zero_when_enough_frames_exist():
    transformed = stft(AudioBuffer(np.zeros(1600, dtype=np.float32), 16000))
    estimate = estimate_noise_power(transformed)
    np.testing.assert_array_equal(estimate.power, np.zeros(257))


def test_estimate_rejects_different_stft_config_and_mutated_nonfinite_spectrum():
    transformed = small_transform()
    other = stft(AudioBuffer(np.ones(16, dtype=np.float32), 16000),
                 STFTConfig(n_fft=8, win_length=4, hop_length=2))
    with pytest.raises(ValueError, match="configurations must match"):
        estimate_noise_power(transformed, noise_reference=other)
    transformed.spectrum[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        estimate_noise_power(transformed)


@pytest.mark.parametrize("changes, error", [
    ({"low_energy_fraction": 0}, ValueError),
    ({"low_energy_fraction": 1.1}, ValueError),
    ({"low_energy_fraction": np.nan}, ValueError),
    ({"low_energy_fraction": True}, TypeError),
    ({"min_valid_frames": 0}, ValueError),
    ({"min_valid_frames": 1.5}, TypeError),
    ({"min_valid_frames": True}, TypeError),
])
def test_invalid_estimation_config(changes, error):
    with pytest.raises(error):
        replace(NoiseEstimationConfig(), **changes)
