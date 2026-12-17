import numpy as np
import pytest

from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.data.mixing import component_snr_db, mix_at_snr


def audio(samples):
    return AudioBuffer(np.asarray(samples, dtype=np.float32), 16000)


def test_hand_calculated_power_scaling_not_amplitude_squared_twice():
    clean, noise = audio([1, -1, 1, -1]), audio([2, 2, -2, -2])
    result = mix_at_snr(clean, noise, 20 * np.log10(2), peak_limit=0.9)
    # P_s=1, P_n=4; SNR=4 về power -> noise scale=1/4, g=.9/1.5=.6.
    assert result.noise_scale == pytest.approx(0.25)
    assert result.common_gain == pytest.approx(0.6)
    np.testing.assert_allclose(result.clean.samples, [0.6, -0.6, 0.6, -0.6], atol=1e-7)
    np.testing.assert_allclose(result.noise.samples, [0.3, 0.3, -0.3, -0.3], atol=1e-7)
    np.testing.assert_array_equal(result.noisy.samples, result.clean.samples + result.noise.samples)


@pytest.mark.parametrize("snr", [-40, 0, 5, 10, 40])
def test_snr_common_gain_alignment_and_inputs_unchanged(snr):
    rng = np.random.default_rng(0)
    clean, noise = audio(3 * rng.normal(size=16000)), audio(0.03 * rng.normal(size=16000))
    before = clean.samples.copy(), noise.samples.copy()
    result = mix_at_snr(clean, noise, snr)
    assert result.measured_snr_db == pytest.approx(snr, abs=1e-4)
    for buffer in (result.clean, result.noise, result.noisy):
        assert buffer.sample_rate == 16000 and buffer.n_samples == 16000
        assert np.max(np.abs(buffer.samples)) <= 0.9500002
        assert not np.shares_memory(buffer.samples, clean.samples)
        assert not np.shares_memory(buffer.samples, noise.samples)
        assert not buffer.samples.flags.writeable
    np.testing.assert_array_equal(clean.samples, before[0])
    np.testing.assert_array_equal(noise.samples, before[1])
    np.testing.assert_allclose(result.clean.samples, clean.samples * result.common_gain, atol=1e-7)


def test_global_power_includes_clean_pauses_and_does_not_demean():
    result = mix_at_snr(audio([1, 0, 0, 0]), audio([1, 1, 1, 1]), 0)
    assert result.noise_scale == 0.5
    assert result.measured_snr_db == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("clean,noise", [([0, 0], [1, 2]), ([1, 2], [0, 0])])
def test_silence_rejected_without_epsilon(clean, noise):
    with pytest.raises(ValueError, match="nonzero"):
        mix_at_snr(audio(clean), audio(noise), 0)


@pytest.mark.parametrize("snr", [float("nan"), float("inf"), -41, 41, True, "5"])
def test_invalid_snr(snr):
    with pytest.raises((TypeError, ValueError)):
        mix_at_snr(audio([1, 2]), audio([2, 1]), snr)


@pytest.mark.parametrize("peak", [0, 1, 2, float("nan"), True])
def test_invalid_headroom(peak):
    with pytest.raises((TypeError, ValueError)):
        mix_at_snr(audio([1, 2]), audio([2, 1]), 0, peak_limit=peak)


def test_mismatched_rate_length_and_revalidation():
    with pytest.raises(ValueError, match="same sample rate and length"):
        component_snr_db(audio([1, 2]), AudioBuffer(np.ones(2, dtype=np.float32), 8000))
    with pytest.raises(ValueError, match="same sample rate and length"):
        mix_at_snr(audio([1]), audio([1, 2]), 0)
    mutated = audio([1, 2])
    mutated.samples[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        mix_at_snr(mutated, audio([1, 2]), 0)
