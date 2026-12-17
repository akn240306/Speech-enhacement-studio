from dataclasses import replace

import numpy as np
import pytest

from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.transforms.stft import STFTConfig, istft, stft


@pytest.mark.parametrize("n", [1, 127, 255, 256, 511, 512, 513, 16000, 16001])
@pytest.mark.parametrize("kind", ["silence", "random", "first_impulse", "last_impulse", "tone"])
def test_roundtrip_length_alignment_and_numerics(n, kind):
    if kind == "silence":
        samples = np.zeros(n)
    elif kind == "random":
        samples = 0.1 * np.random.default_rng(42).standard_normal(n)
    elif kind == "tone":
        samples = 0.4 * np.cos(2 * np.pi * 1000 * np.arange(n) / 16000)
    else:
        samples = np.zeros(n)
        samples[0 if kind == "first_impulse" else -1] = 1
    audio = AudioBuffer(samples.astype(np.float32), 16000)
    before = audio.samples.copy()
    transformed = stft(audio)
    output = istft(transformed)
    assert transformed.spectrum.shape[0] == 257
    assert transformed.analysis_length == max(n, 512)
    assert output.sample_rate == 16000
    assert output.samples.dtype == np.float32
    assert output.samples.shape == (n,)
    assert np.isfinite(output.samples).all()
    np.testing.assert_allclose(output.samples, before, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(audio.samples, before)
    if kind.endswith("impulse"):
        assert np.argmax(np.abs(output.samples)) == (0 if kind == "first_impulse" else n - 1)


def test_frequency_time_axes_and_valid_frame_mask():
    result = stft(AudioBuffer(np.ones(2048, dtype=np.float32), 16000))
    np.testing.assert_allclose(result.frequencies, np.arange(257) * 31.25)
    np.testing.assert_allclose(np.diff(result.times), 0.008)
    assert result.times.shape == (result.spectrum.shape[1],)
    valid = result.valid_frame_mask
    assert valid.any() and not valid[0] and not valid[-1]
    # scale_to=magnitude làm DC của một frame toàn số 1 có magnitude bằng 1.
    np.testing.assert_allclose(np.abs(result.spectrum[0, valid]), 1, atol=1e-12)
    short = stft(AudioBuffer(np.ones(511, dtype=np.float32), 16000))
    assert not short.valid_frame_mask.any()


def test_processed_spectrum_can_be_inverted_without_changing_original():
    audio = AudioBuffer(np.ones(1001, dtype=np.float32), 16000)
    result = stft(audio)
    before = result.spectrum.copy()
    output = istft(result, spectrum=np.zeros_like(result.spectrum))
    np.testing.assert_array_equal(output.samples, np.zeros(1001, dtype=np.float32))
    np.testing.assert_array_equal(result.spectrum, before)


def test_explicit_sample_rate_mismatch_is_rejected():
    with pytest.raises(ValueError, match="sample rates"):
        stft(AudioBuffer(np.zeros(1000, dtype=np.float32), 8000), STFTConfig())


def test_other_config_preserves_rate_and_shape():
    audio = AudioBuffer(np.linspace(-0.2, 0.2, 777, dtype=np.float32), 8000)
    config = STFTConfig(sample_rate=8000, n_fft=256, win_length=128, hop_length=32)
    result = stft(audio, config)
    assert result.spectrum.shape[0] == 129
    output = istft(result)
    assert output.sample_rate == 8000
    np.testing.assert_allclose(output.samples, audio.samples, atol=1e-6, rtol=0)


@pytest.mark.parametrize("kwargs", [
    {"hop_length": 0}, {"hop_length": 512}, {"win_length": 1},
    {"n_fft": 128}, {"sample_rate": 0},
])
def test_invalid_stft_config(kwargs):
    with pytest.raises(ValueError):
        STFTConfig(**kwargs)


def test_boolean_config_value_is_not_an_integer_parameter():
    with pytest.raises(TypeError):
        STFTConfig(n_fft=True)


def test_invalid_spectrum_shape_type_and_finiteness():
    result = stft(AudioBuffer(np.zeros(1000, dtype=np.float32), 16000))
    with pytest.raises(ValueError, match="shape"):
        istft(result, spectrum=result.spectrum[:-1])
    with pytest.raises(TypeError, match="complex"):
        istft(result, spectrum=np.zeros(result.spectrum.shape))
    invalid = result.spectrum.copy()
    invalid[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        istft(result, spectrum=invalid)
    with pytest.raises(ValueError, match="padding"):
        replace(result, analysis_length=999)
