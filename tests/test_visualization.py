from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.transforms.stft import stft
from speech_enhancement.visualization import plot_spectrogram, plot_waveform


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_waveform_preserves_amplitude_and_input():
    audio = AudioBuffer(np.array([-1.5, 0, 1.5], dtype=np.float32), 16000)
    before = audio.samples.copy()
    figure = plot_waveform(audio, comparison=audio)
    np.testing.assert_array_equal(figure.axes[0].lines[0].get_ydata(), before)
    np.testing.assert_array_equal(figure.axes[1].lines[0].get_ydata(), np.zeros(3))
    np.testing.assert_array_equal(audio.samples, before)


def test_silent_spectrogram_is_finite_and_does_not_change_spectrum():
    result = stft(AudioBuffer(np.zeros(1, dtype=np.float32), 16000))
    before = result.spectrum.copy()
    figure = plot_spectrogram(result)
    shown = np.asarray(figure.axes[0].collections[0].get_array())
    assert np.isfinite(shown).all()
    np.testing.assert_array_equal(shown, np.full(shown.shape, -100.0))
    np.testing.assert_array_equal(result.spectrum, before)


def test_spectrogram_uses_fixed_reference_not_peak_normalization():
    result = stft(AudioBuffer(np.zeros(512, dtype=np.float32), 16000))
    result = replace(result, spectrum=np.full_like(result.spectrum, 0.5))
    figure = plot_spectrogram(result)
    shown = np.asarray(figure.axes[0].collections[0].get_array())
    np.testing.assert_allclose(shown, 20 * np.log10(0.5))
    assert figure.axes[0].collections[0].get_clim() == (-100.0, 0.0)


def test_comparison_alignment_is_required():
    audio = AudioBuffer(np.zeros(10, dtype=np.float32), 16000)
    for other in [AudioBuffer(np.zeros(9, dtype=np.float32), 16000),
                  AudioBuffer(np.zeros(10, dtype=np.float32), 8000)]:
        with pytest.raises(ValueError):
            plot_waveform(audio, comparison=other)


@pytest.mark.parametrize("kwargs", [
    {"reference": 0}, {"reference": np.inf}, {"floor_db": 0},
    {"floor_db": np.nan},
])
def test_invalid_spectrogram_scaling(kwargs):
    result = stft(AudioBuffer(np.zeros(512, dtype=np.float32), 16000))
    with pytest.raises(ValueError):
        plot_spectrogram(result, **kwargs)
