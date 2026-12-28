from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.methods import spectral_subtraction as subtraction
from speech_enhancement.methods import wiener
from speech_enhancement.methods.gain_smoothing import temporal_gain_smoothing
from speech_enhancement.noise.estimation import estimate_noise_power
from speech_enhancement.transforms.stft import istft, stft


def reference_ema(gain, coefficient):
    output = np.empty_like(gain)
    for k, row in enumerate(gain):
        previous = row[0]
        output[k, 0] = previous
        for t, value in enumerate(row[1:], start=1):
            previous = coefficient * previous + (1.0 - coefficient) * value
            output[k, t] = previous
    return output


def test_hand_calculated_gain_ema():
    gain = np.array([[0, 0, .8, 0, .6, 0]])
    expected = [[0, 0, .24, .168, .2976, .20832]]
    np.testing.assert_allclose(temporal_gain_smoothing(gain, .7), expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("coefficient", [0, .3, .5, .7, .9, .999])
def test_independent_bounded_gain_ema(coefficient):
    original = np.array([[0, .8, 0, .8, 0], [.2] * 5, [1] * 5, [1, .3, 0, .3, 1]])
    gain = original.copy()
    gain.setflags(write=False)
    output = temporal_gain_smoothing(gain, coefficient)
    assert output.shape == gain.shape and output.dtype == gain.dtype
    assert not np.shares_memory(output, gain)
    np.testing.assert_array_equal(gain, original)
    np.testing.assert_array_equal(output[:, 0], gain[:, 0])
    np.testing.assert_allclose(output, reference_ema(gain, coefficient), atol=1e-15, rtol=0)
    np.testing.assert_allclose(output[1:], reference_ema(original[1:], coefficient), atol=1e-15, rtol=0)
    np.testing.assert_allclose(output[1:3], original[1:3], atol=1e-15, rtol=0)
    assert np.all((0 <= output) & (output <= 1))
    if coefficient:
        assert np.abs(np.diff(output[0])).sum() < np.abs(np.diff(gain[0])).sum()
    else:
        np.testing.assert_array_equal(output, gain)


def test_single_frame_and_independent_calls():
    first = np.array([[0.1], [0.9]], dtype=np.float32)
    np.testing.assert_array_equal(temporal_gain_smoothing(first, .9), first)
    temporal_gain_smoothing(np.ones((2, 10)), .9)
    np.testing.assert_array_equal(temporal_gain_smoothing(first, .9), first)
    np.testing.assert_array_equal(temporal_gain_smoothing(np.array([[0, 1]]), .5), [[0, .5]])


@pytest.mark.parametrize(
    "value,error",
    [(True, TypeError), (np.bool_(False), TypeError), ("0", TypeError), (1j, TypeError),
     (None, TypeError), (np.nan, ValueError), (np.inf, ValueError), (-.1, ValueError),
     (1.0, ValueError), (2, ValueError)],
)
def test_invalid_coefficients_rejected_in_utility_and_both_configs(value, error):
    for make in (
        lambda: temporal_gain_smoothing(np.ones((1, 1)), value),
        lambda: subtraction.SpectralSubtractionConfig(temporal_smoothing=value),
        lambda: wiener.WienerConfig(temporal_smoothing=value),
    ):
        with pytest.raises(error, match="temporal_smoothing"):
            make()


@pytest.mark.parametrize(
    "gain,error",
    [(np.zeros(4), ValueError), (np.zeros((1, 1, 1)), ValueError), (np.zeros((0, 2)), ValueError),
     (np.zeros((2, 0)), ValueError), (np.array([[np.nan]]), ValueError),
     (np.array([[np.inf]]), ValueError), (np.array([[1j]]), TypeError),
     (np.array([[True]]), TypeError), ([[0.5]], TypeError)],
)
def test_invalid_gain_rejected_even_with_zero_coefficient(gain, error):
    with pytest.raises(error, match="gain"):
        temporal_gain_smoothing(gain)


METHODS = [
    (subtraction, subtraction.SpectralSubtractionConfig(beta=.04), subtraction.SpectralSubtractionDenoiser,
     lambda noisy, noise: subtraction.spectral_subtraction_gain(noisy, noise, beta=.04)),
    (wiener, wiener.WienerConfig(gain_floor=.2), wiener.WienerDenoiser,
     lambda noisy, noise: wiener.wiener_gain(noisy, noise, gain_floor=.2)),
]


def make_audio(seed, size=3600):
    rng = np.random.default_rng(seed)
    time = np.arange(size) / 16000
    samples = .03 * rng.normal(size=size) + .2 * np.sin(2 * np.pi * 420 * time) * (time > .07)
    return AudioBuffer(samples.astype(np.float32), 16000)


@pytest.mark.parametrize("module, config, denoiser, raw_gain", METHODS, ids=["subtraction", "wiener"])
@pytest.mark.parametrize("manual", [False, True])
def test_production_matches_reference_and_disabled_bypasses_ema(
    module, config, denoiser, raw_gain, manual, monkeypatch
):
    noisy = make_audio(0)
    profile = make_audio(1, 1600) if manual else None
    result = stft(noisy, config.stft)
    reference_stft = None if profile is None else stft(profile, config.stft)
    estimate = estimate_noise_power(result, noise_reference=reference_stft, config=config.noise)
    gain = raw_gain(np.abs(result.spectrum) ** 2, estimate.power)
    legacy = istft(result, spectrum=gain * result.spectrum).samples
    expected = istft(result, spectrum=reference_ema(gain, .7) * result.spectrum).samples

    def unexpected_ema(*args):
        pytest.fail("Disabled EMA was called.")

    with monkeypatch.context() as disabled:
        disabled.setattr(module, "temporal_gain_smoothing", unexpected_ema)
        for cfg in (config, replace(config, temporal_smoothing=0.0)):
            default = denoiser(cfg).enhance(noisy, noise_reference=profile)
            np.testing.assert_array_equal(default.audio.samples, legacy)
            assert default.diagnostics["configuration"]["temporal_smoothing"] == 0.0

    smoother = denoiser(replace(config, temporal_smoothing=.7))
    actual = smoother.enhance(noisy, noise_reference=profile)
    assert np.isfinite(actual.audio.samples).all()
    assert (actual.audio.n_samples, actual.audio.sample_rate) == (noisy.n_samples, noisy.sample_rate)
    np.testing.assert_array_equal(actual.audio.samples, expected)
    assert not np.array_equal(actual.audio.samples, legacy)
    assert actual.diagnostics["noise_estimation"]["mode"] == ("manual" if manual else "automatic")
    assert actual.diagnostics["configuration"]["temporal_smoothing"] == .7
    smoother.enhance(make_audio(2), noise_reference=profile)
    np.testing.assert_array_equal(smoother.enhance(noisy, noise_reference=profile).audio.samples, expected)


@pytest.mark.parametrize("module, config, denoiser, raw_gain", METHODS, ids=["subtraction", "wiener"])
def test_silent_and_short_inputs_keep_original_policies(module, config, denoiser, raw_gain):
    method = denoiser(replace(config, temporal_smoothing=.9))
    silent = AudioBuffer(np.zeros(1, dtype=np.float32), 16000)
    result = method.enhance(silent)
    np.testing.assert_array_equal(result.audio.samples, silent.samples)
    assert result.diagnostics["noise_estimation"]["status"] == "skipped_silent_input"
    short = make_audio(3, 100)
    with pytest.raises(ValueError, match="complete frames"):
        method.enhance(short)
    result = method.enhance(short, noise_reference=make_audio(4, 1600))
    assert result.audio.n_samples == short.n_samples and result.audio.sample_rate == short.sample_rate
    assert np.isfinite(result.audio.samples).all()


@pytest.mark.parametrize("module, config, denoiser, raw_gain", METHODS, ids=["subtraction", "wiener"])
def test_existing_floor_precedes_recursion_through_zero_power(module, config, denoiser, raw_gain, monkeypatch):
    audio = make_audio(0)
    transform = stft(audio, config.stft)
    spectrum = np.zeros_like(transform.spectrum)
    spectrum[1, [0, 2]] = [1 + 1j, 2j]
    noisy = replace(transform, spectrum=spectrum)
    noise = np.full(spectrum.shape[0], 1e6)
    captured = []

    def capture(result, *, spectrum):
        captured.append(spectrum)
        return istft(result, spectrum=spectrum)

    monkeypatch.setattr(module, "stft", lambda *_: noisy)
    monkeypatch.setattr(module, "estimate_noise_power", lambda *a, **kw:
                        SimpleNamespace(power=noise, to_diagnostics=lambda: {}))
    monkeypatch.setattr(module, "istft", capture)
    original = raw_gain(np.abs(spectrum) ** 2, noise)
    np.testing.assert_allclose(original[1, :3], [.2, 0, .2], rtol=0, atol=1e-15)
    coefficient = .7
    assert reference_ema(original, coefficient)[1, 1] > 0
    denoiser(replace(config, temporal_smoothing=coefficient)).enhance(audio)
    assert captured[0][1, 1] == 0
    np.testing.assert_array_equal(captured[0], reference_ema(original, coefficient) * spectrum)
