import numpy as np
import pytest
import soundfile as sf

from speech_enhancement.audio import load_wav, resample_audio, save_wav, to_mono
from speech_enhancement.core.contracts import AudioBuffer


def test_float_wav_roundtrip_without_clipping(tmp_path):
    # Giá trị vượt 1 kiểm tra rằng WAV FLOAT không âm thầm clip/normalize.
    audio = AudioBuffer(np.array([-1.5, -0.25, 0, 0.75, 1.5], dtype=np.float32), 16000)
    path = save_wav(tmp_path / "audio with spaces.wav", audio)
    loaded = load_wav(path, target_sample_rate=None)
    assert sf.info(path).subtype == "FLOAT"
    assert loaded.sample_rate == audio.sample_rate
    np.testing.assert_array_equal(loaded.samples, audio.samples)


def test_save_never_overwrites_existing_file(tmp_path):
    path = tmp_path / "valuable.wav"
    path.write_bytes(b"existing output")
    with pytest.raises(FileExistsError):
        save_wav(path, AudioBuffer(np.zeros(1, dtype=np.float32), 16000))
    assert path.read_bytes() == b"existing output"


def test_stereo_loading_and_mean_policy(tmp_path):
    channels = np.column_stack((np.full(500, 0.25), np.full(500, 0.75))).astype(np.float32)
    path = tmp_path / "stereo.wav"
    sf.write(path, channels, 22050, subtype="FLOAT")
    loaded = load_wav(path, target_sample_rate=None)
    assert loaded.sample_rate == 22050
    np.testing.assert_array_equal(loaded.samples, np.full(500, 0.5, dtype=np.float32))
    resampled = load_wav(path)
    assert resampled.sample_rate == 16000
    assert resampled.n_samples == (500 * 16000 + 22050 - 1) // 22050


def test_opposite_phase_channels_cancel_without_mutation():
    stereo = np.column_stack((np.full(20, 0.25), np.full(20, -0.25))).astype(np.float32)
    before = stereo.copy()
    np.testing.assert_array_equal(to_mono(stereo), np.zeros(20, dtype=np.float32))
    np.testing.assert_array_equal(stereo, before)


def test_mono_conversion_returns_independent_array():
    source = np.array([0.25, -0.25], dtype=np.float32)
    mono = to_mono(source)
    assert not np.shares_memory(source, mono)


@pytest.mark.parametrize("samples", [
    np.empty((3, 0), dtype=np.float32),
    np.zeros((2, 2, 2), dtype=np.float32),
    np.array([np.nan], dtype=np.float32),
])
def test_invalid_mono_input(samples):
    with pytest.raises(ValueError):
        to_mono(samples)


def test_non_wav_content_is_rejected(tmp_path):
    path = tmp_path / "disguised.wav"
    sf.write(path, np.zeros(20, dtype=np.float32), 16000, format="FLAC")
    with pytest.raises(ValueError, match="WAV"):
        load_wav(path)


def test_empty_wav_is_rejected(tmp_path):
    path = tmp_path / "empty.wav"
    sf.write(path, np.empty(0, dtype=np.float32), 16000, subtype="FLOAT")
    with pytest.raises(ValueError):
        load_wav(path)


@pytest.mark.parametrize("n, source_rate, target_rate", [
    (1, 16000, 8000), (513, 44100, 16000), (1001, 8000, 16000),
])
def test_resampling_length_dtype_and_no_mutation(n, source_rate, target_rate):
    source = AudioBuffer(np.linspace(-0.2, 0.2, n, dtype=np.float32), source_rate)
    before = source.samples.copy()
    output = resample_audio(source, target_rate)
    assert output.n_samples == (n * target_rate + source_rate - 1) // source_rate
    assert output.samples.dtype == np.float32
    assert output.sample_rate == target_rate
    assert np.isfinite(output.samples).all()
    np.testing.assert_array_equal(source.samples, before)


def test_same_rate_returns_copy():
    source = AudioBuffer(np.zeros(7, dtype=np.float32), 16000)
    output = resample_audio(source, 16000)
    assert not np.shares_memory(output.samples, source.samples)


def _tone_amplitude(samples, frequency, sample_rate):
    time = np.arange(len(samples), dtype=np.float64) / sample_rate
    sine = np.dot(samples, np.sin(2 * np.pi * frequency * time))
    cosine = np.dot(samples, np.cos(2 * np.pi * frequency * time))
    return 2 * np.hypot(sine, cosine) / len(samples)


def test_downsampling_suppresses_aliasing_and_preserves_passband():
    time = np.arange(32000) / 16000
    samples = (0.25 * np.sin(2 * np.pi * 1000 * time)
               + 0.25 * np.sin(2 * np.pi * 6000 * time)).astype(np.float32)
    output = resample_audio(AudioBuffer(samples, 16000), 8000)
    # Bỏ 50 ms mỗi đầu khi đo tones để không trộn boundary transient vào phép đo.
    middle = slice(400, -400)
    filtered_alias = _tone_amplitude(output.samples[middle], 2000, 8000)
    naive_alias = _tone_amplitude(samples[::2][middle], 2000, 8000)
    assert filtered_alias < naive_alias * 10 ** (-30 / 20)
    assert abs(_tone_amplitude(output.samples[middle], 1000, 8000) - 0.25) < 0.005
