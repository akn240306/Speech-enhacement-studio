"""GUI reference preprocessing parity; benchmark loader vẫn có policy riêng."""

import numpy as np
import pytest
import soundfile as sf

from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.evaluation.metrics import snr_db
from speech_enhancement.processing.service import load_for_studio, load_reference_for_studio


@pytest.mark.parametrize("rate,channels", [(44100, 1), (48000, 2), (22050, 2),
                                           (8000, 1), (16000, 2), (16000, 1)])
def test_reference_and_input_use_same_preprocessing_without_clipping_or_source_mutation(tmp_path, rate, channels):
    time = np.arange(rate // 5) / rate
    mono = (.75 + .6 * np.sin(2 * np.pi * 400 * time)).astype(np.float32)
    values = mono if channels == 1 else np.column_stack((.5 * mono, 1.5 * mono))
    path = tmp_path / "same recording.wav"
    sf.write(path, values, rate, subtype="FLOAT")
    before = path.read_bytes()
    noisy = load_for_studio(path)
    clean = load_reference_for_studio(path, noisy.audio)
    assert clean.original_sample_rate == rate and clean.original_channels == channels
    assert clean.audio.sample_rate == 16000 and clean.audio.n_samples == 3200
    assert clean.audio.duration_seconds == .2
    # Cùng recording phải cho cùng waveform sau chuẩn bị: không lệch do loader.
    np.testing.assert_array_equal(clean.audio.samples, noisy.audio.samples)
    assert not np.shares_memory(clean.audio.samples, noisy.audio.samples)
    assert clean.audio.samples.max() > 1.  # Không peak-normalize/clip output.
    assert path.read_bytes() == before


def test_reference_resamples_to_supplied_buffer_rate_instead_of_hardcoding_16k(tmp_path):
    path = tmp_path / "16k.wav"
    sf.write(path, np.ones(3200, np.float32) * .2, 16000, subtype="FLOAT")
    noisy = AudioBuffer(np.zeros(1600, np.float32), 8000)
    reference = load_reference_for_studio(path, noisy)
    assert reference.audio.sample_rate == 8000 and reference.audio.n_samples == 1600


@pytest.mark.parametrize("difference", [-1, 1, 16])
def test_length_mismatch_has_details_and_never_trims_or_pads(tmp_path, difference):
    path = tmp_path / "different duration.wav"
    sf.write(path, np.ones(3200 + difference, np.float32), 16000, subtype="FLOAT")
    before = path.read_bytes()
    noisy = AudioBuffer(np.zeros(3200, np.float32), 16000)
    with pytest.raises(ValueError) as captured:
        load_reference_for_studio(path, noisy)
    message = str(captured.value)
    assert "sau chuyển mono/resampling" in message
    assert "3,200" in message and f"{3200 + difference:,}" in message
    assert f"{difference:+d} mẫu" in message
    assert f"{difference / 16:+.6f} ms" in message
    assert "không tự cắt" in message
    assert path.read_bytes() == before


def test_still_mismatched_after_resampling_is_rejected(tmp_path):
    path = tmp_path / "48k short by 3 samples.wav"
    sf.write(path, np.zeros(9597, np.float32), 48000, subtype="FLOAT")
    with pytest.raises(ValueError) as captured:
        load_reference_for_studio(path, AudioBuffer(np.zeros(3200, np.float32), 16000))
    message = str(captured.value)
    assert "48,000" in message and "9,597" in message
    assert "3,199" in message and "-1 mẫu (-0.062500 ms)" in message


def test_matching_header_does_not_trigger_automatic_alignment(tmp_path):
    clean = np.tile(np.array([.2, -.2, .2, -.2], np.float32), 800)
    path = tmp_path / "unshifted clean.wav"
    sf.write(path, clean, 16000, subtype="FLOAT")
    shifted_noisy = AudioBuffer(np.roll(clean, 1), 16000)
    reference = load_reference_for_studio(path, shifted_noisy)
    np.testing.assert_array_equal(reference.audio.samples, clean)
    assert snr_db(reference.audio, shifted_noisy).value == pytest.approx(-6.020599913279624)
