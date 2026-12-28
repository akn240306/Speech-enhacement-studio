import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf


SCRIPT = Path(__file__).resolve().parents[1] / "examples/m2_spectral_subtraction.py"


@pytest.mark.parametrize("mode, smoothing", [("automatic", 0.0), ("manual", 0.0), ("automatic", .7)])
def test_m2_synthetic_demo_outputs_and_no_overwrite(tmp_path, mode, smoothing):
    output = tmp_path / "new output"
    command = [sys.executable, str(SCRIPT), "--noise-mode", mode, "--output-dir", str(output)]
    if smoothing:
        command += ["--temporal-smoothing", str(smoothing)]
    run = subprocess.run(command, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    report = json.loads((output / "metadata.json").read_text())
    assert report["n_samples"] == 32000
    assert report["source"]["kind"] == "synthetic_tone_bursts_plus_noise_not_speech"
    assert report["diagnostics"]["noise_estimation"]["mode"] == mode
    assert report["diagnostics"]["configuration"]["beta"] == 0.02
    assert report["diagnostics"]["configuration"]["temporal_smoothing"] == smoothing
    for name in ["noisy.wav", "enhanced.wav", "waveform.png",
                 "spectrogram_noisy.png", "spectrogram_enhanced.png"]:
        assert (output / name).stat().st_size > 0
    samples, rate = sf.read(output / "enhanced.wav", dtype="float32")
    assert rate == 16000 and samples.shape == (32000,)
    assert np.isfinite(samples).all()
    if mode == "manual":
        assert report["noise_reference"]["kind"] == "independent_synthetic_noise_observation"
        assert (output / "noise_reference.wav").exists()
    else:
        assert report["noise_reference"] is None
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    repeated = subprocess.run(command, capture_output=True, text=True)
    assert repeated.returncode != 0
    assert before == {path.name: path.read_bytes() for path in output.iterdir()}


def test_m2_wav_and_observed_profile_resampling_records_original_metadata(tmp_path):
    source, profile = tmp_path / "source audio.wav", tmp_path / "observed noise.wav"
    time = np.arange(4800) / 48000
    tone = 0.2 * np.sin(2 * np.pi * 1000 * time)
    sf.write(source, np.column_stack((tone, tone)), 48000, subtype="PCM_16")
    sf.write(profile, np.zeros(4410), 44100, subtype="PCM_16")
    original_bytes = (source.read_bytes(), profile.read_bytes())
    output = tmp_path / "output"
    run = subprocess.run([
        sys.executable, str(SCRIPT), "--input", str(source), "--noise-mode", "manual",
        "--noise-reference", str(profile), "--output-dir", str(output),
    ], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    report = json.loads((output / "metadata.json").read_text())
    assert report["n_samples"] == 1600
    assert report["source"]["original_sample_rate"] == 48000
    assert report["source"]["original_channels"] == 2
    assert report["noise_reference"]["original_sample_rate"] == 44100
    assert (source.read_bytes(), profile.read_bytes()) == original_bytes
    noisy, _ = sf.read(output / "noisy.wav", dtype="float32")
    enhanced, _ = sf.read(output / "enhanced.wav", dtype="float32")
    np.testing.assert_allclose(enhanced, noisy, atol=1e-6, rtol=0)


@pytest.mark.parametrize("arguments, message", [
    (["--input", "unused.wav", "--noise-mode", "manual"], "requires --noise-reference"),
    (["--noise-reference", "unused.wav"], "requires --noise-mode manual"),
    (["--alpha", "-1"], "alpha must be nonnegative"),
])
def test_m2_cli_rejects_invalid_requests_without_creating_output(tmp_path, arguments, message):
    output = tmp_path / "must not exist"
    run = subprocess.run([
        sys.executable, str(SCRIPT), "--output-dir", str(output), *arguments,
    ], capture_output=True, text=True)
    assert run.returncode != 0 and message in run.stderr
    assert not output.exists()
