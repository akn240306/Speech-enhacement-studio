import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf


SCRIPT = Path(__file__).resolve().parents[1] / "examples/m3_compare_dsp.py"


@pytest.mark.parametrize("mode, ss_smoothing, w_smoothing",
                         [("automatic", 0., 0.), ("manual", 0., 0.), ("automatic", .7, .5)])
def test_shared_input_demo_and_no_overwrite(tmp_path, mode, ss_smoothing, w_smoothing):
    output = tmp_path / "new output"
    command = [sys.executable, str(SCRIPT), "--noise-mode", mode,
               "--gain-floor", "0.2", "--output-dir", str(output)]
    if ss_smoothing or w_smoothing:
        command += ["--subtraction-temporal-smoothing", str(ss_smoothing),
                    "--wiener-temporal-smoothing", str(w_smoothing)]
    run = subprocess.run(command, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    report = json.loads((output / "metadata.json").read_text())
    assert report["n_samples"] == 32000 and report["sample_rate"] == 16000
    assert report["evaluation_framework_status"] == "available_shared_metrics"
    methods = report["methods"]
    assert set(methods) == {"spectral_subtraction", "wiener"}
    assert methods["spectral_subtraction"]["configuration"]["beta"] == pytest.approx(0.04)
    assert methods["wiener"]["configuration"]["gain_floor"] == 0.2
    assert methods["spectral_subtraction"]["configuration"]["temporal_smoothing"] == ss_smoothing
    assert methods["wiener"]["configuration"]["temporal_smoothing"] == w_smoothing
    assert (methods["spectral_subtraction"]["diagnostics"]["noise_estimation"]
            == methods["wiener"]["diagnostics"]["noise_estimation"])
    assert methods["wiener"]["diagnostics"]["noise_estimation"]["mode"] == mode
    for label in ["noisy", "spectral_subtraction", "wiener"]:
        samples, rate = sf.read(output / f"{label}.wav", dtype="float32")
        assert rate == 16000 and samples.shape == (32000,) and np.isfinite(samples).all()
        assert (output / f"spectrogram_{label}.png").stat().st_size > 0
    assert (output / "waveform.png").stat().st_size > 0
    if mode == "manual":
        assert report["noise_reference"]["kind"] == "independent_synthetic_noise_observation"
        assert (output / "noise_reference.wav").exists()
    else:
        assert report["noise_reference"] is None
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    repeated = subprocess.run(command, capture_output=True, text=True)
    assert repeated.returncode != 0
    assert before == {path.name: path.read_bytes() for path in output.iterdir()}


def test_wav_and_profile_preprocessing_is_shared_and_sources_unchanged(tmp_path):
    source, profile = tmp_path / "input audio.wav", tmp_path / "observed noise.wav"
    time = np.arange(4800) / 48000
    tone = 0.2 * np.sin(2 * np.pi * 1000 * time)
    sf.write(source, np.column_stack((tone, tone)), 48000, subtype="PCM_16")
    sf.write(profile, np.zeros(4410), 44100, subtype="PCM_16")
    before = (source.read_bytes(), profile.read_bytes())
    output = tmp_path / "output"
    run = subprocess.run([
        sys.executable, str(SCRIPT), "--input", str(source), "--noise-mode", "manual",
        "--noise-reference", str(profile), "--output-dir", str(output),
    ], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    report = json.loads((output / "metadata.json").read_text())
    assert report["source"]["original_sample_rate"] == 48000
    assert report["source"]["original_channels"] == 2
    assert report["noise_reference"]["original_sample_rate"] == 44100
    assert (source.read_bytes(), profile.read_bytes()) == before
    noisy, _ = sf.read(output / "noisy.wav", dtype="float32")
    for method_id in report["methods"]:
        enhanced, rate = sf.read(output / f"{method_id}.wav", dtype="float32")
        assert rate == 16000 and enhanced.shape == (1600,)
        np.testing.assert_allclose(enhanced, noisy, atol=1e-6, rtol=0)


@pytest.mark.parametrize("arguments, message", [
    (["--input", "unused.wav", "--noise-mode", "manual"], "requires --noise-reference"),
    (["--noise-reference", "unused.wav"], "requires --noise-mode manual"),
    (["--gain-floor", "-1"], "gain_floor must be finite"),
])
def test_invalid_request_creates_no_output(tmp_path, arguments, message):
    output = tmp_path / "must not exist"
    run = subprocess.run([sys.executable, str(SCRIPT), "--output-dir", str(output), *arguments],
                         capture_output=True, text=True)
    assert run.returncode != 0 and message in run.stderr
    assert not output.exists()
