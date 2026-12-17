import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf


@pytest.mark.parametrize("source_kind", ["synthetic", "wav"])
def test_demo_runs_and_refuses_existing_output_directory(tmp_path, source_kind):
    script = Path(__file__).resolve().parents[1] / "examples/m1_audio_pipeline.py"
    output = tmp_path / "new output"
    command = [sys.executable, str(script), "--duration", "0.1", "--output-dir", str(output)]
    if source_kind == "wav":
        # Kiểm tra cả đường load stereo 48 kHz -> mono 16 kHz, với path có dấu cách.
        time = np.arange(4800) / 48000
        tone = np.sin(2 * np.pi * 1000 * time)
        source = tmp_path / "input recording.wav"
        sf.write(source, np.column_stack((0.3 * tone, 0.1 * tone)), 48000, subtype="PCM_16")
        command.extend(["--input", str(source)])
    run = subprocess.run(command, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    report = json.loads((output / "metadata.json").read_text())
    assert report["n_samples"] == 1600
    assert report["spectrum_shape"][0] == 257
    assert report["max_abs_reconstruction_error_float32"] <= 1e-6
    assert report["source"]["kind"] == (
        "wav" if source_kind == "wav" else "synthetic_tones_plus_noise"
    )
    if source_kind == "wav":
        assert report["source"]["original_sample_rate"] == 48000
        assert report["source"]["original_channels"] == 2
    for name in ["waveform.png", "spectrogram.png", "reconstructed.wav"]:
        assert (output / name).stat().st_size > 0
    samples, rate = sf.read(output / "reconstructed.wav", dtype="float32")
    assert rate == 16000 and samples.shape == (1600,)
    assert np.isfinite(samples).all()
    before = (output / "metadata.json").read_bytes()
    repeated = subprocess.run(command, capture_output=True, text=True)
    assert repeated.returncode != 0
    assert (output / "metadata.json").read_bytes() == before
