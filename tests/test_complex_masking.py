"""Complex-mask mathematics and end-to-end checks with a verified synthetic M5 dataset."""

from dataclasses import replace
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")

from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.data.pipeline import DatasetConfig, prepare_dataset
from speech_enhancement.methods.neural_complex import ComplexNeuralSpectralMaskDenoiser
from speech_enhancement.ml.checkpoint import load_checkpoint as load_irm
from speech_enhancement.ml.checkpoint import save_checkpoint as save_irm
from speech_enhancement.ml.config import FeatureConfig, ModelConfig, TrainingConfig
from speech_enhancement.ml.features import FeatureNormalizer, context_windows
from speech_enhancement.ml.model import TinyMaskMLP
from speech_enhancement.ml_complex.checkpoint import load_checkpoint, save_checkpoint
from speech_enhancement.ml_complex.config import FEATURES, FEATURE_WIDTH, INPUT_WIDTH, METHOD_ID, N_BINS
from speech_enhancement.ml_complex.dataset import ComplexFrameDataset, load_frame_records
from speech_enhancement.ml_complex.features import ComplexFrameRecord, complex_features, fit_normalizer
from speech_enhancement.ml_complex.losses import complex_spectrum_mse, masked_spectrum
from speech_enhancement.ml_complex.model import ComplexMaskMLP
from speech_enhancement.ml_complex.training import train
from speech_enhancement.registry import builtin_methods
from speech_enhancement.transforms.stft import stft

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(autouse=True)
def torch_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def normalizer(width=FEATURE_WIDTH):
    return FeatureNormalizer(np.zeros(width), np.ones(width), ("train-fixture",), 1)


def test_feature_values_order_and_network_dimensions():
    time = np.arange(1024) / 16000
    source = AudioBuffer(np.sin(2 * np.pi * 730 * time).astype(np.float32), 16000)
    result = stft(source, FEATURES.stft)
    features = complex_features(result)
    expected = result.spectrum.T
    assert features.shape == (expected.shape[0], 771)
    assert features.dtype == np.float32
    np.testing.assert_array_equal(features[:, :257], np.log(np.maximum(np.abs(expected), 1e-7)).astype(np.float32))
    np.testing.assert_array_equal(features[:, 257:514], expected.real.astype(np.float32))
    np.testing.assert_array_equal(features[:, 514:], expected.imag.astype(np.float32))
    model = ComplexMaskMLP()
    assert sum(p.numel() for p in model.parameters()) == 576386
    windows = context_windows(features, np.array([0, 1]), 2)
    assert windows.shape == (2, 3855)
    assert model(torch.from_numpy(windows)).shape == (2, 514)
    with pytest.raises(ValueError, match="float32 CPU"):
        model(torch.zeros(1, INPUT_WIDTH, dtype=torch.float64))
    with pytest.raises(ValueError, match="nonfinite"):
        model(torch.full((1, INPUT_WIDTH), float("inf")))


def test_train_only_normalization_and_context_at_recording_edges():
    zero_spectrum = np.zeros((2, N_BINS), dtype=np.complex64)
    first_values = np.broadcast_to(np.array([0, 2], dtype=np.float32)[:, None], (2, FEATURE_WIDTH)).copy()
    first_values[:, 0] = 7  # Constant feature demonstrates the std floor.
    second_values = first_values + np.array([0] + [10] * (FEATURE_WIDTH - 1), dtype=np.float32)
    first = ComplexFrameRecord("first", "train", first_values, zero_spectrum, zero_spectrum)
    second = ComplexFrameRecord("second", "train", second_values, zero_spectrum, zero_spectrum)
    validation = replace(second, case_id="validation", split="validation")
    stats = fit_normalizer([first, second])
    assert stats.mean[0] == 7 and stats.std[0] == np.float32(1e-4)
    assert stats.fit_case_ids == ("first", "second") and stats.n_frames == 4
    with pytest.raises(ValueError, match="training records only"):
        fit_normalizer([first, validation])
    with pytest.raises(ValueError, match="Validation IDs"):
        ComplexFrameDataset([replace(second, split="validation")], stats)
    dataset = ComplexFrameDataset([first, second], stats)
    normalized = stats.apply(first.features)
    x, *spectra = dataset[1]
    np.testing.assert_array_equal(x.reshape(5, -1), normalized[[0, 0, 1, 1, 1]])
    x, *_ = dataset[2]
    np.testing.assert_array_equal(x.reshape(5, -1), stats.apply(second.features)[[0, 0, 0, 1, 1]])
    assert all(value.shape == (257,) for value in spectra)


@pytest.mark.parametrize("gain", [1 + 0j, 0j, 1j, 2 + 0j, -1 - 2j])
def test_complex_multiplication_including_real_endpoints_and_zero_input(gain):
    noisy = torch.full((2, N_BINS), 2 - 3j, dtype=torch.complex64)
    noisy[:, (0, -1)] = 2
    noisy[:, 2] = 0
    mask = torch.cat((torch.full((2, N_BINS), gain.real), torch.full((2, N_BINS), gain.imag)), dim=-1)
    actual = masked_spectrum(mask, noisy.real, noisy.imag)
    expected = noisy * gain
    expected.imag[:, (0, -1)] = 0
    torch.testing.assert_close(actual, expected)
    assert torch.all(actual[:, 2] == 0)
    assert torch.all(actual.imag[:, (0, -1)] == 0)


def test_loss_matches_manual_complex_mse_and_updates_model():
    noisy_real = torch.ones(2, N_BINS)
    noisy_imag = torch.zeros_like(noisy_real)
    clean_real = 2 * noisy_real
    clean_imag = noisy_imag.clone()
    clean_imag[:, 1] = -3
    zero_mask = torch.zeros(2, 514)
    actual = complex_spectrum_mse(zero_mask, noisy_real, noisy_imag, clean_real, clean_imag)
    assert float(actual) == pytest.approx(4 + 9 / 257)
    model = ComplexMaskMLP()
    before = model.network[-1].weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    prediction = model(torch.ones(2, INPUT_WIDTH))
    loss = complex_spectrum_mse(prediction, noisy_real, noisy_imag, clean_real, clean_imag)
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    optimizer.step()
    assert not torch.equal(before, model.network[-1].weight)


@pytest.fixture
def legacy_checkpoint(tmp_path):
    path = tmp_path / "legacy"
    features, architecture = FeatureConfig(), ModelConfig((8,))
    save_irm(path, TinyMaskMLP(features, architecture), features, architecture, normalizer(N_BINS), provenance={})
    return path


def test_checkpoint_round_trip_formats_and_integrity(tmp_path, legacy_checkpoint):
    path = tmp_path / "complex"
    model = ComplexMaskMLP()
    save_checkpoint(path, model, normalizer(), provenance={"fixture": True})
    previous_rng = torch.get_rng_state().clone()
    reloaded, stats, metadata = load_checkpoint(path)
    assert torch.equal(previous_rng, torch.get_rng_state())
    assert not reloaded.training and stats.mean.shape == (771,)
    assert metadata["provenance"] == {"fixture": True}
    inputs = torch.ones(3, INPUT_WIDTH)
    torch.testing.assert_close(reloaded(inputs), model(inputs), rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        save_checkpoint(path, model, normalizer(), provenance={})
    with pytest.raises(ValueError, match="separate schema"):
        load_checkpoint(legacy_checkpoint)
    with pytest.raises(ValueError, match="schema"):
        load_irm(path)
    assert load_irm(legacy_checkpoint)[1] == FeatureConfig()
    with (path / "weights.pt").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_checkpoint(path)


def test_inference_batches_short_silent_and_invalid_inputs(tmp_path):
    path = tmp_path / "complex"
    save_checkpoint(path, ComplexMaskMLP(), normalizer(), provenance={})
    one = ComplexNeuralSpectralMaskDenoiser(path, frame_batch_size=1)
    many = ComplexNeuralSpectralMaskDenoiser(path, frame_batch_size=512)
    for n_samples in (1, 273, 1801):
        samples = np.random.default_rng(n_samples).normal(0, 0.1, n_samples).astype(np.float32)
        audio = AudioBuffer(samples, 16000)
        result = one.enhance(audio)
        assert result.method_id == METHOD_ID
        assert result.audio.n_samples == n_samples and result.audio.sample_rate == 16000
        assert np.isfinite(result.audio.samples).all()
        np.testing.assert_allclose(result.audio.samples, many.enhance(audio).audio.samples, atol=1e-7, rtol=1e-5)
    silence = one.enhance(AudioBuffer(np.zeros(37, dtype=np.float32), 16000))
    assert silence.diagnostics["silence_bypass"] and not np.any(silence.audio.samples)
    with pytest.raises(ValueError, match="sample rates"):
        one.enhance(AudioBuffer(samples, 8000))
    with pytest.raises(ValueError, match="noise_reference"):
        one.enhance(audio, noise_reference=audio)
    with torch.no_grad():
        one.model.network[-1].bias[0] = torch.nan
    with pytest.raises(ValueError, match="nonfinite"):
        one.enhance(audio)


def test_identity_mask_reconstructs_waveform(tmp_path):
    path = tmp_path / "identity"
    model = ComplexMaskMLP()
    with torch.no_grad():
        for weights in model.parameters():
            weights.zero_()
        model.network[-1].bias[:N_BINS] = 1
    save_checkpoint(path, model, normalizer(), provenance={})
    source = AudioBuffer(np.random.default_rng(47).normal(0, 0.1, 2105).astype(np.float32), 16000)
    result = ComplexNeuralSpectralMaskDenoiser(path).enhance(source)
    np.testing.assert_allclose(result.audio.samples, source.samples, atol=3e-8, rtol=0)


@pytest.fixture(scope="module")
def synthetic_dataset(tmp_path_factory):
    work_dir = tmp_path_factory.mktemp("complex_m5")
    archive = work_dir / "synthetic.zip"
    time = np.arange(4096) / 16000
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("fixture/README.md", "Synthetic test audio.")
        stream.writestr("fixture/LICENSE", "Synthetic fixture")
        for i in range(9):
            clean = 0.1 * np.sin(2 * np.pi * (300 + 13 * i) * time)
            noise = np.random.default_rng(i).normal(0, 0.02, len(time))
            for role, name, samples in (("clean", f"p{i:03d}_001.wav", clean), ("noise", f"Noise{i}_1.wav", noise)):
                buffer = io.BytesIO()
                sf.write(buffer, samples, 16000, format="WAV", subtype="FLOAT")
                stream.writestr(f"fixture/{role}_train/{name}", buffer.getvalue())
    dataset = work_dir / "dataset"
    prepare_dataset(archive, dataset, DatasetConfig(clip_seconds=0.128, clean_seconds=0.2,
                    noise_files_per_split=1, mixtures_per_split=(3, 2, 2)))
    return dataset


def run_cli(directory, name, *arguments, check=True):
    return subprocess.run([sys.executable, "-B", str(EXAMPLES / name), *map(str, arguments)],
                          cwd=directory, capture_output=True, text=True, check=check, timeout=60)


def test_training_and_cli_inference_and_evaluation(tmp_path, synthetic_dataset, legacy_checkpoint):
    config_path = tmp_path / "config.json"
    config_path.write_text('{"epochs": 2, "num_threads": 1}', encoding="utf-8")
    training_path = tmp_path / "training"
    run_cli(tmp_path, "train_complex.py", "--dataset-root", synthetic_dataset,
            "--output-dir", training_path, "--config", config_path)
    report = json.loads((training_path / "run.json").read_text())
    validation_loss = report["best_validation_complex_spectrum_mse"]
    assert report["completed_epochs"] == 2 and report["parameter_count"] == 576386
    assert validation_loss == min(row["validation_complex_spectrum_mse"] for row in report["history"][1:])
    assert validation_loss == report["reloaded_validation_complex_spectrum_mse"]
    assert set(report["provenance"]["training_case_ids"]).isdisjoint(report["provenance"]["validation_case_ids"])
    assert report["speech_quality_evaluated"] is False
    checkpoint = training_path / report["selected_checkpoint"]
    assert builtin_methods()[METHOD_ID].build({"checkpoint": str(checkpoint)}).method_id == METHOD_ID

    rows = [json.loads(line) for line in (synthetic_dataset / "mixtures.jsonl").read_text().splitlines()]
    row = next(row for row in rows if row["split"] == "validation")
    noisy = synthetic_dataset / row["noisy_path"]
    output = tmp_path / "enhanced.wav"
    run_cli(tmp_path, "denoise_complex.py", "--checkpoint", checkpoint, "--input", noisy, "--output", output,
            "--num-threads", 1)
    audio, rate = sf.read(output, dtype="float32")
    assert (len(audio), rate) == (row["n_samples"], 16000) and np.isfinite(audio).all()
    assert json.loads(output.with_suffix(".json").read_text())["method_id"] == METHOD_ID
    assert not np.array_equal(audio, sf.read(noisy, dtype="float32")[0])
    repeated = run_cli(tmp_path, "denoise_complex.py", "--checkpoint", checkpoint, "--input", noisy,
                       "--output", output, check=False)
    assert repeated.returncode != 0 and "already exists" in repeated.stderr

    evaluation = run_cli(tmp_path, "evaluate_m5.py", "--dataset-root", synthetic_dataset, "--checkpoint",
                         legacy_checkpoint, "--complex-checkpoint", checkpoint, "--limit", 1)
    run_dir = Path(evaluation.stdout.splitlines()[0])
    result = json.loads((run_dir / "run.json").read_text())
    assert result["execution_counts"] == {"ok": 5} and result["n_common_complete_cases"] == 1
    assert result["method_order"] == ["noisy", "spectral_subtraction", "wiener", "neural_spectral_masking", METHOD_ID]
    assert result["method_configs"][METHOD_ID]["weights_sha256"] == report["checkpoint_weights_sha256"]
    frozen = json.loads((EXAMPLES.parent / "configs/evaluation_pilot.json").read_text())
    config_path.write_text(json.dumps(frozen))
    rejected = run_cli(tmp_path, "evaluate_m5.py", "--config", config_path, "--final-test",
                       "--complex-checkpoint", checkpoint, check=False)
    assert rejected.returncode != 0 and "must freeze the complex checkpoint hashes" in rejected.stderr


def test_training_uses_verified_development_pairs_only(synthetic_dataset, tmp_path, monkeypatch):
    import speech_enhancement.ml.dataset as shared_dataset

    original = shared_dataset.load_wav
    opened = []

    def check_path(path, **kwargs):
        assert "test" not in path.relative_to(synthetic_dataset).parts
        opened.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(shared_dataset, "load_wav", check_path)
    records = load_frame_records(synthetic_dataset, "train")
    assert len(records) == 3 and len(opened) == 9
    with pytest.raises(ValueError, match="restricted"):
        load_frame_records(synthetic_dataset, "test")
    with pytest.raises(TimeoutError, match="complete trained epoch"):
        clock = iter([0.0, 1000.0])
        train(synthetic_dataset, tmp_path / "timeout", TrainingConfig(epochs=1, num_threads=1),
              clock=lambda: next(clock))
    assert (tmp_path / "timeout/failure.json").is_file()
    assert not list((tmp_path / "timeout").glob("checkpoint-*"))
