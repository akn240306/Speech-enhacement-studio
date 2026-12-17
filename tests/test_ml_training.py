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

from speech_enhancement.data.pipeline import DatasetConfig, prepare_dataset
from speech_enhancement.ml.checkpoint import load_checkpoint, save_checkpoint
from speech_enhancement.ml.config import FeatureConfig, ModelConfig, TrainingConfig
from speech_enhancement.ml.dataset import FrameDataset, load_frame_records
from speech_enhancement.ml.features import FeatureNormalizer, FrameRecord
from speech_enhancement.ml.model import TinyMaskMLP
from speech_enhancement.ml.training import train
from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.methods.neural import NeuralSpectralMaskDenoiser
from speech_enhancement.transforms.stft import STFTConfig


@pytest.fixture(autouse=True)
def small_test_thread_count():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def mini_dataset(tmp_path):
    archive = tmp_path / "synthetic.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("fixture/README.md", "Synthetic fixture for tests; not MS-SNSD audio.")
        stream.writestr("fixture/LICENSE", "Synthetic fixture")
        for i in range(9):
            for role, offset in (("clean", 0), ("noise", 100)):
                samples = np.random.default_rng(i + offset).normal(0, 0.05, 1024).astype(np.float32)
                buffer = io.BytesIO()
                sf.write(buffer, samples, 16000, format="WAV", subtype="FLOAT")
                name = f"p{i:03d}_001.wav" if role == "clean" else f"Noise{i}_1.wav"
                stream.writestr(f"fixture/{role}_train/{name}", buffer.getvalue())
    root = tmp_path / "dataset"
    prepare_dataset(archive, root, DatasetConfig(clip_seconds=0.032, clean_seconds=0.2,
                    noise_files_per_split=1, mixtures_per_split=(3, 2, 2)))
    return root


@pytest.fixture
def config():
    return TrainingConfig(features=FeatureConfig(STFTConfig(n_fft=32, win_length=32, hop_length=8), context_radius=1),
                          model=ModelConfig((16, 8)), epochs=3, batch_size=64, learning_rate=0.01, num_threads=1)


def test_model_shape_size_gradient_and_optimizer_are_real():
    torch.manual_seed(0)
    full = TinyMaskMLP(FeatureConfig(), ModelConfig())
    assert sum(p.numel() for p in full.parameters()) == 214273
    assert full(torch.zeros(2, 1285)).shape == (2, 257)
    tiny_config = FeatureConfig(STFTConfig(n_fft=4, win_length=4, hop_length=2), context_radius=0)
    model = TinyMaskMLP(tiny_config, ModelConfig((8,)))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    inputs = torch.ones(16, 3)
    target = torch.full((16, 3), 0.8)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    initial = float(((model(inputs) - target) ** 2).mean().detach())
    for step in range(60):
        optimizer.zero_grad(set_to_none=True)
        output = model(inputs)
        assert torch.all((output >= 0) & (output <= 1))
        loss = ((output - target) ** 2).mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        if step == 0:
            assert all(torch.equal(before[name], p) for name, p in model.named_parameters())
        optimizer.step()
    assert any(not torch.equal(before[name], p) for name, p in model.named_parameters())
    assert float(((model(inputs) - target) ** 2).mean().detach()) < initial * 0.2
    with pytest.raises(ValueError, match="expects shape"):
        model(torch.zeros(4, 4))
    with pytest.raises(ValueError, match="float32 CPU"):
        model(torch.zeros(4, 3, dtype=torch.float64))


def test_loading_and_normalization_never_open_test_wav(mini_dataset, config, monkeypatch):
    import speech_enhancement.ml.dataset as module
    original = module.load_wav
    opened = []
    def spy(path, **kwargs):
        assert "/pairs/test/" not in str(path)
        opened.append(str(path))
        return original(path, **kwargs)
    monkeypatch.setattr(module, "load_wav", spy)
    training = load_frame_records(mini_dataset, "train", config.features)
    validation = load_frame_records(mini_dataset, "validation", config.features)
    assert len(training) == 3 and len(validation) == 2 and len(opened) == 15
    normalizer = FeatureNormalizer.fit(training, config.features)
    assert set(normalizer.fit_case_ids) == {r.case_id for r in training}
    with pytest.raises(ValueError, match="restricted"):
        load_frame_records(mini_dataset, "test", config.features)
    dataset = FrameDataset(training, normalizer, config.features)
    x, y = dataset[0]
    assert x.shape == (config.features.input_size,) and y.shape == (config.features.n_bins,)
    assert len(dataset) == sum(len(r.features) for r in training)
    assert FrameDataset(validation, normalizer, config.features)


def test_context_stays_within_each_record_and_provenance_checked(config):
    bins = config.features.n_bins
    records = [FrameRecord("a", "train", np.full((2, bins), 1, dtype=np.float32), np.zeros((2, bins), dtype=np.float32)),
               FrameRecord("b", "train", np.full((2, bins), 100, dtype=np.float32), np.zeros((2, bins), dtype=np.float32))]
    normalizer = FeatureNormalizer.fit(records, config.features)
    dataset = FrameDataset(records, normalizer, config.features)
    first_record_end, _ = dataset[1]
    second_record_start, _ = dataset[2]
    assert torch.all(first_record_end < 0) and torch.all(second_record_start > 0)
    with pytest.raises(IndexError):
        dataset[len(dataset)]
    with pytest.raises(ValueError, match="provenance"):
        FrameDataset(records[:1], normalizer, config.features)
    duplicate_id = FrameRecord("a", "validation", records[0].features.copy(), records[0].targets.copy())
    with pytest.raises(ValueError, match="normalization fitting"):
        FrameDataset([duplicate_id], normalizer, config.features)


def test_training_checkpoint_repeatability_rng_and_no_overwrite(tmp_path, mini_dataset, config):
    before = {p.relative_to(mini_dataset): p.read_bytes() for p in mini_dataset.rglob("*") if p.is_file()}
    rng_state = torch.get_rng_state().clone()
    threads = torch.get_num_threads()
    first, second = tmp_path / "first", tmp_path / "second"
    report = train(mini_dataset, first, config, log=lambda _: None)
    repeated = train(mini_dataset, second, config, log=lambda _: None)
    assert torch.equal(torch.get_rng_state(), rng_state) and torch.get_num_threads() == threads
    assert report["completed_epochs"] == 3 and report["speech_quality_evaluated"] is False
    assert report["frame_counts"]["train"] > 0
    assert report["history"] == repeated["history"]
    assert report["best_epoch"] == min(report["history"][1:], key=lambda h: h["validation_mask_mse"])["epoch"]
    assert report["best_validation_mask_mse"] == report["reloaded_validation_mask_mse"]
    one, features, normalizer, saved = load_checkpoint(first / report["selected_checkpoint"])
    two, _, _, _ = load_checkpoint(second / repeated["selected_checkpoint"])
    assert all(torch.equal(one.state_dict()[key], two.state_dict()[key]) for key in one.state_dict())
    assert set(normalizer.fit_case_ids) == set(report["provenance"]["training_case_ids"])
    assert features == config.features
    assert saved["provenance"]["epoch"] == report["best_epoch"]
    assert before == {p.relative_to(mini_dataset): p.read_bytes() for p in mini_dataset.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        train(mini_dataset, first, config)


def test_early_stop_selects_completed_epoch_using_validation_only(tmp_path, mini_dataset, config, monkeypatch):
    import speech_enhancement.ml.training as module
    # Loss giả chỉ dùng để unit-test logic selection, không phải experiment result.
    values = iter([0.2, 0.4, 0.1, 0.2, 0.09, 0.3, 0.08, 0.4, 0.2])
    monkeypatch.setattr(module, "evaluate_mask_mse", lambda *args: next(values))
    report = train(mini_dataset, tmp_path / "early", replace(config, epochs=5, patience=2), log=lambda _: None)
    assert report["stop_reason"] == "early_stopping" and report["best_epoch"] == 1
    assert report["completed_epochs"] == 3


def test_budget_before_first_epoch_does_not_claim_trained_checkpoint(tmp_path, mini_dataset, config):
    values = iter([0.0, 1000.0])
    output = tmp_path / "timeout"
    with pytest.raises(TimeoutError, match="complete trained epoch"):
        train(mini_dataset, output, config, log=lambda _: None, clock=lambda: next(values))
    assert not (output / "run.json").exists()
    assert json.loads((output / "failure.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("corruption", ["hash", "normalizer", "conventions"])
def test_checkpoint_integrity_and_conventions(tmp_path, config, corruption):
    bins = config.features.n_bins
    records = [FrameRecord("train", "train", np.zeros((2, bins), dtype=np.float32), np.zeros((2, bins), dtype=np.float32))]
    normalizer = FeatureNormalizer.fit(records, config.features)
    model = TinyMaskMLP(config.features, config.model)
    output = tmp_path / "checkpoint"
    save_checkpoint(output, model, config.features, config.model, normalizer, provenance={"kind": "unit_test"})
    metadata_path = output / "metadata.json"
    value = json.loads(metadata_path.read_text())
    if corruption == "hash":
        value["weights_sha256"] = "wrong"
    elif corruption == "normalizer":
        value["normalizer"]["mean"] = [0]
    else:
        value["conventions"]["context_boundary"] = "other_recording"
    metadata_path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        load_checkpoint(output)


@pytest.fixture
def inference_checkpoint(tmp_path, config):
    torch.manual_seed(12)
    bins = config.features.n_bins
    normalizer = FeatureNormalizer(np.zeros(bins, dtype=np.float32), np.ones(bins, dtype=np.float32), ("unit-train",), 2)
    output = tmp_path / "inference-checkpoint"
    save_checkpoint(output, TinyMaskMLP(config.features, config.model), config.features, config.model,
                    normalizer, provenance={"kind": "untrained_test_fixture_not_quality_experiment"})
    return output


@pytest.mark.parametrize("n,silent", [(1, False), (511, False), (16001, False), (1, True), (511, True)])
def test_neural_waveform_contract_and_chunk_equivalence(inference_checkpoint, n, silent):
    samples = np.zeros(n, dtype=np.float32) if silent else np.random.default_rng(0).normal(0, 0.1, n).astype(np.float32)
    audio = AudioBuffer(samples, 16000)
    before = audio.samples.copy()
    one = NeuralSpectralMaskDenoiser(inference_checkpoint, frame_batch_size=1)
    many = NeuralSpectralMaskDenoiser(inference_checkpoint, frame_batch_size=512)
    first = one.enhance(audio)
    second = many.enhance(audio)
    assert first.method_id == "neural_spectral_masking"
    assert first.audio.sample_rate == 16000 and first.audio.n_samples == n
    assert first.audio.samples.dtype == np.float32 and np.isfinite(first.audio.samples).all()
    assert not np.shares_memory(first.audio.samples, audio.samples)
    np.testing.assert_array_equal(audio.samples, before)
    np.testing.assert_allclose(first.audio.samples, second.audio.samples, atol=1e-6, rtol=0)
    if silent:
        np.testing.assert_array_equal(first.audio.samples, 0)
    # Không dùng transient state từ recording khác.
    one.enhance(AudioBuffer(np.ones(50, dtype=np.float32), 16000))
    np.testing.assert_array_equal(one.enhance(audio).audio.samples, first.audio.samples)
    json.dumps(first.diagnostics, allow_nan=False)


def test_neural_rejects_rate_profile_and_mutated_input(inference_checkpoint):
    denoiser = NeuralSpectralMaskDenoiser(inference_checkpoint)
    audio = AudioBuffer(np.zeros(1, dtype=np.float32), 16000)
    with pytest.raises(ValueError, match="does not use noise_reference"):
        denoiser.enhance(audio, noise_reference=audio)
    with pytest.raises(ValueError, match="sample rates"):
        denoiser.enhance(AudioBuffer(np.ones(50, dtype=np.float32), 8000))
    audio.samples[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        denoiser.enhance(audio)
    with pytest.raises(ValueError, match="frame_batch_size"):
        NeuralSpectralMaskDenoiser(inference_checkpoint, frame_batch_size=0)


def test_cli_training_inference_and_no_overwrite(tmp_path, mini_dataset, config):
    project = Path(__file__).resolve().parents[1]
    config_path = tmp_path / "tiny-config.json"
    config_path.write_text(json.dumps(replace(config, epochs=1).to_dict()))
    output = tmp_path / "cli-training"
    command = [sys.executable, "-B", str(project / "examples/m6_train.py"), "--dataset-root", str(mini_dataset),
               "--config", str(config_path), "--output-dir", str(output)]
    run = subprocess.run(command, capture_output=True, text=True, timeout=40)
    assert run.returncode == 0, run.stderr
    report = json.loads((output / "run.json").read_text())
    row = json.loads((mini_dataset / "mixtures.jsonl").read_text().splitlines()[0])
    enhanced = tmp_path / "enhanced.wav"
    inference = [sys.executable, "-B", str(project / "examples/m6_denoise.py"),
                 "--checkpoint", str(output / report["selected_checkpoint"]),
                 "--input", str(mini_dataset / row["noisy_path"]), "--output", str(enhanced)]
    result = subprocess.run(inference, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert sf.info(enhanced).frames == row["n_samples"] and sf.info(enhanced).subtype == "FLOAT"
    before = enhanced.read_bytes()
    repeated = subprocess.run(inference, capture_output=True, text=True, timeout=30)
    assert repeated.returncode != 0 and "already exists" in repeated.stderr
    assert enhanced.read_bytes() == before
    retrain = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert retrain.returncode != 0 and "already exists" in retrain.stderr
