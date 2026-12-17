import json
import shutil

import numpy as np
import pytest

from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.processing.service import enhance_audio
from speech_enhancement.registry import MethodSpec, ParameterSpec, builtin_methods


@pytest.fixture
def checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from speech_enhancement.ml.checkpoint import save_checkpoint
    from speech_enhancement.ml.config import FeatureConfig, ModelConfig
    from speech_enhancement.ml.features import FeatureNormalizer
    from speech_enhancement.ml.model import TinyMaskMLP
    config, model = FeatureConfig(), ModelConfig((8,))
    normalizer = FeatureNormalizer(np.zeros(257, dtype=np.float32), np.ones(257, dtype=np.float32), ("test-training-id",), 1)
    folder = tmp_path / "checkpoint with spaces"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        save_checkpoint(folder, TinyMaskMLP(config, model), config, model, normalizer,
                        provenance={"kind": "untrained_test_fixture_not_quality_experiment"})
    return folder


def test_neural_metadata_is_a_directory_with_no_manual_profile():
    spec = builtin_methods()["neural_spectral_masking"]
    assert not spec.supports_noise_reference and spec.optional_import == "torch"
    assert spec.resolve_parameters() == {"checkpoint": ""}
    assert spec.parameters[0].path_kind == "directory"
    assert spec.parameters[0].help and spec.description
    assert ParameterSpec("file", "File", "path", "").path_kind == "file"


def test_missing_optional_module_does_not_affect_dsp(monkeypatch):
    import speech_enhancement.registry as registry
    original = registry.find_spec
    monkeypatch.setattr(registry, "find_spec", lambda name: None if name == "torch" else original(name))
    catalog = builtin_methods()
    assert "torch" in catalog["neural_spectral_masking"].unavailable_reason()
    with pytest.raises(ImportError, match="torch"):
        catalog["neural_spectral_masking"].build({"checkpoint": "unused"})
    for method_id in ("spectral_subtraction", "wiener"):
        assert catalog[method_id].unavailable_reason() is None
        audio = AudioBuffer(np.zeros(1, dtype=np.float32), 16000)
        assert catalog[method_id].build().enhance(audio).method_id == method_id


def test_real_factory_uses_generic_service_and_preserves_checkpoint(checkpoint):
    spec = builtin_methods()["neural_spectral_masking"]
    before = {p.name: p.read_bytes() for p in checkpoint.iterdir()}
    denoiser = spec.build({"checkpoint": checkpoint})
    assert denoiser.frame_batch_size == 512
    audio = AudioBuffer(np.random.default_rng(0).normal(0, 0.05, 1600).astype(np.float32), 16000)
    samples = audio.samples.copy()
    result = enhance_audio(denoiser, audio, expected_method_id=spec.id)
    assert result.method_id == spec.id and result.audio.n_samples == audio.n_samples
    np.testing.assert_array_equal(audio.samples, samples)
    assert before == {p.name: p.read_bytes() for p in checkpoint.iterdir()}
    with pytest.raises(ValueError, match="Unknown parameters"):
        spec.build({"checkpoint": checkpoint, "n_fft": 1024})


@pytest.mark.parametrize("problem", ["blank", "missing_directory", "file_not_directory", "missing_weights", "schema", "hash"])
def test_invalid_checkpoint_requests_fail_clearly(tmp_path, checkpoint, problem):
    spec = builtin_methods()["neural_spectral_masking"]
    if problem == "blank":
        path = ""
    elif problem == "missing_directory":
        path = tmp_path / "does not exist"
    elif problem == "file_not_directory":
        path = checkpoint / "weights.pt"
    elif problem == "missing_weights":
        path = tmp_path / "incomplete"
        path.mkdir()
        (path / "metadata.json").write_text("{}")
    else:
        path = tmp_path / "bad-checkpoint"
        shutil.copytree(checkpoint, path)
        metadata = json.loads((path / "metadata.json").read_text())
        metadata["schema" if problem == "schema" else "weights_sha256"] = "invalid"
        (path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="checkpoint|Checkpoint"):
        spec.build({"checkpoint": path})


def test_checkpoint_sample_rate_must_match_studio_policy(tmp_path, checkpoint):
    path = tmp_path / "eight-k"
    shutil.copytree(checkpoint, path)
    metadata = json.loads((path / "metadata.json").read_text())
    metadata["features"]["stft"]["sample_rate"] = 8000
    (path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="16 kHz"):
        builtin_methods()["neural_spectral_masking"].build({"checkpoint": path})


@pytest.mark.parametrize("spec", [
    lambda: ParameterSpec("x", "X", "int", 1, path_kind="directory"),
    lambda: ParameterSpec("x", "X", "path", "", path_kind="other"),
    lambda: MethodSpec("future", "Future", lambda _: None, optional_import="parent.child"),
])
def test_invalid_generic_metadata_is_rejected(spec):
    with pytest.raises(ValueError):
        spec()
