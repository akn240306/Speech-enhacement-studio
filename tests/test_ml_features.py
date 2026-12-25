from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.methods.neural import reconstruct_masked
from speech_enhancement.ml.config import FeatureConfig, ModelConfig, TrainingConfig
from speech_enhancement.ml.features import (
    FeatureNormalizer, FrameRecord, context_windows, ideal_ratio_mask, log_magnitude,
)
from speech_enhancement.transforms.stft import STFTConfig, stft


def small_features():
    return FeatureConfig(stft=STFTConfig(n_fft=4, win_length=4, hop_length=2), context_radius=1)


@pytest.mark.parametrize("speech,noise,expected", [(3, 4, 0.6), (1, 0, 1), (0, 1, 0), (0, 0, 0)])
def test_irm_hand_calculation_and_zero_denominator(speech, noise, expected):
    cfg = small_features()
    template = stft(AudioBuffer(np.zeros(8, dtype=np.float32), 16000), cfg.stft)
    s = replace(template, spectrum=np.full_like(template.spectrum, speech))
    v = replace(template, spectrum=np.full_like(template.spectrum, noise))
    target = ideal_ratio_mask(s, v)
    assert target.dtype == np.float32 and target.shape == template.spectrum.T.shape
    np.testing.assert_allclose(target, expected, atol=1e-7)


def test_phase_cancellation_explains_irm_not_exact_clean_recovery():
    cfg = small_features()
    clean = AudioBuffer(np.ones(8, dtype=np.float32), 16000)
    noise = AudioBuffer(-clean.samples, 16000)
    mixture = AudioBuffer(clean.samples + noise.samples, 16000)
    mask = ideal_ratio_mask(stft(clean, cfg.stft), stft(noise, cfg.stft))
    enhanced = reconstruct_masked(stft(mixture, cfg.stft), mask)
    np.testing.assert_array_equal(enhanced.samples, 0)
    assert not np.array_equal(enhanced.samples, clean.samples)


def test_log_features_silence_config_and_shape():
    cfg = small_features()
    result = stft(AudioBuffer(np.zeros(7, dtype=np.float32), 16000), cfg.stft)
    values = log_magnitude(result, cfg)
    assert values.shape == result.spectrum.T.shape and np.isfinite(values).all()
    np.testing.assert_allclose(values, np.log(cfg.log_floor), atol=1e-6)
    with pytest.raises(ValueError, match="conventions"):
        log_magnitude(result, FeatureConfig())
    with pytest.raises(ValueError, match="aligned"):
        ideal_ratio_mask(result, stft(AudioBuffer(np.zeros(9, dtype=np.float32), 16000), cfg.stft))


def test_context_order_and_replication_are_hand_calculated():
    values = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
    result = context_windows(values, np.array([0, 1, 2]), 1)
    np.testing.assert_array_equal(result, [[1, 2, 1, 2, 3, 4],
                                        [1, 2, 3, 4, 5, 6],
                                        [3, 4, 5, 6, 5, 6]])
    np.testing.assert_array_equal(context_windows(values, np.array([1]), 0), [[3, 4]])
    with pytest.raises(ValueError):
        context_windows(values, np.array([-1]), 1)


def test_train_only_normalizer_matches_reference_and_roundtrip():
    cfg = small_features()
    a = np.array([[1, 2, 9], [3, 4, 9]], dtype=np.float32)
    b = np.array([[7, 8, 9]], dtype=np.float32)
    records = [FrameRecord("a", "train", a, np.zeros_like(a)),
               FrameRecord("b", "train", b, np.ones_like(b))]
    normalizer = FeatureNormalizer.fit(records, cfg)
    expected = np.concatenate((a, b)).astype(np.float64)
    np.testing.assert_allclose(normalizer.mean, expected.mean(axis=0), atol=1e-6)
    np.testing.assert_allclose(normalizer.std, np.maximum(expected.std(axis=0), cfg.std_floor), atol=1e-6)
    np.testing.assert_allclose(normalizer.apply(expected.astype(np.float32)).mean(axis=0), 0, atol=1e-5)
    assert normalizer.fit_case_ids == ("a", "b") and normalizer.n_frames == 3
    restored = FeatureNormalizer.from_dict(json.loads(json.dumps(normalizer.to_dict())))
    np.testing.assert_array_equal(restored.mean, normalizer.mean)
    validation = FrameRecord("v", "validation", a + 1000, np.zeros_like(a))
    with pytest.raises(ValueError, match="training records only"):
        FeatureNormalizer.fit([*records, validation], cfg)
    with pytest.raises(ValueError, match="train/validation"):
        FrameRecord("test", "test", a.copy(), np.zeros_like(a))


@pytest.mark.parametrize("n", [1, 511, 16001])
def test_known_masks_reconstruct_identity_zero_and_alignment(n):
    source = AudioBuffer(np.random.default_rng(0).normal(0, 0.1, n).astype(np.float32), 16000)
    before = source.samples.copy()
    result = stft(source)
    identity = reconstruct_masked(result, np.ones(result.spectrum.T.shape, dtype=np.float32))
    muted = reconstruct_masked(result, np.zeros(result.spectrum.T.shape, dtype=np.float32))
    np.testing.assert_allclose(identity.samples, source.samples, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(muted.samples, np.zeros(n))
    np.testing.assert_array_equal(source.samples, before)
    assert identity.sample_rate == 16000 and identity.n_samples == n


@pytest.mark.parametrize("value", [float("nan"), -0.1, 1.1])
def test_invalid_masks_are_rejected(value):
    result = stft(AudioBuffer(np.ones(100, dtype=np.float32), 16000))
    with pytest.raises(ValueError, match="Mask"):
        reconstruct_masked(result, np.full(result.spectrum.T.shape, value))


@pytest.mark.parametrize("factory,values", [
    (FeatureConfig, {"context_radius": True}), (FeatureConfig, {"log_floor": 0}),
    (FeatureConfig, {"std_floor": float("nan")}), (ModelConfig, {"hidden_sizes": []}),
    (ModelConfig, {"hidden_sizes": [True]}), (TrainingConfig, {"epochs": 0}),
    (TrainingConfig, {"learning_rate": float("inf")}), (TrainingConfig, {"num_threads": True}),
])
def test_invalid_configs(factory, values):
    with pytest.raises((ValueError, TypeError)):
        factory(**values)


def test_config_roundtrip_and_saved_conventions_validation():
    config = TrainingConfig()
    assert TrainingConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config
    corrupted = config.features.to_dict()
    corrupted["stft"]["scaling"] = "psd"
    with pytest.raises(ValueError, match="STFT convention"):
        FeatureConfig.from_dict(corrupted)


def test_core_catalog_and_neural_module_survive_missing_torch():
    code = '''
import importlib.abc, sys
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("blocked optional torch", name="torch")
sys.meta_path.insert(0, BlockTorch())
import speech_enhancement
import speech_enhancement.ml
from speech_enhancement.registry import builtin_methods
from speech_enhancement.methods.neural import NeuralSpectralMaskDenoiser
assert list(builtin_methods()) == [
    "spectral_subtraction", "wiener", "neural_spectral_masking", "neural_complex_masking"
]
assert "torch" in builtin_methods()["neural_complex_masking"].unavailable_reason()
from speech_enhancement.methods.neural_complex import ComplexNeuralSpectralMaskDenoiser
assert "torch" in builtin_methods()["neural_spectral_masking"].unavailable_reason()
assert "torch" not in sys.modules and "PySide6" not in sys.modules
try:
    NeuralSpectralMaskDenoiser("not-used")
except ImportError as error:
    assert "optional ML environment" in str(error)
else:
    raise AssertionError("Missing torch was not reported")
'''
    run = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
