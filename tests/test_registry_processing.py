import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from speech_enhancement.core.contracts import AudioBuffer, EnhancementResult
from speech_enhancement.processing.preview import prepare_preview
from speech_enhancement.processing.service import enhance_audio, load_for_studio
from speech_enhancement.registry import MethodSpec, ParameterSpec, builtin_methods
from speech_enhancement.transforms.stft import stft


def test_catalog_import_is_lazy_and_independent_in_fresh_process():
    code = (
        "import sys; from speech_enhancement.registry import builtin_methods; "
        "assert len(builtin_methods())==4; "
        "builtin_methods()['neural_spectral_masking'].unavailable_reason(); "
        "builtin_methods()['neural_complex_masking'].unavailable_reason(); "
        "assert not {'scipy','matplotlib','PySide6','torch',"
        "'speech_enhancement.methods.wiener',"
        "'speech_enhancement.methods.neural_complex'} & sys.modules.keys()"
    )
    run = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("method_id", ["spectral_subtraction", "wiener"])
def test_factory_and_service_with_real_methods(method_id):
    spec = builtin_methods()[method_id]
    audio = AudioBuffer((0.1 * np.random.default_rng(0).standard_normal(1600)).astype(np.float32), 16000)
    before = audio.samples.copy()
    result = enhance_audio(spec.build(), audio, expected_method_id=method_id)
    assert result.method_id == method_id and result.audio.n_samples == 1600
    assert result.audio.sample_rate == 16000 and np.isfinite(result.audio.samples).all()
    np.testing.assert_array_equal(audio.samples, before)
    json.dumps(spec.resolve_parameters(), allow_nan=False)


@pytest.mark.parametrize("spec, value, expected", [
    (ParameterSpec("a", "A", "int", 1, 0, 10), 3, 3),
    (ParameterSpec("a", "A", "float", 0.2, 0, 1), 1, 1.0),
    (ParameterSpec("a", "A", "bool", False), True, True),
    (ParameterSpec("a", "A", "enum", "soft", choices=("soft", "hard")), "hard", "hard"),
    (ParameterSpec("a", "A", "path", ""), Path("model.pt"), "model.pt"),
])
def test_parameter_schema(spec, value, expected):
    assert spec.validate(value) == expected


@pytest.mark.parametrize("parameters", [{"alpha": -1}, {"alpha": True}, {"beta": np.nan},
                                        {"missing": 2}, {"min_valid_frames": 1.5}])
def test_invalid_parameters_are_rejected_outside_gui(parameters):
    with pytest.raises((ValueError, TypeError)):
        builtin_methods()["spectral_subtraction"].build(parameters)


class Identity:
    def enhance(self, audio, *, noise_reference=None):
        assert not audio.samples.flags.writeable
        return EnhancementResult(audio, "identity")


def test_identity_output_gets_its_own_storage():
    audio = AudioBuffer(np.ones(10, dtype=np.float32), 16000)
    result = enhance_audio(Identity(), audio, expected_method_id="identity")
    assert not np.shares_memory(result.audio.samples, audio.samples)
    np.testing.assert_array_equal(result.audio.samples, audio.samples)


@pytest.mark.parametrize("failure", ["mutate", "unlock_mutate", "id", "length", "rate", "nan", "type"])
def test_service_protects_source_and_rejects_contract_failures(failure):
    audio = AudioBuffer(np.ones(10, dtype=np.float32), 16000)
    class BadMethod:
        def enhance(self, work, *, noise_reference=None):
            if failure in {"mutate", "unlock_mutate"}:
                if failure == "unlock_mutate":
                    work.samples.setflags(write=True)
                work.samples[0] = 0
            if failure == "type":
                return work
            output = AudioBuffer(np.ones(9 if failure == "length" else 10, dtype=np.float32),
                                 8000 if failure == "rate" else 16000)
            result = EnhancementResult(output, "wrong" if failure == "id" else "bad")
            if failure == "nan":
                result.audio.samples[0] = np.nan
            return result
    with pytest.raises((ValueError, TypeError)):
        enhance_audio(BadMethod(), audio, expected_method_id="bad")
    np.testing.assert_array_equal(audio.samples, np.ones(10, dtype=np.float32))


def test_profile_sample_rate_mismatch():
    with pytest.raises(ValueError, match="sample rates"):
        enhance_audio(Identity(), AudioBuffer(np.ones(10, dtype=np.float32), 16000),
                      expected_method_id="identity",
                      noise_reference=AudioBuffer(np.ones(10, dtype=np.float32), 8000))


def test_preview_preserves_display_peaks_and_mean_power_without_mutating_audio():
    values = np.zeros(4000, dtype=np.float32)
    values[125] = 2.5
    values[2633] = -1.5
    audio = AudioBuffer(values, 16000)
    before = values.copy()
    preview = prepare_preview(audio, max_points=20, max_frames=3)
    assert preview.waveform_values.size <= 20 and preview.magnitude_db.shape[1] <= 3
    assert preview.waveform_values.max() == 2.5 and preview.waveform_values.min() == -1.5
    assert preview.spectrum_group_size > 1
    transformed = stft(audio)
    power = np.abs(transformed.spectrum) ** 2
    group = preview.spectrum_group_size
    expected_power = np.column_stack([
        power[:, index:index + group].mean(axis=1) for index in range(0, power.shape[1], group)
    ])
    expected_db = np.maximum(10 * np.log10(np.maximum(expected_power, np.finfo(float).tiny)), -100)
    np.testing.assert_allclose(preview.magnitude_db, expected_db)
    np.testing.assert_array_equal(audio.samples, before)


def test_preview_silence_and_invalid_limits():
    audio = AudioBuffer(np.zeros(1, dtype=np.float32), 16000)
    preview = prepare_preview(audio)
    assert preview.waveform_values.size == 1
    assert np.all(preview.magnitude_db == -100)
    with pytest.raises(ValueError):
        prepare_preview(audio, max_points=1)


def test_loader_records_explicit_preprocessing(tmp_path):
    path = tmp_path / "stereo.wav"
    sf.write(path, np.column_stack((np.full(4800, 0.2), np.full(4800, 0.4))), 48000, subtype="FLOAT")
    before = path.read_bytes()
    document = load_for_studio(path)
    assert document.path == path.resolve()
    assert document.original_sample_rate == 48000 and document.original_channels == 2
    assert document.audio.sample_rate == 16000 and document.audio.n_samples == 1600
    np.testing.assert_allclose(document.audio.samples[100:-100], 0.3, atol=1e-4)
    assert path.read_bytes() == before


def test_method_metadata_rejects_duplicate_keys():
    parameter = ParameterSpec("a", "A", "bool", False)
    with pytest.raises(ValueError, match="Duplicate"):
        MethodSpec("test", "Test", lambda _: Identity(), (parameter, parameter))
