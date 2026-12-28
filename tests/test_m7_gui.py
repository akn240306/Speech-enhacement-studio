"""M7 GUI integration, with isolated fixture checkpoints and fake audio output."""

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import speech_enhancement.gui
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QTimer, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton
from shiboken6 import isValid

from speech_enhancement.core.contracts import EnhancementResult
from speech_enhancement.gui.parameters import ParameterForm
from speech_enhancement.gui.window import MainWindow
from speech_enhancement.registry import MethodSpec, ParameterSpec


def wait_until(predicate, seconds=20):
    deadline = time.monotonic() + seconds
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(10)
    assert predicate(), "M7 GUI operation timed out."


class FakePlayback(QObject):
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.calls = []

    def play(self, audio, label):
        self.calls.append(label)

    def stop(self):
        pass

    def close(self):
        pass


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    instance = MainWindow(playback_factory=FakePlayback)
    instance.show()
    app.processEvents()
    yield instance
    if isValid(instance):
        wait_until(lambda: not instance.is_busy)
        instance.close()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "noisy.wav"
    time_axis = np.arange(3200) / 16000
    samples = 0.15 * np.sin(2 * np.pi * 500 * time_axis) + 0.02 * np.random.default_rng(0).normal(size=3200)
    sf.write(path, samples, 16000, subtype="FLOAT")
    return path


@pytest.fixture
def checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from speech_enhancement.ml.checkpoint import save_checkpoint
    from speech_enhancement.ml.config import FeatureConfig, ModelConfig
    from speech_enhancement.ml.features import FeatureNormalizer
    from speech_enhancement.ml.model import TinyMaskMLP
    folder = tmp_path / "fixture-checkpoint"
    config, architecture = FeatureConfig(), ModelConfig((8,))
    stats = FeatureNormalizer(np.zeros(257, dtype=np.float32), np.ones(257, dtype=np.float32), ("training-fixture",), 1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        save_checkpoint(folder, TinyMaskMLP(config, architecture), config, architecture, stats,
                        provenance={"kind": "untrained_GUI_fixture_not_quality_experiment"})
    return folder


def select_neural(window):
    window.method_combo.setCurrentIndex(window.method_combo.findData("neural_spectral_masking"))


def test_neural_gui_loads_checkpoint_runs_plays_exports_and_remembers_choices(window, wav, checkpoint, tmp_path):
    from speech_enhancement.methods.neural import NeuralSpectralMaskDenoiser
    original = wav.read_bytes()
    window.load_input(wav)
    wait_until(lambda: not window.is_busy)
    window.noise_mode.setCurrentIndex(1)
    window.load_noise(wav)
    wait_until(lambda: not window.is_busy)
    select_neural(window)
    assert not window.noise_mode.isEnabled() and not window.profile_button.isEnabled()
    assert window.noise_mode.currentData() == "automatic"
    window.parameters.editors["checkpoint"].setText(str(checkpoint))
    # Disabled widget vẫn có thể bị set bằng code: capability guard phải giữ
    # noise reference=None, không chỉ dựa vào trạng thái visual của combobox.
    window.noise_mode.setCurrentIndex(1)
    window.start_enhancement()
    assert window.is_busy and not window.parameters.isEnabled()
    wait_until(lambda: not window.is_busy)
    assert window.result is not None, window.status_label.text()
    assert window.result.method_id == "neural_spectral_masking"
    expected = NeuralSpectralMaskDenoiser(checkpoint).enhance(window.loaded.audio)
    np.testing.assert_allclose(window.result.audio.samples, expected.audio.samples, atol=1e-6, rtol=0)
    window.play_enhanced.click()
    assert window._playback.calls == ["enhanced"]
    output = tmp_path / "neural.wav"
    window.export_output(output)
    wait_until(lambda: not window.is_busy)
    exported, rate = sf.read(output, dtype="float32")
    assert rate == 16000 and sf.info(output).subtype == "FLOAT"
    np.testing.assert_array_equal(exported, window.result.audio.samples)
    before_export = output.read_bytes()
    window.export_output(output)
    wait_until(lambda: not window.is_busy)
    assert "FileExistsError" in window.status_label.text() and output.read_bytes() == before_export
    window.parameters.editors["checkpoint"].setText(str(tmp_path / "another-model"))
    assert window.result is None and not window.export_button.isEnabled() and not window.play_enhanced.isEnabled()
    window.parameters.editors["checkpoint"].setText(str(checkpoint))
    window.method_combo.setCurrentIndex(window.method_combo.findData("spectral_subtraction"))
    window.parameters.editors["alpha"].setValue(2)
    select_neural(window)
    assert window.parameters.editors["checkpoint"].text() == str(checkpoint)
    window.method_combo.setCurrentIndex(window.method_combo.findData("spectral_subtraction"))
    assert window.parameters.editors["alpha"].value() == 2
    assert window.noise_mode.isEnabled()
    window.start_enhancement()
    wait_until(lambda: not window.is_busy)
    assert window.result.method_id == "spectral_subtraction" and wav.read_bytes() == original


@pytest.mark.parametrize("problem", ["empty", "missing", "incomplete", "schema", "hash"])
def test_bad_checkpoint_restores_controls_then_allows_recovery(window, wav, checkpoint, tmp_path, problem):
    window.load_input(wav)
    wait_until(lambda: not window.is_busy)
    select_neural(window)
    if problem == "empty":
        bad = ""
    elif problem == "missing":
        bad = str(tmp_path / "missing")
    else:
        import shutil
        bad = str(tmp_path / "bad")
        if problem == "incomplete":
            Path(bad).mkdir()
        else:
            shutil.copytree(checkpoint, bad)
            metadata = json.loads((Path(bad) / "metadata.json").read_text())
            metadata["schema" if problem == "schema" else "weights_sha256"] = "wrong"
            (Path(bad) / "metadata.json").write_text(json.dumps(metadata))
    window.parameters.editors["checkpoint"].setText(bad)
    window.start_enhancement()
    wait_until(lambda: not window.is_busy)
    assert window.result is None and "checkpoint" in window.status_label.text().lower()
    assert window.input_button.isEnabled() and window.run_button.isEnabled()
    window.parameters.editors["checkpoint"].setText(str(checkpoint))
    window.start_enhancement()
    wait_until(lambda: not window.is_busy)
    assert window.result is not None and window.export_button.isEnabled()


def test_missing_torch_disables_only_optional_method(window, wav, monkeypatch):
    import speech_enhancement.registry as registry
    original = registry.find_spec
    monkeypatch.setattr(registry, "find_spec", lambda name: None if name == "torch" else original(name))
    window.load_input(wav)
    wait_until(lambda: not window.is_busy)
    select_neural(window)
    assert "torch" in window.method_notice.text() and not window.run_button.isEnabled()
    window.start_enhancement()
    assert not window.is_busy and "torch" in window.status_label.text()
    window.method_combo.setCurrentIndex(window.method_combo.findData("wiener"))
    assert window.run_button.isEnabled()
    window.start_enhancement()
    wait_until(lambda: not window.is_busy)
    assert window.result.method_id == "wiener"


def test_directory_and_file_browsers_follow_metadata_and_cancel_keeps_path(app, monkeypatch):
    form = ParameterForm()
    spec = MethodSpec("paths", "Paths", lambda _: None, (
        ParameterSpec("folder", "Folder", "path", "", path_kind="directory"),
        ParameterSpec("file", "File", "path", ""),
    ))
    calls = []
    def directory(*args):
        calls.append("directory")
        return "/some/checkpoint"
    def file(*args):
        calls.append("file")
        return "/some/file.pt", ""
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", directory)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", file)
    try:
        form.set_method(spec)
        form.findChild(QPushButton, "browse_parameter_folder").click()
        form.findChild(QPushButton, "browse_parameter_file").click()
        assert calls == ["directory", "file"]
        assert form.values() == {"folder": "/some/checkpoint", "file": "/some/file.pt"}
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: "")
        form.findChild(QPushButton, "browse_parameter_folder").click()
        assert form.values()["folder"] == "/some/checkpoint"
    finally:
        form.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_factory_loading_runs_in_worker_and_close_waits(app, wav):
    gate, started = threading.Event(), threading.Event()
    factory_threads = []
    class Identity:
        def enhance(self, audio, *, noise_reference=None):
            return EnhancementResult(audio, "loader")
    def factory(parameters):
        factory_threads.append(threading.get_ident())
        started.set()
        assert gate.wait(5)
        return Identity()
    spec = MethodSpec("loader", "Loading fixture", factory, supports_noise_reference=False)
    window = MainWindow(catalog={spec.id: spec}, playback_factory=FakePlayback)
    window.show()
    timer = QTimer()
    ticks = []
    timer.timeout.connect(lambda: ticks.append(1))
    timer.setInterval(10)
    try:
        window.load_input(wav)
        wait_until(lambda: not window.is_busy)
        timer.start()
        window.start_enhancement()
        wait_until(started.is_set)
        wait_until(lambda: len(ticks) >= 3)
        assert len(factory_threads) == 1 and factory_threads[0] != threading.get_ident()
        window.close()
        assert window.isVisible() and window._close_pending
        gate.set()
        wait_until(lambda: not isValid(window) or not window.isVisible())
    finally:
        gate.set()
        timer.stop()
        if isValid(window):
            wait_until(lambda: not window.is_busy)
            window.close()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_m7_smoke_cli_all_methods_without_audio_hardware(tmp_path, checkpoint, wav):
    script = Path(__file__).resolve().parents[1] / "examples/m7_gui_smoke.py"
    output = tmp_path / "offscreen-smoke"
    before = {p.name: p.read_bytes() for p in checkpoint.iterdir()}
    run = subprocess.run([sys.executable, "-B", str(script), "--checkpoint", str(checkpoint),
                          "--input", str(wav), "--output-dir", str(output)],
                         capture_output=True, text=True, timeout=80)
    assert run.returncode == 0, run.stdout + run.stderr
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["input_and_checkpoint_unchanged"] and metadata["missing_checkpoint_recovery"]
    assert metadata["torch_imported_at_window_startup"] is False
    assert metadata["torch_imported_after_empty_checkpoint"] is False
    assert metadata["speech_quality_evaluated"] is False and metadata["playback"]["tested"] is False
    assert [row["method_id"] for row in metadata["cases"]] == ["spectral_subtraction", "wiener", "neural_spectral_masking"]
    for row in metadata["cases"]:
        method = row["method_id"]
        assert sf.info(output / f"{method}.wav").frames == 3200
        assert (output / f"{method}_waveform.png").stat().st_size > 0
        assert (output / f"{method}_spectrogram.png").stat().st_size > 0
    assert before == {p.name: p.read_bytes() for p in checkpoint.iterdir()}


def test_complex_gui_opt_in_checkpoint_isolation_and_processing(window, wav, checkpoint, tmp_path):
    torch = pytest.importorskip("torch")
    from speech_enhancement.methods.neural_complex import ComplexNeuralSpectralMaskDenoiser
    from speech_enhancement.ml.features import FeatureNormalizer
    from speech_enhancement.ml_complex.checkpoint import save_checkpoint
    from speech_enhancement.ml_complex.config import FEATURE_WIDTH, METHOD_ID
    from speech_enhancement.ml_complex.model import ComplexMaskMLP

    assert window.method_combo.currentData() == "spectral_subtraction"
    window.load_input(wav)
    wait_until(lambda: not window.is_busy)
    window.method_combo.setCurrentIndex(window.method_combo.findData(METHOD_ID))
    assert window.method_combo.currentData() == METHOD_ID
    assert not window.noise_mode.isEnabled()
    window.parameters.editors["checkpoint"].setText(str(checkpoint))
    window.start_enhancement()
    wait_until(lambda: not window.is_busy)
    assert window.result is None and "separate schema" in window.status_label.text()
    stats = FeatureNormalizer(np.zeros(FEATURE_WIDTH), np.ones(FEATURE_WIDTH), ("fixture",), 1)
    complex_path = tmp_path / "complex"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        save_checkpoint(complex_path, ComplexMaskMLP(), stats, provenance={"fixture": True})
    window.parameters.editors["checkpoint"].setText(str(complex_path))
    window.start_enhancement()
    wait_until(lambda: not window.is_busy)
    assert window.result is not None, window.status_label.text()
    assert window.result.method_id == METHOD_ID
    expected = ComplexNeuralSpectralMaskDenoiser(complex_path).enhance(window.loaded.audio)
    np.testing.assert_allclose(window.result.audio.samples, expected.audio.samples, atol=1e-7, rtol=0)
    output = tmp_path / "complex-output.wav"
    window.export_output(output)
    wait_until(lambda: not window.is_busy)
    exported, rate = sf.read(output, dtype="float32")
    assert rate == 16000
    np.testing.assert_array_equal(exported, window.result.audio.samples)


def test_dsp_ema_edit_invalidates_results_and_is_saved_per_method(window, wav, tmp_path):
    from speech_enhancement.registry import builtin_methods

    catalog = builtin_methods()
    key = "temporal_smoothing"
    window.load_input(wav)
    wait_until(lambda: not window.is_busy)
    assert not any(key in {p.key for p in catalog[method].parameters} for method in
                   ("neural_spectral_masking", "neural_complex_masking"))
    for method, coefficient in (("spectral_subtraction", .7), ("wiener", .3)):
        window.method_combo.setCurrentIndex(window.method_combo.findData(method))
        editor = window.parameters.editors[key]
        assert (editor.value(), editor.minimum(), editor.maximum(), editor.singleStep()) == (0, 0, .99, .01)
        assert editor.decimals() >= 2 and "musical noise" in editor.toolTip()
        window.start_enhancement()
        wait_until(lambda: not window.is_busy)
        assert window.result is not None, window.status_label.text()
        before = window.result.audio.samples.copy()
        editor.setValue(coefficient)
        assert window.result is None and not window.play_enhanced.isEnabled()
        assert not window.export_button.isEnabled()
        window.start_enhancement()
        wait_until(lambda: not window.is_busy)
        assert window.result is not None, window.status_label.text()
        assert not np.array_equal(window.result.audio.samples, before)
        assert window.result.diagnostics["configuration"][key] == coefficient
        expected = catalog[method].build({key: coefficient}).enhance(window.loaded.audio)
        np.testing.assert_array_equal(window.result.audio.samples, expected.audio.samples)

    window.play_enhanced.click()
    assert window._playback.calls[-1] == "enhanced"
    output = tmp_path / "wiener-ema.wav"
    window.export_output(output)
    wait_until(lambda: not window.is_busy)
    samples, rate = sf.read(output, dtype="float32")
    assert rate == 16000
    np.testing.assert_array_equal(samples, window.result.audio.samples)
    for method, coefficient in (("spectral_subtraction", .7), ("wiener", .3)):
        window.method_combo.setCurrentIndex(window.method_combo.findData(method))
        assert window.parameters.editors[key].value() == coefficient
