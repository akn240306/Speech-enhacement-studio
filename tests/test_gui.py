"""Optional offscreen GUI checks without pytest-qt or access to audio hardware."""

import os
import threading
import time

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import speech_enhancement.gui  # Preload renderer before QtWidgets; see GUI bootstrap.
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QTimer, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid

from speech_enhancement.core.contracts import EnhancementResult
from speech_enhancement.gui.window import MainWindow
from speech_enhancement.registry import MethodSpec, ParameterSpec


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait_until(predicate, seconds=10):
    deadline = time.monotonic() + seconds
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(10)
    assert predicate(), "GUI operation did not complete before timeout."


class FakePlayback(QObject):
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.calls = []

    def play(self, audio, label):
        self.calls.append(label)
        self.status.emit(label)

    def stop(self):
        pass

    def close(self):
        pass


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
    path = tmp_path / "input recording.wav"
    time_axis = np.arange(3200) / 16000
    samples = 0.2 * np.sin(2 * np.pi * 500 * time_axis) + 0.03 * np.random.default_rng(0).standard_normal(3200)
    sf.write(path, samples, 16000, subtype="FLOAT")
    return path


@pytest.mark.parametrize("method_id", ["spectral_subtraction", "wiener"])
@pytest.mark.parametrize("manual", [False, True])
def test_load_process_play_export_and_refuse_overwrite(window, wav, tmp_path, method_id, manual):
    before = wav.read_bytes()
    assert not window.run_button.isEnabled() and not window.export_button.isEnabled()
    window.load_input(wav)
    wait_until(lambda: not window.is_busy)
    assert window.loaded.audio.n_samples == 3200
    window.method_combo.setCurrentIndex(window.method_combo.findData(method_id))
    if manual:
        profile = tmp_path / "observed profile.wav"
        sf.write(profile, 0.03 * np.random.default_rng(1).standard_normal(1600), 16000, subtype="FLOAT")
        window.noise_mode.setCurrentIndex(1)
        assert not window.run_button.isEnabled()
        window.load_noise(profile)
        wait_until(lambda: not window.is_busy)
    window.play_original.click()
    assert window._playback.calls == ["original"]
    window.start_enhancement()
    assert window.is_busy and not window.method_combo.isEnabled()
    wait_until(lambda: not window.is_busy)
    assert window.result is not None, window.status_label.text()
    assert window.result.method_id == method_id
    assert window.result.diagnostics["noise_estimation"]["mode"] == ("manual" if manual else "automatic")
    window.play_enhanced.click()
    assert window._playback.calls[-1] == "enhanced"
    output = tmp_path / "enhanced.wav"
    window.export_output(output)
    wait_until(lambda: not window.is_busy)
    values, rate = sf.read(output, dtype="float32")
    assert rate == 16000 and values.shape == (3200,)
    np.testing.assert_array_equal(values, window.result.audio.samples)
    exported = output.read_bytes()
    window.export_output(output)
    wait_until(lambda: not window.is_busy)
    assert "FileExistsError" in window.status_label.text()
    assert output.read_bytes() == exported and wav.read_bytes() == before


def test_changes_invalidate_output_and_new_recording_clears_profile(window, wav, tmp_path):
    window.load_input(wav)
    wait_until(lambda: not window.is_busy)
    window.start_enhancement()
    wait_until(lambda: not window.is_busy)
    assert window.result is not None
    window.parameters.editors["alpha"].setValue(2.0)
    assert window.result is None and not window.export_button.isEnabled()
    window.noise_mode.setCurrentIndex(1)
    window.load_noise(wav)
    wait_until(lambda: not window.is_busy)
    assert window.noise is not None
    second = tmp_path / "new.wav"
    sf.write(second, np.zeros(1600), 16000, subtype="FLOAT")
    window.load_input(second)
    wait_until(lambda: not window.is_busy)
    assert window.noise is None and window.noise_mode.currentData() == "automatic"
    assert window.result is None


def test_errors_restore_controls_and_gui_remains_usable(window, wav, tmp_path):
    window.load_input(wav)
    wait_until(lambda: not window.is_busy)
    window.load_input(tmp_path / "missing.wav")
    wait_until(lambda: not window.is_busy)
    assert window.loaded.path == wav.resolve() and "Không thể" in window.status_label.text()
    short = tmp_path / "short.wav"
    sf.write(short, np.ones(64) * 0.1, 16000, subtype="FLOAT")
    window.load_input(short)
    wait_until(lambda: not window.is_busy)
    window.start_enhancement()
    wait_until(lambda: not window.is_busy)
    assert window.result is None and "manual noise reference" in window.status_label.text()
    assert window.input_button.isEnabled()


def test_worker_keeps_event_loop_alive_and_close_waits_for_completion(app, wav):
    gate, started = threading.Event(), threading.Event()
    thread_ids = []
    class SlowMethod:
        def enhance(self, audio, *, noise_reference=None):
            thread_ids.append(threading.get_ident())
            started.set()
            assert gate.wait(timeout=5)
            return EnhancementResult(audio, "slow")
    window = MainWindow(catalog={"slow": MethodSpec("slow", "Slow", lambda _: SlowMethod(),
                                                    supports_noise_reference=False)},
                        playback_factory=FakePlayback)
    window.show()
    try:
        window.load_input(wav)
        wait_until(lambda: not window.is_busy)
        ticks = []
        timer = QTimer()
        timer.setInterval(10)
        timer.timeout.connect(lambda: ticks.append(1))
        timer.start()
        window.start_enhancement()
        wait_until(started.is_set)
        wait_until(lambda: len(ticks) >= 3)
        assert window.is_busy and thread_ids[0] != threading.get_ident()
        window.close()
        assert window.isVisible() and window._close_pending
        gate.set()
        wait_until(lambda: not isValid(window) or not window.isVisible())
        timer.stop()
    finally:
        gate.set()
        if isValid(window):
            wait_until(lambda: not window.is_busy)
            window.close()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_non_stft_mock_and_all_parameter_kinds_work_without_gui_algorithm_branch(app, wav):
    captured = []
    class NonSTFTMock:
        def enhance(self, audio, *, noise_reference=None):
            assert noise_reference is None
            return EnhancementResult(audio, "future_method")
    def factory(parameters):
        captured.append(dict(parameters))
        return NonSTFTMock()
    spec = MethodSpec("future_method", "Non-STFT mock", factory, (
        ParameterSpec("count", "Count", "int", 2, 1, 5),
        ParameterSpec("strength", "Strength", "float", 0.5, 0, 1),
        ParameterSpec("enabled", "Enabled", "bool", True),
        ParameterSpec("mode", "Mode", "enum", "soft", choices=("soft", "hard")),
        ParameterSpec("checkpoint", "Path", "path", ""),
    ), supports_noise_reference=False)
    window = MainWindow(catalog={spec.id: spec}, playback_factory=FakePlayback)
    window.show()
    try:
        window.load_input(wav)
        wait_until(lambda: not window.is_busy)
        assert not window.noise_mode.isEnabled()
        window.parameters.editors["enabled"].setChecked(False)
        window.parameters.editors["mode"].setCurrentText("hard")
        window.parameters.editors["checkpoint"].setText("example.pt")
        window.start_enhancement()
        wait_until(lambda: not window.is_busy)
        assert window.result.method_id == "future_method"
        assert captured == [{"count": 2, "strength": 0.5, "enabled": False,
                             "mode": "hard", "checkpoint": "example.pt"}]
        np.testing.assert_array_equal(window.result.audio.samples, window.loaded.audio.samples)
    finally:
        wait_until(lambda: not window.is_busy)
        window.close()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_playback_backend_error_is_reported_without_crashing(window, wav):
    def unavailable(parent):
        raise RuntimeError("No audio output")
    window._playback_factory = unavailable
    window.load_input(wav)
    wait_until(lambda: not window.is_busy)
    window.play_original.click()
    assert "No audio output" in window.audio_status.text()
    assert window.run_button.isEnabled()
