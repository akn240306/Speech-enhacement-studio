"""Evaluation GUI: synthetic pairs, không dùng audio hardware hoặc real test set."""

import os
import time

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import speech_enhancement.gui  # Native renderer trước Qt, cùng bootstrap production.
from PySide6.QtCore import QCoreApplication, QEvent, QObject, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog
from shiboken6 import isValid

from speech_enhancement.core.contracts import AudioBuffer, EnhancementResult
from speech_enhancement.gui.window import MainWindow
from speech_enhancement.registry import MethodSpec, ParameterSpec


def wait_until(predicate):
    deadline = time.monotonic() + 15
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(10)
    assert predicate(), "Evaluation GUI operation timed out."


class FakePlayback(QObject):
    status, failed = Signal(str), Signal(str)
    def __init__(self, parent=None):
        super().__init__(parent)
    def stop(self):
        pass
    def close(self):
        pass


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    calls = []
    class Spy:
        def __init__(self, gain):
            self.gain = gain
        def enhance(self, audio, *, noise_reference=None):
            calls.append((audio.samples.copy(), noise_reference))
            return EnhancementResult(AudioBuffer((audio.samples * self.gain).astype(np.float32),
                                                  audio.sample_rate), "identity")
    spec = MethodSpec("identity", "Identity test", lambda values: Spy(values["gain"]),
                      (ParameterSpec("gain", "Gain", "float", 1., 0., 2.),),
                      supports_noise_reference=False)
    instance = MainWindow(catalog={"identity": spec}, playback_factory=FakePlayback)
    instance.test_calls = calls
    instance.show()
    yield instance
    if isValid(instance):
        wait_until(lambda: not instance.is_busy)
        instance.close()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.fixture
def pair(tmp_path):
    clean = np.tile(np.array([1, -1, 1, -1], np.float32) * .1, 800)
    noise = np.tile(np.array([.5, .5, -.5, -.5], np.float32) * .1, 800)
    for name, values in (("clean", clean), ("noisy", clean + noise)):
        sf.write(tmp_path / f"{name}.wav", values, 16000, subtype="FLOAT")
    return tmp_path / "noisy.wav", tmp_path / "clean.wav"


def load(window, path):
    window.load_input(path)
    wait_until(lambda: not window.is_busy)


def enhance(window):
    window.start_enhancement()
    wait_until(lambda: not window.is_busy)
    assert window.result is not None, window.status_label.text()


def test_no_reference_still_denoises_and_reports_time(window, pair):
    assert not window.reference_button.isEnabled()
    load(window, pair[0])
    enhance(window)
    assert window.elapsed_seconds >= 0 and window.reference_metrics is None
    assert "Enhance-only" in window.metrics_info.text() and "cần clean" in window.metrics_info.text()
    assert len(window.test_calls) == 1


def test_reference_before_or_after_inference_never_enters_denoiser(window, pair):
    load(window, pair[0])
    window.load_clean(pair[1])
    wait_until(lambda: not window.is_busy)
    assert window.reference_metrics["input_snr_db"].value == pytest.approx(6.020599913, abs=1e-5)
    assert window.reference_metrics["output_snr_db"].status == "not_computed"
    enhance(window)
    assert window.reference_metrics["snr_improvement_db"].value == pytest.approx(0, abs=1e-12)
    original_result, elapsed = window.result, window.elapsed_seconds
    window.clear_reference()
    assert window.result is original_result and window.elapsed_seconds == elapsed
    assert window.reference_metrics is None
    window.load_clean(pair[1])
    wait_until(lambda: not window.is_busy)
    assert window.result is original_result and len(window.test_calls) == 1
    assert window.reference_metrics["snr_improvement_db"].value == pytest.approx(0)
    np.testing.assert_array_equal(window.test_calls[0][0], window.loaded.audio.samples)
    assert window.test_calls[0][1] is None


@pytest.mark.parametrize("fault", ["duration_after_resampling", "length", "nan"])
def test_bad_reference_clears_old_metrics_but_preserves_enhancement(window, pair, tmp_path, fault):
    load(window, pair[0])
    enhance(window)
    window.load_clean(pair[1])
    wait_until(lambda: not window.is_busy)
    result, elapsed = window.result, window.elapsed_seconds
    values = np.ones(3199 if fault == "length" else 3200, np.float32)
    if fault == "nan":
        values[0] = np.nan
    bad = tmp_path / f"bad-{fault}.wav"
    sf.write(bad, values, 8000 if fault == "duration_after_resampling" else 16000, subtype="FLOAT")
    window.load_clean(bad)
    wait_until(lambda: not window.is_busy)
    assert window.clean is None and window.reference_metrics is None
    assert window.result is result and window.elapsed_seconds == elapsed
    assert "Không thể" in window.status_label.text()
    if fault != "nan":
        assert "Clean sau chuẩn bị" in window.status_label.text()
        assert "Chênh lệch" in window.status_label.text()


@pytest.mark.parametrize("rate,channels", [(44100, 1), (48000, 2)])
def test_gui_accepts_paired_non16k_recordings_and_discloses_preprocessing(window, tmp_path, rate, channels):
    time_axis = np.arange(rate // 5) / rate
    clean = (.1 * np.sin(2 * np.pi * 400 * time_axis)).astype(np.float32)
    noisy = clean + np.random.default_rng(7).normal(0, .015, len(clean)).astype(np.float32)
    paths = {}
    for name, values in (("noisy", noisy), ("clean", clean)):
        path = tmp_path / f"{name}-{rate}.wav"
        sf.write(path, values if channels == 1 else np.column_stack((values, values)), rate, subtype="FLOAT")
        paths[name] = path
    before = {name: path.read_bytes() for name, path in paths.items()}
    load(window, paths["noisy"])
    enhance(window)
    result = window.result
    window.load_clean(paths["clean"])
    wait_until(lambda: not window.is_busy)
    assert window.clean is not None, window.status_label.text()
    assert window.result is result and len(window.test_calls) == 1  # Nạp clean không rerun inference.
    assert window.clean.original_sample_rate == rate and window.clean.original_channels == channels
    assert window.clean.audio.n_samples == window.loaded.audio.n_samples == 3200
    assert window.reference_metrics["input_snr_db"].status == "finite"
    assert window.reference_metrics["snr_improvement_db"].value == pytest.approx(0)
    assert f"{rate:,} Hz" in window.reference_info.text()
    assert "16,000 Hz" in window.reference_info.text() and "Sau chuẩn bị" in window.reference_info.text()
    assert "mono/resample" in window.reference_help.text()
    assert window.reference_info.toolTip() == str(paths["clean"].resolve())
    assert before == {name: path.read_bytes() for name, path in paths.items()}
    window.clear_reference()
    assert window.reference_info.toolTip() == ""


def test_config_and_new_input_invalidate_measurements(window, pair):
    load(window, pair[0])
    window.load_clean(pair[1])
    wait_until(lambda: not window.is_busy)
    enhance(window)
    window.parameters.editors["gain"].setValue(.5)
    assert window.clean is not None and window.result is None
    assert window.elapsed_seconds is None and window.reference_metrics is None
    enhance(window)
    load(window, pair[0])
    assert window.clean is None and window.result is None and window.elapsed_seconds is None


def test_zero_reference_has_undefined_status_and_browser_cancel_is_safe(window, pair, tmp_path, monkeypatch):
    load(window, pair[0])
    enhance(window)
    zeros = tmp_path / "zeros.wav"
    sf.write(zeros, np.zeros(3200, np.float32), 16000, subtype="FLOAT")
    window.load_clean(zeros)
    wait_until(lambda: not window.is_busy)
    assert window.reference_metrics["output_snr_db"].status == "undefined_reference"
    assert "clean zero-energy" in window.metrics_info.text()
    reference = window.clean
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: ("", ""))
    window._browse_reference()
    assert window.clean is reference
