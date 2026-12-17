"""Offscreen GUI smoke: ba methods + paired validation + shared metrics/timing.

Không phát audio, không dùng final test data. Mỗi run tạo folder mới.
"""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

import speech_enhancement.gui
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QObject, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QScrollArea

from speech_enhancement.audio import save_wav
from speech_enhancement.evaluation.metrics import evaluate_enhancement
from speech_enhancement.evaluation.reporting import write_json_new
from speech_enhancement.gui.window import MainWindow


class NoAudio(QObject):
    status, failed = Signal(str), Signal(str)
    def __init__(self, parent=None):
        super().__init__(parent)
    def stop(self):
        pass
    def close(self):
        pass


def wait_until(predicate):
    if predicate():
        return
    # Dùng event loop thật như app, nhường GIL cho worker/lazy Torch imports.
    loop, timer = QEventLoop(), QTimer()
    deadline = time.monotonic() + 90
    def check():
        if predicate() or time.monotonic() >= deadline:
            loop.quit()
    timer.timeout.connect(check)
    timer.start(30)
    loop.exec()
    timer.stop()
    if not predicate():
        raise TimeoutError("GUI operation timed out")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    records = [json.loads(line) for line in (args.dataset_root / "mixtures.jsonl").read_text().splitlines()]
    row = next(row for row in records if row["split"] == "validation")
    parent = Path("artifacts/evaluation_gui")
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="smoke-", dir=parent))
    app = QApplication.instance() or QApplication([])
    app.setFont(QFont("DejaVu Sans", 10))
    window = MainWindow(playback_factory=NoAudio)
    window.show()
    results = {}
    try:
        window.load_input(args.dataset_root / row["noisy_path"])
        wait_until(lambda: not window.is_busy)
        window.load_clean(args.dataset_root / row["clean_path"])
        wait_until(lambda: not window.is_busy)
        if window.clean is None:
            raise AssertionError(window.status_label.text())
        for method in ("spectral_subtraction", "wiener", "neural_spectral_masking"):
            window.method_combo.setCurrentIndex(window.method_combo.findData(method))
            if method == "neural_spectral_masking":
                window.parameters.editors["checkpoint"].setText(str(args.checkpoint.resolve()))
            window.start_enhancement()
            wait_until(lambda: not window.is_busy)
            if window.result is None or window.reference_metrics is None:
                raise AssertionError(window.status_label.text())
            expected = evaluate_enhancement(window.clean.audio, window.loaded.audio, window.result.audio)
            if expected != window.reference_metrics or window.elapsed_seconds < 0:
                raise AssertionError("GUI metrics/timing mismatch")
            app.processEvents()
            scroll = window.findChild(QScrollArea)
            scroll.ensureWidgetVisible(window.reference_button)
            app.processEvents()
            screenshot = output / f"{method}.png"
            if not window.grab().save(str(screenshot)):
                raise RuntimeError("Could not save GUI screenshot")
            save_wav(output / f"{method}.wav", window.result.audio)
            results[method] = {"elapsed_seconds": window.elapsed_seconds,
                               "metrics": {key: asdict(value) for key, value in expected.items()},
                               "n_samples": window.result.audio.n_samples,
                               "screenshot": screenshot.name}
        before = window.result
        window.clear_reference()
        if window.reference_metrics is not None or window.result is not before:
            raise AssertionError("Clearing reference must preserve enhanced waveform")
        write_json_new(output / "verification.json", {
            "case_id": row["case_id"], "split": "validation", "methods": results,
            "same_shared_metric_functions": True, "no_audio_device_used": True,
            "subjective_listening_performed": False, "backend": os.environ["QT_QPA_PLATFORM"],
        })
        print(output.resolve())
    finally:
        if window.is_busy:
            # Deferred close để app giữ worker sống đến khi kết thúc tự nhiên.
            window.close()
            app.exec()
        else:
            window.close()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()


if __name__ == "__main__":
    main()
