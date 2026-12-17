"""Exercise GUI with synthetic WAVs and save screenshots; no quality benchmark.

Default offscreen; --native opens a real desktop window. --playback additionally
checks actual backend state/position (not subjective human listening).
"""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import tempfile
import time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New directory only.")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--playback", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "speech-enhancement-m4-mpl"))
    if args.native:
        os.environ.pop("QT_QPA_PLATFORM", None)
    else:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    if args.output_dir is None:
        parent = Path("artifacts/m4")
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="native-" if args.native else "offscreen-", dir=parent))
    else:
        output = args.output_dir
        output.mkdir(parents=True, exist_ok=False)

    import numpy as np
    import soundfile as sf
    import speech_enhancement.gui
    from PySide6.QtCore import QTimer, qVersion
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication
    from shiboken6 import isValid
    from speech_enhancement.gui.window import MainWindow

    time_axis = np.arange(32000) / 16000
    first, second = (np.random.default_rng(seed) for seed in np.random.SeedSequence(0).spawn(2))
    tone = 0.15 * ((time_axis >= 0.5) & (time_axis < 1.5)) * np.sin(2 * np.pi * 500 * time_axis)
    source = output / "synthetic_noisy.wav"
    profile = output / "independent_observed_noise.wav"
    sf.write(source, tone + 0.02 * first.standard_normal(32000), 16000, subtype="FLOAT")
    sf.write(profile, 0.02 * second.standard_normal(16000), 16000, subtype="FLOAT")
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (source, profile)}
    app = QApplication([])
    app.setFont(QFont("DejaVu Sans", 10))
    window = MainWindow()
    window.show()
    report = {
        "kind": "GUI_workflow_smoke_synthetic_not_speech_benchmark", "seed": 0,
        "qt_version": qVersion(), "platform": app.platformName(),
        "versions": {name: metadata.version(name) for name in
                     ["PySide6-Essentials", "PySide6-Addons", "matplotlib"]},
        "cases": [], "playback": {"tested": False, "subjective_listening": False},
        "evaluation_framework": "available_shared_metrics",
    }
    state = {"stage": "input", "exit_code": 0, "play_seen": False}
    timer = QTimer()
    timer.setInterval(30)
    deadline = time.monotonic() + 45

    def screenshot(name):
        if not window.grab().save(str(output / name)):
            raise OSError(f"Could not save {name}.")

    def finish():
        for path in (source, profile):
            assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name]
        report["source_files_unchanged"] = True
        for label in ("spectral_subtraction", "wiener"):
            info = sf.info(output / f"{label}.wav")
            assert (info.samplerate, info.frames, info.subtype) == (16000, 32000, "FLOAT")
        with (output / "metadata.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        state["stage"] = "done"
        timer.stop()
        window.close()

    def advance():
        try:
            if time.monotonic() > deadline:
                raise TimeoutError("GUI smoke timed out.")
            if not isValid(window) or window.is_busy:
                return
            stage = state["stage"]
            if stage == "input":
                if window.loaded is None:
                    raise RuntimeError(window.status_label.text())
                window.start_enhancement()
                state["stage"] = "subtraction"
            elif stage == "subtraction":
                if window.result is None:
                    raise RuntimeError(window.status_label.text())
                report["cases"].append({"method_id": window.result.method_id,
                                         "diagnostics": window.result.diagnostics})
                screenshot("subtraction_waveform.png")
                window.plots.tabs.setCurrentIndex(1)
                state["stage"] = "subtraction_spectrum"
            elif stage == "subtraction_spectrum":
                screenshot("subtraction_spectrogram.png")
                window.export_output(output / "spectral_subtraction.wav")
                state["stage"] = "subtraction_export"
            elif stage == "subtraction_export":
                if not (output / "spectral_subtraction.wav").exists():
                    raise RuntimeError(window.status_label.text())
                window.method_combo.setCurrentIndex(window.method_combo.findData("wiener"))
                window.noise_mode.setCurrentIndex(1)
                window.load_noise(profile)
                state["stage"] = "profile"
            elif stage == "profile":
                if window.noise is None:
                    raise RuntimeError(window.status_label.text())
                window.start_enhancement()
                state["stage"] = "wiener"
            elif stage == "wiener":
                if window.result is None:
                    raise RuntimeError(window.status_label.text())
                report["cases"].append({"method_id": window.result.method_id,
                                         "diagnostics": window.result.diagnostics})
                screenshot("wiener_spectrogram.png")
                window.plots.tabs.setCurrentIndex(0)
                state["stage"] = "wiener_waveform"
            elif stage == "wiener_waveform":
                screenshot("wiener_waveform.png")
                window.export_output(output / "wiener.wav")
                state["stage"] = "wiener_export"
            elif stage == "wiener_export":
                if not (output / "wiener.wav").exists():
                    raise RuntimeError(window.status_label.text())
                if args.playback:
                    window._play(True)
                    if window._playback is None:
                        raise RuntimeError(window.audio_status.text())
                    window._playback.output.setVolume(0.1)
                    state["stage"] = "playback"
                else:
                    finish()
            elif stage == "playback":
                from PySide6.QtMultimedia import QMediaPlayer
                player = window._playback.player
                if player.error() != QMediaPlayer.Error.NoError:
                    raise RuntimeError(player.errorString())
                state["play_seen"] |= player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
                if state["play_seen"] and player.position() >= 100:
                    report["playback"] = {"tested": True, "playing_state_observed": True,
                                           "position_ms": player.position(), "subjective_listening": False}
                    window._stop_audio()
                    finish()
        except Exception as error:
            state["exit_code"] = 1
            timer.stop()
            report["error"] = f"{type(error).__name__}: {error}"
            window.close()

    timer.timeout.connect(advance)
    QTimer.singleShot(0, lambda: window.load_input(source))
    timer.start()
    app.exec()
    print(json.dumps({"output_dir": str(output.resolve()), "stage": state["stage"],
                      "platform": report["platform"], "playback": report["playback"],
                      "error": report.get("error")}, indent=2))
    return state["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
