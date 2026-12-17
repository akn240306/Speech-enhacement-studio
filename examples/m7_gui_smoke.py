"""M7 GUI smoke: ba methods, checkpoint thật, plots/export; không benchmark quality.

Default offscreen, không dùng audio hardware. --native mở cửa sổ desktop;
--native --playback kiểm tra backend PlayingState/position, không thay listening.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import tempfile
import time


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, help="Noisy WAV; otherwise synthetic tone bursts plus noise.")
    parser.add_argument("--output-dir", type=Path, help="New directory only.")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--playback", action="store_true")
    args = parser.parse_args()
    if args.playback and not args.native:
        parser.error("--playback requires --native; offscreen smoke does not access audio hardware.")
    checkpoint = args.checkpoint.resolve()
    if not all((checkpoint / name).is_file() for name in ("weights.pt", "metadata.json")):
        parser.error("Checkpoint folder must contain weights.pt and metadata.json.")
    checkpoint_hashes = {name: digest(checkpoint / name) for name in ("weights.pt", "metadata.json")}
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "speech-enhancement-m7-mpl"))
    if args.native:
        os.environ.pop("QT_QPA_PLATFORM", None)
    else:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    if args.output_dir is None:
        parent = Path("artifacts/m7")
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="native-" if args.native else "offscreen-", dir=parent))
    else:
        output = args.output_dir
        output.mkdir(parents=True, exist_ok=False)

    import numpy as np
    import soundfile as sf
    # Bootstrap renderer trước QtWidgets như GUI launcher; không import Torch ở đây.
    import speech_enhancement.gui
    from PySide6.QtCore import QTimer, qVersion
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication
    from shiboken6 import isValid
    from speech_enhancement.gui.window import MainWindow

    if args.input is None:
        source = output / "synthetic_noisy.wav"
        axis = np.arange(32000) / 16000
        tone = 0.15 * ((axis >= 0.5) & (axis < 1.5)) * np.sin(2 * np.pi * 500 * axis)
        sf.write(source, tone + 0.02 * np.random.default_rng(0).standard_normal(32000), 16000, subtype="FLOAT")
    else:
        source = args.input.resolve()
    source_hash = digest(source)
    app = QApplication([])
    app.setFont(QFont("DejaVu Sans", 10))
    window = MainWindow()
    window.show()
    methods = ("spectral_subtraction", "wiener", "neural_spectral_masking")
    report = {
        "kind": "GUI_integration_smoke_not_quality_or_timing_benchmark",
        "input_kind": "noisy_WAV_only" if args.input else "synthetic_tone_bursts_not_speech",
        "input_sha256": source_hash, "checkpoint_hashes": checkpoint_hashes,
        "platform": app.platformName(), "qt_version": qVersion(),
        "torch_imported_at_window_startup": "torch" in sys.modules,
        "versions": {name: metadata.version(name) for name in
                     ("PySide6-Essentials", "PySide6-Addons", "matplotlib", "torch")},
        "cases": [], "playback": {"tested": False, "subjective_listening": False},
        "evaluation_framework": "available_shared_metrics", "speech_quality_evaluated": False,
        "timer_ticks_while_busy": 0,
    }
    state = {"stage": "input", "index": 0, "exit_code": 0, "play_seen": False}
    timer = QTimer()
    timer.setInterval(30)
    deadline = time.monotonic() + 90

    def screenshot(name: str) -> None:
        if not window.grab().save(str(output / name)):
            raise OSError(f"Could not save {name}.")

    def begin_case() -> None:
        method_id = methods[state["index"]]
        window.method_combo.setCurrentIndex(window.method_combo.findData(method_id))
        if method_id == "neural_spectral_masking":
            if window.noise_mode.isEnabled() or window.profile_button.isEnabled():
                raise AssertionError("Unsupported noise profile controls are enabled.")
            # Kiểm tra lỗi chọn thiếu model rồi recovery bằng checkpoint thật.
            window.parameters.editors["checkpoint"].setText("")
            window.start_enhancement()
            state["stage"] = "missing_checkpoint"
        else:
            window.start_enhancement()
            state["stage"] = "processing"

    def finish() -> None:
        assert digest(source) == source_hash
        assert {name: digest(checkpoint / name) for name in checkpoint_hashes} == checkpoint_hashes
        report["input_and_checkpoint_unchanged"] = True
        state["stage"] = "done"
        timer.stop()
        window.close()

    def advance() -> None:
        try:
            if time.monotonic() >= deadline:
                raise TimeoutError("M7 GUI smoke timed out.")
            if not isValid(window):
                raise RuntimeError("Window closed before smoke completed.")
            if window.is_busy:
                report["timer_ticks_while_busy"] += 1
                return
            stage = state["stage"]
            method_id = methods[state["index"]]
            if stage == "input":
                if window.loaded is None:
                    raise RuntimeError(window.status_label.text())
                begin_case()
            elif stage == "missing_checkpoint":
                if window.result is not None or "checkpoint" not in window.status_label.text().lower():
                    raise AssertionError("Missing checkpoint was not reported.")
                report["missing_checkpoint_recovery"] = True
                report["torch_imported_after_empty_checkpoint"] = "torch" in sys.modules
                window.parameters.editors["checkpoint"].setText(str(checkpoint))
                window.start_enhancement()
                state["stage"] = "processing"
            elif stage == "processing":
                if window.result is None or window.result.method_id != method_id:
                    raise RuntimeError(window.status_label.text())
                report["cases"].append({"method_id": method_id,
                                         "parameters": window.parameters.values(),
                                         "diagnostics": window.result.diagnostics})
                window.plots.tabs.setCurrentIndex(0)
                state["stage"] = "waveform"
            elif stage == "waveform":
                screenshot(f"{method_id}_waveform.png")
                window.plots.tabs.setCurrentIndex(1)
                state["stage"] = "spectrogram"
            elif stage == "spectrogram":
                screenshot(f"{method_id}_spectrogram.png")
                window.export_output(output / f"{method_id}.wav")
                state["stage"] = "export"
            elif stage == "export":
                path = output / f"{method_id}.wav"
                info = sf.info(path)
                samples, rate = sf.read(path, dtype="float32")
                assert (rate, info.channels, info.frames, info.subtype) == (16000, 1, window.loaded.audio.n_samples, "FLOAT")
                assert np.isfinite(samples).all() and np.array_equal(samples, window.result.audio.samples)
                report["cases"][-1]["export"] = {"sha256": digest(path), "sample_rate": rate,
                                                   "n_samples": info.frames, "subtype": info.subtype}
                if state["index"] < len(methods) - 1:
                    state["index"] += 1
                    begin_case()
                elif args.playback:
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
            report["error"] = f"{type(error).__name__}: {error}"
            timer.stop()
            if isValid(window):
                window.close()  # Nếu worker còn chạy, deferred close/join của MainWindow xử lý.

    timer.timeout.connect(advance)
    QTimer.singleShot(0, lambda: window.load_input(source))
    timer.start()
    app.exec()
    if state["stage"] != "done":
        state["exit_code"] = 1
        report.setdefault("error", "Window closed before completion.")
    with (output / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({"output_dir": str(output.resolve()), "stage": state["stage"],
                      "platform": report["platform"], "playback": report["playback"],
                      "torch_at_startup": report["torch_imported_at_window_startup"],
                      "error": report.get("error")}, indent=2))
    return state["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
