"""Qt playback of temporary FLOAT WAVs, with explicit asynchronous errors."""

from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaDevices, QMediaPlayer

from ..audio import save_wav
from ..core.contracts import AudioBuffer


class PlaybackController(QObject):
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        if not QMediaDevices.audioOutputs():
            raise RuntimeError("Không có thiết bị audio output khả dụng.")
        self.directory = tempfile.TemporaryDirectory(prefix="speech-studio-playback-", ignore_cleanup_errors=True)
        self.player = QMediaPlayer(self)
        self.output = QAudioOutput(self)
        self.output.setVolume(0.5)  # Cùng playback volume cho original/enhanced.
        self.player.setAudioOutput(self.output)
        self.player.errorOccurred.connect(self._error)
        self.player.playbackStateChanged.connect(self._state)
        self._label = ""

    def play(self, audio: AudioBuffer, label: str) -> None:
        self.stop()
        path = Path(self.directory.name) / f"{uuid4().hex}.wav"
        save_wav(path, audio)
        warning = " · peak >1, thiết bị phát có thể clip" if np.max(np.abs(audio.samples)) > 1 else ""
        self._label = label + warning
        self.status.emit(f"Đang mở âm thanh: {self._label}")
        # setSource là asynchronous: không coi việc set URL là đã phát thành công.
        self.player.setSource(QUrl.fromLocalFile(str(path)))
        self.player.play()

    def _state(self, state) -> None:
        if state == QMediaPlayer.PlaybackState.PlayingState:
            self.status.emit(f"Đang phát: {self._label}")
        elif state == QMediaPlayer.PlaybackState.StoppedState:
            self.status.emit("Đã dừng phát.")

    def _error(self, error, message: str) -> None:
        self.failed.emit(message or "Audio backend không thể phát file.")

    def stop(self) -> None:
        self.player.stop()
        self.player.setSource(QUrl())

    def close(self) -> None:
        self.stop()
        self.directory.cleanup()
