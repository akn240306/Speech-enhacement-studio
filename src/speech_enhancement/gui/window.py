"""Desktop MVP: metadata-driven controls and one background job at a time."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, QThread, Qt, Slot
from PySide6.QtGui import QAction, QColor, QKeySequence, QPalette
from PySide6.QtWidgets import (
    QComboBox, QGroupBox, QHBoxLayout, QLabel, QMainWindow, QFileDialog,
    QProgressBar, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from ..audio import save_wav
from ..core.contracts import EnhancementResult
from ..evaluation.metrics import MetricValue, evaluate_enhancement, snr_db
from ..processing.preview import AudioPreview, prepare_preview
from ..processing.service import (
    LoadedAudio, enhance_audio_with_timing, load_for_studio, load_reference_for_studio,
)
from ..registry import MethodSpec, builtin_methods
from .parameters import ParameterForm
from .playback import PlaybackController
from .plots import PlotPanel
from .worker import WorkerThread


def _plain_label(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


class MainWindow(QMainWindow):
    def __init__(self, *, catalog: Mapping[str, MethodSpec] | None = None,
                 playback_factory: Callable = PlaybackController) -> None:
        super().__init__()
        # Đóng window phải giải phóng native widgets/canvases khi Qt còn sống,
        # thay vì để Python GC dọn các reference cycles sau QApplication teardown.
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        # Palette tường minh: tránh text trắng của OS dark theme trên buttons
        # trắng do stylesheet. Chỉ đổi palette của app window và children.
        palette = QPalette()
        colors = {
            QPalette.ColorRole.Window: "#f5f7fb", QPalette.ColorRole.WindowText: "#20364d",
            QPalette.ColorRole.Base: "#ffffff", QPalette.ColorRole.AlternateBase: "#edf2f8",
            QPalette.ColorRole.Text: "#20364d", QPalette.ColorRole.Button: "#ffffff",
            QPalette.ColorRole.ButtonText: "#20364d", QPalette.ColorRole.Highlight: "#176bcd",
            QPalette.ColorRole.HighlightedText: "#ffffff", QPalette.ColorRole.PlaceholderText: "#77889b",
        }
        for role, color in colors.items():
            palette.setColor(role, QColor(color))
        for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
            palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#909ba8"))
        self.setPalette(palette)
        self.catalog = dict(builtin_methods() if catalog is None else catalog)
        if not self.catalog or any(key != spec.id for key, spec in self.catalog.items()):
            raise ValueError("Catalog must be nonempty with matching method IDs.")
        self.loaded: LoadedAudio | None = None
        self.noise: LoadedAudio | None = None
        self.clean: LoadedAudio | None = None
        self.result: EnhancementResult | None = None
        self.elapsed_seconds: float | None = None
        self.reference_metrics: dict[str, MetricValue] | None = None
        self._original_preview: AudioPreview | None = None
        self._enhanced_preview: AudioPreview | None = None
        self._thread: QThread | None = None
        self._job_kind = ""
        self._close_pending = False
        self._playback_factory = playback_factory
        self._playback = None
        self.setWindowTitle("Speech Enhancement Studio")
        self.resize(1380, 860)
        self.setMinimumSize(1000, 650)
        self._build_ui()
        self._method_changed()

    @property
    def is_busy(self) -> bool:
        return self._thread is not None

    @property
    def selected_method(self) -> MethodSpec:
        return self.catalog[self.method_combo.currentData()]

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        title = _plain_label("Speech Enhancement Studio")
        title.setObjectName("heading")
        outer.addWidget(title)
        outer.addWidget(_plain_label("Classical DSP + Neural Masking · WAV offline · 16 kHz mono"))
        body = QHBoxLayout()
        outer.addLayout(body, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(400)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(scroll, 1)
        body.addWidget(left)
        sidebar = QWidget()
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(0, 0, 10, 0)
        scroll.setWidget(sidebar)
        self.plots = PlotPanel()
        body.addWidget(self.plots, 1)

        files = QGroupBox("1 · Audio đầu vào")
        file_layout = QVBoxLayout(files)
        self.input_button = QPushButton("Mở WAV…")
        self.input_button.clicked.connect(self._browse_input)
        file_layout.addWidget(self.input_button)
        self.input_info = _plain_label("Chưa mở audio.")
        file_layout.addWidget(self.input_info)
        side.addWidget(files)

        method_box = QGroupBox("2 · Phương pháp")
        method_layout = QVBoxLayout(method_box)
        self.method_combo = QComboBox()
        for spec in self.catalog.values():
            self.method_combo.addItem(spec.label, spec.id)
        self.method_combo.currentIndexChanged.connect(self._method_changed)
        method_layout.addWidget(self.method_combo)
        self.method_notice = _plain_label()
        method_layout.addWidget(self.method_notice)
        self.parameters = ParameterForm()
        self.parameters.changed.connect(self._configuration_changed)
        method_layout.addWidget(self.parameters)
        side.addWidget(method_box)

        noise_box = QGroupBox("3 · Noise estimation")
        noise_layout = QVBoxLayout(noise_box)
        self.noise_mode = QComboBox()
        self.noise_mode.addItem("Tự động", "automatic")
        self.noise_mode.addItem("Manual · noise-only WAV", "manual")
        self.noise_mode.currentIndexChanged.connect(self._configuration_changed)
        noise_layout.addWidget(self.noise_mode)
        self.profile_button = QPushButton("Chọn noise profile…")
        self.profile_button.clicked.connect(self._browse_profile)
        noise_layout.addWidget(self.profile_button)
        self.profile_info = _plain_label("Chưa chọn noise profile.")
        noise_layout.addWidget(self.profile_info)
        self.noise_help = _plain_label(
            "Tự động phù hợp khi có khoảng ít giọng nói. Manual cần đoạn chỉ có nhiễu, "
            "cùng điều kiện ghi và thang amplitude."
        )
        noise_layout.addWidget(self.noise_help)
        self.noise_unused = _plain_label("Phương pháp này không dùng noise estimation hoặc manual noise profile.")
        noise_layout.addWidget(self.noise_unused)
        side.addWidget(noise_box)

        evaluation_box = QGroupBox("4 · Evaluation (tùy chọn)")
        evaluation_layout = QVBoxLayout(evaluation_box)
        self.reference_button = QPushButton("Chọn clean reference…")
        self.reference_button.clicked.connect(self._browse_reference)
        self.clear_reference_button = QPushButton("Bỏ clean reference")
        self.clear_reference_button.clicked.connect(self.clear_reference)
        evaluation_layout.addWidget(self.reference_button)
        evaluation_layout.addWidget(self.clear_reference_button)
        self.reference_info = _plain_label("Chưa có clean reference.")
        evaluation_layout.addWidget(self.reference_info)
        self.reference_help = _plain_label(
            "Clean được chuyển mono/resample theo input trước khi tính SNR. "
            "Chọn đúng recording/alignment; không tự cắt, chèn mẫu, dịch thời gian "
            "hoặc chuẩn hóa biên độ. Clean không đi vào denoiser."
        )
        evaluation_layout.addWidget(self.reference_help)
        side.addWidget(evaluation_box)
        side.addStretch(1)

        self.run_button = QPushButton("Khử nhiễu")
        self.run_button.setObjectName("runButton")
        self.run_button.clicked.connect(self.start_enhancement)
        left_layout.addWidget(self.run_button)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        left_layout.addWidget(self.progress)
        self.status_label = _plain_label("Mở WAV để bắt đầu.")
        left_layout.addWidget(self.status_label)
        self.result_info = _plain_label("Chưa có kết quả.")
        left_layout.addWidget(self.result_info)
        self.metrics_info = _plain_label()
        left_layout.addWidget(self.metrics_info)
        self._refresh_metrics()
        self.export_button = QPushButton("Xuất enhanced WAV…")
        self.export_button.clicked.connect(self._browse_export)
        left_layout.addWidget(self.export_button)

        playback = QHBoxLayout()
        self.play_original = QPushButton("Nghe original")
        self.play_original.clicked.connect(lambda: self._play(False))
        self.play_enhanced = QPushButton("Nghe enhanced")
        self.play_enhanced.clicked.connect(lambda: self._play(True))
        self.stop_button = QPushButton("Dừng phát")
        self.stop_button.clicked.connect(self._stop_audio)
        for button in (self.play_original, self.play_enhanced, self.stop_button):
            playback.addWidget(button)
        self.audio_status = _plain_label("")
        playback.addWidget(self.audio_status, 1)
        outer.addLayout(playback)
        for shortcut, callback in ((QKeySequence.StandardKey.Open, self._browse_input),
                                   (QKeySequence.StandardKey.Save, self._browse_export)):
            action = QAction(self)
            action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(callback)
            self.addAction(action)
        self.setStyleSheet("""
            QMainWindow, QWidget { font-size: 13px; color: #20364d; background-color: #f5f7fb; }
            QMainWindow { background: #f5f7fb; }
            QLabel#heading { font-size: 25px; font-weight: 650; color: #16375b; }
            QGroupBox { border: 1px solid #d6dfe9; border-radius: 7px;
                        margin-top: 12px; padding: 12px 9px 9px; background: white; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; color: #23415f; }
            QPushButton { padding: 7px 10px; border: 1px solid #bdcad8;
                          border-radius: 5px; background: #ffffff; color: #20364d; }
            QPushButton:hover { background: #e9f1fc; }
            QPushButton:disabled { color: #909ba8; background: #eef1f5; }
            QPushButton#runButton:enabled { background: #176bcd; color: white; font-weight: bold; }
            QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
                min-height: 26px; background: white; color: #20364d;
                border: 1px solid #c8d3df; border-radius: 3px; }
            QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {
                color: #909ba8; background: #eef1f5; }
            QLabel { background: transparent; }
            QTabBar::tab { background: #e8eef7; color: #20364d; padding: 7px 13px; }
            QTabBar::tab:selected { background: white; color: #176bcd; }
            QTabWidget::pane { border: 1px solid #d6dfe9; background: white; }
        """)

    def _status(self, message: str, *, error: bool = False) -> None:
        self.status_label.setText(message)
        self.status_label.setStyleSheet("color: #b42318;" if error else "color: #23415f;")

    def _refresh_controls(self) -> None:
        idle = not self.is_busy
        supports_profile = self.selected_method.supports_noise_reference
        manual = supports_profile and self.noise_mode.currentData() == "manual"
        reason = self.selected_method.unavailable_reason()
        self.method_notice.setText(reason or self.selected_method.description)
        self.method_notice.setVisible(bool(reason or self.selected_method.description))
        self.method_notice.setStyleSheet("color: #b42318;" if reason else "color: #23415f;")
        self.input_button.setEnabled(idle)
        self.reference_button.setEnabled(idle and self.loaded is not None)
        self.clear_reference_button.setEnabled(idle and self.clean is not None)
        self.method_combo.setEnabled(idle)
        self.parameters.setEnabled(idle)
        self.noise_mode.setEnabled(idle and supports_profile)
        self.profile_button.setEnabled(idle and manual and supports_profile and self.loaded is not None)
        self.run_button.setEnabled(idle and reason is None and self.loaded is not None
                                   and (not manual or self.noise is not None))
        self.export_button.setEnabled(idle and self.result is not None)
        self.play_original.setEnabled(idle and self.loaded is not None)
        self.play_enhanced.setEnabled(idle and self.result is not None)
        self.stop_button.setEnabled(self._playback is not None)
        self.progress.setVisible(not idle)

    def _invalidate_result(self) -> None:
        self._stop_audio()
        self.result = None
        self.elapsed_seconds = None
        self.reference_metrics = None
        self._refresh_metrics()
        self._enhanced_preview = None
        self.result_info.setText("Chưa có kết quả cho cấu hình hiện tại.")
        self.plots.set_previews(self._original_preview, None)

    def _method_changed(self, *_args) -> None:
        self.parameters.set_method(self.selected_method)
        if not self.selected_method.supports_noise_reference:
            blocker = QSignalBlocker(self.noise_mode)
            self.noise_mode.setCurrentIndex(0)
            del blocker
        self.noise_help.setVisible(self.selected_method.supports_noise_reference)
        self.noise_unused.setVisible(not self.selected_method.supports_noise_reference)
        self._configuration_changed()

    def _configuration_changed(self, *_args) -> None:
        if not self.is_busy:
            self._invalidate_result()
            if self.loaded is not None:
                self._status("Cấu hình đã đổi. Chạy khử nhiễu để tạo kết quả mới.")
            self._refresh_controls()

    def _browse_input(self) -> None:
        if self.is_busy:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Mở audio", "", "WAV audio (*.wav)")
        if path:
            self.load_input(path)

    def _browse_profile(self) -> None:
        if self.is_busy:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Noise-only profile", "", "WAV audio (*.wav)")
        if path:
            self.load_noise(path)

    def _browse_reference(self) -> None:
        if self.is_busy or self.loaded is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Aligned clean reference", "", "WAV audio (*.wav)")
        if path:
            self.load_clean(path)

    def clear_reference(self) -> None:
        if self.is_busy:
            return
        self.clean = None
        self.reference_metrics = None
        self.reference_info.setText("Chưa có clean reference.")
        self.reference_info.setToolTip("")
        self._refresh_metrics()
        self._refresh_controls()

    def _refresh_metrics(self) -> None:
        lines = []
        if self.elapsed_seconds is not None and self.loaded is not None:
            lines.append(f"Enhance-only: {self.elapsed_seconds:.6f} s · RTF {self.elapsed_seconds / self.loaded.audio.duration_seconds:.5f}")
            lines.append("Không gồm đọc file, load model, metrics hoặc vẽ.")
        else:
            lines.append("Thời gian xử lý: chưa đo.")
        if self.reference_metrics is None:
            lines.append("SNR: cần clean reference hợp lệ và kết quả cho cấu hình hiện tại.")
        else:
            names = {"input_snr_db": "Input SNR", "output_snr_db": "Output SNR",
                     "snr_improvement_db": "SNR Improvement"}
            for key, value in self.reference_metrics.items():
                display = f"{value.value:.3f} dB" if value.status == "finite" else {
                    "positive_infinity": "+∞ (zero residual)",
                    "undefined_reference": "không xác định (clean zero-energy)",
                    "nonfinite_operand": "không xác định (operand không hữu hạn)",
                    "not_computed": "chưa tính",
                }[value.status]
                lines.append(f"{names[key]}: {display}")
        self.metrics_info.setText("\n".join(lines))

    def _browse_export(self) -> None:
        if self.is_busy or self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Xuất file mới (không ghi đè)", "enhanced.wav", "WAV audio (*.wav)",
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if path:
            self.export_output(path)

    def _start_job(self, kind: str, operation: Callable[[], object], message: str) -> None:
        if self.is_busy:
            return
        self._job_kind = kind
        self._thread = WorkerThread(operation, self)
        self._thread.succeeded.connect(self._job_succeeded)
        self._thread.failed.connect(self._job_failed)
        self._thread.finished.connect(self._job_finished)
        self._status(message)
        self._refresh_controls()
        self._thread.start()

    def load_input(self, path: str | Path) -> None:
        def operation():
            document = load_for_studio(path)
            return document, prepare_preview(document.audio)
        self._stop_audio()
        self._start_job("input", operation, "Đang đọc và chuẩn bị audio…")

    def load_noise(self, path: str | Path) -> None:
        self._start_job("profile", lambda: load_for_studio(path), "Đang đọc noise profile…")

    def load_clean(self, path: str | Path) -> None:
        if self.is_busy or self.loaded is None:
            return
        audio, result = self.loaded.audio, self.result
        self.clear_reference()  # Reference lỗi không được để lại metrics của reference trước.
        def operation():
            reference = load_reference_for_studio(path, audio)
            metrics = evaluate_enhancement(reference.audio, audio, result.audio) if result else {
                "input_snr_db": snr_db(reference.audio, audio),
                "output_snr_db": MetricValue(None, "not_computed"),
                "snr_improvement_db": MetricValue(None, "not_computed"),
            }
            return reference, metrics
        self._start_job("reference", operation, "Đang kiểm tra clean reference…")

    def start_enhancement(self) -> None:
        if self.is_busy or self.loaded is None:
            return
        spec = self.selected_method
        if reason := spec.unavailable_reason():
            self._status(reason, error=True)
            return
        manual = spec.supports_noise_reference and self.noise_mode.currentData() == "manual"
        if manual and self.noise is None:
            self._status("Hãy chọn noise-only WAV cho manual mode.", error=True)
            return
        try:
            values = self.parameters.values()
        except (TypeError, ValueError) as error:
            self._status(str(error), error=True)
            return
        audio = self.loaded.audio
        clean = self.clean.audio if self.clean is not None else None
        # Capability là metadata chung, không rẽ nhánh theo method ID. Profile
        # của DSP không được lọt vào neural dù UI state bị đổi bằng code.
        profile = self.noise.audio if manual else None
        self._invalidate_result()
        def operation():
            # Build/load checkpoint ngoài timer; clean chỉ dùng sau inference.
            result, elapsed = enhance_audio_with_timing(spec.build(values), audio,
                                                       expected_method_id=spec.id, noise_reference=profile)
            metrics = evaluate_enhancement(clean, audio, result.audio) if clean is not None else None
            return result, prepare_preview(result.audio), elapsed, metrics
        self._start_job("enhance", operation, f"Đang khử nhiễu · {spec.label}…")

    def export_output(self, path: str | Path) -> None:
        if self.is_busy or self.result is None:
            return
        audio = self.result.audio
        self._start_job("export", lambda: save_wav(path, audio), "Đang xuất WAV FLOAT…")

    @Slot(object)
    def _job_succeeded(self, value: object) -> None:
        if self._close_pending:
            return
        if self._job_kind == "input":
            self.loaded, self._original_preview = value
            self.clean = None
            self.reference_info.setText("Chưa có clean reference.")
            self.reference_info.setToolTip("")
            # Không âm thầm tái dùng profile của recording/môi trường trước.
            self.noise = None
            self.profile_info.setText("Chưa chọn noise profile.")
            blocker = QSignalBlocker(self.noise_mode)
            self.noise_mode.setCurrentIndex(0)
            del blocker
            self._invalidate_result()
            document = self.loaded
            self.input_info.setText(
                f"{document.path.name}\n{document.audio.duration_seconds:.3f} s · 16,000 Hz · mono\n"
                f"Nguồn: {document.original_sample_rate:,} Hz · {document.original_channels} kênh"
            )
            self._status("Đã mở audio. Chọn phương pháp rồi khử nhiễu.")
        elif self._job_kind == "profile":
            self.noise = value
            self._invalidate_result()
            self.profile_info.setText(f"{self.noise.path.name}\n{self.noise.audio.duration_seconds:.3f} s · 16 kHz mono")
            self._status("Đã chọn observed noise profile.")
        elif self._job_kind == "enhance":
            self.result, self._enhanced_preview, self.elapsed_seconds, self.reference_metrics = value
            self._refresh_metrics()
            self.plots.set_previews(self._original_preview, self._enhanced_preview)
            self.result_info.setText(f"Kết quả: {self.selected_method.label}\n{self.result.audio.n_samples:,} mẫu · WAV FLOAT")
            self._status("Đã khử nhiễu. Có thể nghe, xem và xuất kết quả.")
        elif self._job_kind == "reference":
            self.clean, self.reference_metrics = value
            audio = self.clean.audio
            self.reference_info.setText(
                f"{self.clean.path.name}\n"
                f"Nguồn: {self.clean.original_sample_rate:,} Hz · {self.clean.original_channels} kênh\n"
                f"Sau chuẩn bị: {audio.sample_rate:,} Hz · mono · {audio.n_samples:,} mẫu "
                f"· {audio.duration_seconds:.3f} s"
            )
            self.reference_info.setToolTip(str(self.clean.path))
            self._refresh_metrics()
            self._status("Đã chuẩn bị clean reference cho metrics; cần tự xác nhận đúng recording/alignment.")
        elif self._job_kind == "export":
            self._status(f"Đã xuất file mới:\n{value}")

    @Slot(str)
    def _job_failed(self, message: str) -> None:
        self._status(f"Không thể hoàn tất tác vụ:\n{message}", error=True)

    @Slot()
    def _job_finished(self) -> None:
        thread = self._thread
        # finished được emit trước khi mọi native/thread-local cleanup xong.
        # Join tại đây (sau finished), không wait trong lúc thuật toán đang chạy.
        # Giữ Python worker/thread references cho tới khi native thread dừng hẳn.
        thread.wait()
        self._thread = None
        thread.deleteLater()
        self._refresh_controls()
        if self._close_pending:
            self.close()

    def _play(self, enhanced: bool) -> None:
        if self.is_busy:
            return
        audio = self.result.audio if enhanced and self.result is not None else (
            self.loaded.audio if not enhanced and self.loaded is not None else None)
        if audio is None:
            return
        try:
            # Khởi tạo lazy: mở GUI không bắt buộc truy cập thiết bị audio.
            if self._playback is None:
                self._playback = self._playback_factory(self)
                self._playback.status.connect(self.audio_status.setText)
                self._playback.failed.connect(lambda message: self.audio_status.setText(f"Lỗi playback: {message}"))
            self._playback.play(audio, "enhanced" if enhanced else "original")
        except Exception as error:
            self.audio_status.setText(f"Lỗi playback: {error}")
        self._refresh_controls()

    def _stop_audio(self) -> None:
        if self._playback is not None:
            self._playback.stop()

    def closeEvent(self, event) -> None:
        if self.is_busy:
            # Không terminate thread giữa NumPy/SciPy hoặc khi đang ghi file.
            self._close_pending = True
            self._status("Đang kết thúc tác vụ trước khi đóng…")
            event.ignore()
            return
        if self._playback is not None:
            self._playback.close()
        event.accept()
