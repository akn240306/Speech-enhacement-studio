"""Qt canvases: draw prepared arrays on GUI thread, no denoising or FFT here."""

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np
from PySide6.QtWidgets import QLabel, QTabWidget, QVBoxLayout, QWidget

from ..processing.preview import AudioPreview


class PlotPanel(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.waveform = FigureCanvasQTAgg(Figure(figsize=(9, 5), layout="constrained"))
        self.spectrum = FigureCanvasQTAgg(Figure(figsize=(9, 5), layout="constrained"))
        for title, canvas in (("Waveform", self.waveform), ("Spectrogram", self.spectrum)):
            page = QWidget()
            page_layout = QVBoxLayout(page)
            # MVP không cần toolbar zoom/pan. Tránh đường render SVG icon của
            # toolbar đang gây native crash trong stack Qt/Matplotlib đã kiểm tra.
            page_layout.addWidget(canvas, 1)
            self.tabs.addTab(page, title)
        layout.addWidget(self.tabs, 1)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.set_previews(None, None)

    def set_previews(self, original: AudioPreview | None, enhanced: AudioPreview | None) -> None:
        self.waveform.figure.clear()
        self.spectrum.figure.clear()
        wave = self.waveform.figure.subplots()
        if original is None:
            for figure in (self.waveform.figure, self.spectrum.figure):
                axis = figure.axes[0] if figure.axes else figure.subplots()
                axis.text(0.5, 0.5, "Open a WAV file to begin", ha="center", va="center",
                          transform=axis.transAxes, color="0.45")
                axis.set_axis_off()
            self.note.setText("")
        else:
            for preview, label, color in ((original, "Original", "0.5"), (enhanced, "Enhanced", "#176bcd")):
                if preview is not None:
                    wave.plot(preview.waveform_times, preview.waveform_values, label=label,
                              color=color, linewidth=0.65, alpha=0.85,
                              marker="o" if preview.waveform_values.size == 1 else None)
            wave.set(xlabel="Time (s)", ylabel="Amplitude", xlim=(0, original.duration))
            wave.grid(alpha=0.15)
            wave.legend(loc="upper right")
            axes = self.spectrum.figure.subplots(1, 2, squeeze=False)[0]
            mesh = None
            for axis, preview, title in zip(axes, (original, enhanced), ("Original", "Enhanced")):
                axis.set(title=title, xlabel="Time (s)", ylabel="Frequency (Hz)",
                         xlim=(0, original.duration), ylim=(0, original.sample_rate / 2))
                if preview is None:
                    axis.text(0.5, 0.5, "Run enhancement to view output", ha="center", va="center",
                              transform=axis.transAxes, color="0.45")
                else:
                    mesh = axis.pcolormesh(preview.spectrum_times, preview.frequencies,
                                           preview.magnitude_db, shading="auto", cmap="magma",
                                           vmin=-100, vmax=0)
            extends = any(item is not None and np.max(item.magnitude_db) > 0
                          for item in (original, enhanced))
            self.spectrum.figure.colorbar(mesh, ax=list(axes), label="STFT magnitude (dB re 1)",
                                           extend="max" if extends else "neither")
            grouped = any(item is not None and (item.waveform_group_size > 1 or item.spectrum_group_size > 1)
                          for item in (original, enhanced))
            self.note.setText("Biểu đồ được gộp điểm để hiển thị; audio xuất giữ nguyên mọi mẫu."
                              if grouped else "Cùng thang amplitude và màu; không normalize riêng từng tín hiệu.")
        self.waveform.draw()
        self.spectrum.draw()
