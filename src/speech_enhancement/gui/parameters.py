"""Build controls from metadata; no concrete algorithm names in this widget."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLineEdit, QPushButton, QSpinBox, QWidget,
)

from ..registry import MethodSpec


class CompactDoubleSpinBox(QDoubleSpinBox):
    def textFromValue(self, value: float) -> str:
        # Giữ precision nội bộ, nhưng không để 15 số thập phân làm tràn sidebar.
        return f"{value:.8g}"


class ParameterForm(QWidget):
    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.form = QFormLayout(self)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.editors: dict[str, QWidget] = {}
        self.spec: MethodSpec | None = None
        self._saved_values: dict[str, dict[str, object]] = {}

    def set_method(self, spec: MethodSpec) -> None:
        # Chỉ nhớ trong phiên app: quay lại một method không phải chọn checkpoint
        # hoặc nhập các knobs lại. Không ghi settings vào disk/source data.
        if self.spec is not None:
            self._saved_values[self.spec.id] = self.values()
        while self.form.rowCount():
            self.form.removeRow(0)
        self.spec = spec
        self.editors = {}
        for parameter in spec.parameters:
            kind = parameter.kind
            default = self._saved_values.get(spec.id, {}).get(parameter.key, parameter.default)
            if kind in {"int", "float"}:
                editor = QSpinBox() if kind == "int" else CompactDoubleSpinBox()
                if kind == "float":
                    editor.setDecimals(15)
                    editor.setSingleStep(0.01)
                low = parameter.minimum if parameter.minimum is not None else -1000000
                high = parameter.maximum if parameter.maximum is not None else 1000000
                editor.setRange(int(low) if kind == "int" else low,
                                int(high) if kind == "int" else high)
                editor.setValue(default)
                editor.valueChanged.connect(lambda *_: self.changed.emit())
            elif kind == "bool":
                editor = QCheckBox()
                editor.setChecked(default)
                editor.toggled.connect(lambda *_: self.changed.emit())
            elif kind == "enum":
                editor = QComboBox()
                editor.addItems(parameter.choices)
                editor.setCurrentText(default)
                editor.currentTextChanged.connect(lambda *_: self.changed.emit())
            else:
                editor = QLineEdit(str(default))
                if kind == "path":
                    editor.setPlaceholderText("Chọn thư mục…" if parameter.path_kind == "directory" else "Chọn file…")
                editor.textChanged.connect(lambda *_: self.changed.emit())
            editor.setObjectName(f"parameter_{parameter.key}")
            editor.setToolTip(parameter.help)
            self.editors[parameter.key] = editor
            row = editor
            if kind == "path":
                row = QWidget()
                layout = QHBoxLayout(row)
                layout.setContentsMargins(0, 0, 0, 0)
                layout.addWidget(editor)
                browse = QPushButton("…")
                browse.setObjectName(f"browse_parameter_{parameter.key}")
                browse.setToolTip("Chọn thư mục" if parameter.path_kind == "directory" else "Chọn file")
                browse.setMaximumWidth(32)
                browse.clicked.connect(lambda checked=False, target=editor, path_kind=parameter.path_kind:
                                       self._choose_path(target, path_kind))
                layout.addWidget(browse)
            self.form.addRow(parameter.label, row)

    def _choose_path(self, editor: QLineEdit, path_kind: str) -> None:
        if path_kind == "directory":
            path = QFileDialog.getExistingDirectory(self, "Chọn thư mục checkpoint/dữ liệu", editor.text())
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Chọn file", editor.text())
        if path:
            editor.setText(path)

    def values(self) -> dict[str, object]:
        values = {}
        for parameter in self.spec.parameters:
            editor = self.editors[parameter.key]
            if parameter.kind in {"int", "float"}:
                value = editor.value()
            elif parameter.kind == "bool":
                value = editor.isChecked()
            elif parameter.kind == "enum":
                value = editor.currentText()
            else:
                value = editor.text()
            values[parameter.key] = value
        return self.spec.resolve_parameters(values)
