"""One background operation; signals return data, never update widgets here."""

from collections.abc import Callable

from PySide6.QtCore import QThread, Signal


class WorkerThread(QThread):
    succeeded = Signal(object)
    failed = Signal(str)
    def __init__(self, operation: Callable[[], object], parent=None) -> None:
        super().__init__(parent)
        self.operation = operation

    def run(self) -> None:
        # Tác vụ hữu hạn không cần event loop/slots trong worker. QThread.run
        # trả về là kết thúc thread; chỉ dùng signals để đưa data về GUI.
        try:
            self.succeeded.emit(self.operation())
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")
