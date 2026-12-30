"""Janela de progresso com as etapas reais do treino, o tempo decorrido e o cancelamento."""
from __future__ import annotations

import time
from typing import Sequence, Tuple

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import QDialog, QLabel, QProgressBar, QPushButton, QVBoxLayout

from gui.strings import tr


class StageProgressDialog(QDialog):
    """A barra conta etapas terminadas; não estima percentagens dentro de uma etapa. Só fecha quando o trabalho acaba."""

    canceled = pyqtSignal()

    def __init__(self, stages: Sequence[Tuple[str, str]], parent=None):
        super().__init__(parent)
        self.stages, self.current, self._over, self._cancelling = list(stages), -1, False, False
        self.setWindowTitle(tr("progress.title.training"))
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumWidth(420)
        layout = QVBoxLayout(self)
        self.labels = [QLabel() for _ in self.stages]
        for label in self.labels:
            layout.addWidget(label)
        self.bar = QProgressBar()
        self.bar.setRange(0, max(1, len(self.stages)))
        self.bar.setFormat("%v / %m")
        layout.addWidget(self.bar)
        self.note = QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.cancel_button = QPushButton(tr("progress.cancel"))
        self.cancel_button.clicked.connect(self.request_cancel)
        layout.addWidget(self.cancel_button)
        self._started = time.monotonic()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(1000)
        self._refresh()

    def set_stage(self, key: str) -> None:
        at = next((i for i, (k, _) in enumerate(self.stages) if k == key), None)
        if at is not None and at > self.current:
            self.current = at
            self.bar.setValue(at)
            self._refresh()

    def _refresh(self) -> None:
        for i, (label, (_key, text)) in enumerate(zip(self.labels, self.stages)):
            mark = "✓" if i < self.current else ("▶" if i == self.current else "○")
            label.setText(f"{mark}  {text}")
            label.setStyleSheet("font-weight: bold;" if i == self.current else "")
        s = int(time.monotonic() - self._started)
        self.note.setText(tr("progress.elapsed", time=f"{s // 60:02d}:{s % 60:02d}") + (" " + tr("progress.cancel_wait") if self._cancelling else ""))

    def request_cancel(self) -> None:
        if self._cancelling or self._over:
            return
        self._cancelling = True
        self.cancel_button.setEnabled(False)
        self.cancel_button.setText(tr("progress.cancelling"))
        self._refresh()
        self.canceled.emit()

    def finish(self) -> None:
        """O trabalho acabou (bem, mal ou cancelado): a janela já se pode fechar."""
        self._over = True
        self._timer.stop()

    def reject(self) -> None:                     # Esc e o X pedem o cancelamento; a janela espera pelo fim do cálculo
        if self._over:
            super().reject()
        else:
            self.request_cancel()

    def closeEvent(self, event) -> None:
        if self._over:
            event.accept()
        else:
            self.request_cancel()
            event.ignore()


__all__ = ["StageProgressDialog"]
