"""Verificação do Java no arranque. Só o raciocinador das ontologias (HermiT) precisa dele; o resto da aplicação funciona sem Java."""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from typing import Callable, Optional

from PyQt6.QtCore import QObject, QSettings, Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QMessageBox

from core.ontology_reasoner import find_java_executable
from gui.strings import tr

RECOMMENDED = 17
DOWNLOAD_URL = "https://adoptium.net/temurin/releases/?version=17"


@dataclass(frozen=True)
class JavaStatus:
    kind: str                          # "ok" | "old" | "broken" | "missing"
    path: Optional[str] = None
    version: Optional[int] = None

    def text(self, part: str) -> str:
        return tr(f"java.{self.kind}.{part}", version=self.version, path=self.path, url=DOWNLOAD_URL, needed=RECOMMENDED)


def parse_version(output: str) -> Optional[int]:
    """Versão principal: ``"17.0.2"`` -> 17 e, na numeração antiga, ``"1.8.0_392"`` -> 8."""
    found = re.search(r'version "(\d+)(?:\.(\d+))?', output)
    if not found:
        return None
    major = int(found.group(1))
    return int(found.group(2) or 0) if major == 1 else major


def java_status(find: Callable[[], Optional[str]] = find_java_executable, run: Callable = subprocess.run) -> JavaStatus:
    path = find()
    if not path:
        return JavaStatus("missing")
    try:
        done = run([path, "-version"], capture_output=True, text=True, errors="replace", timeout=60, stdin=subprocess.DEVNULL,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return JavaStatus("broken", path)
    version = parse_version(f"{done.stderr}\n{done.stdout}")
    if done.returncode != 0 or version is None:
        return JavaStatus("broken", path)
    return JavaStatus("ok" if version >= RECOMMENDED else "old", path, version)


class JavaCheck(QThread):
    """``java -version`` pode demorar numa máquina fria: corre fora da janela."""
    done = pyqtSignal(object)

    def run(self) -> None:
        self.done.emit(java_status())


class JavaNotice(QObject):
    """Mostra o estado na barra de estado e, se faltar o Java, um aviso que não bloqueia a janela."""

    def __init__(self, window, label, settings: Optional[QSettings] = None):
        super().__init__(window)
        self.window, self.label = window, label
        self.settings = settings if settings is not None else QSettings("BIURI", "BIURI")
        self.box: Optional[QMessageBox] = None
        self.status: Optional[JavaStatus] = None
        label.linkActivated.connect(lambda _link: self.show_box())

    def start(self) -> None:
        self.check = JavaCheck(self)
        self.check.done.connect(self.show)
        self.check.start()

    def show(self, status: JavaStatus) -> None:
        self.status = status
        self.label.setText(status.text("label") if status.kind == "ok" else f'<a href="#java">{status.text("label")}</a>')
        self.label.setToolTip(status.text("body"))
        if status.kind != "ok" and self.settings.value("java_notice_hidden", "") != status.kind:
            self.show_box()

    def show_box(self) -> None:
        self.box = box = QMessageBox(QMessageBox.Icon.Information, tr("java.title"), self.status.text("body"),
                                     QMessageBox.StandardButton.Ok, self.window)
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.LinksAccessibleByMouse)
        hide = QCheckBox(tr("java.hide"), box)
        box.setCheckBox(hide)
        box.setModal(False)
        kind = self.status.kind
        box.finished.connect(lambda _r: self.settings.setValue("java_notice_hidden", kind if hide.isChecked() else ""))
        box.show()

    def wait(self) -> None:
        if getattr(self, "check", None) is not None:
            self.check.wait(5000)


__all__ = ["JavaStatus", "JavaCheck", "JavaNotice", "java_status", "parse_version"]
