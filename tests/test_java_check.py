"""Aviso do Java no arranque: diz o que falta e o que continua a funcionar, sem bloquear a janela."""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).parent))

from PyQt6.QtCore import QSettings  # noqa: E402

from gui import java_check as J  # noqa: E402
from test_gui_as_trepan import qapp, window  # noqa: E402,F401


@pytest.mark.parametrize("text, version", [
    ('openjdk version "17.0.12" 2024-07-16', 17), ('java version "1.8.0_392"', 8), ('openjdk version "21" 2023-09-19', 21),
    ('Picked up JAVA_TOOL_OPTIONS: -Dx=1\nopenjdk version "11.0.2"', 11), ("nada", None)])
def test_version(text, version):
    assert J.parse_version(text) == version


def answer(text, code=0):
    return lambda *a, **k: SimpleNamespace(stdout="", stderr=text, returncode=code)


def fail(*a, **k):
    raise subprocess.TimeoutExpired("java", 60)


@pytest.mark.parametrize("path, run, kind", [
    (None, fail, "missing"), ("java", answer('openjdk version "17.0.1"'), "ok"), ("java", answer('java version "1.8.0_1"'), "old"),
    ("java", answer("erro", 1), "broken"), ("java", fail, "broken")])
def test_status_and_texts(path, run, kind):
    status = J.java_status(lambda: path, run)
    assert status.kind == kind
    for part in ("label", "body"):
        text = status.text(part)
        assert text and "{" not in text and not text.startswith("java.")
    if kind != "ok":
        assert "17" in status.text("body") and J.DOWNLOAD_URL in status.text("body")


def notice(window, tmp_path):  # noqa: F811
    window.java_label.linkActivated.disconnect()   # na aplicação só há um aviso por janela
    return J.JavaNotice(window, window.java_label, QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))


def test_notice_does_not_block_and_can_be_hidden(window, tmp_path):  # noqa: F811
    n = notice(window, tmp_path)
    n.show(J.JavaStatus("ok", "java", 17))
    assert n.box is None and window.java_label.text() == "Java 17"
    n.show(J.JavaStatus("missing"))
    assert n.box is not None and not n.box.isModal() and "Sem Java" in window.java_label.text()
    n.box.checkBox().setChecked(True)
    n.box.accept()
    again = notice(window, tmp_path)
    again.show(J.JavaStatus("missing"))
    assert again.box is None                       # escondido, mas a barra de estado continua a dizê-lo e abre o aviso
    again.label.linkActivated.emit("#java")
    assert again.box is not None
    other = notice(window, tmp_path)
    other.show(J.JavaStatus("old", "java", 8))
    assert other.box is not None                   # um problema diferente volta a avisar


def test_check_runs_outside_the_window_thread(window, tmp_path, monkeypatch, qapp):  # noqa: F811
    from PyQt6.QtCore import QThread
    threads = []
    monkeypatch.setattr(J, "java_status", lambda: threads.append(QThread.currentThread() is qapp.thread()) or J.JavaStatus("missing"))
    n = notice(window, tmp_path)
    n.start()
    n.wait()
    qapp.processEvents()
    assert threads == [False] and n.status.kind == "missing"
