"""Destruir a janela não pode deixar objetos Python «vivos» sobre componentes que o Qt já apagou."""
import os
import subprocess
import sys

import pytest

pytest.importorskip("PyQt6")

SCRIPT = """
import gc
from PyQt6 import sip
from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget
from gui.biuri_app_complete import BiuriApp

app = QApplication([])                      # o PyQt só vigia por si os objetos criados pelo Qt até a primeira aplicação acabar
del app
app = QApplication([])
window = BiuriApp()
window.close()
del app
app = QApplication([])
alive = {sip.unwrapinstance(w) for w in QApplication.allWidgets()}
ghosts = [type(o).__name__ for o in gc.get_objects() if isinstance(o, QWidget) and not sip.isdeleted(o) and sip.unwrapinstance(o) not in alive]
print("GHOSTS", ghosts, sip.isdeleted(window))
"""


def test_no_widget_outlives_its_window():
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", SCRIPT], cwd=root, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "GHOSTS [] True" in r.stdout, r.stdout


def test_tests_share_one_application(pytestconfig):
    """Largada a referência do módulo, a aplicação tem de continuar viva (``conftest.py``)."""
    from PyQt6.QtWidgets import QApplication
    conftest = next(m for m in pytestconfig.pluginmanager.get_plugins() if hasattr(m, "_keep_the_application"))
    app = QApplication.instance() or QApplication([])
    conftest._keep_the_application()
    del app
    assert conftest._app is not None and QApplication.instance() is conftest._app
