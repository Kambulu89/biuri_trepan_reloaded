"""Guardar e abrir sessões a partir da janela: a segunda janela nunca treina e mostra o mesmo resultado."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).parent))

from PyQt6.QtWidgets import QFileDialog, QMessageBox  # noqa: E402

import core.as_trepan as AT  # noqa: E402
import core.reloaded_v4 as R4  # noqa: E402
from core.exporters import export_model  # noqa: E402
from gui import reloaded_v4_mode as M  # noqa: E402
from gui.biuri_app_complete import BiuriApp  # noqa: E402
from test_agnosticism_contract import fast_cfg  # noqa: E402
from test_gui_as_trepan import _set_mode, qapp, window  # noqa: E402,F401
from test_gui_reloaded_v4 import _train, files  # noqa: E402,F401


@pytest.fixture()
def second(qapp):  # noqa: F811
    w = BiuriApp()
    yield w
    w.close()


def use(monkeypatch, path, errors):
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(path), "")))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(path), "")))
    for name in ("critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: errors.append(a[2])))


@pytest.mark.parametrize("mode", ["TREPAN_RELOADED_V4", "AS_TREPAN_EXPERIMENTAL"])
def test_save_and_reopen_in_another_window(window, second, files, monkeypatch, tmp_path, mode):  # noqa: F811
    real = R4.run_reloaded_v4
    monkeypatch.setattr(R4, "run_reloaded_v4", lambda ds, owl=None, **kw: real(ds, owl, config=fast_cfg(), **kw))
    errors, path = [], tmp_path / "s.biuri"
    use(monkeypatch, str(path)[:-6], errors)                                  # a extensão acrescenta-se
    window.load_data_from_file(files[0])
    _set_mode(window, mode)
    if mode == "TREPAN_RELOADED_V4":
        window.v4_checkboxes["conformal"].setChecked(True)
    else:
        real_343 = AT.run_as_trepan
        monkeypatch.setattr(AT, "run_as_trepan", lambda ds, owl, **kw: real_343(ds, owl, config=fast_cfg(), **kw))
        window.load_ontology_from_file(files[1])
    first = _train(window)
    window.save_session_action()
    assert not errors and path.exists()

    def never(*a, **k):
        raise AssertionError("abrir uma sessão não treina")
    monkeypatch.setattr(R4, "run_reloaded_v4", never)
    monkeypatch.setattr(AT, "run_as_trepan", never)
    use(monkeypatch, path, errors)
    second.open_session_action()
    again = second.as_trepan_outcome
    assert not errors and again is not None and second._get_execution_mode().value == mode
    assert second._selected_oracle_builder() == window._selected_oracle_builder()
    assert again.metrics() == first.metrics()
    assert second.original_data[0].tolist() == window.original_data[0].tolist() and second.dataset_fingerprint == window.dataset_fingerprint
    assert second.dataset_info["name"] == "dados.arff" and second.arff_meta["classes"] == window.arff_meta["classes"]
    for name in ("btn_visualize_tree", "btn_export_model", "btn_report", "btn_save_session", "btn_natural_explanations"):
        assert getattr(second, name).isEnabled() == getattr(window, name).isEnabled(), name
    assert second.trepan_original_tree is not None and second.c45_tree is not None
    if mode == "TREPAN_RELOADED_V4":
        assert second.v4_checkboxes["conformal"].isChecked() and M.v4_summary_text(again) == M.v4_summary_text(first)
    export_model(again, "c45", str(tmp_path / "m.py"), name="C4.5", fmt="py")
    html = second._report_html()
    assert "dados.arff" in html and len(html) > 10_000
    # depois de abrir, a aplicação continua a funcionar com outros dados
    second.load_data_from_file(files[0])
    assert second.as_trepan_outcome is None


def test_a_bad_file_changes_nothing(window, files, monkeypatch, tmp_path):  # noqa: F811
    errors, path = [], tmp_path / "mau.biuri"
    path.write_bytes(b"nada")
    use(monkeypatch, path, errors)
    window.load_data_from_file(files[0])
    before = window.original_data
    window.open_session_action()
    assert len(errors) == 1 and window.original_data is before
