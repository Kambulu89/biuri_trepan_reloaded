"""Prontidão dos botões de «Ferramentas avançadas» e relatório HTML/PDF, em cada fluxo real (offscreen, núcleo real, ficheiros reais).

Regressão: no SCIENTIFIC / BENCHMARK, depois de treinar, «Explicações naturais», «Contrafactuais» e «Exportar resultados» pediam para treinar.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).parent))

from PyQt6.QtWidgets import QDialog, QFileDialog, QMessageBox, QPlainTextEdit  # noqa: E402

import core.as_trepan as AT  # noqa: E402
import core.reloaded_v4 as R4  # noqa: E402
import gui.biuri_app_complete as APP  # noqa: E402
from gui import report as R  # noqa: E402
from gui.session_results import AS_TREPAN, BENCHMARK, INTERACTIVE, benchmark_explanation, results_kind  # noqa: E402
from gui.strings import tr  # noqa: E402
from test_agnosticism_contract import fast_cfg  # noqa: E402
from test_gui_as_trepan import _set_mode, qapp, window  # noqa: E402,F401
from test_gui_reloaded_v4 import _Dlg, _train, files  # noqa: E402,F401
from test_gui_session import second  # noqa: E402,F401

SECTIONS = ("Identificação e metadados", "Dataset e ontologia", "Enriquecimento semântico do MLP / Oracle", "TREPAN Original vs Reloaded",
            "Diagnóstico científico", "Métricas no conjunto de teste", "Explicações em linguagem natural", "Contrafactuais", "Árvores")


class Screen:
    """Regista alertas e janelas; os diálogos de ficheiro devolvem caminhos dentro de ``folder``."""

    def __init__(self, monkeypatch, folder: Path):
        self.folder, self.alerts, self.dialogs, self.report = folder, [], [], (str(folder / "rel.html"), "Página HTML (*.html)")
        for name in ("critical", "warning", "information"):
            monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: self.alerts.append(a[2])))
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(folder)))
        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: self.report))
        monkeypatch.setattr(QDialog, "exec", lambda dialog: self.dialogs.append(dialog) or 0)


class _CFWorker:
    """O cálculo interativo corre noutro fio e tem testes próprios; aqui só se confirma que o clique o lança."""

    STAGE_GENERATE, STAGE_TRANSFER, STAGE_TREE, STAGE_GENERATE_TREE, STAGE_GLOBAL, STAGE_IMPROVE = "g", "t", "tr", "gt", "gl", "i"
    started: list = []

    def __init__(self, session, **kw):
        self.session = session
        for signal in ("progress", "finished_ok", "failed"):
            setattr(self, signal, type("S", (), {"connect": lambda *a: None})())

    def start(self):
        _CFWorker.started.append(self.session)

    def isRunning(self):
        return False

    def request_cancel(self):
        pass


def click(window, screen, name):
    button = getattr(window, name)
    assert button.isEnabled() and not button.isHidden(), name
    button.click()
    assert not screen.alerts, (name, screen.alerts)


def report_html(window, screen) -> str:
    click(window, screen, "btn_report")
    page = (screen.folder / "rel.html").read_text(encoding="utf-8")
    for title in SECTIONS:
        assert title in page, title
    assert "indisponível (" not in page, page[page.index("indisponível (") - 200:][:400]
    assert page.startswith("<!DOCTYPE html>") and "<script" not in page and 'src="http' not in page and "data:image/png;base64," in page
    for item in ("Build", "Modo de execução", "Seed", "Hash de configuração", "Cache de modelos", "Queries ao Oracle", "Motivo de paragem",
                 "Splits semânticos", "Accuracy", "Fidelity"):
        assert item in page, item
    return page


def test_nothing_trained_keeps_the_warning(window, files, monkeypatch, tmp_path):  # noqa: F811
    screen = Screen(monkeypatch, tmp_path)
    window.load_data_from_file(files[0])
    assert results_kind(window) is None
    for action in (window.show_natural_explanations, window.generate_counterfactuals_action, window.export_results, window.report_action):
        del screen.alerts[:]
        action()
        assert len(screen.alerts) == 1 and "reine" in screen.alerts[0], (action.__name__, screen.alerts)
    assert not window.btn_report.isEnabled() and not window.btn_export_results.isEnabled()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("with_owl", [False, True])
def test_benchmark_results_are_recognised_by_every_button(window, files, monkeypatch, tmp_path, with_owl):  # noqa: F811
    screen = Screen(monkeypatch, tmp_path)
    window.load_data_from_file(files[0])
    if with_owl:
        window.load_ontology_from_file(files[1])
    _set_mode(window, "SCIENTIFIC_BENCHMARK")
    window._training_started_for_current_state()
    window.audit.on_training_started()
    window._on_benchmark_finished({"outcome": window._execute_benchmark_pipeline()}, _Dlg())
    outcome = window.benchmark_outcome
    assert results_kind(window) == BENCHMARK and window.mlp_model is None
    assert not window.btn_improve_surrogate.isEnabled()
    assert window.btn_improve_surrogate.toolTip() == tr("action.disabled.interactive_only")

    click(window, screen, "btn_generate_explanation")                           # não treina um segundo MLP
    assert window.mlp_model is None and "regras das árvores avaliadas" in window.results_text.toPlainText()
    click(window, screen, "btn_natural_explanations")
    dialog = screen.dialogs[-1]
    assert dialog.tree_combo.count() >= 2
    for i in range(dialog.tree_combo.count()):
        dialog.tree_combo.setCurrentIndex(i)
        assert all(box.toPlainText() for box in dialog.findChildren(QPlainTextEdit))
    click(window, screen, "btn_generate_counterfactuals")
    cf = window.counterfactual_tab.current_result
    assert cf["target_model"].startswith("Trepan") and cf["status"] in ("SUCCESS", "NO_COUNTERFACTUAL")
    assert cf["_runtime_tree_model"] in (outcome.artifacts["trepan_original"], outcome.artifacts["trepan_reloaded"])

    click(window, screen, "btn_export_results")
    assert list(tmp_path.glob("resultados_biuri_*.txt")) and list(tmp_path.glob("relatorio_benchmark_*.json"))
    assert list(tmp_path.glob("experimento_*/metrics.csv"))

    page = report_html(window, screen)
    assert outcome.oracle_id in page and "SCIENTIFIC_BENCHMARK" in page and cf["target_model"] in page and "<td>dados.arff</td>" in page
    accuracy = outcome.result.models["trepan_original"].metrics["accuracy"].value
    assert f"{accuracy:.3f}" in page
    if with_owl:
        assert "dados.owl" in page and "TBox" in page and "Cobertura" in page

    if not with_owl:                                                           # Reloaded em espaço aumentado: tem a sua própria matriz
        art = outcome.artifacts
        assert art["X_reloaded_all"] is None
        art["X_reloaded_all"] = np.hstack([art["X_model_all"], art["X_model_all"][:, :1]])
        art["feature_names_reloaded"] = list(art["feature_names_original"]) + ["onto_extra"]
        outcome.explanation = benchmark_explanation(outcome)
        window.benchmark_view = outcome.tree_view()
        assert list(outcome.explanation.extra_views) == ["Trepan-Reloaded"] and list(outcome.explanation.models) == ["trepan_original"]
        window._refresh_counterfactual_panel()
        click(window, screen, "btn_natural_explanations")
        dialog = screen.dialogs[-1]
        dialog.tree_combo.setCurrentIndex(dialog.tree_combo.findText("Trepan-Reloaded"))
        assert all(box.toPlainText() for box in dialog.findChildren(QPlainTextEdit))
        click(window, screen, "btn_generate_counterfactuals")
        assert window.counterfactual_tab.current_result["target_model"] == "Trepan-Original"
        page = report_html(window, screen)
        assert "<td>onto_extra</td>" in page and "Trepan-Reloaded</h3>" in page

    window.load_data_from_file(files[0])                                       # dados novos: o resultado anterior deixa de contar
    assert results_kind(window) is None


def test_interactive_training_and_cache_hit(window, files, monkeypatch, tmp_path):  # noqa: F811
    screen = Screen(monkeypatch, tmp_path)
    monkeypatch.setattr(APP, "CounterfactualWorker", _CFWorker)
    monkeypatch.setattr(APP.BiuriApp, "_ensure_counterfactual_modules_loaded", lambda self: None)
    monkeypatch.setattr("core.model_cache._cache_root", lambda: tmp_path)        # cache própria: a 1.ª execução treina mesmo
    window.load_data_from_file(files[0])
    _set_mode(window, "INTERACTIVE_EXPLORATORY")
    window.training_cache_checkbox.setChecked(True)
    for run in range(2):                                                        # o segundo vem da cache
        window._training_started_for_current_state()
        window.audit.on_training_started()
        window._on_training_finished(window._execute_training_pipeline(window._get_selected_training_preset()), _Dlg())
        assert results_kind(window) == INTERACTIVE, run
        del _CFWorker.started[:]
        for name in ("btn_natural_explanations", "btn_generate_counterfactuals", "btn_export_results", "btn_report"):
            del screen.alerts[:]
            if name == "btn_generate_counterfactuals":
                window.counterfactual_tab.set_busy(False)
                window._cf_worker = None
            click(window, screen, name)
        assert len(_CFWorker.started) == 1
    assert window._last_cache_info.get("used")
    page = (tmp_path / "rel.html").read_text(encoding="utf-8")
    assert "INTERACTIVE_EXPLORATORY" in page and "sem oracle_id" in page
    for title in SECTIONS:
        assert title in page, title
    assert "indisponível (" not in page


@pytest.mark.parametrize("mode", ["TREPAN_RELOADED_V4", "AS_TREPAN_EXPERIMENTAL"])
def test_outcome_modes_and_reopened_session(window, second, files, monkeypatch, tmp_path, mode):  # noqa: F811
    real_v4, real_343 = R4.run_reloaded_v4, AT.run_as_trepan
    monkeypatch.setattr(R4, "run_reloaded_v4", lambda ds, owl=None, **kw: real_v4(ds, owl, config=fast_cfg(), **kw))
    monkeypatch.setattr(AT, "run_as_trepan", lambda ds, owl, **kw: real_343(ds, owl, config=fast_cfg(), **kw))
    screen = Screen(monkeypatch, tmp_path)
    window.load_data_from_file(files[0])
    _set_mode(window, mode)
    if mode == "AS_TREPAN_EXPERIMENTAL":
        window.load_ontology_from_file(files[1])
    _train(window)
    session = str(tmp_path / "s.biuri")
    screen.report = (session, "")
    window.save_session_action()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (session, "")))
    second.open_session_action()
    for app in (window, second):
        screen.report = (str(tmp_path / "rel.html"), "Página HTML (*.html)")
        assert results_kind(app) == AS_TREPAN
        for name in ("btn_natural_explanations", "btn_generate_counterfactuals", "btn_export_results"):
            click(app, screen, name)
        assert list(tmp_path.glob("metricas_*.json")) and list(tmp_path.glob("previsoes_teste_*.csv"))
        page = report_html(app, screen)
        assert mode in page and app.as_trepan_outcome.context.oracle.oracle_id in page


def test_pdf_both_formats_and_html_fallback(window, files, monkeypatch, tmp_path):  # noqa: F811
    real = R4.run_reloaded_v4
    monkeypatch.setattr(R4, "run_reloaded_v4", lambda ds, owl=None, **kw: real(ds, owl, config=fast_cfg(), **kw))
    screen = Screen(monkeypatch, tmp_path)
    window.load_data_from_file(files[0])
    _set_mode(window, "TREPAN_RELOADED_V4")
    _train(window)
    screen.report = (str(tmp_path / "so_pdf"), "Documento PDF (*.pdf)")          # sem extensão: segue o filtro
    click(window, screen, "btn_report")
    assert (tmp_path / "so_pdf.pdf").read_bytes().startswith(b"%PDF-") and not (tmp_path / "so_pdf.html").exists()
    screen.report = (str(tmp_path / "dois.html"), "HTML e PDF (*.html *.pdf)")
    click(window, screen, "btn_report")
    assert (tmp_path / "dois.pdf").read_bytes().startswith(b"%PDF-") and "Relatório BIURI" in (tmp_path / "dois.html").read_text(encoding="utf-8")

    screen.report = (str(tmp_path / "ingles.html"), "HTML page (*.html)")
    window.change_language("en")                                                # o relatório sai no idioma escolhido
    try:
        click(window, screen, "btn_report")
    finally:
        window.change_language("pt")
    page = (tmp_path / "ingles.html").read_text(encoding="utf-8")
    assert '<html lang="en">' in page
    for title in ("Identification and metadata", "Dataset and ontology", "Semantic enrichment of the MLP / Oracle", "Scientific diagnostics",
                  "Natural language explanations", "Report date and time"):
        assert title in page, title
    assert "Identificação" not in page and "Enriquecimento" not in page

    real_save = R.save_report

    def no_pdf(html, path):
        if path.endswith(".pdf"):
            raise OSError("não foi possível criar o PDF; guarde em HTML.")
        return real_save(html, path)
    monkeypatch.setattr(R, "save_report", no_pdf)
    screen.report = (str(tmp_path / "falha.pdf"), "Documento PDF (*.pdf)")
    window.btn_report.click()
    assert (tmp_path / "falha.html").exists() and not (tmp_path / "falha.pdf").exists()
    assert len(screen.alerts) == 1 and "PDF" in screen.alerts[0] and "falha.html" in screen.alerts[0]
    assert not list(tmp_path.glob("*.tmp"))
