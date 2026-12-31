"""Modo «Trepan-Reloaded (v4)» na GUI (offscreen): dados ARFF e OWL reais em ficheiro, núcleo real, botões 7b e 7c."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).parent))

from PyQt6.QtWidgets import QApplication, QLabel  # noqa: E402

import core.as_trepan as AT  # noqa: E402
import core.reloaded_v4 as R4  # noqa: E402
from core.v4 import natural_explanations as NE  # noqa: E402
from gui import reloaded_v4_mode as M  # noqa: E402
from gui.strings import tr  # noqa: E402
from test_agnosticism_contract import fast_cfg  # noqa: E402
from test_gui_as_trepan import _set_mode, qapp, window  # noqa: E402,F401
from test_v4_43_product import NAMES, make, write_owl  # noqa: E402

LABELS = ["baixo", "medio", "alto"]


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("v4")
    X, y = make(220)
    lines = ["@relation t"] + [f"@attribute {n} numeric" for n in NAMES] + ["@attribute class {baixo,medio,alto}", "@data"]
    lines += [",".join(f"{v:.4f}" for v in r) + f",{LABELS[c]}" for r, c in zip(X, y)]
    (d / "dados.arff").write_text("\n".join(lines), encoding="utf-8")
    return str(d / "dados.arff"), write_owl(d / "dados.owl")


@pytest.fixture()
def fast(monkeypatch):
    """Só reduz o orçamento de tuning; todo o resto é o núcleo real."""
    real = R4.run_reloaded_v4
    monkeypatch.setattr(R4, "run_reloaded_v4", lambda ds, owl=None, **kw: real(ds, owl, config=fast_cfg(), **kw))


class _Dlg:
    def close(self):
        pass


def _train(w):
    w._on_as_trepan_finished({"outcome": w._execute_as_trepan_pipeline()}, _Dlg())
    return w.as_trepan_outcome


def test_v4_options_are_hidden_off_and_never_leak_to_other_modes(window):  # noqa: F811
    assert not window._selected_v4_options().needs_ontology and window._selected_v4_options() == R4.ReloadedV4Options()
    assert window.v4_options_box.isHidden()
    combo = window.oracle_builder_combo
    _set_mode(window, "TREPAN_RELOADED_V4")
    assert not window.v4_options_box.isHidden() and window.semantic_enrichment_checkbox.isEnabled()
    assert window._selected_oracle_builder() == R4.DEFAULT_ORACLE == "optimized_acc"
    assert not window.v31_checkbox.isEnabled()
    for flag, box in window.v4_checkboxes.items():
        assert not box.isChecked() and box.toolTip() and not box.text().startswith("v4."), flag
    combo.setCurrentIndex(combo.findData("factory"))
    assert window._selected_oracle_builder() == "factory"
    _set_mode(window, "AS_TREPAN_EXPERIMENTAL")
    assert window._selected_oracle_builder() == "factory" and window.v4_options_box.isHidden()
    _set_mode(window, "TREPAN_RELOADED_V4")
    _set_mode(window, "SCIENTIFIC_BENCHMARK")
    assert window._selected_oracle_builder() == "factory"


def test_v4_sidebar_only_shows_what_works_in_this_mode(window, monkeypatch):  # noqa: F811
    widgets = [getattr(window, n) for n in M.INTERACTIVE_ONLY]
    _set_mode(window, "TREPAN_RELOADED_V4")
    assert all(w.isHidden() for w in widgets)
    for name in ("btn_load_data", "btn_train_model", "btn_visualize_tree", "btn_compare_metrics", "btn_natural_explanations", "btn_generate_counterfactuals", "btn_export_tree",
                 "btn_export_model", "btn_report", "btn_export_results"):
        assert not getattr(window, name).isHidden(), name
    clicked = []
    for name in ("btn_natural_explanations", "btn_generate_explanation"):
        button = getattr(window, name)
        button.clicked.disconnect()
        button.clicked.connect(lambda _c=False, n=name: clicked.append(n))
        button.setEnabled(True)
    window._explain_shortcut()                                                      # Ctrl+E abre a explicação que existe no modo atual
    for mode in ("INTERACTIVE_EXPLORATORY", "SCIENTIFIC_BENCHMARK", "AS_TREPAN_EXPERIMENTAL"):
        _set_mode(window, mode)
        assert not any(w.isHidden() for w in widgets), mode
    window._explain_shortcut()
    assert clicked == ["btn_natural_explanations", "btn_generate_explanation"]


def test_v4_needs_an_ontology_only_for_owl_options(window, files, monkeypatch):  # noqa: F811
    import gui.biuri_app_complete as APP
    seen, started = [], []
    monkeypatch.setattr(APP.QMessageBox, "warning", staticmethod(lambda *a, **k: seen.append(a[2])))
    monkeypatch.setattr(APP, "ASTrepanWorker", lambda app: started.append(app) or (_ for _ in ()).throw(RuntimeError("lançado")))
    window.load_data_from_file(files[0])
    window.loaded_ontology_path = None
    _set_mode(window, "TREPAN_RELOADED_V4")
    window.v4_checkboxes["owl_oblique"].setChecked(True)
    window._launch_as_trepan_worker()
    assert len(seen) == 1 and "ontologia" in seen[0] and not started
    with pytest.raises(ValueError, match="ontologia"):
        window._execute_as_trepan_pipeline()
    window.v4_checkboxes["owl_oblique"].setChecked(False)
    with pytest.raises(RuntimeError, match="lançado"):
        window._launch_as_trepan_worker()


def test_v4_without_ontology_end_to_end(window, files, fast, monkeypatch, tmp_path):  # noqa: F811
    window.load_data_from_file(files[0])
    _set_mode(window, "TREPAN_RELOADED_V4")
    out = _train(window)
    text = window.results_text.toPlainText()
    assert out.oracle == "optimized_acc" and "observed_only" in text and "NÃO é um ganho da ontologia" in text
    assert "MLP ≥ Trepan-Reloaded (v4)" in text and "Sem a opção 3b" in text and "conformal" not in text.lower()
    cmp = M.comparison_results_from_v4(out)
    assert set(cmp["precision"]) == {"mlp", "trepan_original", "c45_j48", "reloaded_v4"} and "mlp" not in cmp["fidelity"]
    assert cmp["precision"]["reloaded_v4"]["accuracy"] == out.metrics()["base_v4"]["accuracy"]
    assert window.btn_natural_explanations.isEnabled() and window.btn_generate_counterfactuals.isEnabled()
    assert all(window.clarity_trail._done.values())                                                         # Dados → Modelo → Árvore, tudo aceso
    shown = window.metrics_widget.metrics_visualizer.models_data                                            # o gráfico «Comparar Modelos» usa estes valores
    assert set(shown) == {"MLP Original", "Trepan-Original", "C4.5-Nativo", "Trepan-Reloaded (v4)"}
    assert shown["Trepan-Reloaded (v4)"]["accuracy"] == pytest.approx(100 * out.metrics()["base_v4"]["accuracy"])
    assert shown["Trepan-Reloaded (v4)"]["fidelity"] == pytest.approx(100 * out.metrics()["base_v4"]["fidelity"])
    window.visualize_tree()
    labels = [lbl for lbl, _ in window.tree_widget.tree_options]
    assert labels == ["Trepan-Original", "Trepan-Reloaded (v4)", "C4.5"]
    for i in range(len(labels)):
        window.tree_widget.tree_combo.setCurrentIndex(i)
    window.tree_widget.tree_combo.setCurrentIndex(1)
    assert window._as_trepan_tree_to_export() == ("Trepan-Reloaded (v4)", out.models["base_v4"])
    offered = []
    monkeypatch.setattr(M.QInputDialog, "getItem", lambda _p, _t, _l, items, current, _e: (offered.append((items, items[current])), ("C4.5", True))[1])
    for chosen, wanted, start in (("m.py", "m.py", '"""Modelo exportado'), ("n", "n.json", "{"), ("q.sql", "q.sql", "-- Modelo")):
        kind = {"n.json": "Dados JSON (*.json)"}.get(wanted, "Programa Python (*.py)")
        monkeypatch.setattr(M.QFileDialog, "getSaveFileName", lambda *a, c=chosen, k=kind: (str(tmp_path / c), k))
        window.btn_export_model.click()
        assert (tmp_path / wanted).read_text(encoding="utf-8").startswith(start)
    assert set(offered[0][0]) == {"C4.5", "Trepan-Original", "Trepan-Reloaded (v4)"} and offered[0][1] == "Trepan-Reloaded (v4)"
    for chosen, wanted, kind in (("r", "r.html", "Página HTML (*.html)"), ("r2", "r2.pdf", "Documento PDF (*.pdf)")):
        monkeypatch.setattr(M.QFileDialog, "getSaveFileName", lambda *a, c=chosen, k=kind: (str(tmp_path / c), k))
        window.btn_report.click()
        assert (tmp_path / wanted).stat().st_size > 20_000
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    acc = f"{100 * out.metrics()['base_v4']['accuracy']:.1f}%"
    assert "dados.arff" in page and f"<td>Trepan-Reloaded (v4)</td><td>{acc}</td>" in page and page.count("<img ") == 3        # gráfico + 2 árvores
    assert "ENTÃO" in page and "Não foram calculados contrafactuais" in page and "NÃO é um ganho da ontologia" in page
    assert (tmp_path / "r2.pdf").read_bytes().startswith(b"%PDF-") and not list(tmp_path.glob("*.tmp"))
    failed = []
    monkeypatch.setattr(M.QMessageBox, "critical", lambda _p, _t, text: failed.append(text))
    monkeypatch.setattr(M.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "nao_existe" / "m.py"), ""))
    window.btn_export_model.click()
    assert len(failed) == 1


def test_v4_with_every_option_and_both_explanation_buttons(window, files, fast, monkeypatch):  # noqa: F811
    window.load_data_from_file(files[0])
    window.loaded_ontology_path = files[1]
    _set_mode(window, "TREPAN_RELOADED_V4")
    for box in window.v4_checkboxes.values():
        box.setChecked(True)
    window.semantic_enrichment_checkbox.setChecked(True)
    window.oracle_builder_combo.setCurrentIndex(window.oracle_builder_combo.findData("factory"))     # o O2 real corre no teste anterior
    out = _train(window)
    assert "v4_owl" in out.models and out.context.semantics.source == "owl"
    text = window.results_text.toPlainText()
    for piece in ("Parte ontológica (v4 + OWL − base v4)", "perdeu fidelidade", "Hierarquia conjunta desta unidade", "Predição conformal", "AS-ancorado",
                  "Professor híbrido", "EXPERIMENTO SEPARADO, fora da hierarquia", "Enriquecimento semântico", "o Oracle não muda"):
        assert piece in text, piece
    assert "Não disponível" not in text
    table = text.split("Atribuição científica")[0]
    assert "ancorado" not in table and "híbrido" not in table

    # 7c: botão real → diálogo
    shown = []
    monkeypatch.setattr(M.NaturalExplanationDialog, "exec", lambda self: shown.append(self))
    window.btn_natural_explanations.click()
    dlg = shown[0]
    assert dlg.tree_combo.count() == 3 and "SE " in dlg.rules_text.toPlainText()
    dlg.tree_combo.setCurrentText("Trepan-Reloaded (v4)")
    dlg.instance_spin.setValue(5)
    got = dlg.instance_text.toPlainText()
    label = out.class_names[int(out.models["base_v4"].predict(out.dataset_X[5:6])[0])]
    assert f"prevê a classe {label}" in got and "Conjunto conformal" in got and label in got.split("Conjunto conformal")[1]
    dlg.tree_combo.setCurrentText("Trepan-Original")
    assert "Conjunto conformal" not in dlg.instance_text.toPlainText()                  # calibrado só para a base v4

    # 7b: botão real → painel
    panel = window.counterfactual_tab
    assert [panel.method_combo.itemData(i) for i in range(panel.method_combo.count())] == ["TREE-PATH", "PLAUSIBLE-OWL"]
    assert panel.tree_button.isEnabled() and panel.global_button.isEnabled() and panel.transfer_button.isEnabled() and not panel.immutable_edit.isHidden()
    panel.model_combo.setCurrentIndex(panel.model_combo.findText("Trepan-Reloaded (v4)"))
    results = []
    monkeypatch.setattr(panel, "display_result", lambda r, _f=panel.display_result: (results.append(r), _f(r)))
    assert panel.desired_combo.itemText(0) == "Qualquer outra classe"
    panel.immutable_edit.setText("v2")
    for i in range(12):
        panel.instance_spin.setValue(i)
        panel.generate_button.click()
    assert len(results) == 12 and sum(len(r["candidates"]) for r in results) > 0
    for r in results:
        assert set(r["audit"]["immutable"]) == {"v1", "v2"}                             # v1 pela OWL, v2 pelo utilizador
        assert not {q["feature"] for c in r["candidates"] for q in c["changes"]} & {"v1", "v2"}
        assert len(r["tree_paths"]) == len(r["candidates"]) and all(c["rule"].startswith("SE ") for c in r["candidates"])

    # regras globais e caminhos sobre a mesma árvore, nunca sobre um substituto
    tree = out.models["base_v4"]
    panel.global_button.click()
    g = results[-1]
    assert g["result_type"] == "global_rules" and g["_runtime_tree_model"] is tree and g["counterfactual_rules"]
    assert not {q["feature"] for c in g["counterfactual_rules"] for q in c["example"]["changes"]} & {"v1", "v2"}
    assert panel.candidates_table.rowCount() == len(g["counterfactual_rules"]) and panel.visualize_tree_button.isEnabled()
    panel.candidates_table.selectRow(len(g["counterfactual_rules"]) - 1)
    panel.visualize_tree_button.click()
    view = window.tree_widget.tree_widget
    assert view.tree_model is tree and view.model.root_id in view.factual_ids & view.counterfactual_ids
    assert g["tree_paths"][-1]["counterfactual_leaf"] in view.counterfactual_ids
    i = next(i for i, r in enumerate(results[:12]) if r["candidates"])
    panel.instance_spin.setValue(i)
    panel.tree_button.click()
    assert window.tree_widget.tree_widget.tree_model is tree

    # o cálculo não corre no fio da janela, desativa o painel e pode ser cancelado sem perder o resultado anterior
    import threading
    where, real_payload = [], M.counterfactual_payload

    def slow(outcome, options, tick=None):
        where.append((threading.current_thread() is threading.main_thread(), panel.global_button.isEnabled(), window._warn_if_busy.__self__._busy_workers_running()))
        window._cf_worker.request_cancel()
        return real_payload(outcome, options, tick)

    n = len(results)
    with monkeypatch.context() as m:
        m.setattr(M, "counterfactual_payload", slow)
        panel.generate_button.click()
    assert where == [(False, False, True)] and len(results) == n and panel.generate_button.isEnabled() and window._cf_worker is None

    # transferência: botão real → trabalho em segundo plano → resultado; o último contrafactual continua a poder ver-se
    panel.transfer_button.click()
    assert not panel.generate_button.isEnabled()                                        # ocupado enquanto corre
    end = time.time() + 120
    while (panel.current_result.get("rows") is None or not panel.generate_button.isEnabled()) and time.time() < end:
        window.repaint()
        QApplication.processEvents()
        time.sleep(0.01)
    r = panel.current_result
    assert r["protocol"] == "P1-P8" and r["tree_b_label"] == "Trepan-Reloaded (v4)" and r["rows"] and r["ontology_active"]
    assert panel.candidates_table.rowCount() == len(r["rows"])
    X = out.context.X_train
    for row in (q for q in r["rows"] if q.get("cf_valid_mlp")):
        x, cf = X[row["instance_index"]], np.asarray(row["counterfactual"])
        got = [int(m.predict(cf.reshape(1, -1))[0]) for m in (out.context.oracle, out.models["trepan_original"], tree)]
        assert got == [row["cf_class_mlp"], row["cf_class_trepan"], row["cf_class_reloaded"]] and got[0] != row["factual_mlp"]
        assert cf[1] == x[1] and cf[2] == x[2]                                           # v1 imutável pela OWL, v2 pelo utilizador
        assert (row["category"] == "STRONG_TRANSFER") == (got[0] == got[1] == got[2])
    assert any(q.get("cf_valid_mlp") for q in r["rows"])
    assert all(b.isEnabled() for b in (panel.global_button, panel.tree_button, panel.transfer_button, panel.visualize_tree_button))
    panel.visualize_tree_button.click()
    assert window.tree_widget.tree_widget.tree_model is tree and window.content_tabs.currentWidget() is window.visualization_tab
    del results[12:]
    warned = []
    monkeypatch.setattr(M.QMessageBox, "warning", staticmethod(lambda *a, **k: warned.append(a[2])))
    panel.immutable_edit.setText("nao_existe")
    panel.generate_button.click()
    assert warned and "nao_existe" in warned[0] and len(results) == 12
    before = window.tree_widget
    panel.tree_button.click()                                                           # um pedido inválido nunca mostra o caminho anterior
    panel.global_button.click()
    assert len(warned) == 3 and len(results) == 12 and window.tree_widget is before

    # voltar a carregar dados descarta tudo e o painel regressa ao modo normal
    window.load_data_from_file(files[0])
    assert window.as_trepan_outcome is None and not window._as_explanations_available()
    window._refresh_counterfactual_panel()
    assert panel.immutable_edit.isHidden() or not panel._plausible_only
    assert panel.method_combo.count() > 1


def test_v343_mode_gets_the_explanations_and_the_same_result(window, files, monkeypatch):  # noqa: F811
    real = AT.run_as_trepan
    monkeypatch.setattr(AT, "run_as_trepan", lambda ds, owl=None, **kw: real(ds, owl, config=fast_cfg(), **kw))
    window.load_data_from_file(files[0])
    window.loaded_ontology_path = files[1]
    _set_mode(window, "AS_TREPAN_EXPERIMENTAL")
    out = _train(window)
    ds, _cls, _enc = window._as_dataset()
    ref = real(ds, files[1], seed=out.seed, oracle="factory", config=fast_cfg())
    for col in ref.result.predictions.columns:
        assert np.array_equal(out.result.predictions[col], ref.result.predictions[col]), col  # guardar o contexto não muda nada
    assert "AS-TREPAN" in window.results_text.toPlainText() and not M.is_v4(out)
    assert set(M.explainable_trees(out)) == {"Trepan-Original", "O_soft+LL", "AS-TREPAN"}
    for tree in M.explainable_trees(out).values():
        assert np.array_equal(NE.rules_predict(NE.tree_rules(tree), out.dataset_X), tree.predict(out.dataset_X))
    r = M.counterfactual_payload(out, {"target_model": "AS-TREPAN", "instance_index": 0, "total_cfs": 3})
    assert r["audit"]["owl_immutable"] == ["v1"]
    assert window.btn_natural_explanations.isEnabled() and window.btn_generate_explanation.toolTip() == tr("action.disabled.as_trepan")


def test_oblique_nodes_show_the_variables_of_the_sum():
    from gui.tree_viz.labels import make_display_feature_name as short
    assert short("0.63*z(alcohol) + 0.51*z(color_intensity) - 1*z(proline)") == "Σ Alc·CI·Pro"
    assert short("2.2e-05*z(mean radius) + 1*z(worst area)") == "Σ MeRa·WoAr" and short("alcohol") == "alcohol"


def test_v4_with_and_without_owl_share_one_yellow_bar(qapp):  # noqa: F811
    from gui.pyqt_metrics_visualizer import MetricsVisualizer
    v = MetricsVisualizer()
    v.models_data = {n: {"accuracy": 90.0, "balanced_accuracy": 90.0, "macro_f1": 90.0, "precision": 90.0, "fidelity": 90.0}
                     for n in ("Trepan-Reloaded (v4)", "Trepan-Reloaded (v4) + OWL")}
    for ax in v._create_bar_chart().figure.axes:                                          # Precision e Fidelidad
        assert [p.get_facecolor() for p in ax.patches] == [(1.0, 1.0, 0.0, 1.0)]
        assert [t.get_text() for t in ax.get_xticklabels()] == ["Trepan-Reloaded"]


@pytest.mark.parametrize("size", [(560, 700), (900, 700), (1400, 900)])
def test_counterfactual_labels_are_never_cut(qapp, size):  # noqa: F811
    """As alturas vêm do conteúdo: nenhum rótulo é cortado nem fica fora da vista no topo, com letras maiores ou janela estreita."""
    from gui.counterfactual_panel import CounterfactualPanel
    panel = CounterfactualPanel()
    panel.setStyleSheet(panel.styleSheet() + "QLabel[fieldLabel=\"true\"] { font-size: 19px; }")     # escala grande do Windows
    panel.configure(n_instances=5, class_labels={0: "a", 1: "b"}, available_models=["Trepan-Original", "Trepan-Reloaded (v4)"], dataset_name="d", plausible_only=True)
    assert panel.transfer_button.isEnabled() and panel.global_button.isEnabled() and panel.tree_button.isEnabled()
    panel.resize(1400, 900)
    panel.show()
    qapp.processEvents()
    panel.resize(*size)
    for _ in range(4):                                                                  # o Qt acerta as alturas na passagem seguinte
        qapp.processEvents()
    labels = [q for q in panel.controls_box.findChildren(QLabel) if q.isVisible()]
    assert {"Modelo alvo", "Instância"} <= {q.text() for q in labels}
    assert all(q.height() >= q.sizeHint().height() for q in labels)
    panel.scroll_area.verticalScrollBar().setValue(40)
    panel.display_result({"candidates": []})
    first = next(q for q in labels if q.text() == "Modelo alvo")
    assert panel.scroll_area.verticalScrollBar().value() == 0
    assert first.mapTo(panel.scroll_area.viewport(), first.rect().topLeft()).y() > 0
    panel.close()
