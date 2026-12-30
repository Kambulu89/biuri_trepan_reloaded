"""Integração da camada de auditoria no BiuriApp real (offscreen, sem treino pesado)."""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from core.experiment_result import ExperimentState as S  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def arff(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "small.arff"
    lines = ["@relation small", "@attribute a numeric", "@attribute b numeric", "@attribute class {neg,pos}", "@data"]
    for _ in range(60):
        a, b = rng.normal(size=2)
        lines.append(f"{a:.3f},{b:.3f},{'pos' if a + b > 0 else 'neg'}")
    path.write_text("\n".join(lines))
    return str(path)


@pytest.fixture()
def window(qapp):
    from gui.biuri_app_complete import BiuriApp
    w = BiuriApp()
    yield w
    w.close()


def test_audit_tab_exists_and_initial_state_has_no_data(window):
    tabs = [window.content_tabs.tabText(i) for i in range(window.content_tabs.count())]
    assert any("Auditoria" in t for t in tabs)
    assert window.audit.sm.state == S.NO_DATA
    assert window.btn_load_data.isEnabled()
    for btn in (window.btn_train_model, window.btn_generate_explanation, window.btn_visualize_tree,
                window.btn_compare_metrics, window.btn_export_results, window.btn_export_tree):
        assert not btn.isEnabled() and btn.toolTip()


def test_loading_data_updates_state_buttons_and_dataset_info(window, arff):
    window.load_data_from_file(arff)
    assert window.audit.sm.state == S.DATA_LOADED
    assert window.btn_train_model.isEnabled() and not window.btn_visualize_tree.isEnabled()
    info = window.dataset_info
    assert info["rows"] == 60 and info["features"] == 2 and info["classes"] == 2 and info["name"] == "small.arff"
    assert window.dataset_fingerprint and len(window.dataset_fingerprint) == 16


def test_export_buttons_are_separate_actions(window):
    assert window.btn_export_results is not window.btn_export_tree
    assert "dados" in window.btn_export_results.text() and "imagem" in window.btn_export_tree.text()


def test_bias_weight_change_marks_trained_result_stale(window, arff):
    window.load_data_from_file(arff)
    window.audit.on_training_started()
    window.mlp_model = object()
    window.trepan_original_tree = window.trepan_reloaded_tree = object()
    window.trepan_original_audit = {"node_count": 5}
    window.trepan_reloaded_audit = {"node_count": 5}
    window.audit.on_training_finished()
    window.audit.on_metrics_finished()
    assert window.audit.sm.state == S.RESULTS_READY and not window.audit.result.stale
    window._apply_onto_bias_weight(0.9)
    assert window.audit.result.stale and "stale.config_changed" in window.audit.result.stale_reasons
    assert "DESATUALIZADOS" in window.audit_panel.stale_banner.text()
    window.load_data_from_file(arff)  # novo dataset: o resultado anterior continua marcado como stale
    assert window.audit.result.stale and window.audit.sm.state == S.DATA_LOADED


def test_structured_failure_shows_id_and_keeps_buttons_usable(window, arff, monkeypatch):
    shown = []
    monkeypatch.setattr(type(window), "_show_structured_error", lambda self, msg: shown.append(msg))
    window.load_data_from_file(arff)
    eid = window.audit.on_training_started()
    window._pending_failure_detail = "Traceback (most recent call last):\nValueError: boom"

    class Dlg:
        def close(self):
            pass

    window._on_training_failed("boom", Dlg())
    assert shown and shown[0].experiment_id == eid and "ValueError" in shown[0].details
    assert eid in window.audit_panel.error_banner.text()
    assert window.btn_train_model.isEnabled() and window.audit.sm.state == S.DATA_LOADED


def test_training_worker_emits_failure_detail_before_failed(qapp):
    from gui.training_worker import TrainingWorker
    order = []

    class Boom:
        def _execute_training_pipeline(self, *a, **k):
            raise RuntimeError("falhou")

    from core.training_config import enforce_scientific_preset
    w = TrainingWorker(Boom(), _preset())
    w.failed_detail.connect(lambda m, tb: order.append(("detail", m, "RuntimeError" in tb)))
    w.failed.connect(lambda m: order.append(("failed", m)))
    w.run()
    assert order == [("detail", "falhou", True), ("failed", "falhou")]


def _preset():
    from core.training_config import enforce_scientific_preset
    return enforce_scientific_preset(use_cache=False)


def test_metrics_widget_never_shows_zero_fidelity_for_models_without_oracle(qapp):
    from gui.biuri_app_complete import MetricsComparisonWidget
    w = MetricsComparisonWidget()
    block = {"accuracy": .9, "precision_macro": .9, "f1_macro": .9, "balanced_accuracy": .9}
    w.update_comparison_results({
        "precision": {"mlp": block, "trepan_original": block, "c45_j48": block},
        "fidelity": {"trepan_original": {"overall_fidelity": .95, "fidelity_reference": "mlp_original"},
                     "c45_j48": {"overall_fidelity": .8, "fidelity_reference": "mlp_original"}},
        "model_info": {"n_test_samples": 40}})
    data = w.metrics_visualizer.models_data
    assert data["MLP Original"]["fidelity_kind"] is None
    assert data["Trepan-Original"]["fidelity_kind"] == "oracle"
    assert data["C4.5-Nativo"]["fidelity_kind"] == "agreement"
    from gui.result_presenter import fidelity_label_text
    assert fidelity_label_text(None, None).startswith("Fidelity: Não aplicável")
    assert fidelity_label_text("agreement", 80.0).startswith("Concordância com o MLP (diagnóstico)")
    assert fidelity_label_text("oracle", 95.0) == "Fidelity: 95.0%"


def test_comparison_chart_has_no_gate_banner_title_annotations_or_legend(qapp):
    """Elementos removidos a pedido: título geral, prefixo em espanhol, anotações vs C4.5 e legenda do baseline."""
    from gui.pyqt_metrics_visualizer import MetricsVisualizer
    v = MetricsVisualizer()
    for name, prec, fid, kind in (("MLP Original", 93.0, 0, None), ("Trepan-Original", 94.4, 97.8, "oracle"),
                                  ("C4.5-Nativo", 89.0, 0, "agreement"), ("Trepan-Reloaded", 93.0, 100.0, "oracle")):
        v.add_model_data(name, prec, fid, accuracy=prec, sample_size=45, fidelity_kind=kind)
    res = v._create_bar_chart()
    fig = getattr(res, "figure", res)
    texts = [t.get_text() for ax in fig.axes for t in ax.texts] + [ax.get_title() for ax in fig.axes]
    joined = " ".join(texts)
    for forbidden in ("OK C4.5", "ABAIXO", "pp)", "Baseline C4.5", "Comparación de Métricas", "Precisão Macro /"):
        assert forbidden not in joined, forbidden
    assert fig._suptitle is None or not fig._suptitle.get_text()
    assert all(ax.get_legend() is None for ax in fig.axes)
    assert "Precision" in texts and "Precision Macro" not in texts and "93.0%" in texts and "94.4%" in texts


def test_comparison_dialog_no_longer_builds_the_c45_gate_banner():
    import inspect
    from gui.pyqt_metrics_visualizer import MetricsVisualizer
    src = inspect.getsource(MetricsVisualizer._show_comparison_chart)
    assert "_c45_gate_summary_text" not in src and "gate_label" not in src


def _chart_with_c45(qapp):
    from gui.pyqt_metrics_visualizer import MetricsVisualizer
    v = MetricsVisualizer()
    for name, prec, fid, kind in (("MLP Original", 93.0, 0, None), ("Trepan-Original", 94.4, 97.8, "oracle"),
                                  ("C4.5-Nativo", 89.0, 0, "agreement"), ("Trepan-Reloaded", 93.0, 100.0, "oracle")):
        v.add_model_data(name, prec, fid, accuracy=prec, sample_size=45, fidelity_kind=kind)
    return v, v._create_bar_chart()


def test_visual_labels_show_c45_and_precision_without_changing_the_values(qapp):
    """Pedido visual: «C4.5-Nativo» → «C4.5» e «Precision Macro/Precisão Macro» → «Precision»; os valores e as chaves internas ficam iguais."""
    v, res = _chart_with_c45(qapp)
    fig = getattr(res, "figure", res)
    ax1 = fig.axes[0]
    ticks = [t.get_text() for t in ax1.get_xticklabels()]
    assert "C4.5" in ticks and not any("Nativo" in t for t in ticks)
    assert ax1.get_title() == "Precision" and ax1.get_ylabel() == "Precision (%)"
    assert [round(p.get_height(), 1) for p in ax1.patches] == [93.0, 89.0, 94.4, 93.0]
    assert "C4.5-Nativo" in v.models_data                                                   # a chave interna não muda


def test_chart_image_can_be_downloaded(qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog, QMessageBox
    v, res = _chart_with_c45(qapp)
    out = tmp_path / "comparacao.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(out), "PNG (*.png)")))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))
    assert v._download_chart_image(res) == str(out)
    assert out.exists() and out.stat().st_size > 5000 and out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: ("", "")))
    assert v._download_chart_image(res) is None                                              # cancelar não grava nada


def test_counterfactual_combo_shows_c45_but_keeps_the_internal_model_name(qapp):
    from gui.counterfactual_panel import CounterfactualPanel
    panel = CounterfactualPanel()
    panel.configure(n_instances=3, class_labels={0: "a", 1: "b"}, available_models=["MLP Original", "C4.5-Nativo"], dataset_name="d")
    texts = [panel.model_combo.itemText(i) for i in range(panel.model_combo.count())]
    assert "C4.5" in texts and "C4.5-Nativo" not in texts
    panel.model_combo.setCurrentIndex(texts.index("C4.5"))
    assert panel.options()["target_model"] == "C4.5-Nativo"


def test_comparison_chart_does_not_show_ontological_mlp(qapp):
    """Pedido: o gráfico de comparação não mostra o MLP Ontológico; os restantes valores e os dados internos não mudam."""
    from gui.pyqt_metrics_visualizer import MetricsVisualizer
    v = MetricsVisualizer()
    for name, prec, fid, kind in (("MLP Original", 66.6, 0, None), ("MLP Ontológico", 74.8, 0, None),
                                  ("C4.5-Nativo", 81.6, 0, "agreement"), ("Trepan-Original", 69.2, 81.3, "oracle"),
                                  ("Trepan-Reloaded", 75.4, 81.3, "oracle")):
        v.add_model_data(name, prec, fid, accuracy=prec, sample_size=45, fidelity_kind=kind)
    fig = getattr(v._create_bar_chart(), "figure", None)
    ticks = [t.get_text() for ax in fig.axes for t in ax.get_xticklabels()]
    assert not any("Ontol" in t for t in ticks), ticks
    assert [round(p.get_height(), 1) for p in fig.axes[0].patches] == [66.6, 81.6, 69.2, 75.4]
    assert "MLP Ontológico" in v.models_data


def test_comparison_chart_has_two_panels_in_the_requested_order(qapp):
    """Dois painéis: Precision (MLP, C4.5, Original, Reloaded e extras) e Fidelidad, com uma só barra «Trepan-Reloaded», amarela (com OWL se correu). Balanced Accuracy e Macro-F1 ficam nos dados (cartões e resumo)."""
    from gui.pyqt_metrics_visualizer import MetricsVisualizer
    rows = (("MLP Original", 93.0, 0, None, 91.0, 92.0), ("Trepan-Original", 94.4, 97.8, "oracle", 93.5, None),
            ("C4.5-Nativo", 89.0, 0, "agreement", 88.0, 87.5), ("{}", 95.0, 99.0, "oracle", 92.2, 91.9))
    owl = "Trepan-Reloaded (v4) + OWL"
    for reloaded, extra, at in (("Trepan-Reloaded", None, 0), ("Trepan-Reloaded (v4)", None, 0), ("Trepan-Reloaded (v4)", owl, 0), ("Trepan-Reloaded (v4)", owl, 4)):
        v = MetricsVisualizer()
        data = [(r[0].format(reloaded), *r[1:]) for r in rows]
        if extra:
            data.insert(at, (extra, 90.0, 85.0, "oracle", 90.1, 90.2))                     # pior do que a base: a regra não escolhe o melhor
        for name, prec, fid, kind, ba, f1 in data:
            v.add_model_data(name, prec, fid, accuracy=prec, sample_size=45, fidelity_kind=kind, balanced_accuracy=ba, macro_f1=f1)
        fig = v._create_bar_chart().figure
        assert [ax.get_title() for ax in fig.axes] == ["Precision", "Fidelidad"]
        top, bottom = fig.axes
        ticks = lambda ax: [t.get_text() for t in ax.get_xticklabels()]
        assert ticks(top) == ["MLP Original", "C4.5", "Trepan-Original", "Trepan-Reloaded"]
        assert [round(p.get_height(), 1) for p in top.patches] == [93.0, 89.0, 94.4, 90.0 if extra else 95.0]
        assert ticks(bottom) == ["Trepan-Original", "Trepan-Reloaded"]
        assert [round(p.get_height(), 1) for p in bottom.patches] == [97.8, 85.0 if extra else 99.0]
        assert all(ax.patches[-1].get_facecolor() == (1.0, 1.0, 0.0, 1.0) for ax in fig.axes)
        assert [p.get_x() for p in bottom.patches] == [p.get_x() for p in top.patches][2:]  # cada TREPAN na mesma coluna dos dois painéis
        assert set(v.models_data) == {d[0] for d in data}                                    # os dados das duas variantes não se perdem
        assert all(ax.get_legend() is None for ax in fig.axes)
        assert v.models_data["C4.5-Nativo"]["balanced_accuracy"] == 88.0 and v.models_data["C4.5-Nativo"]["macro_f1"] == 87.5
