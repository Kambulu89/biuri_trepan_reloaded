"""Modo AS-TREPAN v3.4.2 (experimental) e seletor do oráculo: núcleo (``core/as_trepan.py``) e GUI (offscreen).

Só fixtures sintéticas genéricas. O executor da campanha (``validation/benchmark/run_v34.py``) usa a MESMA lógica do núcleo.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).parent))

import core.as_trepan as AT  # noqa: E402
import core.benchmark.runner as RB  # noqa: E402
import core.scientific_benchmark_service as svc  # noqa: E402
from core.benchmark.semantic import GroupSemanticProvider  # noqa: E402
from core.execution_mode import ExecutionMode  # noqa: E402
from gui.benchmark_metrics import as_trepan_summary_text, comparison_results_from_as_trepan  # noqa: E402
from test_agnosticism_contract import fast_cfg  # noqa: E402


# ==================================================================================================== núcleo
def test_campaign_executor_uses_the_core_logic_and_the_same_config():
    from validation.benchmark import run_v34 as V
    for name in ("V34Runner", "v34_arms", "make_sparse_leaf", "CM", "LL_KW", "SOFT", "R_SOFT", "VERSION", "Z_MIN"):
        assert getattr(V, name) is getattr(AT, name), name
    for seed in (42, 7):
        assert AT.as_trepan_config(seed).to_dict() == V.R.benchmark_config(seed).to_dict()
    from validation.benchmark import manifest as mf
    assert (AT.EVALUATION_SCHEME, AT.EVALUATION_TEST_SIZE) == (mf.EVALUATION["scheme"], mf.EVALUATION["test_size"])


def test_oracle_builder_validates_and_restores_the_factory():
    original = RB.fit_mlp
    with pytest.raises(ValueError):
        with AT.oracle_builder("outro"):
            pass
    for kind in AT.ORACLE_CHOICES:
        with AT.oracle_builder(kind):
            assert (RB.fit_mlp is original) == (kind in (AT.ORACLE_FACTORY, AT.ORACLE_OPTIMIZED))
        assert RB.fit_mlp is original


def test_balanced_oracle_resamples_only_when_the_training_set_is_imbalanced():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y_bal, y_imb = np.arange(120) % 2, (np.arange(120) % 10 == 0).astype(int)
    with AT.oracle_builder(AT.ORACLE_FACTORY_BALANCED):
        _, info_bal = RB.fit_mlp(X, y_bal, 1)
        _, info_imb = RB.fit_mlp(X, y_imb, 1)
    assert info_bal["resampling"]["applied"] is False
    assert info_imb["resampling"]["applied"] is True and info_imb["resampling"]["class_counts_after"] == {"0": 108, "1": 108}


def test_dataset_from_arrays_numeric_path_is_direct_and_mixed_data_is_encoded():
    X = np.arange(12.0).reshape(6, 2)
    ds, names = AT.dataset_from_arrays(X, ["b", "a", "b", "a", "b", "a"], ["x", "y"], "zz")
    assert names == ["a", "b"] and list(ds.y) == [1, 0, 1, 0, 1, 0] and np.array_equal(ds.X, X) and ds.feature_names == ["x", "y"]
    _ds, _n, info = AT.dataset_from_table(X, [0, 1] * 3, ["x", "y"])
    assert info is None                                                              # numéricos limpos: sem codificação
    mixed = np.array([[1.0, "verde"], [2.0, "azul"], [np.nan, "verde"], [4.0, None], [5.0, "azul"], [6.0, "verde"]], dtype=object)
    ds2, _, info2 = AT.dataset_from_table(mixed, [0, 1] * 3, ["x", "cor"])
    assert ds2.feature_names == ["x", "x__missing", "cor", "cor__missing"]                      # 2 níveis observados ⇒ binária (azul=0, verde=1)
    assert info2["dictionary_source"] == "inferred_from_data" and info2["missing_per_attribute"] == {"x": 1, "cor": 1}
    assert np.isfinite(ds2.X).all() and ds2.X[2, :2].tolist() == [0.0, 1.0] and ds2.X[3, 2:].tolist() == [0.0, 1.0]
    assert ds2.X[0, 2:].tolist() == [1.0, 0.0] and ds2.X[1, 2:].tolist() == [0.0, 0.0]
    with pytest.raises(ValueError, match="duas classes"):
        AT.dataset_from_arrays(X, [0] * 6, ["x", "y"])
    with pytest.raises(ValueError, match="alvo"):
        AT.dataset_from_arrays(X, [0, 1, None, 1, 0, 1], ["x", "y"])


def _synthetic():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(200, 2))
    X = np.column_stack([Z[:, 0] + 0.2 * rng.normal(size=200), Z[:, 0] + 0.2 * rng.normal(size=200), Z[:, 0] - 0.1 * rng.normal(size=200),
                         Z[:, 1] + 0.2 * rng.normal(size=200), Z[:, 1] + 0.2 * rng.normal(size=200), Z[:, 1] + 0.1 * rng.normal(size=200)])
    y = (Z[:, 0] + 0.7 * Z[:, 1] > 0).astype(int) + (Z[:, 0] > 1.0)
    names = [f"s{i}" for i in range(6)]
    return X, y, names, GroupSemanticProvider({"A": names[:3], "B": names[3:]})


@pytest.fixture(scope="module")
def core_outcome():
    X, y, names, prov = _synthetic()
    ds, cls = AT.dataset_from_arrays(X, y, names, "zq_sintetico")
    return AT.run_as_trepan(ds, prov, seed=7, config=fast_cfg()), cls


def test_run_as_trepan_runs_exactly_the_requested_arms_with_one_frozen_oracle(core_outcome):
    out, _ = core_outcome
    m = out.metrics()
    assert set(m) == set(AT.GUI_ARM_IDS) and not out.result.skipped
    assert m["as_trepan"]["v34_decision"] in ("reloaded", "fallback_gate", "fallback_ineligible")
    assert len(set(out.frame["oracle_id"].dropna())) == 1                                    # um só oráculo congelado para todos
    for arm in ("trepan_original", "o_soft_ll", "as_trepan"):
        assert 0.0 <= m[arm]["fidelity"] <= 1.0 and 0.0 <= m[arm]["accuracy"] <= 1.0
    if m["as_trepan"]["v34_decision"] != "reloaded":                                        # porta rejeitou ⇒ saída = O_soft+LL
        assert np.array_equal(out.result.predictions["pred__as_trepan"], out.result.predictions["pred__o_soft_ll"])


def test_run_as_trepan_rejects_unknown_choices():
    X, y, names, prov = _synthetic()
    ds, _ = AT.dataset_from_arrays(X, y, names)
    with pytest.raises(ValueError):
        AT.run_as_trepan(ds, prov, oracle="nao_existe", config=fast_cfg())
    with pytest.raises(ValueError):
        AT.run_as_trepan(ds, prov, arms=("braço_inventado",), config=fast_cfg())


def test_presentation_only_reformats_the_runner_metrics(core_outcome):
    out, cls = core_outcome
    m = out.metrics()
    comp = comparison_results_from_as_trepan(m, "factory")
    assert set(comp["precision"]) == {"mlp", "trepan_original", "c45_j48", "o_soft_ll", "as_trepan"}
    assert "mlp" not in comp["fidelity"] and comp["fidelity"]["as_trepan"]["overall_fidelity"] == m["as_trepan"]["fidelity"]
    assert comp["precision"]["as_trepan"]["precision_macro"] == m["as_trepan"]["precision_macro"]
    text = as_trepan_summary_text(m, oracle="factory", seed=7, class_names=cls)
    assert "AS-TREPAN" in text and "O_soft+LL" in text and "observed_only" in text and "Decisão do AS-TREPAN" in text


# ==================================================================================================== GUI
@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def window(qapp):
    from gui.biuri_app_complete import BiuriApp
    w = BiuriApp()
    yield w
    w.close()


@pytest.fixture(scope="module")
def arff6(tmp_path_factory):
    X, y, names, _ = _synthetic()
    path = tmp_path_factory.mktemp("at") / "seis_sensores.arff"
    labels = ["baixo", "medio", "alto"]
    lines = ["@relation seis"] + [f"@attribute {n} numeric" for n in names] + ["@attribute class {baixo,medio,alto}", "@data"]
    lines += [",".join(f"{v:.4f}" for v in row) + f",{labels[c]}" for row, c in zip(X, y)]
    path.write_text("\n".join(lines))
    return str(path)


def _set_mode(w, mode):
    w.execution_mode_combo.setCurrentIndex(w.execution_mode_combo.findData(mode))


def test_oracle_selector_depends_on_the_mode_and_defaults_to_factory(window):
    combo = window.oracle_builder_combo
    assert window._get_execution_mode() is ExecutionMode.INTERACTIVE_EXPLORATORY
    assert not combo.isEnabled() and window._selected_oracle_builder() == "factory"
    _set_mode(window, "SCIENTIFIC_BENCHMARK")
    assert combo.isEnabled() and [combo.itemData(i) for i in range(combo.count())] == ["factory", "factory_balanced"]
    assert window._selected_oracle_builder() == "factory"
    assert window.v31_checkbox.isEnabled() and window.training_cache_checkbox.isEnabled()
    _set_mode(window, "AS_TREPAN_EXPERIMENTAL")
    assert [combo.itemData(i) for i in range(combo.count())] == ["factory", "factory_balanced", "optimized",
                                                                  "factory_balanced_calibrated", "optimized_acc"]
    assert not window.v31_checkbox.isEnabled() and not window.training_cache_checkbox.isEnabled()   # sem efeito neste modo
    combo.setCurrentIndex(combo.findData("optimized"))
    assert window._selected_oracle_builder() == "optimized"
    _set_mode(window, "SCIENTIFIC_BENCHMARK")                                  # «optimized» não existe aqui ⇒ volta à omissão
    assert window._selected_oracle_builder() == "factory"


def test_benchmark_mode_passes_the_selected_oracle_to_the_shared_service(window, arff6, monkeypatch):
    seen = []
    monkeypatch.setattr(svc, "run_scientific_benchmark", lambda df, **kw: seen.append(kw.get("oracle_builder")) or "ok")
    window.load_data_from_file(arff6)
    _set_mode(window, "SCIENTIFIC_BENCHMARK")
    window._execute_benchmark_pipeline()
    window.oracle_builder_combo.setCurrentIndex(window.oracle_builder_combo.findData("factory_balanced"))
    window._execute_benchmark_pipeline()
    assert seen == ["factory", "factory_balanced"]


def test_as_trepan_mode_requires_an_ontology(window, arff6):
    window.load_data_from_file(arff6)
    _set_mode(window, "AS_TREPAN_EXPERIMENTAL")
    window.loaded_ontology_path = None
    with pytest.raises(ValueError, match="ontologia"):
        window._execute_as_trepan_pipeline()


def test_as_trepan_mode_end_to_end_in_the_gui(window, arff6, monkeypatch):
    """Fluxo GUI completo com o runner REAL (config rápida e ontologia programática no lugar do OWL): 5 modelos nos 2 painéis, sem recálculo."""
    real = AT.run_as_trepan
    calls = {}

    def fast(dataset, ontology=None, **kw):
        calls.update(kw, ontology=ontology, n=len(dataset.y), names=list(dataset.feature_names))
        return real(dataset, _synthetic()[3], config=fast_cfg(), **kw)

    monkeypatch.setattr(AT, "run_as_trepan", fast)
    window.load_data_from_file(arff6)
    _set_mode(window, "AS_TREPAN_EXPERIMENTAL")
    window.oracle_builder_combo.setCurrentIndex(window.oracle_builder_combo.findData("factory_balanced"))
    window.loaded_ontology_path = "/caminho/ficticio.owl"
    outcome = window._execute_as_trepan_pipeline()
    assert calls["oracle"] == "factory_balanced" and calls["ontology"] == "/caminho/ficticio.owl" and calls["n"] == 200
    assert calls["names"] == [f"s{i}" for i in range(6)] and outcome.class_names

    class _Dlg:
        def close(self):
            pass
    window._on_as_trepan_finished({"outcome": outcome}, _Dlg())
    assert window.as_trepan_outcome is outcome and window.content_tabs.currentWidget() is window.metrics_tab
    viz = window.metrics_widget.metrics_visualizer
    assert {"MLP Original", "Trepan-Original", "C4.5-Nativo", "O_soft+LL", "AS-TREPAN"} <= set(viz.models_data)
    assert viz.models_data["AS-TREPAN"]["fidelity_kind"] == "oracle" and viz.models_data["MLP Original"]["fidelity_kind"] is None
    m = outcome.metrics()
    assert viz.models_data["AS-TREPAN"]["precision"] == pytest.approx(100 * m["as_trepan"]["precision_macro"])
    assert viz.models_data["O_soft+LL"]["balanced_accuracy"] == pytest.approx(100 * m["o_soft_ll"]["balanced_accuracy"])
    canvas = viz._create_bar_chart(figsize=(9, 6))                                     # os 2 painéis desenham-se com os 5 modelos
    labels = {t.get_text() for ax in canvas.figure.axes for t in ax.get_xticklabels()}
    assert {"AS-TREPAN", "O_soft+LL", "C4.5"} <= labels
    assert "AS-TREPAN v3.4.2" in window.statusBar().currentMessage()
    monkeypatch.setattr(type(window), "_execute_metrics_comparison",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("recalculou na interface")))
    window.compare_metrics()                                                           # mostra as mesmas métricas, sem recálculo
    assert window.content_tabs.currentWidget() is window.metrics_tab
    _set_mode(window, "INTERACTIVE_EXPLORATORY")
    window._clear_benchmark_view()
    assert window.as_trepan_outcome is None                                            # nunca passa para outro modo


def test_as_trepan_mode_handles_a_mixed_arff_with_missing_values(window, tmp_path, monkeypatch):
    """ARFF com numérico, nominais declarados e '?' ⇒ codificação EC11 pelas declarações do ARFF; o runner recebe uma matriz finita."""
    rng = np.random.default_rng(5)
    path = tmp_path / "misto.arff"
    lines = ["@relation misto", "@attribute idade numeric", "@attribute cor {azul,verde,vermelho}", "@attribute nivel {baixo,medio,alto}",
             "@attribute class {sim,nao}", "@data"]
    for i in range(160):
        idade = "?" if i % 9 == 0 else f"{20 + rng.integers(0, 50)}"
        cor = "?" if i % 7 == 0 else ["azul", "verde", "vermelho"][i % 3]
        lines.append(f"{idade},{cor},{['baixo', 'medio', 'alto'][(i // 3) % 3]},{'sim' if (i % 3 == 0) or (i % 5 == 0) else 'nao'}")
    path.write_text("\n".join(lines))
    real = AT.run_as_trepan
    seen = {}

    def fast(dataset, ontology=None, **kw):
        seen.update(names=list(dataset.feature_names), finite=bool(np.isfinite(dataset.X).all()))
        prov = GroupSemanticProvider({"Pessoa": [n for n in dataset.feature_names if n.startswith("idade")],
                                      "Aspeto": [n for n in dataset.feature_names if n.startswith(("cor", "nivel"))]})
        return real(dataset, prov, config=fast_cfg(), **kw)

    monkeypatch.setattr(AT, "run_as_trepan", fast)
    window.load_data_from_file(str(path))
    _set_mode(window, "AS_TREPAN_EXPERIMENTAL")
    window.loaded_ontology_path = "/caminho/ficticio.owl"
    outcome = window._execute_as_trepan_pipeline()
    assert seen["finite"] and seen["names"] == ["idade", "idade__missing", "cor__azul", "cor__verde", "cor__vermelho", "cor__missing",
                                                "nivel__baixo", "nivel__medio", "nivel__alto"]
    assert outcome.encoding["dictionary_source"] == "declared_arff" and set(outcome.encoding["missing_per_attribute"]) == {"idade", "cor"}

    class _Dlg:
        def close(self):
            pass
    window._on_as_trepan_finished({"outcome": outcome}, _Dlg())
    text = window.results_text.toPlainText()
    assert "Codificação EC11" in text and "declared_arff" in text and "AS-TREPAN" in text


# ==================================================================================================== árvores do modo AS-TREPAN
def test_captured_models_are_exactly_the_evaluated_ones(core_outcome):
    out, _ = core_outcome
    assert {"trepan_original", "c45", "o_soft_ll", "as_trepan"} <= set(out.models) and "mlp_original" not in out.models
    assert out.models["o_soft_ll"].__dict__.get("sparse_leaf_") is not None


def test_capture_does_not_change_any_result():
    X, y, names, prov = _synthetic()
    ds, _ = AT.dataset_from_arrays(X, y, names, "zq")
    out = AT.run_as_trepan(ds, prov, seed=7, config=fast_cfg())
    r = AT.V34Runner(fast_cfg())
    r.arms = [a for a in r.arms if a.arm_id in AT.GUI_ARM_IDS]
    ref = r.run(ds, prov)
    from validation.benchmark import equivalence as eq
    assert not eq.compare_frames(out.frame, ref.frame())
    assert np.array_equal(out.result.predictions.filter(like="pred__").to_numpy(), ref.predictions.filter(like="pred__").to_numpy())
    test_idx = out.result.predictions["test_row_index"].to_numpy()
    for arm in ("trepan_original", "c45", "o_soft_ll", "as_trepan"):                      # o modelo capturado reproduz o avaliado
        assert np.array_equal(np.asarray(out.models[arm].predict(ds.X[test_idx])), out.result.predictions[f"pred__{arm}"].to_numpy())


def test_linear_leaves_are_drawn_with_exact_equations():
    from core.sparse_leaf_mdl import SparseLeafMDL
    from core.scientific_experiment_contract import FrozenOracle
    from core.trepan_original import TrepanOriginalClassifier
    from gui.tree_viz.details import node_details_text, rule_path_text
    from gui.tree_viz.model import build_visualization_model
    from sklearn.neural_network import MLPClassifier
    X, y, names, _ = _synthetic()
    mlp = MLPClassifier((16,), max_iter=800, random_state=0).fit(X, y)
    fo = FrozenOracle(mlp, X[:40])
    with fo.scope("t"):
        tree = TrepanOriginalClassifier(random_state=0, max_queries=3000).fit(X, oracle=fo)
    with fo.scope("ll"):
        sl = SparseLeafMDL().fit(tree, fo)
    lin_ids = [nid for nid, t in sl.terminal_.items() if t["kind"] == "linear"]
    assert lin_ids, "o fixture tem de produzir pelo menos uma folha linear"
    tree.sparse_leaf_ = sl
    model = build_visualization_model(tree, names, ["baixo", "medio", "alto"])
    assert model.source_kind == "trepan_sparse_leaf" and model.node_count == sl.complexity()["ll_node_count"]
    assert {nid for nid, n in model.nodes.items() if n.is_leaf} == set(sl.terminal_)
    for nid in lin_ids:
        n = model.nodes[nid]
        eq = n.metadata["linear_leaf"]
        ch = sl.terminal_[nid]["choice"]
        # as equações em unidades originais reproduzem EXATAMENTE as probabilidades do modelo linear
        Z = np.column_stack([sum(lg["coefficients"][f] * X[:, names.index(f)] for f in eq["features"]) + lg["intercept"] for lg in eq["logits"]])
        E = np.exp(np.column_stack([Z, np.zeros(len(X))]))
        assert np.allclose(E / E.sum(1, keepdims=True), ch.linear.proba(X), atol=1e-9)
        assert "logit(" in node_details_text(model, nid) and "logit(" in rule_path_text(model, nid)
        assert n.display_lines()[0] == "LIN"
    del tree.sparse_leaf_
    plain = build_visualization_model(tree, names, ["baixo", "medio", "alto"])
    assert plain.source_kind == "trepan" and plain.node_count == tree.node_count_                 # sem invólucro: árvore base intacta


def test_gui_draws_the_as_trepan_trees(window, arff6, monkeypatch):
    real = AT.run_as_trepan
    monkeypatch.setattr(AT, "run_as_trepan", lambda dataset, ontology=None, **kw: real(dataset, _synthetic()[3], config=fast_cfg(), **kw))
    window.load_data_from_file(arff6)
    _set_mode(window, "AS_TREPAN_EXPERIMENTAL")
    window.loaded_ontology_path = "/caminho/ficticio.owl"
    outcome = window._execute_as_trepan_pipeline()

    class _Dlg:
        def close(self):
            pass
    window._on_as_trepan_finished({"outcome": outcome}, _Dlg())
    assert window.trepan_original_tree is outcome.models["trepan_original"] and window.c45_tree is outcome.models["c45"]
    assert "Desequilíbrio das classes" in window.results_text.toPlainText()
    window.visualize_tree()
    viz = window.tree_widget
    labels = [lbl for lbl, _ in viz.tree_options]
    assert labels[0] == "Trepan-Original" and labels[-1] == "C4.5"
    assert any(lbl.startswith("O_soft+LL") for lbl in labels) and any(lbl.startswith("AS-TREPAN (") for lbl in labels)
    for idx in range(len(labels)):
        viz.tree_combo.setCurrentIndex(idx)                                             # cada árvore desenha sem erro


def test_sidebar_tree_buttons_are_enabled_after_as_trepan_training(window, arff6, monkeypatch, tmp_path):
    """Barra lateral: «Visualizar árvore» e «Exportar árvore» ativam-se quando o treino AS-TREPAN termina (fluxo de lançamento real,
    worker síncrono); o clique abre as 4 árvores avaliadas; as ações que precisam do MLP interativo ficam desativadas com motivo."""
    import gui.biuri_app_complete as APP
    from PyQt6.QtCore import QObject, pyqtSignal
    from gui.strings import tr
    real = AT.run_as_trepan
    monkeypatch.setattr(AT, "run_as_trepan", lambda dataset, ontology=None, **kw: real(dataset, _synthetic()[3], config=fast_cfg(), **kw))
    window.load_data_from_file(arff6)
    _set_mode(window, "AS_TREPAN_EXPERIMENTAL")
    window.loaded_ontology_path = "/caminho/ficticio.owl"
    assert not window.btn_visualize_tree.isEnabled() and not window.btn_export_tree.isEnabled()   # antes do treino
    busy_seen = {}

    class _SyncWorker(QObject):
        progress = pyqtSignal(str, int, str)
        finished_ok = pyqtSignal(object)
        failed = pyqtSignal(str)
        failed_detail = pyqtSignal(str)
        stage = pyqtSignal(str)

        def __init__(self, app):
            super().__init__()
            self.app = app

        def request_cancel(self):
            pass

        def isRunning(self):
            return False

        def start(self):
            busy_seen["busy"] = self.app.audit.sm.busy and not self.app.btn_visualize_tree.isEnabled()
            self.finished_ok.emit({"outcome": self.app._execute_as_trepan_pipeline()})

    monkeypatch.setattr(APP, "ASTrepanWorker", _SyncWorker)
    window._launch_as_trepan_worker()
    assert busy_seen["busy"]                                                            # durante o treino: ocupado, botões bloqueados
    outcome = window.as_trepan_outcome
    assert outcome is not None and set(outcome.models) >= {"trepan_original", "o_soft_ll", "as_trepan", "c45"}
    assert window.btn_visualize_tree.isEnabled() and window.btn_export_tree.isEnabled()
    assert window.btn_compare_metrics.isEnabled()
    # 4.3: explicações naturais e contrafactuais passam a funcionar sobre as árvores avaliadas (``core/v4``); o resto continua a exigir o MLP interativo
    assert window.btn_natural_explanations.isEnabled() and window.btn_generate_counterfactuals.isEnabled()
    assert window.btn_export_results.isEnabled() and window.btn_report.isEnabled()             # há resultado: exportar e relatório funcionam
    for btn in (window.btn_generate_explanation, window.btn_improve_surrogate):
        assert not btn.isEnabled() and btn.toolTip() == tr("action.disabled.as_trepan")

    window.btn_visualize_tree.click()                                                   # o botão abre diretamente as 4 árvores
    assert window.content_tabs.currentWidget() is window.visualization_tab
    viz = window.tree_widget
    trees = [t for _, t in viz.tree_options]
    assert trees[0] is outcome.models["trepan_original"] and trees[-1] is outcome.models["c45"]
    assert outcome.models["o_soft_ll"] in trees and outcome.models["as_trepan"] in trees and len(trees) == 4

    idx = next(i for i, (lbl, _) in enumerate(viz.tree_options) if lbl.startswith("AS-TREPAN ("))
    viz.tree_combo.setCurrentIndex(idx)
    target = tmp_path / "arvore.png"
    monkeypatch.setattr(APP.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "")))
    assert window._as_trepan_tree_to_export()[1] is outcome.models["as_trepan"]       # exporta a árvore escolhida na visualização
    window.btn_export_tree.click()
    assert target.exists() and target.stat().st_size > 0
