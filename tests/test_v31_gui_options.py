"""v3.1 na GUI: opção explícita, desligada por omissão (nada muda); ligada aplica O_soft ao Original e R_soft + porta ao Reloaded."""
from __future__ import annotations

import os

import numpy as np
import pytest

from core.v31_options import V31Options, gate_folds, lambda0_gate, resolve


def test_disabled_by_default_changes_nothing():
    o = V31Options()
    assert o.enabled is False and o.original_kwargs() == {} and o.reloaded_kwargs() == {} and o.onto_weight_source() == "prefix"
    assert resolve(None) == V31Options()


def test_enabled_kwargs_follow_the_preregistration():
    o = V31Options(enabled=True)
    assert o.original_kwargs() == {"hybrid_gain_eta0": 0.5, "hybrid_gain_n0": None}
    assert o.reloaded_kwargs() == {"hybrid_gain_eta0": 0.5, "hybrid_gain_n0": None, "semantic_calibration": "bounded",
                                   "semantic_lambda_cap": 0.40, "semantic_lambda_schedule": "depth_decay",
                                   "semantic_lambda_gamma": 0.7, "mirror_when_no_semantic_effect": False}
    assert o.onto_weight_source() == "ontology_content"
    assert V31Options(enabled=True, b1_content_weights=False).onto_weight_source() == "prefix"
    with pytest.raises(ValueError):
        V31Options(gamma=0.0)


@pytest.mark.parametrize("lam_better, expect0", [(True, False), (False, True), (None, False)])
def test_gate_decision_rule(lam_better, expect0):
    y = np.repeat([0, 1], 30)
    X = np.arange(60, dtype=float)[:, None]

    def fit_predict(tr, va, lam):
        good = y[va]
        bad = 1 - y[va]
        if lam_better is None:                         # empate ⇒ mantém λ
            return good
        return good if (lam > 0) == lam_better else bad

    g = lambda0_gate(fit_predict, X, y, lambda Z: y[np.asarray(Z[:, 0], dtype=int)], k=3, seed=1)
    assert g["use_lambda0"] is expect0 and g["semantic_lambda_effective"] == (0.0 if expect0 else 1.0)
    assert g["test_used"] is False and sum(f["n_val"] for f in g["folds"]) == 60
    assert gate_folds(y, 3, 1)[1] is True


def _core_extractor(v31):
    from core.trepan_reloaded_extractor import TrepanReloadedExtractor
    rng = np.random.default_rng(123)
    base = rng.normal(size=(120, 2))
    X = np.column_stack([base, base[:, 0] + base[:, 1]])
    y = (X[:, 2] > 0).astype(int)

    class Oracle:
        n_features_in_ = 3
        classes_ = np.array([0, 1])

        def predict(self, rows):
            return (np.asarray(rows, dtype=float)[:, 2] > 0).astype(int)

        def predict_proba(self, rows):
            p = self.predict(rows)
            return np.column_stack([1 - p, p]).astype(float)

    class Processor:
        is_fitted_ = True

        def transform_matrix(self, base_rows, base_names):
            base_rows = np.asarray(base_rows, dtype=float)
            return np.column_stack([base_rows, base_rows[:, 0] + base_rows[:, 1]]), ['a', 'b', 'onto_sum']

        def prune_semantically_incoherent_rules(self, rules, *args, **kwargs):
            return rules, []

    ex = TrepanReloadedExtractor(ontology=object())
    if v31 is not None:
        ex.set_v31_options(v31)
    ex.ontology_processor = Processor()
    ex.feature_semantics = {0: {'semantic_group': 'base', 'mapping_score': 0.0}, 1: {'semantic_group': 'base', 'mapping_score': 0.0},
                            2: {'semantic_group': 'ontology', 'mapping_score': 1.0, 'ontology_derived': True, 'split_priority': 1.2}}
    ex._matrix_feature_names = ['a', 'b', 'onto_sum']
    ex._base_feature_names = ex._original_feature_names = ['a', 'b']
    ex._X_augmented_reference = X
    ex._training_limits = {'canonical_max_nodes': 7, 'canonical_max_depth': 3, 'historical_min_sample': 150,
                           'historical_max_queries': 600, 'canonical_m_of_n_max_n': 2}
    ex._validate_semantic_coherence = lambda *a, **k: {'issues': [], 'warnings': [], 'total_nodes': 0, 'validated_nodes': 0}
    ex._extract_historical_reloaded_core(labeling_oracle=Oracle(), mlp_model=Oracle(), X_train_augmented=X[:90], y_train_real=y[:90],
                                         X_eval=X[90:], y_eval_real=y[90:], tree_feature_names=['a', 'b', 'onto_sum'],
                                         base_feature_names=['a', 'b'], class_names=['não', 'sim'], sample_size=400)
    return ex, X


def test_reloaded_extractor_disabled_is_identical_to_no_option():
    ex0, X = _core_extractor(None)
    ex1, _ = _core_extractor(V31Options(enabled=False))
    assert np.array_equal(ex0.explainer_tree.predict(X), ex1.explainer_tree.predict(X))
    assert ex0.v31_audit_ == ex1.v31_audit_ == {"enabled": False}
    assert ex1.onto_weight_source == "prefix"
    t = ex1.explainer_tree
    assert t.hybrid_gain_eta0 == 0.0 and t.semantic_calibration is None and t.semantic_lambda_schedule is None


def test_set_v31_options_switches_b1_source_and_original_extractor():
    from core.trepan_reloaded_extractor import TrepanReloadedExtractor
    ex = TrepanReloadedExtractor(ontology=None)
    ex.set_v31_options(V31Options(enabled=True))
    assert ex.onto_weight_source == "ontology_content" and ex._original_extractor.v31_options.enabled
    ex.set_v31_options(None)
    assert ex.onto_weight_source == "prefix" and ex.v31_options == V31Options()


def test_reloaded_extractor_enabled_applies_r_soft_and_gate():
    # O B1 precisa de um OntologyProcessor ajustado (coberto em test_b1_onto_content_weights.py); este harness isola o núcleo.
    ex, _ = _core_extractor(V31Options(enabled=True, b1_content_weights=False))
    t, a = ex.explainer_tree, ex.v31_audit_
    assert a["enabled"] is True and a["onto_weight_source"] == "prefix"
    assert (t.hybrid_gain_eta0, t.hybrid_gain_n0, t.semantic_calibration, t.semantic_lambda_cap) == (0.5, None, "bounded", 0.40)
    assert (t.semantic_lambda_schedule, t.semantic_lambda_gamma, t.mirror_when_no_semantic_effect) == ("depth_decay", 0.7, False)
    g = a["gate"]
    assert g["test_used"] is False and g["k"] == 3 and sum(f["n_val"] for f in g["folds"]) == 90      # só as 90 linhas de treino
    assert t.semantic_lambda == g["semantic_lambda_effective"] and g["use_lambda0"] == (g["score_lambda"] < g["score_lambda0"])


def test_original_extractor_gets_o_soft_only_when_enabled():
    from core.trepan_original import TrepanOriginalExtractor
    kw = dict(training_limits={"max_queries": 500, "max_nodes": 7, "max_depth": 3, "min_sample": 100}, sample_size=100, n_train=50)
    e = TrepanOriginalExtractor()
    c0 = e._build_classifier(**kw)
    e.v31_options = V31Options(enabled=False)
    c1 = e._build_classifier(**kw)
    e.v31_options = V31Options(enabled=True)
    c2 = e._build_classifier(**kw)
    assert c0.get_params() == c1.get_params()
    assert c2.hybrid_gain_eta0 == 0.5 and c2.hybrid_gain_n0 is None
    assert {k: v for k, v in c2.get_params().items() if not k.startswith("hybrid_gain")} == \
           {k: v for k, v in c0.get_params().items() if not k.startswith("hybrid_gain")}


def test_gui_checkbox_exists_and_is_off_by_default():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])  # noqa: F841
    from gui.biuri_app_complete import BiuriApp
    w = BiuriApp()
    try:
        assert w.v31_checkbox.isChecked() is False
        assert "v3.1" in w.v31_checkbox.text()
    finally:
        w.close()


def test_gate_exact_tie_is_never_decided_by_rounding():
    # Mesmas pontuações por dobra em ordem diferente: em vírgula flutuante as médias diferem (≈1e-16); em aritmética exata empatam ⇒ mantém λ.
    n, correct = 35, {1.0: (28, 28, 34), 0.0: (34, 28, 28)}
    assert float(np.mean([2 * c / n for c in correct[1.0]])) != float(np.mean([2 * c / n for c in correct[0.0]]))
    y = np.repeat([0, 1, 2], 35)
    folds, _ = gate_folds(y, 3, 7)
    fold_of = {tuple(sorted(va)): i for i, (_, va) in enumerate(folds)}

    def fit_predict(tr, va, lam):
        k = correct[lam][fold_of[tuple(sorted(va))]]
        p = y[va].copy()
        p[k:] = (p[k:] + 1) % 3                                     # exatamente k acertos (em accuracy e em fidelidade)
        return p

    g = lambda0_gate(fit_predict, np.arange(len(y), dtype=float)[:, None], y, lambda Z: y[np.asarray(Z[:, 0], dtype=int)], k=3, seed=7)
    assert g["tie"] is True and g["use_lambda0"] is False and g["semantic_lambda_effective"] == 1.0
