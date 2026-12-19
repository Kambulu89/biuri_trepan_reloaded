"""Contratos dos Oracles opcionais O1 (factory_balanced_calibrated) e O2 (optimized_acc).

Pré-registo: docs/v3_nextgen/PREREGISTO_ORACULO_CALIBRADO.md. Só fixtures sintéticas genéricas.
"""
import numpy as np
import pytest
from sklearn.datasets import make_classification

import core.as_trepan as AT
import core.benchmark.runner as RB
from core.mlp_balanced import DEFAULT_THRESHOLD
from core.mlp_calibrated import (O2_ALPHA, O2_HIDDEN, PriorCorrectedClassifier, fit_mlp_balanced_calibrated,
                                 fit_mlp_optimized_acc, o2_candidates)
from core.scientific_experiment_contract import freeze_oracle, weights_fingerprint


def _data(n, weights, k=2, seed=0):
    X, y = make_classification(n, 8, n_informative=5, n_redundant=1, n_classes=k, weights=weights, flip_y=0.02, class_sep=1.2,
                               random_state=seed)
    return X, y


def test_o1_below_threshold_is_exactly_the_factory():
    X, y = _data(160, [0.6, 0.4])
    m1, info = fit_mlp_balanced_calibrated(X, y, 3)
    m0, _ = RB.fit_mlp(X, y, 3, 0, 3)
    assert info["calibrated"] is False and weights_fingerprint(m1) == weights_fingerprint(m0)
    assert np.array_equal(m1.predict_proba(X), m0.predict_proba(X))


def test_o1_keeps_the_profile_of_the_original_training_size():
    X, y = _data(420, [0.88, 0.12], seed=1)                 # 420 < 500 ⇒ lbfgs; sobre-amostrado passaria de 500 ⇒ adam
    from core.mlp_balanced import balanced_resample
    assert len(balanced_resample(X, y, seed=2)[1]) >= 500
    m, info = fit_mlp_balanced_calibrated(X, y, 2)
    assert info["calibrated"] is True and info["resampling"]["applied"] is True
    assert info["solver"] == "lbfgs" and info["profile_n"] == 420
    assert isinstance(m, PriorCorrectedClassifier)


def test_o1_probabilities_are_the_prior_corrected_ones():
    X, y = _data(300, [0.15, 0.25, 0.6], k=3, seed=4)
    assert max(np.bincount(y)) / min(np.bincount(y)) >= DEFAULT_THRESHOLD
    m, info = fit_mlp_balanced_calibrated(X, y, 5)
    prior = np.bincount(y) / len(y)
    raw = m.estimator_.predict_proba(X)
    expected = raw * prior / (raw * prior).sum(1, keepdims=True)
    P = m.predict_proba(X)
    assert np.allclose(P.sum(1), 1.0) and np.allclose(P, expected)
    assert np.array_equal(m.predict(X), m.classes_[np.argmax(expected, 1)])
    assert np.allclose(m.prior_, prior)                    # frequências do treino ORIGINAL, não do sobre-amostrado


def test_o1_text_labels_and_frozen_oracle():
    X, y = _data(240, [0.85, 0.15], seed=6)
    y_txt = np.where(y == 1, "raro", "comum")
    m, _ = fit_mlp_balanced_calibrated(X, y_txt, 1)
    assert set(m.predict(X)) <= {"raro", "comum"} and list(m.classes_) == ["comum", "raro"]
    fo = freeze_oracle(m, X, builder="test")
    assert np.array_equal(fo.predict(X[:10]), m.predict(X[:10]))
    with pytest.raises(Exception):
        fo.fit(X, y_txt)


def test_o2_grid_is_the_preregistered_one_and_selection_is_deterministic():
    small = o2_candidates(200, 8, 2, 1.0, 0)
    assert len(small) == len(O2_HIDDEN) * len(O2_ALPHA) and {c["solver"] for c in small} == {"lbfgs"}   # n<500: solvers coincidem
    big = o2_candidates(900, 8, 2, 1.0, 0)
    assert len(big) == 2 * len(O2_HIDDEN) * len(O2_ALPHA) and {c["solver"] for c in big} == {"adam", "lbfgs"}
    X, y = _data(150, [0.5, 0.5], seed=8)
    m1, i1 = fit_mlp_optimized_acc(X, y, 7)
    m2, i2 = fit_mlp_optimized_acc(X, y, 7)
    assert i1["chosen"] == i2["chosen"] and i1["selection"] == "grid_inner_cv_accuracy" and i1["grid_size"] == 20
    assert np.array_equal(m1.predict_proba(X), m2.predict_proba(X))


def test_o2_selects_with_training_data_only(monkeypatch):
    X, y = _data(150, [0.5, 0.5], seed=9)
    seen = []
    import core.mlp_calibrated as MC
    real = MC._pipeline

    def spy(p):
        pipe = real(p)
        fit = pipe.fit

        def fit_rec(Xf, yf):
            seen.append(len(Xf))
            return fit(Xf, yf)
        pipe.fit = fit_rec
        return pipe
    monkeypatch.setattr(MC, "_pipeline", spy)
    fit_mlp_optimized_acc(X, y, 0)
    assert max(seen) == len(X)                             # nunca recebe nada além do treino entregue


def test_existing_oracles_are_unchanged_by_the_new_options():
    X, y = _data(200, [0.9, 0.1], seed=10)
    base, _ = RB.fit_mlp(X, y, 1, 0, 3)
    for kind in (AT.ORACLE_FACTORY_BALANCED_CALIBRATED, AT.ORACLE_OPTIMIZED_ACC):
        with AT.oracle_builder(kind):
            pass
    again, _ = RB.fit_mlp(X, y, 1, 0, 3)
    assert weights_fingerprint(base) == weights_fingerprint(again)
    with AT.oracle_builder(AT.ORACLE_FACTORY_BALANCED):
        _, info = RB.fit_mlp(X, y, 1)
    assert info["oracle_builder"] == AT.ORACLE_FACTORY_BALANCED


@pytest.mark.parametrize("kind", ["factory_balanced_calibrated", "optimized_acc"])
def test_new_oracles_run_end_to_end_through_the_as_trepan_runner(kind):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_agnosticism_contract import fast_cfg
    X, y = _data(260, [0.82, 0.18], seed=11)
    ds, _ = AT.dataset_from_arrays(X, y, [f"f{i}" for i in range(X.shape[1])], "sintetico")
    out = AT.run_as_trepan(ds, None, seed=3, oracle=kind, config=fast_cfg(), arms=("mlp_original", "c45", "trepan_original", "o_soft_ll"))
    m = out.metrics()
    assert {"mlp_original", "c45", "trepan_original", "o_soft_ll"} <= set(m)
    assert out.oracle == kind and 0.0 <= m["trepan_original"]["fidelity"] <= 1.0
    assert RB.fit_mlp.__module__ == "core.benchmark.runner"                        # o Oracle de omissão é reposto


def test_c45_does_not_depend_on_the_oracle_choice():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_agnosticism_contract import fast_cfg
    X, y = _data(220, [0.8, 0.2], seed=12)
    ds, _ = AT.dataset_from_arrays(X, y, [f"f{i}" for i in range(X.shape[1])], "sintetico")
    runs = {k: AT.run_as_trepan(ds, None, seed=5, oracle=k, config=fast_cfg(), arms=("mlp_original", "c45")).metrics()
            for k in ("factory", "factory_balanced_calibrated", "optimized_acc")}
    keys = ("accuracy", "balanced_accuracy", "macro_f1", "node_count")
    assert len({tuple(r["c45"][k] for k in keys) for r in runs.values()}) == 1         # rótulos reais só ⇒ C4.5 idêntico
