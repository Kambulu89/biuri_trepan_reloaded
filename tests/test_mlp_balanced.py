"""Construtor ``factory_balanced``: braço separado; abaixo de 3:1 é o ``factory``; acima, reamostragem equilibrada só do treino."""
import numpy as np
import pytest
from sklearn.datasets import make_classification

from core.mlp_balanced import balanced_resample, build_factory_balanced, imbalance_ratio
from core.scientific_experiment_contract import oracle_identity


def _data(weights, n=400, seed=1):
    X, y = make_classification(n_samples=n, n_features=8, n_informative=4, weights=weights, random_state=seed)
    return X, y


def test_below_threshold_is_exactly_the_reference_factory():
    from core.scientific_experiment_contract import ORACLE_BUILDERS
    X, y = _data([0.6, 0.4])
    assert imbalance_ratio(y) < 3
    ref = ORACLE_BUILDERS["factory"](X, y, 7)
    bal = build_factory_balanced(X, y, 7)
    assert oracle_identity(ref, X).oracle_id == oracle_identity(bal, X).oracle_id
    assert bal._resampling_audit["applied"] is False


def test_above_threshold_balances_the_training_sample_deterministically():
    X, y = _data([0.85, 0.15])
    assert imbalance_ratio(y) >= 3
    Z1, y1, a1 = balanced_resample(X, y, seed=3)
    Z2, y2, _ = balanced_resample(X, y, seed=3)
    assert np.array_equal(Z1, Z2) and np.array_equal(y1, y2)
    _, counts = np.unique(y1, return_counts=True)
    assert counts[0] == counts[1] == np.bincount(y).max() and a1["applied"]
    rows = {tuple(r) for r in X}
    assert all(tuple(r) in rows for r in Z1)                       # só linhas do treino (cópias), nada inventado


def test_balanced_oracle_differs_from_reference_when_applied():
    from core.scientific_experiment_contract import ORACLE_BUILDERS
    X, y = _data([0.85, 0.15])
    ref = ORACLE_BUILDERS["factory"](X, y, 7)
    bal = build_factory_balanced(X, y, 7)
    assert oracle_identity(ref, X).oracle_id != oracle_identity(bal, X).oracle_id


def test_registered_without_replacing_the_reference_builder():
    import core.production_training  # noqa: F401  (regista o braço)
    from core.scientific_experiment_contract import ORACLE_BUILDERS, _build_factory
    assert ORACLE_BUILDERS["factory"] is _build_factory
    assert ORACLE_BUILDERS["factory_balanced"] is build_factory_balanced


def test_string_labels_above_threshold_train_and_decode():
    """Com reamostragem o MLP passa a adam + early_stopping; rótulos de texto têm de funcionar (treino com códigos)."""
    rng = np.random.RandomState(0)
    X = rng.randn(450, 8)
    y = np.array(["a"] * 381 + ["b"] * 69, dtype=object)
    m = build_factory_balanced(X, y, 1)
    assert m._resampling_audit["applied"] and set(m.predict(X)) <= {"a", "b"}
    assert list(m.classes_) == ["a", "b"] and m.predict_proba(X).shape == (450, 2)
