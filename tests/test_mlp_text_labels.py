"""Rótulos de texto no MLP de produção: numéricos ficam iguais a antes; texto funciona acima do limiar (adam + early stopping)
e, abaixo dele, dá as mesmas previsões que o caminho antigo."""
import numpy as np

from core.mlp_labels import factory_builder, fit_text_label_safe, labels_are_numeric
from core.scientific_experiment_contract import ORACLE_BUILDERS, oracle_identity


def _xy(n, labels, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, 8)
    y_int = (X[:, 0] + 0.5 * X[:, 1] + rng.randn(n) * 0.5 > 0.4).astype(int)
    return X, np.asarray(labels, dtype=object)[y_int] if labels is not None else y_int


def test_detects_numeric_and_text_labels():
    assert labels_are_numeric(np.array([0, 1, 1])) and labels_are_numeric(np.array([0.0, 1.0]))
    assert not labels_are_numeric(np.array(["NO", "Si"], dtype=object)) and not labels_are_numeric(np.array(["a", "b"]))


def test_numeric_labels_are_bit_identical_to_the_reference_factory():
    X, y = _xy(900, None)
    ref = ORACLE_BUILDERS["factory"](X, y, 3)
    new = fit_text_label_safe(factory_builder, X, y, 3)
    assert type(new) is type(ref)
    assert oracle_identity(ref, X).oracle_id == oracle_identity(new, X).oracle_id


def test_text_labels_small_sample_give_the_same_predictions_as_before():
    X, y = _xy(300, ["NO", "Si"])
    old = ORACLE_BUILDERS["factory"](X, y, 3)          # funcionava (lbfgs)
    new = fit_text_label_safe(factory_builder, X, y, 3)
    assert list(new.classes_) == list(old.classes_) == ["NO", "Si"]
    assert np.array_equal(new.predict(X), old.predict(X))
    assert np.allclose(new.predict_proba(X), old.predict_proba(X))


def test_text_labels_large_sample_now_train():
    X, y = _xy(900, ["NO", "Si"])
    try:
        ORACLE_BUILDERS["factory"](X, y, 3)
        old_failed = False
    except TypeError:
        old_failed = True
    assert old_failed                                   # o defeito que esta correção resolve (scikit-learn 1.6.1)
    new = fit_text_label_safe(factory_builder, X, y, 3)
    assert set(new.predict(X)) <= {"NO", "Si"} and new.predict_proba(X).shape == (900, 2)
