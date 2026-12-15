"""v3.4-b — folhas lineares esparsas sob MDL (``core/sparse_leaf_mdl.py``)."""
import inspect
import warnings

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPClassifier

from core.scientific_experiment_contract import FrozenOracle
from core.sparse_leaf_mdl import SparseLeafMDL, _fit_linear, _softmax_ref
from core.trepan_original import TrepanOriginalClassifier

warnings.filterwarnings("ignore")


def _setup(n_classes, seed=0):
    X, y = make_classification(600, 6, n_informative=4, n_redundant=0, n_classes=n_classes, n_clusters_per_class=1, random_state=seed)
    mlp = MLPClassifier((16,), max_iter=600, random_state=seed).fit(X, y)
    fo = FrozenOracle(mlp, X[:50])
    with fo.scope("tree"):
        tree = TrepanOriginalClassifier(random_state=seed, max_queries=3000).fit(X, oracle=fo)
    return X, y, fo, tree


@pytest.mark.parametrize("n_classes", [2, 3, 5])
def test_param_count_exact_and_predictions_valid(n_classes):
    X, _y, fo, tree = _setup(n_classes)
    with fo.scope("ll"):
        ll = SparseLeafMDL().fit(tree, fo)
    for t in ll.terminal_.values():
        ch = t["choice"]
        if t["kind"] == "linear":
            k = len(ch.linear.feats)
            assert 1 <= k <= 2
            assert ch.n_params == (ch.k_eff - 1) * (k + 1)
            assert ch.linear.W.shape == (k + 1, ch.k_eff - 1)          # exatamente os parâmetros livres contados
        elif ch is not None:
            assert ch.n_params == ch.k_eff - 1
    pred = ll.predict(X)
    assert set(np.unique(pred)) <= set(fo.classes_)
    assert ll.audit_["ll_linear_params"] == sum(t["choice"].n_params for t in ll.terminal_.values() if t["kind"] == "linear")


def test_oracle_queries_go_through_cache_and_are_accounted():
    _X, _y, fo, tree = _setup(3)
    before = fo.calls.get("ll", {}).get("queries", 0)
    with fo.scope("ll"):
        ll = SparseLeafMDL().fit(tree, fo)
    used = fo.calls["ll"]["queries"] - before
    s = ll.audit_["oracle_cache"]
    assert used == s["physical_rows"] > 0                          # tudo o que foi ao oráculo está contabilizado no âmbito
    assert s["logical_proba_rows"] == ll.audit_["pool_rows"]


def test_never_receives_real_labels():
    params = inspect.signature(SparseLeafMDL.fit).parameters
    assert list(params) == ["self", "tree", "oracle"]                   # nenhum argumento de rótulos reais


def test_no_acceptance_reproduces_base_tree():
    X, _y, fo, tree = _setup(3)
    ll = SparseLeafMDL(min_rows_per_param=10 ** 9, prune=False).fit(tree, fo)
    assert np.array_equal(ll.predict(X), tree.predict(X))
    assert ll.audit_["ll_linear_leaves"] == 0 and ll.audit_["nodes_pruned"] == 0


def test_deterministic():
    X, _y, fo, tree = _setup(3)
    a = SparseLeafMDL().fit(tree, fo).predict(X)
    b = SparseLeafMDL().fit(tree, fo).predict(X)
    assert np.array_equal(a, b)


def test_soft_logistic_recovers_calibrated_probabilities():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 3))
    W = np.array([[0.2, -0.3], [1.5, -0.5]])                          # intercepto + 1 variável (feature 0), 3 classes
    P = _softmax_ref(np.column_stack([np.ones(len(X)), X[:, [0]]]) @ W)
    lin = _fit_linear(X, P, (0,), ridge=0.0)
    assert np.allclose(lin.proba(X), P, atol=1e-3)                    # binário e multiclasse: alvo suave reproduzido (calibrado)


def test_binary_has_k_plus_one_params():
    _X, _y, fo, tree = _setup(2)
    ll = SparseLeafMDL().fit(tree, fo)
    for t in ll.terminal_.values():
        if t["kind"] == "linear":
            assert t["choice"].k_eff == 2 and t["choice"].n_params == len(t["choice"].linear.feats) + 1
