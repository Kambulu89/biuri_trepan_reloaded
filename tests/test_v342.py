"""v3.4.2 (emenda E3/E4): thresholds dos literais conceituais por irmão e poda MDL sem folhas constantes."""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPClassifier

from core.scientific_experiment_contract import FrozenOracle
from core.sparse_leaf_mdl import SparseLeafMDL
from core.trepan_original import TrepanOriginalClassifier
from core.trepan_reloaded_historical import TrepanReloadedClassifier
from validation.benchmark import run_v34 as V

warnings.filterwarnings("ignore")


def _data(n_features=12, seed=3):
    X, y = make_classification(600, n_features, n_informative=8, n_redundant=0, n_classes=3, n_clusters_per_class=1,
                               random_state=seed)
    mlp = MLPClassifier((16,), max_iter=600, random_state=seed).fit(X, y)
    return X, mlp


GROUPS = ["g1"] * 4 + ["g2"] * 4 + ["g3"] * 4


def _fit(X, mlp, **kw):
    return TrepanReloadedClassifier(random_state=3, max_queries=3000, **kw).fit(X, oracle=mlp, semantic_feature_groups=GROUPS)


# ---------------------------------------------------------------- E3
def test_thresholds_option_validated_and_default_is_v341():
    assert TrepanReloadedClassifier().conceptual_mofn_thresholds == "original_pool"
    X, mlp = _data()
    with pytest.raises(ValueError):
        _fit(X, mlp, conceptual_mofn=True, conceptual_mofn_thresholds="x")


def test_thresholds_option_without_flag_has_no_effect():
    X, mlp = _data()
    a = _fit(X, mlp)
    b = _fit(X, mlp, conceptual_mofn_thresholds="per_sibling")
    assert np.array_equal(a.predict(X), b.predict(X))
    assert a.membership_queries_ == b.membership_queries_ and a.node_count_ == b.node_count_


def test_best_oriented_literal_matches_original_pool_for_top_features():
    """Para uma feature que o Original avalia no nó, o literal por irmão é exatamente o melhor literal do pool do Original."""
    X, mlp = _data()
    t = _fit(X, mlp, conceptual_mofn=True, conceptual_mofn_rule="aligned")
    y = mlp.predict(X)
    best = {}
    for _s, lit in t._candidate_literals(X, y):
        best.setdefault((int(lit.feature), bool(lit.greater)), lit)
    assert best
    for (j, g), lit in best.items():
        mine = t._best_oriented_literal(X, y, j, g)
        assert mine is not None and (mine.feature, mine.greater) == (lit.feature, lit.greater)
        assert mine.threshold == pytest.approx(lit.threshold, abs=1e-12)


def test_per_sibling_creates_candidates_outside_feature_budget():
    """Com max_features_per_node=1 o pool do Original quase não cobre os irmãos: ``original_pool`` perde literais, ``per_sibling`` não."""
    X, mlp = _data()
    kw = dict(conceptual_mofn=True, conceptual_mofn_rule="aligned", max_features_per_node=1)
    pool = _fit(X, mlp, **kw).conceptual_mofn_audit_
    sib = _fit(X, mlp, conceptual_mofn_thresholds="per_sibling", **kw).conceptual_mofn_audit_
    assert pool["groups_accepted"] > 0
    assert pool["literals_missing"] > 0 and pool["families_lt2_literals"] > 0
    assert sib["literals_missing"] <= pool["literals_missing"] and sib["candidates"] > pool["candidates"]
    assert sib["thresholds"] == "per_sibling"


def test_per_sibling_deterministic():
    X, mlp = _data()
    kw = dict(conceptual_mofn=True, conceptual_mofn_rule="aligned", conceptual_mofn_thresholds="per_sibling")
    a, b = _fit(X, mlp, **kw), _fit(X, mlp, **kw)
    assert np.array_equal(a.predict(X), b.predict(X)) and a.conceptual_mofn_audit_ == b.conceptual_mofn_audit_


# ---------------------------------------------------------------- E4
def _tree(n_classes, seed=0):
    X, y = make_classification(600, 6, n_informative=4, n_redundant=0, n_classes=n_classes, n_clusters_per_class=1, random_state=seed)
    mlp = MLPClassifier((16,), max_iter=600, random_state=seed).fit(X, y)
    fo = FrozenOracle(mlp, X[:50])
    with fo.scope("tree"):
        tree = TrepanOriginalClassifier(random_state=seed, max_queries=3000).fit(X, oracle=fo)
    return X, fo, tree


@pytest.mark.parametrize("k", [2, 3])
def test_no_constant_prune_never_creates_constant_terminals(k):
    X, fo, tree = _tree(k)
    ll = SparseLeafMDL(prune_to_constant=False).fit(tree, fo)
    leaf_ids = {n.node_id for n in tree.iter_nodes() if n.is_leaf}
    for nid, t in ll.terminal_.items():
        if nid not in leaf_ids:                                    # nó interno tornado terminal ⇒ só pode ser linear
            assert t["kind"] == "linear"
    assert all(t["kind"] in ("base", "linear") for t in ll.terminal_.values())


def test_no_constant_prune_default_unchanged_and_blocked_counted():
    X, fo, tree = _tree(3)
    a = SparseLeafMDL().fit(tree, fo)
    b = SparseLeafMDL(prune_to_constant=True).fit(tree, fo)
    assert np.array_equal(a.predict(X), b.predict(X)) and a.complexity() == b.complexity()
    assert a.audit_["constant_prunes_blocked"] == 0
    c = SparseLeafMDL(prune_to_constant=False).fit(tree, fo)
    const_prunes = sum(1 for t in a.terminal_.values() if t["kind"] == "constant")
    if const_prunes:
        assert c.audit_["constant_prunes_blocked"] > 0


def test_support_blocks_all_and_no_constant_prune_reproduces_base_tree():
    X, fo, tree = _tree(3)
    ll = SparseLeafMDL(min_real_rows_floor=10 ** 9, min_real_rows_per_class=1, prune_to_constant=False).fit(tree, fo)
    assert ll.audit_["ll_linear_leaves"] == 0
    assert np.array_equal(ll.predict(X), tree.predict(X))           # sem lineares e sem poda para constante ⇒ árvore base intacta


# ---------------------------------------------------------------- executor
def test_executor_constants_v342():
    assert V.VERSION in ("v3.4.2", "v3.4.3")                     # v3.4.3 acrescenta só E5 (test_v343)
    assert V.CM == {"conceptual_mofn": True, "conceptual_mofn_rule": "aligned", "conceptual_mofn_thresholds": "per_sibling"}
    ll = V.make_sparse_leaf()
    assert (ll.min_real_rows_floor, ll.min_real_rows_per_class, ll.prune_to_constant) == (30, 10, False)
    _arms, extra, fb = V.v34_arms(V.R.benchmark_config(42))
    for a in ("r_cm", "r_cm_perm", "r_cm_rand", "as_trepan"):
        assert extra[a]["conceptual_mofn_thresholds"] == "per_sibling"   # controlos com o MESMO procedimento
    assert "conceptual_mofn_thresholds" not in extra["r"] and fb["as_trepan"] == "o_soft_ll"
