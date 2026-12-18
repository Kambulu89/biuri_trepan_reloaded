"""v3.4.3 (EMENDA_V34_3, E5): sem folhas lineares MDL quando o desequilíbrio PREVISTO pelo Oracle nas linhas reais de treino é ≥ 3:1.

Fixtures sintéticas genéricas. Contrato: (1) ≥ 3 ⇒ árvore base intacta (sem lineares nem poda); (2) < 3 ⇒ idêntico à v3.4.2; (3) nenhuma
consulta extra ao Oracle e nenhum rótulo real; (4) ativo no executor e no modo AS-TREPAN da GUI; (5) agnóstico.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).parent))

import core.as_trepan as AT  # noqa: E402
from core.mlp_balanced import DEFAULT_THRESHOLD  # noqa: E402
from core.scientific_experiment_contract import FrozenOracle  # noqa: E402
from core.sparse_leaf_mdl import SparseLeafMDL  # noqa: E402
from core.trepan_original import TrepanOriginalClassifier  # noqa: E402

warnings.filterwarnings("ignore")
V342_KW = {"min_real_rows_floor": 30, "min_real_rows_per_class": 10, "prune_to_constant": False}


def _tree(weights, seed=0, n=700, k=2):
    X, y = make_classification(n, 8, n_informative=6, n_redundant=0, n_classes=k, n_clusters_per_class=1, weights=weights,
                               class_sep=1.2, random_state=seed)
    mlp = MLPClassifier((16,), max_iter=800, random_state=seed).fit(X, y)
    fo = FrozenOracle(mlp, X[:40])
    with fo.scope("tree"):
        tree = TrepanOriginalClassifier(random_state=seed, max_queries=3000, **AT.SOFT).fit(X, oracle=fo)
    return X, fo, tree, mlp


def _ratio_by_hand(tree, mlp):
    lab = mlp.predict(np.asarray(tree.root_.real_X, dtype=float))
    c = np.bincount(lab)
    c = c[c > 0]
    return c.max() / c.min() if len(c) > 1 else 1.0


def test_threshold_is_global_and_equal_to_the_balanced_oracle_rule():
    assert AT.IMBALANCE_THRESHOLD == DEFAULT_THRESHOLD == 3.0
    assert AT.LL_KW == {**V342_KW, "disable_linear_if_imbalance": 3.0} and AT.VERSION == "v3.4.3"
    assert SparseLeafMDL().disable_linear_if_imbalance is None                             # omissão = comportamento anterior
    with pytest.raises(ValueError):
        SparseLeafMDL(disable_linear_if_imbalance=0.5)


def test_ratio_uses_oracle_predictions_on_real_rows_without_new_queries():
    X, fo, tree, mlp = _tree([0.85, 0.15])
    with fo.scope("ll"):
        before = sum(int(v["queries"]) for v in fo.calls.values())
        a = AT.make_sparse_leaf().fit(tree, fo)
        q_new = sum(int(v["queries"]) for v in fo.calls.values()) - before
    with fo.scope("ll_ref"):
        before = sum(int(v["queries"]) for v in fo.calls.values())
        SparseLeafMDL(**V342_KW).fit(tree, fo)
        q_ref = sum(int(v["queries"]) for v in fo.calls.values()) - before
    assert q_new == q_ref                                                                    # nenhuma consulta adicional ao Oracle
    assert a.audit_["imbalance_ratio_oracle_train"] == pytest.approx(_ratio_by_hand(tree, mlp))


def test_imbalanced_oracle_keeps_the_base_tree_intact():
    X, fo, tree, mlp = _tree([0.9, 0.1], seed=1)
    assert _ratio_by_hand(tree, mlp) >= 3.0
    with fo.scope("ll"):
        ll = AT.make_sparse_leaf().fit(tree, fo)
    a = ll.audit_
    assert a["linear_disabled_by_imbalance"] and a["ll_linear_leaves"] == 0 and a["nodes_pruned"] == 0
    assert all(t["kind"] == "base" for t in ll.terminal_.values())
    assert set(ll.terminal_) == {n.node_id for n in tree.iter_nodes() if n.is_leaf}
    assert np.array_equal(ll.predict(X), tree.predict(X)) and a["ll_node_count"] == tree.node_count_


@pytest.mark.parametrize("weights,k", [(None, 2), (None, 3), ([0.6, 0.4], 2)])
def test_below_threshold_is_identical_to_v342(weights, k):
    X, fo, tree, mlp = _tree(weights, seed=2, k=k)
    assert _ratio_by_hand(tree, mlp) < 3.0
    with fo.scope("a"):
        new = AT.make_sparse_leaf().fit(tree, fo)
    with fo.scope("b"):
        old = SparseLeafMDL(**V342_KW).fit(tree, fo)
    assert not new.audit_["linear_disabled_by_imbalance"]
    assert np.array_equal(new.predict(X), old.predict(X)) and new.complexity() == old.complexity()
    assert {k: v["kind"] for k, v in new.terminal_.items()} == {k: v["kind"] for k, v in old.terminal_.items()}
    drop = ("imbalance_ratio_oracle_train", "linear_disabled_by_imbalance", "oracle_cache")
    assert {k: v for k, v in new.audit_.items() if k not in drop} == {k: v for k, v in old.audit_.items() if k not in drop}


def test_single_predicted_class_counts_as_balanced():
    Xp = np.arange(12.0).reshape(6, 2)
    P = np.tile([[0.9, 0.1]], (6, 1))
    assert SparseLeafMDL.oracle_imbalance_ratio(Xp, P, Xp[:4]) == 1.0
    assert SparseLeafMDL.oracle_imbalance_ratio(Xp, P, Xp[:0]) == 1.0
    P2 = np.array([[0.9, 0.1]] * 5 + [[0.1, 0.9]])
    assert SparseLeafMDL.oracle_imbalance_ratio(Xp, P2, np.vstack([Xp, Xp[:1]])) == 6.0      # linhas repetidas contam como aparecem


def test_gui_as_trepan_mode_applies_e5_automatically():
    """O modo AS-TREPAN da GUI usa ``make_sparse_leaf()`` ⇒ E5 ativo sem nenhuma opção do utilizador; O_soft+LL ≡ O_soft quando ≥ 3:1."""
    from core.benchmark.semantic import GroupSemanticProvider
    from test_agnosticism_contract import fast_cfg
    X, y = make_classification(500, 6, n_informative=4, n_redundant=0, weights=[0.88, 0.12], class_sep=1.2, random_state=3)
    names = [f"s{i}" for i in range(6)]
    ds, _ = AT.dataset_from_arrays(X, y, names)
    out = AT.run_as_trepan(ds, GroupSemanticProvider({"A": names[:3], "B": names[3:]}), seed=7, config=fast_cfg(),
                           arms=("mlp_original", "o_soft", "o_soft_ll", "as_trepan"))
    f = out.frame.set_index("arm")
    assert f.loc["o_soft_ll", "ll_linear_disabled_by_imbalance"] and f.loc["o_soft_ll", "ll_imbalance_ratio_oracle_train"] >= 3.0
    assert np.array_equal(out.result.predictions["pred__o_soft_ll"], out.result.predictions["pred__o_soft"])
    assert f.loc["o_soft_ll", "ll_linear_leaves"] == 0 and bool(f.loc["as_trepan", "ll_linear_disabled_by_imbalance"])
