"""v3.4.1 (emenda): polaridade ALINHADA nos m-of-n conceituais e suporte real mínimo das folhas lineares em multiclasse."""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPClassifier

import core.semantic_polarity as SP
from core.scientific_experiment_contract import FrozenOracle
from core.semantic_polarity import PolarityConfig, aligned_polarity_check, polarity_check
from core.sparse_leaf_mdl import SparseLeafMDL
from core.trepan_original import TrepanOriginalClassifier
from core.trepan_reloaded_historical import TrepanReloadedClassifier
from validation.benchmark import run_v34 as V

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- polaridade alinhada
def _opposite(n=800, seed=0):
    """3 irmãos: x0 puxa c* para cima, x1 para baixo (forte), x2 é ruído (efeito ≈ 0)."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = np.column_stack([y + rng.normal(0, 0.7, n), -y + rng.normal(0, 0.7, n), rng.normal(0, 1, n)])
    return X, y


def test_aligned_accepts_opposite_signs_where_coherent_rejects():
    X, y = _opposite()
    coh = polarity_check(X, y, [0, 1, 2], PolarityConfig(seed=1))
    ali = aligned_polarity_check(X, y, [0, 1, 2], PolarityConfig(seed=1))
    assert not coh.accepted                                               # quota de sinal e min|e| chumbam a família inteira
    assert ali.accepted, ali.reasons
    assert ali.active == [0, 1]                                           # o irmão fraco é EXCLUÍDO, não chumba a família
    assert np.sign(ali.effects[0]) != np.sign(ali.effects[1])
    assert len(ali.sign_stability) == 2 and min(ali.sign_stability) >= 0.9


def test_aligned_needs_two_active_and_reports_all_reasons():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    X = np.column_stack([y + rng.normal(0, 0.7, 600), rng.normal(0, 1, 600), rng.normal(0, 1, 600)])
    d = aligned_polarity_check(X, y, [0, 1, 2], PolarityConfig(seed=0, eps=0.2))
    assert not d.accepted and d.active == [0]
    assert d.reasons[0].startswith("irmãos ativos insuficientes")


def test_aligned_deterministic_and_coherent_unchanged():
    X, y = _opposite(seed=3)
    a = aligned_polarity_check(X, y, [0, 1, 2], PolarityConfig(seed=7))
    b = aligned_polarity_check(X, y, [0, 1, 2], PolarityConfig(seed=7))
    assert a.to_dict() == b.to_dict()
    c = polarity_check(X, y, [0, 1, 2], PolarityConfig(seed=7))
    assert c.active == []                                                 # polarity_check (v3.4) não usa o campo novo


# ---------------------------------------------------------------- no classificador
def _toy():
    X, y = make_classification(500, 6, n_informative=4, n_redundant=0, n_classes=3, n_clusters_per_class=1, random_state=3)
    mlp = MLPClassifier((16,), max_iter=600, random_state=3).fit(X, y)
    return X, mlp


def _fit(X, mlp, groups, **kw):
    return TrepanReloadedClassifier(random_state=3, max_queries=2000, **kw).fit(X, oracle=mlp, semantic_feature_groups=groups)


def test_rule_validated_and_default_is_v34():
    X, mlp = _toy()
    with pytest.raises(ValueError):
        _fit(X, mlp, ["g"] * 6, conceptual_mofn=True, conceptual_mofn_rule="other")
    assert TrepanReloadedClassifier().conceptual_mofn_rule == "coherent"


def test_rule_without_flag_has_no_effect():
    X, mlp = _toy()
    groups = ["g1", "g1", "g1", "g2", "g2", "g2"]
    t0 = _fit(X, mlp, groups)
    t1 = _fit(X, mlp, groups, conceptual_mofn_rule="aligned")             # flag desligada ⇒ a regra não tem efeito
    assert np.array_equal(t0.predict(X), t1.predict(X))
    assert t0.membership_queries_ == t1.membership_queries_ and t0.node_count_ == t1.node_count_
    assert not hasattr(t1, "conceptual_mofn_audit_")


def test_aligned_uses_oracle_labels_and_only_active_siblings(monkeypatch):
    X, mlp = _toy()
    seen = []
    real = SP.aligned_polarity_check

    def spy(Xn, yn, sib, config):
        d = real(Xn, yn, sib, config)
        seen.append((np.asarray(Xn), np.asarray(yn), list(sib), d))
        return d

    monkeypatch.setattr(SP, "aligned_polarity_check", spy)
    monkeypatch.setattr(SP, "polarity_check", lambda *a, **k: pytest.fail("a regra alinhada não pode chamar polarity_check"))
    groups = ["g1", "g1", "g1", "g2", "g2", "g2"]
    t = _fit(X, mlp, groups, conceptual_mofn=True, conceptual_mofn_rule="aligned")
    a = t.conceptual_mofn_audit_
    assert seen and a["groups_tested"] == len(seen) and a["rule"] == "aligned"
    for Xn, yn, _sib, _d in seen:
        assert np.array_equal(yn, mlp.predict(Xn))                         # rótulos do ORÁCULO, nunca y_real
    assert a["groups_accepted"] + sum(a["rejections"].values()) == a["groups_tested"]
    assert a["active_siblings"] == sum(len(d.active) for *_r, d in seen)
    assert a["siblings_tested"] == sum(len(s) for _x, _y, s, _d in seen)


# ---------------------------------------------------------------- suporte real mínimo das folhas lineares
def _setup(n_classes, seed=0):
    X, y = make_classification(600, 6, n_informative=4, n_redundant=0, n_classes=n_classes, n_clusters_per_class=1, random_state=seed)
    mlp = MLPClassifier((16,), max_iter=600, random_state=seed).fit(X, y)
    fo = FrozenOracle(mlp, X[:50])
    with fo.scope("tree"):
        tree = TrepanOriginalClassifier(random_state=seed, max_queries=3000).fit(X, oracle=fo)
    return X, fo, tree


def test_support_rule_off_by_default_is_identical():
    X, fo, tree = _setup(3)
    a = SparseLeafMDL().fit(tree, fo)
    b = SparseLeafMDL(min_real_rows_floor=0, min_real_rows_per_class=0).fit(tree, fo)
    assert a.min_real_rows(3) == 0 and b.min_real_rows(3) == 0
    assert np.array_equal(a.predict(X), b.predict(X)) and a.complexity() == b.complexity()
    assert a.audit_["linear_blocked_by_support"] == 0


def test_support_rule_multiclass_only_and_counts_real_rows():
    X, fo, tree = _setup(3)
    ll = SparseLeafMDL(min_real_rows_floor=30, min_real_rows_per_class=10).fit(tree, fo)
    assert ll.min_real_rows(3) == 30 and ll.min_real_rows(10) == 100 and ll.min_real_rows(2) == 0
    assert ll.audit_["real_rows"] == len(tree.root_.real_X)
    leaves = ll.audit_["leaf_decisions"]
    assert sum(d["n_real"] for d in leaves) == len(tree.root_.real_X)    # cada linha real chega a exatamente uma folha
    for d in leaves:
        if d["kind"] == "linear":
            assert d["n_real"] >= 30
    for t in ll.terminal_.values():                                       # também nas subárvores podadas para linear
        if t["kind"] == "linear":
            assert t["choice"].n_rows > 0
    with pytest.raises(ValueError):
        SparseLeafMDL(min_real_rows_floor=30)


def test_support_rule_blocks_everything_reproduces_base_tree():
    X, fo, tree = _setup(3)
    ll = SparseLeafMDL(min_real_rows_floor=10 ** 9, min_real_rows_per_class=1, prune=False).fit(tree, fo)
    assert ll.audit_["ll_linear_leaves"] == 0 and ll.audit_["linear_blocked_by_support"] > 0
    assert np.array_equal(ll.predict(X), tree.predict(X))


def test_support_rule_does_not_touch_binary():
    X, fo, tree = _setup(2)
    a = SparseLeafMDL().fit(tree, fo)
    b = SparseLeafMDL(min_real_rows_floor=10 ** 9, min_real_rows_per_class=10 ** 6).fit(tree, fo)
    assert np.array_equal(a.predict(X), b.predict(X)) and a.complexity() == b.complexity()


def test_executor_constants():
    assert V.CM["conceptual_mofn"] is True and V.CM["conceptual_mofn_rule"] == "aligned"   # v3.4.2 acrescenta E3/E4 (test_v342)
    ll = V.make_sparse_leaf()
    assert (ll.min_real_rows_floor, ll.min_real_rows_per_class) == (30, 10)
    _arms, extra, fb = V.v34_arms(V.R.benchmark_config(42))
    for a in ("r_cm", "r_cm_perm", "r_cm_rand", "as_trepan"):
        assert extra[a]["conceptual_mofn_rule"] == "aligned"              # controlos com a MESMA regra
    assert "conceptual_mofn_rule" not in extra["r"] and fb["as_trepan"] == "o_soft_ll"
