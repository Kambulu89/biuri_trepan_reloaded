"""PR 4.2 (AS-TREPAN v4): folhas v2 (4), conceitos do MLP (5a), professor híbrido (5b) e opção da GUI (5c); tudo desligado por omissão."""
import itertools

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from core.as_trepan_v4 import AS4Options, v4_tree_class
from core.sparse_leaf_mdl import SparseLeafMDL
from core.trepan_original import Literal, MofNTest, TrepanOriginalClassifier
from core.v4.concept_discovery import discover_concepts
from core.v4.oblique_splits import ObliqueLiteral, ObliqueTest
from core.v4.semantics import V4Semantics
from core.v4.sparse_leaf_v2 import SparseLeafV2, balanced_accuracy, decision_offset, test_bits as leaf_test_bits

KW = dict(min_sample=200, max_queries=6000, max_nodes=15, random_state=5)
GROUPS = ((0, 1, 2), (3, 4, 5))


def fit(opts, X, orc, semantics=None, **kw):
    return v4_tree_class(TrepanOriginalClassifier, opts, semantics)(**dict(KW, **kw)).fit(X, oracle=orc)


def same(a, b, X):
    assert a.export_text() == b.export_text() and a.membership_queries_ == b.membership_queries_
    assert np.array_equal(a.predict_proba(X), b.predict_proba(X))


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((400, 6))
    return X, LogisticRegression().fit(X, (X[:, 0] - X[:, 1] + 0.8 * X[:, 2] > 0).astype(int))


@pytest.fixture(scope="module")
def multiclass():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((600, 5))
    y = np.digitize(X[:, 0] + 0.7 * X[:, 1], [-0.8, 0.0, 0.8])
    return X, LogisticRegression(max_iter=500).fit(X, y)


@pytest.fixture(scope="module")
def skewed():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((800, 5))
    y = (X[:, 0] + 0.8 * X[:, 1] + 0.6 * rng.standard_normal(800) > 1.5).astype(int)
    return X, LogisticRegression().fit(X, y)


# ------------------------------------------------------------ opções e equivalência
def test_defaults_are_off_and_options_validated():
    o = AS4Options()
    assert o.sparse_leaf == "off" and o.is_default and v4_tree_class(TrepanOriginalClassifier, o) is TrepanOriginalClassifier
    for bad in (dict(sparse_leaf="v1"), dict(leaf_min_class_support=0), dict(leaf_guard_ratio=0.5), dict(oblique="owl+mlp")):
        with pytest.raises(ValueError):
            AS4Options(**bad)


@pytest.mark.parametrize("semantics", [None, V4Semantics(), V4Semantics(groups=((0,),))])
def test_free_plus_owl_without_structure_equals_free(data, semantics):
    X, orc = data
    same(fit(AS4Options(oblique="free"), X, orc), fit(AS4Options(oblique="free+owl"), X, orc, semantics), X)


def test_free_plus_mlp_without_concepts_equals_free(data, monkeypatch):
    import core.v4.concept_discovery as C
    X, orc = data
    monkeypatch.setattr(C, "discover_concepts", lambda *a, **k: C.DiscoveredConcepts(reason="teste"))
    t = fit(AS4Options(oblique="free+mlp"), X, orc)
    same(fit(AS4Options(oblique="free"), X, orc), t, X)
    assert t.v4_concepts_audit_["ontological"] is False


def test_free_plus_owl_records_the_origin_and_charges_for_it(data):
    X, orc = data
    a = fit(AS4Options(oblique="free+owl"), X, orc, V4Semantics(GROUPS, source="owl")).v4_oblique_audit_
    assert a["admissible_supports"] == 35 + 8 and len(a["final_origins"]) == len(a["final_supports"]) > 0
    for s, origin in zip(a["final_supports"], a["final_origins"]):
        assert origin in ("free", "owl") and (origin == "free" or any(set(s) <= set(g) for g in GROUPS))
    assert "owl" in a["final_origins"]                                   # mesmo suporte, menos bits: ganha a origem mais curta


def test_oblique_uses_the_same_criterion_as_the_original_under_o_soft(data):
    X, orc = data
    seen = []

    class Spy(v4_tree_class(TrepanOriginalClassifier, AS4Options(oblique="free"))):
        def _best_mofn_search(self, X, y):
            out = super()._best_mofn_search(X, y)
            if out is not None and isinstance(out[0], ObliqueTest):
                seen.append(abs(out[1] - self._split_selection_score(y, out[0].evaluate(X))) < 1e-12 and self._soft_ctx_ is not None)
            return out

    Spy(**KW, hybrid_gain_eta0=0.5).fit(X, oracle=orc)
    assert seen and all(seen)


# ------------------------------------------------------------ folhas v2
def test_leaf_test_bits_match_v1_on_axial_and_charge_oblique():
    one, two = MofNTest(1, (Literal(0, 0.0),)), MofNTest(1, (Literal(0, 0.0), Literal(1, 0.0)))
    assert leaf_test_bits(one, 8, 1024) == pytest.approx(1 + 3 + 10 + 1)
    assert leaf_test_bits(two, 8, 1024) == pytest.approx(1 + 1 + 2 * (3 + 10 + 1))
    lit = ObliqueLiteral((0, 1, 2), (1.0, 0.5, 0.2), (0.0,) * 3, (1.0,) * 3, 0.0)
    assert leaf_test_bits(ObliqueTest(1, (lit,)), 8, 1024) == pytest.approx(1 + 3 * 3 + 2 * 5 + 10 + 1)


def test_v2_without_new_rules_equals_v1(data):
    """Binário equilibrado e sem correção de prior: a v2 reduz-se à v1 (v3.4.2)."""
    X, orc = data
    tree = TrepanOriginalClassifier(**KW).fit(X, oracle=orc)
    v1 = SparseLeafMDL(min_real_rows_floor=30, min_real_rows_per_class=10, prune_to_constant=False).fit(tree, orc)
    v2 = SparseLeafV2(prior_correction=False).fit(tree, orc)
    assert v1.audit_["leaves_linear"] > 0 and np.array_equal(v1.predict(X), v2.predict(X))
    for k in ("leaves_linear", "nodes_pruned", "ll_node_count", "ll_linear_params", "pool_rows"):
        assert v1.audit_[k] == v2.audit_[k], k


def test_decision_offset_restores_a_suppressed_minority_and_never_loses_agreement():
    p = np.linspace(0.05, 0.45, 200)
    proba, target = np.column_stack([1 - p, p]), (p > 0.35).astype(int)
    b = decision_offset(proba, target)
    after = (np.log(proba) + b).argmax(axis=1)
    assert proba.argmax(axis=1).sum() == 0 and abs(int(after.sum()) - int(target.sum())) <= 2
    rng = np.random.default_rng(0)
    for _ in range(20):
        q, t = rng.dirichlet(np.ones(4), 100), rng.integers(0, 4, 100)
        assert ((np.log(q) + decision_offset(q, t)).argmax(1) == t).sum() >= (q.argmax(1) == t).sum()


def test_effective_classes_unlock_multiclass_leaves(multiclass):
    X, orc = multiclass
    tree = TrepanOriginalClassifier(**KW).fit(X, oracle=orc)
    leaf = SparseLeafV2(min_real_rows_floor=30, min_real_rows_per_class=60).fit(tree, orc)
    strict = SparseLeafMDL(min_real_rows_floor=30, min_real_rows_per_class=60, prune_to_constant=False).fit(tree, orc)
    assert leaf.audit_["linear_blocked_by_support"] < strict.audit_["linear_blocked_by_support"]
    assert all(d["n_real"] >= max(30, 60 * d["k_eff"]) for d in leaf.audit_["leaf_decisions"] if d["kind"] == "linear")


def test_guard_keeps_balanced_accuracy_and_agreement_with_the_oracle(skewed):
    X, orc = skewed
    tree = TrepanOriginalClassifier(**KW).fit(X, oracle=orc)
    leaf = SparseLeafV2().fit(tree, orc)
    a = leaf.audit_
    assert a["guard_active"] and a["imbalance_ratio_oracle_train"] >= 3
    off = SparseLeafV2(guard_ratio=1e9).fit(tree, orc)
    assert off.audit_["guard_active"] is False and a["leaves_linear"] + a["guard_rejected"] >= 1
    assert balanced_accuracy(np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1])) == pytest.approx((2 / 3 + 1) / 2)


def test_guard_rejection_restores_the_base_tree(skewed, monkeypatch):
    import core.v4.sparse_leaf_v2 as V
    X, orc = skewed
    tree = TrepanOriginalClassifier(**KW).fit(X, oracle=orc)
    values = itertools.cycle([0.0, 1.0])                                 # candidata, atual: a BA desce sempre
    monkeypatch.setattr(V, "balanced_accuracy", lambda reference, predicted: next(values))
    leaf = V.SparseLeafV2().fit(tree, orc)
    assert leaf.audit_["guard_rejected"] >= 1 and leaf.audit_["leaves_linear"] == 0
    assert np.array_equal(leaf.predict(X), tree.predict(X)) and leaf.audit_["ll_node_count"] == tree.node_count_


@pytest.mark.parametrize("oblique", ["off", "free"])
def test_leaf_mixin_predictions_are_consistent(multiclass, oblique):
    X, orc = multiclass
    t = fit(AS4Options(sampler="gmm", oblique=oblique, sparse_leaf="v2"), X, orc)
    assert t.sparse_leaf_.audit_["uses_real_labels"] is False
    P = t.predict_proba(X)
    assert np.allclose(P.sum(axis=1), 1) and np.array_equal(t.classes_[P.argmax(axis=1)], t.predict(X))
    base = fit(AS4Options(sampler="gmm", oblique=oblique), X, orc)
    assert t.export_text() == base.export_text() and t.membership_queries_ == base.membership_queries_


# ------------------------------------------------------------ 5a
def test_concepts_recovered_from_weighted_sums_and_none_without_structure():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((1500, 6))
    y = ((X[:, 0] - X[:, 1] + X[:, 2] > 0) ^ (X[:, 3] + X[:, 4] - X[:, 5] > 0)).astype(int)
    mlp = MLPClassifier((32,), alpha=1e-2, max_iter=600, random_state=0).fit(X, y)
    c = discover_concepts(mlp, X)
    assert set(c.groups) == set(GROUPS) and c.stability >= 0.5 and c.oracle_rows == 2 * 6 * 1500 and c.ontological is False
    assert discover_concepts(mlp, X) == c

    class Constant:
        def predict_proba(self, Z):
            return np.full((len(Z), 2), 0.5)
    assert discover_concepts(Constant(), X).groups == ()


# ------------------------------------------------------------ 5b
def test_hybrid_teacher_is_a_separate_experiment():
    from core.scientific_experiment_contract import freeze_oracle
    from core.v4.hybrid_teacher import STATE, build_hybrid_teacher, separate_record
    rng = np.random.default_rng(2)
    X = rng.standard_normal((400, 6))
    y = (X[:, :3].mean(axis=1) + 0.3 * rng.standard_normal(400) > 0).astype(int)
    train = lambda A, b: LogisticRegression().fit(A, b)
    ref = train(X, y)
    assert build_hybrid_teacher(X, y, ref, None, fit=train, seed=1)[0] is None
    teacher, audit = build_hybrid_teacher(X, y, ref, V4Semantics(GROUPS, source="owl"), fit=train, seed=1)
    frozen = freeze_oracle(ref, X)
    assert audit["state"] == STATE and teacher.oracle_id != frozen.oracle_id and abs(sum(audit["weights"].values()) - 1) < 1e-9
    tree = TrepanOriginalClassifier(**KW).fit(X, oracle=teacher)
    rec = separate_record(tree, teacher, X, y)
    assert rec["state"] == STATE and 0 <= rec["fidelity_to_own_teacher"] <= 1
    with pytest.raises(ValueError):
        separate_record(tree, frozen, X, y)


def test_gmm_sampler_shortcut_is_bitwise_identical_to_the_direct_formula():
    """O sorteio por componentes, com as colunas do caminho primeiro, devolve os bytes da fórmula direta, com as mesmas contagens."""
    from core.trepan_original import ConstraintSet, Literal, MofNTest
    from core.v4.manifold_sampler import ManifoldDistributionModel
    from core.v4.oblique_splits import ObliqueLiteral, ObliqueTest

    class Direct(ManifoldDistributionModel):
        def _draw_accepted(self, n, constraints):
            comp, E = self._gmm_noise(n)
            out = (self._means[comp] + np.einsum("nij,nj->ni", self._chols[comp], E)) * self._sd + self._mu
            for j in np.flatnonzero(self.discrete_):
                obs = self._observed[j]
                if len(obs) > 1:
                    pos = np.clip(obs.searchsorted(out[:, j]), 1, len(obs) - 1)
                    left, right = obs[pos - 1], obs[pos]
                    out[:, j] = np.where(np.abs(out[:, j] - left) <= np.abs(right - out[:, j]), left, right)
                else:
                    out[:, j] = obs[0]
            return out[constraints.accepts(out)]

    rng = np.random.default_rng(3)
    for d in (2, 5, 17):
        X = np.vstack([rng.normal(size=(150, d)), rng.normal(3, 0.5, size=(150, d))]) * rng.uniform(0.1, 20, d)
        X[:, 0] = np.round(X[:, 0] / X[:, 0].std())
        axial = MofNTest(1, (Literal(0, 0.0, True),))
        mofn = MofNTest(1, (Literal(0, 1.0, True), Literal(1, float(np.median(X[:, 1])), False)))
        oblique = ObliqueTest(1, (ObliqueLiteral((0, d - 1), (1.0, -0.5), (0.0, 0.0), (1.0, float(X[:, -1].std())), 0.0),))
        for clauses in ([], [(axial, True)], [(axial, False), (mofn, True)], [(mofn, True), (oblique, True)]):
            a, b = Direct("gmm", 7).fit(X), ManifoldDistributionModel("gmm", 7).fit(X)
            for n in (1, 40, 400):
                assert a.draw(n, ConstraintSet(list(clauses))).tobytes() == b.draw(n, ConstraintSet(list(clauses))).tobytes()
            assert (a.n_drawn_, a.n_rejected_) == (b.n_drawn_, b.n_rejected_)
