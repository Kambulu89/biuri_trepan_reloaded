"""Frente 2 da v4.5: refinamento sem poda e folhas suaves multiclasse."""
import numpy as np
import pytest

from core.sparse_leaf_mdl import _fit_linear, _Linear
from core.trepan_original import TrepanOriginalClassifier
from core.v5.multiclass_refinement import fit_shrunk, lower_bound_of_improvement, refined_budget
from core.v5.options import AS5Options, v5_tree_class
from validation.v5.synthetics import multiclass_rare, multiclass_regions

KW = dict(min_sample=600, max_queries=8000, max_nodes=9, random_state=3)
REFINE, SOFT = AS5Options(refinement=True), AS5Options(soft_leaves="shrunk")


class _Oracle:
    """Oracle determinístico: probabilidades suaves de um índice por classe; regista as consultas."""

    def __init__(self, kind, k=4):
        self.kind, self.classes_, self.log = kind, np.arange(k), []
        self.W = np.random.default_rng(0).normal(size=(5, k))

    def _p(self, X):
        X = np.asarray(X, dtype=float)
        if self.kind == "constant":
            return np.tile(np.eye(len(self.classes_))[0], (len(X), 1))
        if self.kind == "noise":                                     # classe quase aleatória, sem relação aprendível com X, mas determinística
            u = np.abs(np.sin(X @ np.array([12989.8, 78233.1, 37719.3, 9311.7, 5527.9])) * 43758.5453) % 1.0
            return np.eye(len(self.classes_))[(u * len(self.classes_)).astype(int)] * 0.9 + 0.1 / len(self.classes_)
        Z = np.column_stack([X[:, 0], X[:, 1] * X[:, 2], X[:, 3], X[:, 4], np.ones(len(X))]) @ self.W * 2
        E = np.exp(Z - Z.max(axis=1, keepdims=True))
        return E / E.sum(axis=1, keepdims=True)

    def predict_proba(self, X):
        self.log.append(np.asarray(X, dtype=float).tobytes())
        return self._p(X)

    def predict(self, X):
        self.log.append(np.asarray(X, dtype=float).tobytes())
        return self.classes_[self._p(X).argmax(axis=1)]


def _fit(opts, kind="signal", n=500, kw=KW, k=4):
    X = np.random.default_rng(1).standard_normal((n, 5))
    oracle = _Oracle(kind, k)
    return v5_tree_class(TrepanOriginalClassifier, opts)(**kw).fit(X, oracle=oracle), oracle, X


def _tests_by_node(tree):
    return {n.node_id: repr(n.test) for n in tree.iter_nodes() if not n.is_leaf}


@pytest.fixture(scope="module")
def base():
    return _fit(AS5Options())


@pytest.fixture(scope="module")
def refined():
    return _fit(REFINE)


# ---------------------------------------------------------------- refinamento
def test_v4_tree_stays_intact_and_only_grows(base, refined):
    (b, bo, X), (r, ro, _) = base, refined
    audit = r.v5_refinement_audit_
    assert audit["accepted"] >= 1 and audit["extra_nodes_used"] == 2 * audit["accepted"] <= audit["extra_nodes_allowed"]
    old, new = _tests_by_node(b), _tests_by_node(r)
    assert all(new[i] == t for i, t in old.items()) and len(new) == len(old) + audit["accepted"]
    assert r.node_count_ == b.node_count_ + audit["extra_nodes_used"]
    grown = b.membership_queries_
    assert r.membership_queries_ == grown + audit["queries"] <= refined_budget(KW["max_nodes"], KW["max_queries"], 0.25)[1]
    T = np.random.default_rng(9).standard_normal((3000, 5))
    truth = bo._p(T).argmax(axis=1)
    raw = lambda t: np.mean(t._predict_with_root(t.root_, T) == truth)
    assert raw(r) > raw(b)
    assert r.max_queries == KW["max_queries"] and r.max_nodes == KW["max_nodes"] and r.oracle_ is None


def test_refinement_is_deterministic(refined):
    r, ro, X = refined
    again, ao, _ = _fit(REFINE)
    assert ro.log == ao.log and r.predict_proba(X).tobytes() == again.predict_proba(X).tobytes()


@pytest.mark.parametrize("kind", ("noise", "constant"))
def test_null_oracle_is_not_overfitted(kind):
    b, _, X = _fit(AS5Options(), kind)
    r, _, _ = _fit(REFINE, kind)
    audit = r.v5_refinement_audit_
    assert audit["accepted"] == 0 and r.node_count_ == b.node_count_
    assert b.predict_proba(X).tobytes() == r.predict_proba(X).tobytes()              # recusas não deixam rasto nas folhas


def test_queries_never_exceed_the_budget():
    kw = dict(KW, max_queries=1500)
    r, _, _ = _fit(REFINE, kw=kw)
    assert r.membership_queries_ <= refined_budget(kw["max_nodes"], 1500, 0.25)[1] == 1875


def test_max_depth_is_respected():
    kw = dict(KW, max_depth=2)
    assert _fit(REFINE, kw=kw)[0].get_depth() <= 2


def test_real_labels_are_never_used():
    X = np.random.default_rng(1).standard_normal((300, 5))
    cls = v5_tree_class(TrepanOriginalClassifier, AS5Options(refinement=True, soft_leaves="shrunk"))
    a, b = (cls(**KW).fit(X, y=y, oracle=_Oracle("signal")) for y in (np.zeros(300, dtype=int), np.random.default_rng(2).integers(0, 4, 300)))
    assert a.predict_proba(X).tobytes() == b.predict_proba(X).tobytes()


def test_bound_and_budget():
    assert refined_budget(15, 1000, 0.25) == (17, 1250) and refined_budget(41, 100, 0.25) == (51, 125)
    wrong = np.r_[np.ones(40), np.zeros(60)]
    assert lower_bound_of_improvement(wrong, np.zeros(100)) > 0.3 and lower_bound_of_improvement(wrong, wrong) == 0
    assert lower_bound_of_improvement(np.r_[1.0, np.zeros(99)], np.zeros(100)) < 0


# ---------------------------------------------------------------- folhas suaves
def test_shrinkage_goes_from_the_leaf_fit_to_the_parent():
    rng = np.random.default_rng(0)
    X, o = rng.standard_normal((400, 5)), _Oracle("signal", 3)
    P = o._p(X)
    parent = _fit_linear(X, P, (0, 3), 1e-4)
    leaf = X[:60] + 1.0
    close, free = fit_shrunk(leaf, o._p(leaf), parent, 1e4), fit_shrunk(leaf, o._p(leaf), parent, 0.0)
    assert isinstance(close, _Linear) and np.abs(close.W - parent.W).max() < 1e-3 < np.abs(free.W - parent.W).max()


def test_soft_leaves_do_not_lower_training_agreement():
    kw = dict(KW, max_nodes=21)                                                     # mais folhas com poucas linhas reais
    b, o, X = _fit(AS5Options(), n=260, kw=kw)
    s, _, _ = _fit(SOFT, n=260, kw=kw)
    a = s.sparse_leaf_.audit_
    assert a["shrunk_tried"] >= 1 and a["shrunk_accepted"] >= 1 and a["leaves_linear"] >= b.sparse_leaf_.audit_["leaves_linear"] + a["shrunk_accepted"]
    truth = o._p(X).argmax(axis=1)
    assert np.mean(s.predict(X) == truth) >= np.mean(b.predict(X) == truth) - 0.02
    P = s.predict_proba(X)
    assert np.allclose(P.sum(axis=1), 1) and (s.classes_[P.argmax(axis=1)] == s.predict(X)).all()


def test_soft_leaves_are_v4_in_binary_problems():
    X = np.random.default_rng(4).standard_normal((250, 5))
    a, b = (v5_tree_class(TrepanOriginalClassifier, o)(**KW).fit(X, oracle=_Oracle("signal", 2)) for o in (AS5Options(), SOFT))
    assert a.predict_proba(X).tobytes() == b.predict_proba(X).tobytes()


# ---------------------------------------------------------------- conjunto
def test_all_fronts_together_and_invalid_options():
    rng = np.random.default_rng(7)
    X = np.hstack([rng.standard_normal((300, 2)), np.eye(3)[rng.integers(0, 3, 300)]])
    t = v5_tree_class(TrepanOriginalClassifier, AS5Options(sampler="gmm_blocks", refinement=True, soft_leaves="shrunk"))(**KW).fit(X, oracle=_Oracle("signal"))
    assert t.v4_sampler_audit_["sampler"] == "gmm_blocks" and "shrunk_tried" in t.sparse_leaf_.audit_ and t.v5_refinement_audit_["queries"] > 0
    for bad in (dict(refine_fraction=0.5), dict(refine_accept_queries=5), dict(soft_leaves="x")):
        with pytest.raises(ValueError):
            AS5Options(**bad)


@pytest.mark.parametrize("make", (multiclass_regions, multiclass_rare))
def test_generators(make):
    X, y = make(np.random.default_rng(0), 2000)
    assert X.shape == (2000, 6) and set(np.unique(y)) == set(range(5)) and np.bincount(y).min() >= 60
