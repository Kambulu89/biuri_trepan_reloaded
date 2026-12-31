"""Frente 1 da v4.5: desligada ≡ v4; ligada, o amostrador misto respeita tipos, blocos one-hot e o caminho até ao nó."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

import core.benchmark.runner as RB
from core.as_trepan_v4 import AS4Options, v4_tree_class
from core.reloaded_v4 import BASE_OPTIONS
from core.trepan_original import ConstraintSet, Literal, MofNTest, TrepanOriginalClassifier
from core.v4.oblique_splits import ObliqueLiteral, ObliqueTest
from core.v5.discrete_manifold_sampler import DiscreteManifoldModel, _truncated_normal, infer_schema, onehot_blocks
from core.v5.options import V4_BASE, AS5Options, v5_patched_trees, v5_tree_class
from validation.v5.synthetics import SCENARIOS, mixed

KW = dict(min_sample=150, max_queries=2000, max_nodes=9, random_state=3)


def _path(*tests):
    return ConstraintSet([(t if isinstance(t, MofNTest) else MofNTest(1, (t,)), out) for t, out in tests])


def _model(X, seed=1):
    return DiscreteManifoldModel(infer_schema(X), random_state=seed).fit(X)


class _Oracle:
    """Regista as consultas, byte a byte."""

    def __init__(self, X, y):
        self.model, self.log = LogisticRegression(max_iter=500).fit(X, y), []
        self.classes_ = self.model.classes_

    def predict(self, X):
        self.log.append(np.asarray(X, dtype=float).tobytes())
        return self.model.predict(X)

    def predict_proba(self, X):
        self.log.append(np.asarray(X, dtype=float).tobytes())
        return self.model.predict_proba(X)


def _fit(cls, X, y):
    oracle = _Oracle(X, y)
    tree = cls(**KW).fit(X, oracle=oracle)
    return tree, oracle.log


# ---------------------------------------------------------------- desligada ≡ v4
def test_off_is_the_v4_class_itself():
    assert V4_BASE == BASE_OPTIONS and AS5Options().is_off
    v4 = v4_tree_class(TrepanOriginalClassifier, V4_BASE)
    assert v5_tree_class(TrepanOriginalClassifier) is v4 and v5_tree_class(TrepanOriginalClassifier, AS5Options()) is v4
    before = RB.TrepanOriginalClassifier
    with v5_patched_trees():
        assert RB.TrepanOriginalClassifier is v4_tree_class(before, V4_BASE)
    assert RB.TrepanOriginalClassifier is before


def test_on_with_only_continuous_features_is_v4_byte_for_byte():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 4))
    y = (X[:, 0] + X[:, 1] * X[:, 2] > 0).astype(int)
    a, qa = _fit(v5_tree_class(TrepanOriginalClassifier), X, y)
    b, qb = _fit(v5_tree_class(TrepanOriginalClassifier, AS5Options(sampler="mixed")), X, y)
    assert qa == qb and a.node_count_ == b.node_count_ and a.v4_sampler_audit_ == b.v4_sampler_audit_
    T = rng.standard_normal((400, 4))
    assert a.predict_proba(T).tobytes() == b.predict_proba(T).tobytes()


def test_invalid_options():
    for bad in (dict(sampler="kde"), dict(sampler="mixed", v4=AS4Options()), dict(sampler="gmm_blocks", v4=AS4Options())):
        with pytest.raises(ValueError):
            AS5Options(**bad)


# ---------------------------------------------------------------- esquema
def test_onehot_blocks_are_found_and_unrelated_binaries_are_not():
    rng = np.random.default_rng(0)
    a, b = np.eye(3)[rng.integers(0, 3, 300)], np.eye(4)[rng.integers(0, 4, 300)]
    free = (rng.random((300, 2)) < 0.4).astype(float)
    assert onehot_blocks(np.hstack([free[:, :1], a, b, free[:, 1:]])) == ((1, 2, 3), (4, 5, 6, 7))
    assert onehot_blocks(np.column_stack([a[:, 0], b[:, 0], a[:, 1:], b[:, 1:]])) == ((0, 2, 3), (1, 4, 5, 6))    # colunas intercaladas
    assert onehot_blocks(np.hstack([a[:, :2], free])) == () and onehot_blocks(np.ones((10, 2))) == ()


# ---------------------------------------------------------------- amostras
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_only_observed_discrete_values_and_valid_blocks(name):
    X, _ = SCENARIOS[name](np.random.default_rng(2), 300)
    m = _model(X)
    Z = m.draw(2000)
    for j, discrete in enumerate(m.schema.discrete):
        if discrete:
            assert set(np.unique(Z[:, j])) <= set(np.unique(X[:, j]))
    for block in m.schema.blocks:
        assert (Z[:, list(block)].sum(axis=1) == 1).all()
    assert np.isfinite(Z).all() and Z.shape == (2000, X.shape[1])
    assert _model(X).draw(500).tobytes() == _model(X).draw(500).tobytes()


def test_path_conditioning_is_exact():
    X, _ = mixed(np.random.default_rng(1), 600)
    m = _model(X)
    path = _path((Literal(0, 0.3), True), (Literal(1, 0.2), True), (Literal(4, 0.5), False), (Literal(7, 0.5), True))
    A, U = m.draw(20000, path), m._draw_unconstrained(200000)
    B = U[path.accepts(U)]                                                # rejeição pura: a distribuição de referência
    assert len(B) > 20000 and path.accepts(A).all() and getattr(m, "n_marginal_fallback_", 0) == 0
    se = np.sqrt(A.var(axis=0) / len(A) + B.var(axis=0) / len(B))
    assert (np.abs(A.mean(axis=0) - B.mean(axis=0)) <= 4.5 * se + 1e-12).all()
    assert np.abs(np.cov(A.T) - np.cov(B.T)).max() < 0.03


def test_mofn_and_oblique_paths_hold():
    X, _ = mixed(np.random.default_rng(3), 400)
    oblique = ObliqueLiteral((0, 1), (1.0, -0.5), (0.0, 0.0), (1.0, 1.0), 0.2)
    path = _path((MofNTest(2, (Literal(7, 0.5), Literal(8, 0.5), Literal(9, 0.5))), True), (ObliqueTest(1, (oblique,)), False))
    Z = _model(X).draw(1500, path)
    assert len(Z) == 1500 and path.accepts(Z).all() and (Z[:, 4:7].sum(axis=1) == 1).all()


def test_rare_tail_region_is_sampled_directly():
    X, _ = mixed(np.random.default_rng(4), 500)
    m = _model(X)
    path = _path((Literal(0, 4.0), True))                                 # ~3e-5 da massa: a rejeição da v4 falharia quase sempre
    Z = m.draw(500, path)
    assert (Z[:, 0] > 4.0).all() and getattr(m, "n_marginal_fallback_", 0) == 0


def test_truncated_normal_far_tails():
    rng = np.random.default_rng(0)
    for a, b in ((6.0, np.inf), (-np.inf, -6.0), (-0.1, 0.1)):
        z = _truncated_normal(rng, np.full(2000, a), np.full(2000, b))
        assert np.isfinite(z).all() and (z >= a).all() and (z <= b).all() and len(np.unique(z)) > 1900


def test_small_constant_and_missing_inputs():
    rng = np.random.default_rng(5)
    X = np.column_stack([np.ones(20), rng.integers(0, 2, 20), rng.standard_normal(20)])
    X[3, 1] = X[4, 2] = np.nan
    Z = _model(X).draw(50)
    assert np.isfinite(Z).all() and (Z[:, 0] == 1).all()
    same = np.tile([[0.0, 1.0]], (30, 1))
    assert (_model(same).draw(10) == same[:10]).all()


# ---------------------------------------------------------------- árvore
@pytest.mark.parametrize("n_classes", (2, 4))
def test_tree_with_mixed_sampler(n_classes):
    X, _ = mixed(np.random.default_rng(6), 400)
    score = X[:, 0] + X[:, 4] - X[:, 7]
    y = np.digitize(score, np.quantile(score, np.arange(1, n_classes) / n_classes))
    cls = v5_tree_class(TrepanOriginalClassifier, AS5Options(sampler="mixed"))
    a, qa = _fit(cls, X, y)
    b, qb = _fit(cls, X, y)
    assert qa == qb and a.predict(X).tobytes() == b.predict(X).tobytes()
    assert a.v4_sampler_audit_["sampler"] == "mixed" and a.v4_sampler_audit_["onehot_blocks"] == 1 and a.v4_sampler_audit_["rows_requested"] > 0
    assert a.membership_queries_ <= KW["max_queries"] and a.node_count_ <= KW["max_nodes"] and a.node_count_ > 1
    assert (a.predict(X) == y).mean() > 1.5 / n_classes
