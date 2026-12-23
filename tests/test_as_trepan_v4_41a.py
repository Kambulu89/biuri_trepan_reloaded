"""PR 4.1-a (AS-TREPAN v4): AS4Options, equivalência com as flags desligadas e amostrador de variedade (1a)."""
import numpy as np
import pytest
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

import core.benchmark.runner as RB
from core.as_trepan_v4 import VERSION, AS4Options, ManifoldSamplingMixin, v4_patched_trees, v4_tree_class
from core.trepan_original import ConstraintSet, FeatureDistributionModel, Literal, MofNTest, TrepanOriginalClassifier
from core.trepan_reloaded_historical import TrepanReloadedClassifier
from core.v4.manifold_sampler import ManifoldDistributionModel


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    X = np.column_stack([z, 0.9 * z + 0.3 * rng.standard_normal(n), rng.integers(0, 4, n), rng.standard_normal(n), rng.integers(0, 2, n)])
    y = (X[:, 0] + X[:, 1] + 0.5 * X[:, 4] > 0.2).astype(int)
    return X, y


def _cs(feature, threshold):
    cs = ConstraintSet()
    cs.add(MofNTest(1, (Literal(feature, threshold, True),)), True)
    return cs


KW = dict(min_sample=150, max_queries=2000, max_nodes=9, random_state=3)


# ---------------------------------------------------------------- opções
def test_options_defaults_are_off():
    o = AS4Options()
    assert o.sampler == "marginal" and o.is_default
    assert o.to_dict()["version"] == VERSION


@pytest.mark.parametrize("bad", [dict(sampler="kde"), dict(manifold_min_rows=2), dict(gmm_max_components=0)])
def test_options_validation(bad):
    with pytest.raises(ValueError):
        AS4Options(**bad)


def test_options_frozen():
    with pytest.raises(Exception):
        AS4Options().sampler = "copula"


# ---------------------------------------------------------------- equivalência (flags desligadas ≡ main)
def test_default_options_touch_nothing():
    o, r = RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier
    with v4_patched_trees(AS4Options()):
        assert RB.TrepanOriginalClassifier is o and RB.TrepanReloadedClassifier is r
    with v4_patched_trees(None):
        assert RB.TrepanOriginalClassifier is o
    assert v4_tree_class(TrepanOriginalClassifier, AS4Options()) is TrepanOriginalClassifier


def test_default_options_byte_identical_tree():
    X, y = _data()
    orc = LogisticRegression().fit(X, y)
    a = TrepanOriginalClassifier(**KW).fit(X, oracle=orc)
    with v4_patched_trees(AS4Options()):
        b = RB.TrepanOriginalClassifier(**KW).fit(X, oracle=orc)
    assert a.export_text() == b.export_text()
    assert a.membership_queries_ == b.membership_queries_
    assert np.array_equal(a.predict(X), b.predict(X))
    assert not hasattr(b, "v4_sampler_audit_")


def test_patch_is_restored_and_composes():
    o = RB.TrepanOriginalClassifier
    with v4_patched_trees(AS4Options(sampler="copula")):
        sub = RB.TrepanOriginalClassifier
        assert issubclass(sub, ManifoldSamplingMixin) and issubclass(sub, o) and sub.__name__ == o.__name__
    assert RB.TrepanOriginalClassifier is o


# ---------------------------------------------------------------- amostrador
@pytest.mark.parametrize("kind", ["copula", "gmm"])
def test_manifold_preserves_dependence_and_discrete_support(kind):
    X, _ = _data(n=500)
    S = ManifoldDistributionModel(kind, random_state=1).fit(X).draw(4000)
    assert S.shape == (4000, X.shape[1])
    assert spearmanr(S[:, 0], S[:, 1]).statistic > 0.7                   # real ≈ 0,94
    for j in (2, 4):                                                     # discretas: só valores observados
        assert set(np.unique(S[:, j])) <= set(np.unique(X[:, j]))
    M = FeatureDistributionModel(random_state=1).fit(X).draw(4000)
    assert abs(spearmanr(M[:, 0], M[:, 1]).statistic) < 0.1               # o Original sorteia independente (fora da variedade)


@pytest.mark.parametrize("kind", ["copula", "gmm"])
def test_manifold_respects_constraints_and_is_deterministic(kind):
    X, _ = _data()
    cs = _cs(0, 0.5)
    a = ManifoldDistributionModel(kind, random_state=7).fit(X).draw(300, cs)
    b = ManifoldDistributionModel(kind, random_state=7).fit(X).draw(300, cs)
    assert len(a) == 300 and cs.accepts(a).all()
    assert np.array_equal(a, b)


def test_manifold_rare_region_falls_back_to_marginal_without_violation():
    X, _ = _data()
    m = ManifoldDistributionModel("copula", random_state=2).fit(X)
    m._draw_unconstrained = lambda n: np.full((n, X.shape[1]), -99.0)     # variedade que nunca satisfaz a restrição
    cs = _cs(0, 0.0)
    out = m.draw(50, cs)
    assert len(out) == 50 and cs.accepts(out).all() and m.n_marginal_fallback_ == 50


def test_manifold_handles_constant_and_nonfinite_columns():
    X, _ = _data(n=120)
    X = np.column_stack([X, np.ones(len(X))])
    X[3, 0] = np.nan
    for kind in ("copula", "gmm"):
        S = ManifoldDistributionModel(kind, random_state=0).fit(X).draw(200)
        assert np.isfinite(S).all() and S.shape == (200, X.shape[1])


# ---------------------------------------------------------------- integração no TREPAN
@pytest.mark.parametrize("kind", ["copula", "gmm"])
def test_original_with_manifold_sampler_runs_and_audits(kind):
    X, y = _data()
    orc = LogisticRegression().fit(X, y)
    cls = v4_tree_class(TrepanOriginalClassifier, AS4Options(sampler=kind))
    a = cls(**KW).fit(X, oracle=orc)
    b = cls(**KW).fit(X, oracle=orc)
    au = a.v4_sampler_audit_
    assert au["sampler"] == kind and au["nodes_local"] + au["nodes_global"] >= 1 and au["rows_requested"] == a.membership_queries_
    assert a.export_text() == b.export_text()                             # determinístico
    assert (a.predict(X) == orc.predict(X)).mean() > 0.8


def test_reloaded_without_ontology_with_manifold_sampler_runs():
    X, y = _data()
    orc = LogisticRegression().fit(X, y)
    cls = v4_tree_class(TrepanReloadedClassifier, AS4Options(sampler="copula"))
    t = cls(**KW).fit(X, oracle=orc)
    assert t.v4_sampler_audit_["rows_requested"] + t.v4_sampler_audit_["passthrough_calls"] > 0
