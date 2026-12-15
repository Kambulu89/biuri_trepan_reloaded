"""v3.2 — amostragem de fronteira (core/boundary_sampling.py) e ganchos no Original/Reloaded."""
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from core.boundary_sampling import (boundary_anchor_indices, boundary_queries, group_covariance_mask, oracle_margin)
from core.trepan_original import ConstraintSet, TrepanOriginalClassifier
from core.trepan_reloaded_historical import TrepanReloadedClassifier


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=240, n_features=6, n_informative=4, n_redundant=1, n_classes=3, random_state=5)
    X[:, 5] = np.round(np.abs(X[:, 5]) * 2)            # coluna discreta (inteiros)
    oracle = LogisticRegression(max_iter=500).fit(X, y)
    return X, oracle


KW = dict(max_nodes=15, min_sample=120, max_queries=3000, random_state=7)


def test_margin_and_anchors():
    p = np.array([[0.5, 0.4, 0.1], [0.9, 0.05, 0.05], [0.34, 0.33, 0.33], [0.6, 0.4, 0.0]])
    assert np.allclose(oracle_margin(p), [0.1, 0.85, 0.01, 0.2])
    assert list(boundary_anchor_indices(oracle_margin(p), 0.5)) == [2, 0]
    assert len(boundary_anchor_indices(oracle_margin(p), 0.01)) == 1            # mínimo 1


def test_group_mask():
    assert group_covariance_mask([None, None, "a"]) is None                     # sem grupo com ≥ 2 features ⇒ sem máscara
    m = group_covariance_mask(["a", "a", None, "b", "b"])
    assert m[0, 1] == 1 and m[3, 4] == 1 and m[0, 3] == 0 and m[2, 2] == 1 and m[2, 0] == 0


def test_queries_respect_constraints_and_are_deterministic(data):
    X, oracle = data
    accepts = lambda r: r[:, 0] > 0.0                                            # noqa: E731
    disc = [None] * 5 + [np.unique(X[:, 5])]
    a, au = boundary_queries(X, oracle.predict_proba(X), 50, accepts, np.random.default_rng(1), discrete_values=disc)
    b, _ = boundary_queries(X, oracle.predict_proba(X), 50, accepts, np.random.default_rng(1), discrete_values=disc)
    assert np.array_equal(a, b) and len(a) <= 50 and np.all(a[:, 0] > 0.0)
    assert set(np.unique(a[:, 5])) <= set(np.unique(X[:, 5]))                   # discretas ajustadas a valores observados
    assert au["anchors"] == int(np.ceil(0.2 * len(X)))


def test_mask_removes_cross_group_covariance(data):
    X, oracle = data
    groups = ["a", "a", "a", "b", "b", "b"]
    rows, _ = boundary_queries(X, oracle.predict_proba(X), 4000, lambda r: np.ones(len(r), bool), np.random.default_rng(2),
                               margin_quantile=1e-6, k=40, cov_mask=group_covariance_mask(groups))
    anchor = X[boundary_anchor_indices(oracle_margin(oracle.predict_proba(X)), 1e-6)[0]]
    d = rows - anchor                                                            # uma âncora ⇒ ruído puro
    c = np.cov(d.T)
    assert abs(c[0, 4]) < 0.15 * np.sqrt(c[0, 0] * c[4, 4]) + 1e-9               # covariância entre grupos ≈ 0


def test_rho_zero_is_bitwise_original(data):
    X, oracle = data
    a = TrepanOriginalClassifier(**KW).fit(X, oracle=oracle)
    b = TrepanOriginalClassifier(boundary_query_fraction=0.0, **KW).fit(X, oracle=oracle)
    assert np.array_equal(a.predict(X), b.predict(X)) and a.membership_queries_ == b.membership_queries_
    assert a.node_audit_ == b.node_audit_ and b.boundary_audit_["nodes"] == 0


def test_rho_positive_keeps_budget_and_records(data):
    X, oracle = data
    m = TrepanOriginalClassifier(boundary_query_fraction=0.25, **KW).fit(X, oracle=oracle)
    a = m.boundary_audit_
    assert a["nodes"] > 0 and a["generated"] + a["filled_by_standard_draw"] == a["requested"]
    assert m.membership_queries_ <= KW["max_queries"]


def test_invalid_params():
    for bad in (dict(boundary_query_fraction=-0.1), dict(boundary_query_fraction=1.5), dict(boundary_margin_quantile=0.0), dict(boundary_k=0)):
        with pytest.raises(ValueError):
            TrepanOriginalClassifier(**bad)


def test_reloaded_group_covariance_only_with_effective_ontology(data):
    X, oracle = data
    groups = ["a", "a", "a", "b", "b", None]
    r = TrepanReloadedClassifier(boundary_query_fraction=0.25, boundary_group_covariance=True, mirror_when_no_semantic_effect=False,
                                 **KW).fit(X, oracle=oracle, semantic_feature_groups=groups)
    assert r.boundary_audit_["masked"] is True
    # λ = 0 descarta a ontologia ⇒ covariância completa (como no Original)
    r0 = TrepanReloadedClassifier(boundary_query_fraction=0.25, boundary_group_covariance=True, semantic_lambda=0.0,
                                  mirror_when_no_semantic_effect=False, **KW).fit(X, oracle=oracle, semantic_feature_groups=groups)
    assert r0.boundary_audit_["masked"] is False
    o = TrepanOriginalClassifier(boundary_query_fraction=0.25, **KW).fit(X, oracle=oracle)
    assert np.array_equal(r0.predict(X), o.predict(X)) and r0.membership_queries_ == o.membership_queries_


def test_random_groups_override_and_guards(data):
    X, oracle = data
    with pytest.raises(ValueError):
        TrepanReloadedClassifier(boundary_query_fraction=0.25, boundary_covariance_groups=["a", "a"], **KW).fit(
            X, oracle=oracle, semantic_feature_groups=["a"] * 6)
    with pytest.raises(ValueError):
        TrepanReloadedClassifier(boundary_query_fraction=0.25, coherent_sampling=True, **KW).fit(X, oracle=oracle)
    assert isinstance(ConstraintSet(), ConstraintSet)
