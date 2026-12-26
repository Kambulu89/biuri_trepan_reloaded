"""Contrafactuais e regras globais nativos nos cortes oblíquos e nas folhas lineares (pedido após o teste da GUI em Windows)."""
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core.as_trepan_v4 import v4_tree_class
from core.reloaded_v4 import BASE_OPTIONS
from core.trepan_original import TrepanOriginalClassifier
from core.v4.owl_projection import Condition, Disjunction, Interval, OwlConstraints
from core.v4.semantics import V4Semantics
from counterfactuals.export import export_counterfactual_result
from counterfactuals.global_rules import analyse_global_rules, extract_global_rules
from counterfactuals.rule_paths import PathSearch, rule_of, rule_transition, tree_path_counterfactuals

NAMES = [f"v{j}" for j in range(6)]


@pytest.fixture(scope="module", params=[2, 3])
def fitted(request):
    k = request.param
    X, y = make_classification(400, 6, n_informative=5, n_redundant=0, n_classes=k, n_clusters_per_class=1, class_sep=1.0, random_state=k)
    X = X * np.array([1, 10, 100, 0.1, 1, 1000.0]) + np.array([0, 5, -300, 0, 2, 4000.0])           # escalas muito diferentes
    X[:, 4] = np.round(X[:, 4])                                                                     # inteira com poucos valores
    mu, sd = X.mean(0), X.std(0)
    orc = make_pipeline(StandardScaler(), MLPClassifier((8,), max_iter=600, random_state=0)).fit(X, y)
    tree = v4_tree_class(TrepanOriginalClassifier, BASE_OPTIONS, None)(min_sample=200, max_queries=6000, max_nodes=15, random_state=5).fit(X, oracle=orc)
    probe = np.random.default_rng(0).normal(mu, 2 * sd, (3000, 6))
    return X, orc, tree, extract_global_rules(tree, NAMES), np.vstack([X, probe])


def test_rules_are_exactly_the_evaluated_tree(fitted):
    X, _orc, tree, rules, probe = fitted
    assert any(c.kind == "oblique" for r in rules for c in r.conditions)
    linear = [i for i, t in tree.sparse_leaf_.terminal_.items() if t["kind"] == "linear"]
    assert linear and any(r.leaf_id in linear for r in rules)
    assert {r.leaf_id for r in rules} <= set(tree.sparse_leaf_.terminal_)                           # nunca uma folha já podada
    pred = tree.predict(probe)
    for row, p in zip(probe, pred):
        hits = [r for r in rules if all(c.matches(row) for c in r.conditions)]
        assert len(hits) == 1 and hits[0].predicted_class == p
    total = {r.leaf_id: 0.0 for r in rules}
    for r in rules:
        total[r.leaf_id] += r.support
    assert sum(total.values()) == pytest.approx(1.0, abs=1e-6)


def test_rule_text_in_original_units_agrees_with_the_condition(fitted):
    X, _o, _t, rules, probe = fitted
    for c in {c for r in rules for c in r.conditions if c.kind == "oblique"}:
        coefs, limit = c.linear_form()
        value = sum(a * probe[:, j] for j, a in coefs)
        gap = np.abs(value - limit) > 1e-9 * (1 + abs(limit))
        truth = np.array([c.matches(r) for r in probe])
        assert np.array_equal((value > limit if c.operator == ">" else value <= limit)[gap], truth[gap])
        assert all(t[1] in c.text() for t in c.terms) and "·" in c.text() or len(c.terms) == 1


def test_path_counterfactuals_cross_the_tree_and_respect_every_constraint(fitted):
    X, orc, tree, rules, _p = fitted
    low, high = np.quantile(X[:, 0], [0.02, 0.98])
    sem = V4Semantics(immutable=(1,), constraints=OwlConstraints(
        (Interval(0, float(low), float(high)),),
        (Disjunction((Condition(2, float(np.median(X[:, 2])), True),), (Condition(3, float(np.quantile(X[:, 3], 0.6)), True),)),)))
    n = 0
    for i in range(0, 60):
        r = tree_path_counterfactuals(tree, X, X[i], feature_names=NAMES, semantics=sem, extra_immutable=[5], oracle=orc)
        assert r["factual_rule"].predicted_class == tree.predict(X[i:i + 1])[0] == r["prediction"]
        for c in r["candidates"]:
            n += 1
            x = c["x"]
            assert tree.predict(x[None])[0] == c["prediction"] == c["rule"].predicted_class != r["prediction"]
            assert all(q.matches(x) for q in c["rule"].conditions) and rule_of(rules, x).text() == c["rule"].text()
            assert x[1] == X[i, 1] and x[5] == X[i, 5] and x[4] in X[:, 4]
            for a in sem.constraints.axioms:
                assert a.violated(X[i:i + 1])[0] or not a.violated(x[None])[0]
            assert (x >= np.minimum(X.min(0), X[i]) - 1e-9).all() and (x <= np.maximum(X.max(0), X[i]) + 1e-9).all()
    assert n > 30


def test_change_is_minimal_against_sampling(fitted):
    X, _orc, tree, rules, _p = fitted
    search, rng = PathSearch(X), np.random.default_rng(1)
    for i in range(5):
        for rule in rules:
            if rule.predicted_class == tree.predict(X[i:i + 1])[0]:
                continue
            row = search.reach(tree, X[i], rule)
            pool = X[[all(c.matches(z) for c in rule.conditions) for z in X]]
            if row is None:
                assert not len(pool)                                                                # uma regra com casos reais é sempre alcançável
                continue
            cost = lambda Z: (np.abs(Z - X[i]) / search.scale).sum(axis=-1)
            if len(pool):
                Z = X[i] + rng.random((400, 1)) * (pool[rng.integers(len(pool), size=400)] - X[i])
                Z[:, 4] = np.round(Z[:, 4])
                Z = np.vstack([pool, Z[[all(c.matches(z) for c in rule.conditions) for z in Z]]])
                assert cost(row) <= cost(Z).min() + 0.05


def test_m_of_n_paths_are_searched_exactly():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))

    class Votes:
        classes_ = np.array([0, 1])

        def predict(self, Z):
            return ((np.asarray(Z)[:, :3] > 0).sum(1) >= 2).astype(int)

    tree = TrepanOriginalClassifier(min_sample=400, max_nodes=7, random_state=0).fit(X, oracle=Votes(), feature_names=list("abcd"))
    assert any(c.kind == "m_of_n" and len(c.literals) > 1 for r in extract_global_rules(tree, list("abcd")) for c in r.conditions)
    got = [tree_path_counterfactuals(tree, X, X[i], feature_names=list("abcd"), extra_immutable=[0]) for i in range(30)]
    assert sum(bool(r["candidates"]) for r in got) >= 25
    assert all("a" not in {q["feature"] for q in c["changes"]} for r in got for c in r["candidates"])


def test_encoded_attributes_never_become_missing_nor_fractional():
    rng = np.random.default_rng(2)
    level = rng.integers(0, 4, 400)                                                                 # três níveis; 3 = ausente
    H = np.eye(4)[level]
    age = rng.normal(50, 10, 400)
    X = np.column_stack([age, H])
    y = ((age > 50) ^ (level == 1)).astype(int)
    orc = MLPClassifier((8,), max_iter=800, random_state=0).fit((X - X.mean(0)) / X.std(0), y)

    class O:
        classes_ = orc.classes_

        def predict_proba(self, Z):
            return orc.predict_proba((np.asarray(Z) - X.mean(0)) / X.std(0))

        def predict(self, Z):
            return self.predict_proba(Z).argmax(1)

    tree = v4_tree_class(TrepanOriginalClassifier, BASE_OPTIONS, None)(min_sample=200, max_queries=4000, max_nodes=15, random_state=1).fit(X, oracle=O())
    n = 0
    for i in range(40):
        for c in tree_path_counterfactuals(tree, X, X[i], feature_names=["age", "a", "b", "c", "miss"], blocks=[[1, 2, 3, 4]], missing=[4])["candidates"]:
            n += 1
            assert c["x"][4] == X[i, 4] and c["x"][1:].sum() == 1.0 and set(c["x"][1:]) == {0.0, 1.0}
            assert X[i, 4] == 0.0 or np.array_equal(c["x"][1:], X[i, 1:])
    assert n > 20


def test_global_transitions_have_a_real_example_and_honour_immutables(fitted, tmp_path):
    X, orc, tree, _r, _p = fitted
    free = analyse_global_rules(tree, orc, X, NAMES, transition=rule_transition(tree, PathSearch(X), NAMES))
    assert free["counterfactual_rules"] and free["aggregate_metrics"]["rule_consistency"] == 1.0
    assert all(c["example"]["changes"] for c in free["counterfactual_rules"])
    locked = analyse_global_rules(tree, orc, X, NAMES, transition=rule_transition(tree, PathSearch(X, immutable=[0, 1, 2]), NAMES))
    assert not {q["feature"] for c in locked["counterfactual_rules"] for q in c["example"]["changes"]} & {"v0", "v1", "v2"}
    everything = analyse_global_rules(tree, orc, X, NAMES, transition=rule_transition(tree, PathSearch(X, immutable=range(6)), NAMES))
    assert everything["counterfactual_rules"] == []
    export_counterfactual_result(free, tmp_path)
    assert "Σ(" in (tmp_path / "counterfactual_report.json").read_text(encoding="utf-8")


def test_other_rule_consumers_cross_an_oblique_condition_at_the_nearest_point(fitted):
    X, _orc, _tree, rules, _p = fitted
    span = X.max(0) - X.min(0)
    for c in {c for r in rules for c in r.conditions if c.kind == "oblique"}:
        coefs, limit = c.linear_form()
        slope = np.array([a * span[j] for j, a in coefs])
        for x in X[:40]:
            moved = c.crossed(x, span)
            assert c.matches(moved) and (moved is x) == c.matches(x)
            expected = 0.0 if moved is x else abs(sum(a * x[j] for j, a in coefs) - limit) / np.linalg.norm(slope)
            assert np.linalg.norm((moved - x) / span) == pytest.approx(expected, abs=2e-3)


def test_fixing_what_the_rule_does_not_use_keeps_the_optimum():
    """A redução do problema é exata: o custo é o do problema com todas as variáveis livres (força bruta em dados inteiros pequenos)."""
    import itertools
    from types import SimpleNamespace
    from counterfactuals.global_rules import RuleCondition
    X = np.array(list(itertools.product(range(4), repeat=4)), dtype=float)
    search = PathSearch(X)
    rng = np.random.default_rng(0)
    for _ in range(25):
        j, k = rng.choice(4, 2, replace=False)
        w = rng.normal(size=2)
        limit = float(rng.uniform(-3, 3))
        rule = SimpleNamespace(conditions=[RuleCondition(kind="oblique", feature_index=-1, feature="o", operator=">", threshold=limit,
                                                         terms=((int(j), "a", float(w[0]), 0.0, 1.0), (int(k), "b", float(w[1]), 0.0, 1.0)))])
        x = X[rng.integers(len(X))]
        ok = X[X[:, j] * w[0] + X[:, k] * w[1] > limit + 1e-3 * 10]
        got = search.nearest(x, rule, 1e-3)
        if got is None:
            assert not len(ok)
            continue
        cost = lambda r: np.abs((r - x) / search.scale).sum()
        assert not np.any(np.delete(got != x, [j, k])) and rule.conditions[0].matches(got)
        assert not len(ok) or cost(got) <= min(map(cost, ok)) + 1e-6
