"""PR 4.1-c (AS-TREPAN v4): cortes oblíquos (3a livre, 3b por conceito-pai OWL) e projeção OWL sob OWA (1b); flags desligadas por omissão."""
import copy
import hashlib
import pickle
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

import core.benchmark.runner as RB
from core.as_trepan_v4 import AS4Options, v4_patched_trees, v4_tree_class
from core.trepan_original import Literal, MofNTest, TrepanOriginalClassifier, _information_gain
from core.v4.oblique_splits import (ObliqueLiteral, ObliqueSplitMixin, ObliqueTest, admissible_supports, class_scatter, lda_direction,
                                    literal_features, oblique_bits, ordered_supports, original_bits, test_literal_count as n_literals)
from core.v4.owl_projection import Condition, Disjunction, Interval, OwlConstraints, OwlProjectionMixin
from core.v4.semantics import V4Semantics, groups_from_labels, semantics_from_owl

ROOT = Path(__file__).resolve().parents[1]
OWL = ROOT / "validation" / "benchmark" / "ontologies" / "v2"
KW = dict(min_sample=200, max_queries=6000, max_nodes=15, random_state=5)
GROUPS = ((0, 1, 2), (3, 4, 5))


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((400, 6))
    y = ((X[:, 0] - X[:, 1] + 0.8 * X[:, 2]) > 0).astype(int)
    return X, LogisticRegression().fit(X, y)


def fit(opts, X, orc, semantics=None, **kw):
    return v4_tree_class(TrepanOriginalClassifier, opts, semantics)(**dict(KW, **kw)).fit(X, oracle=orc)


def same(a, b, X):
    assert a.export_text() == b.export_text()
    assert a.membership_queries_ == b.membership_queries_ and a.node_count_ == b.node_count_
    assert np.array_equal(a.predict_proba(X), b.predict_proba(X))
    qa, qb = [n.query_X for n in a.iter_nodes()], [n.query_X for n in b.iter_nodes()]
    assert all((p is None and q is None) or np.array_equal(p, q) for p, q in zip(qa, qb))


# ---------------------------------------------------------------- opções e equivalência
def test_defaults_off_and_validation():
    o = AS4Options()
    assert o.oblique == "off" and o.owl_projection is False and o.is_default
    assert v4_tree_class(TrepanOriginalClassifier, o, V4Semantics(GROUPS)) is TrepanOriginalClassifier
    with v4_patched_trees(o, V4Semantics(GROUPS)):
        assert RB.TrepanOriginalClassifier is TrepanOriginalClassifier
    for bad in (dict(oblique="x"), dict(oblique_max_arity=1), dict(oblique_max_candidates=0), dict(owl_min_coverage=0.0)):
        with pytest.raises(ValueError):
            AS4Options(**bad)


@pytest.mark.parametrize("semantics", [None, V4Semantics(), V4Semantics(groups=((0,), (3,)))])
def test_owl_mechanisms_without_structure_equal_base(data, semantics):
    X, orc = data
    base = fit(AS4Options(sampler="gmm"), X, orc)
    same(base, fit(AS4Options(sampler="gmm", oblique="owl", owl_projection=True), X, orc, semantics), X)


def test_projection_with_inapplicable_axioms_equals_base(data):
    X, orc = data
    sem = V4Semantics(constraints=OwlConstraints((Interval(0, 5.0, 9.0),)))          # nenhuma linha de treino cumpre: axioma ignorado
    t = fit(AS4Options(sampler="gmm", owl_projection=True), X, orc, sem)
    assert t.v4_projection_audit_["axioms_applied"] == 0 and len(t.v4_projection_audit_["skipped_coverage"]) == 1
    same(fit(AS4Options(sampler="gmm"), X, orc), t, X)


def test_single_concept_with_all_features_equals_free(data):
    X, orc = data
    a = fit(AS4Options(sampler="gmm", oblique="free"), X, orc)
    b = fit(AS4Options(sampler="gmm", oblique="owl"), X, orc, V4Semantics((tuple(range(6)),)))
    assert a.v4_oblique_audit_["accepted"] > 0
    same(a, b, X)


@pytest.mark.parametrize("name", ["iris", "wine", "breast_cancer", "digits"])
def test_real_owl_groups_match_provider_and_have_no_applicable_constraints(name):
    from core.benchmark.semantic import OwlSemanticProvider, column_groups
    from validation.benchmark.datasets import REGISTRY
    spec = REGISTRY[name]
    ds, _, _ = spec.load()
    sem = semantics_from_owl(str(spec.ontology_path), ds.feature_names)
    ctx = OwlSemanticProvider(str(spec.ontology_path)).build(ds.X, ds.feature_names)
    assert sem.source == "owl", sem.reason
    assert sem.groups and sem.groups == groups_from_labels(column_groups(ctx))
    assert not sem.constraints                                                         # disjunções só entre agrupadores: nada se afirma sobre linhas


# ---------------------------------------------------------------- cortes oblíquos
def test_oblique_literal_row_and_batch_agree_and_has_no_feature(data):
    X, _ = data
    lit = ObliqueLiteral((0, 1, 2), (1.0, -0.37, 0.21), (0.1, 0.2, 0.3), (1.1, 0.9, 1.3), 0.05)
    batch = lit.evaluate(X)
    assert np.array_equal(batch, [bool(lit.evaluate(r.reshape(1, -1))[0]) for r in X])
    assert np.array_equal(lit.negate().evaluate(X), ~batch)
    assert not hasattr(lit, "feature")
    assert literal_features(lit) == (0, 1, 2) and literal_features(Literal(4, 0.0)) == (4,)
    assert n_literals(ObliqueTest(1, (lit,))) == 3
    assert ObliqueTest(1, (lit,)).text(["a", "b", "c"]) == "1-of-1(1*z(a) - 0.37*z(b) + 0.21*z(c) > 0.05)"


def test_supports_respect_groups_cap_and_order():
    assert sum(map(len, admissible_supports(6, None, 3))) == 15 + 20
    sup = admissible_supports(6, GROUPS, 3)
    assert sum(map(len, sup)) == 2 * (3 + 1)
    assert all(set(map(int, s)) <= {0, 1, 2} or set(map(int, s)) <= {3, 4, 5} for m in sup for s in m)
    imp = np.array([3.0, 2.0, 0.0, 1.0, 0.0, 0.0])
    got = ordered_supports(admissible_supports(6, None, 3), imp, np.ones(6, bool), 3)
    assert got == [(0, 1, 3), (0, 1), (0, 1, 2)]                                       # empate em Σ: menos variáveis primeiro
    usable = np.array([False] + [True] * 5)
    assert all(0 not in s for s in ordered_supports(admissible_supports(6, None, 3), imp, usable, 64))


def test_lda_direction_recovers_known_weights():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((20000, 3))
    y = (Z @ np.array([1.0, -0.5, 0.25]) > 0).astype(int)
    w = lda_direction(*class_scatter(Z, y), (0, 1, 2), len(Z))
    assert np.allclose(w, [1.0, -0.5, 0.25], atol=0.05) and max(map(abs, w)) == 1.0
    assert all(float(f"{v:.2g}") == v for v in w)


def test_mdl_bits_by_hand():
    assert oblique_bits(32, 3, 1024) == pytest.approx(5 + 2 * 0.5 * 10 + np.log2(24))
    one = MofNTest(1, (Literal(0, 0.0),))
    two = MofNTest(1, (Literal(0, 0.0), Literal(1, 0.0)))
    assert original_bits(one, 8) == pytest.approx(3 + np.log2(24))
    assert original_bits(two, 8) == pytest.approx(2 * (3 + np.log2(24)) + 1)


def test_accepted_splits_beat_the_original_by_more_than_the_mdl_margin(data):
    X, orc = data
    seen = []

    class Spy(v4_tree_class(TrepanOriginalClassifier, AS4Options(oblique="free"))):
        def _best_mofn_search(self, X, y):
            out = super()._best_mofn_search(X, y)
            base = TrepanOriginalClassifier._best_mofn_search(self, X, y)
            if isinstance(out[0], ObliqueTest):
                k = len(out[0].literals[0].features)
                g0 = _information_gain(y, base[0].evaluate(X), self.classes_)
                g1 = _information_gain(y, out[0].evaluate(X), self.classes_)
                seen.append(g1 > g0 and len(y) * (g1 - g0) > oblique_bits(35, k, len(y)) - original_bits(base[0], 6))
            else:
                assert out[0] == base[0]
            return out
    t = Spy(**KW).fit(X, oracle=orc)
    assert seen and all(seen) and t.v4_oblique_audit_["accepted"] == len(seen)


def test_oblique_improves_fidelity_on_oblique_oracle_and_owl_mode_stays_inside_concepts(data):
    X, orc = data
    Xe = np.random.default_rng(9).standard_normal((3000, 6))
    fid = lambda t: float(np.mean(t.predict(Xe) == orc.predict(Xe)))
    base = fit(AS4Options(), X, orc)
    owl = fit(AS4Options(oblique="owl"), X, orc, V4Semantics(GROUPS))
    assert fid(owl) > fid(base)
    sup = owl.v4_oblique_audit_["final_supports"]
    assert sup and all(set(s) <= set(GROUPS[0]) or set(s) <= set(GROUPS[1]) for s in sup)


def test_multiclass_determinism_constant_column_and_serialisation():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.standard_normal((300, 4)), np.full(300, 2.0)])
    s = X[:, 0] + X[:, 1]
    y = np.digitize(s, [-0.7, 0.7])
    orc = MLPClassifier((16,), max_iter=300, random_state=0).fit(X, y)
    a = fit(AS4Options(sampler="gmm", oblique="free"), X, orc)
    same(a, fit(AS4Options(sampler="gmm", oblique="free"), X, orc), X)
    assert all(4 not in t for t in a.v4_oblique_audit_["final_supports"])
    clone = copy.deepcopy(a)
    assert np.array_equal(clone.predict(X), a.predict(X))
    test = next(t for _, t in a.iter_splits() if isinstance(t, ObliqueTest))
    assert pickle.loads(pickle.dumps(test)) == test


# ---------------------------------------------------------------- consumidores
def test_consumers_accept_oblique_trees(data):
    from core.benchmark.structure import trepan_structure
    from core.semantic_coherence import tree_coherence
    from core.tree_build_report import trepan_complexity
    X, orc = data
    t = fit(AS4Options(oblique="owl"), X, orc, V4Semantics(GROUPS))
    names = list("abcdef")
    st = trepan_structure(t, names, X.std(axis=0))
    used = sorted({j for _, test in t.iter_splits() for l in test.literals for j in literal_features(l)})
    assert st["features_used_idx"] == used == trepan_complexity(t)["features_used"]
    assert st["max_rule_literals"] >= 3
    assert 0.0 <= tree_coherence(t, ["A"] * 3 + ["B"] * 3, np.eye(6)) <= 1.0
    assert "z(" in t.export_text()


def test_counterfactual_rules_support_oblique_trees(data):
    from counterfactuals.global_rules import extract_global_rules
    X, orc = data
    names = list("abcdef")
    assert extract_global_rules(fit(AS4Options(), X, orc), names)
    tree = fit(AS4Options(oblique="owl"), X, orc, V4Semantics(GROUPS))
    rules = extract_global_rules(tree, names)
    assert any(c.kind == "oblique" for r in rules for c in r.conditions)
    for row, p in zip(X, tree.predict(X)):
        assert [r.predicted_class for r in rules if all(c.matches(row) for c in r.conditions)] == [p]


def test_gui_model_shows_the_linear_combination(data):
    pytest.importorskip("PyQt6")
    from gui.tree_viz.model import build_visualization_model, tree_signature
    X, orc = data
    t = fit(AS4Options(oblique="owl"), X, orc, V4Semantics(GROUPS))
    before = tree_signature(t)
    m = build_visualization_model(t, list("abcdef"), ["n", "p"])
    assert any("z(a)" in (n.feature_full or "") for n in m.nodes.values())
    assert tree_signature(t) == before


# ---------------------------------------------------------------- projeção OWL sob OWA
def test_interval_and_disjunction_projection_is_minimal():
    c = OwlConstraints((Interval(0, 0.0, 1.0),), (Disjunction((Condition(1, 0.0, True),), (Condition(2, 0.0, True),)),))
    X = np.array([[2.0, -1, 1], [0.5, 0.2, 3.0], [0.5, 3.0, 0.2], [0.5, 1.0, -1.0], [-1.0, 1.0, 0.5]])
    assert c.violated(X).tolist() == [True, True, True, False, True]
    P = c.project(X, np.ones(3))
    assert P.tolist() == [[1.0, -1, 1], [0.5, 0.0, 3.0], [0.5, 3.0, 0.0], [0.5, 1.0, -1.0], [0.0, 1.0, 0.0]]
    assert not c.violated(P).any()
    scaled = c.project(np.array([[0.5, 1.0, 1.5]]), np.array([1.0, 1.0, 10.0]))         # 1,5/10 < 1,0/1: recua x2
    assert scaled.tolist() == [[0.5, 1.0, 0.0]]
    inc = OwlConstraints((), (Disjunction((Condition(0, 1.0, True, True),), (Condition(1, 1.0, True, True),)),))
    Q = inc.project(np.array([[1.0, 5.0]]), np.ones(2))
    assert Q[0, 0] < 1.0 and not inc.violated(Q).any()


def test_projection_respects_observed_values():
    c = OwlConstraints((Interval(0, 1.0, 3.0),))
    P = c.project(np.array([[0.0], [9.0]]), np.ones(1), {0: np.array([0.0, 2.0, 3.0, 5.0])})
    assert P.ravel().tolist() == [2.0, 3.0]


def test_permuted_axioms_move_with_their_columns():
    c = OwlConstraints((Interval(0, 0.0, 1.0),), (Disjunction((Condition(1, 0.0, True),), (Condition(2, 0.5, False),)),))
    p = c.permuted([2, 0, 1])
    assert p.intervals[0] == Interval(2, 0.0, 1.0)
    assert p.disjunctions[0] == Disjunction((Condition(0, 0.0, True),), (Condition(1, 0.5, False),))


def test_projected_queries_never_leave_the_path_and_budget_is_unchanged():
    rng = np.random.default_rng(4)
    X = rng.uniform(-1, 1, (400, 4))
    orc = MLPClassifier((16,), max_iter=400, random_state=0).fit(X, ((X[:, 0] > 0.2) ^ (X[:, 1] > -0.2)).astype(int))
    sem = V4Semantics(constraints=OwlConstraints(tuple(Interval(j, -1.0, 1.0) for j in range(4))))
    cls = v4_tree_class(TrepanOriginalClassifier, AS4Options(sampler="gmm", owl_projection=True), sem)
    assert issubclass(cls, OwlProjectionMixin) and not issubclass(cls, ObliqueSplitMixin)
    t = cls(**KW).fit(X, oracle=orc)
    a, inside, total = t.v4_projection_audit_, 0, 0
    for n in t.iter_nodes():
        if n.query_X is not None and len(n.query_X):
            assert n.constraints.accepts(n.query_X).all()
            inside += int((~sem.constraints.violated(n.query_X)).sum())
            total += len(n.query_X)
    assert a["violating"] > 0 and a["projected_used"] > 0 and total <= a["queries"]
    assert total - inside <= a["left_unprojected"]
    assert t.membership_queries_ <= KW["max_queries"]


_OWL = """<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
 xmlns:owl="http://www.w3.org/2002/07/owl#" xmlns:xsd="http://www.w3.org/2001/XMLSchema#" xml:base="http://example.org/t41c" xmlns="http://example.org/t41c#">
<owl:Ontology rdf:about="http://example.org/t41c"/>
<owl:Class rdf:about="#ConceptA"/><owl:Class rdf:about="#ConceptB"/>
{props}{classes}
<rdf:Description><rdf:type rdf:resource="http://www.w3.org/2002/07/owl#AllDisjointClasses"/><owl:members rdf:parseType="Collection">
<rdf:Description rdf:about="#HighP"/><rdf:Description rdf:about="#HighQ"/><rdf:Description rdf:about="#OnlyNecessary"/></owl:members></rdf:Description>
</rdf:RDF>"""


def _facet(kind, v):
    return (f'<rdfs:Datatype><owl:onDatatype rdf:resource="http://www.w3.org/2001/XMLSchema#double"/><owl:withRestrictions rdf:parseType="Collection">'
            + "".join(f'<rdf:Description><xsd:{k} rdf:datatype="http://www.w3.org/2001/XMLSchema#double">{x}</xsd:{k}></rdf:Description>'
                      for k, x in zip(kind, v)) + "</owl:withRestrictions></rdfs:Datatype>")


def test_only_asserted_sufficient_conditions_restrict(tmp_path):
    prop = lambda n, c, rng: (f'<owl:DatatypeProperty rdf:about="#{n}"><rdfs:label>{n}</rdfs:label><rdfs:domain rdf:resource="#{c}"/>'
                              f'<rdfs:range>{rng}</rdfs:range></owl:DatatypeProperty>')
    plain = '<rdfs:Datatype rdf:about="http://www.w3.org/2001/XMLSchema#double"/>'
    some = lambda p, t: (f'<owl:Restriction><owl:onProperty rdf:resource="#{p}"/><owl:someValuesFrom>{_facet(["minExclusive"], [t])}'
                         f'</owl:someValuesFrom></owl:Restriction>')
    cls = lambda n, rel, p, t: f'<owl:Class rdf:about="#{n}"><{rel}>{some(p, t)}</{rel}></owl:Class>'
    body = _OWL.format(props=prop("pressure", "ConceptA", _facet(["minInclusive", "maxInclusive"], [0, 10])) + prop("quantity", "ConceptA", plain)
                       + prop("radius", "ConceptB", plain) + prop("speed", "ConceptB", plain),
                       classes=cls("HighP", "owl:equivalentClass", "pressure", 5) + cls("HighQ", "owl:equivalentClass", "quantity", 7)
                       + cls("OnlyNecessary", "rdfs:subClassOf", "radius", 1))
    path = tmp_path / "t.owl"
    path.write_text(body, encoding="utf-8")
    sem = semantics_from_owl(str(path), ["pressure", "quantity", "radius", "speed"])
    assert sem.source == "owl", sem.reason
    assert sem.groups == ((0, 1), (2, 3))
    assert sem.constraints.intervals == (Interval(0, 0.0, 10.0),)
    assert sem.constraints.disjunctions == (Disjunction((Condition(0, 5.0, True),), (Condition(1, 7.0, True),)),)   # subClassOf não conta


def test_missing_or_invalid_owl_gives_empty_structure(tmp_path):
    bad = tmp_path / "bad.owl"
    bad.write_text("isto não é OWL")
    for p in ("", str(bad), str(tmp_path / "nao_existe.owl")):
        s = semantics_from_owl(p, ["a", "b"])
        assert not s.groups and not s.constraints and s.reason


def test_original_source_untouched():
    """Os mecanismos v4 entram só por subclasses: qualquer mudança em ``core/trepan_original.py`` tem de ser deliberada e atualizar o hash."""
    src = (ROOT / "core" / "trepan_original.py").read_text(encoding="utf-8")
    assert "oblique" not in src.lower() and "v4" not in src.lower()
    assert hashlib.sha256(src.encode()).hexdigest() == ORIGINAL_SHA256


# As campanhas 4.1-b a 4.4 correram com 2c53e2f69d1d6344… (ver os pré-registos); este é o hash após a correção da poda e do teste m-of-n.
ORIGINAL_SHA256 = "15aba76b920f3178d5724891ad5370c42faa07578c3861c9d5c4deb58fd1edd2"
