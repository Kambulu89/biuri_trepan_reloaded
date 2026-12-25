"""Fase 4.3 (docs/v4_nextgen/PLANO_TECNICO_V4_43.md): base v4 no produto, conformal, contrafactuais com OWL, explicações e AS-ancorado."""
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).parent))

import core.as_trepan as AT  # noqa: E402
import core.reloaded_v4 as R4  # noqa: E402
from core.as_trepan_v4 import AS4Options, v4_tree_class  # noqa: E402
from core.scientific_experiment_contract import freeze_oracle  # noqa: E402
from core.trepan_original import TrepanOriginalClassifier  # noqa: E402
from core.v4 import anchored as AN  # noqa: E402
from core.v4 import natural_explanations as NE  # noqa: E402
from core.v4.calibration_unit import CalibrationUnit, fit_calibration_unit, split_train, terminal_ids  # noqa: E402
from core.v4.leaf_conformal import LeafConformal, conformal_quantile, leaf_groups  # noqa: E402
from core.v4.owl_counterfactuals import blocks_from_encoding, owl_counterfactuals  # noqa: E402
from core.v4.owl_projection import Interval, OwlConstraints  # noqa: E402
from core.v4.semantics import V4Semantics, semantics_from_owl  # noqa: E402
from test_agnosticism_contract import fast_cfg  # noqa: E402

BUDGET = dict(min_sample=200, max_queries=2000, max_nodes=9, max_depth=5, max_n=3, beam_width=2, min_samples_leaf=3, max_features_per_node=6,
              purity_epsilon=0.05)
NAMES = [f"v{i}" for i in range(6)]


def make(n=240, k=3, seed=0, d=6):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    s = X[:, 0] + 0.8 * X[:, 1] - 0.6 * X[:, 2] + 0.3 * rng.normal(size=n)
    return X, np.digitize(s, np.quantile(s, np.linspace(0, 1, k + 1)[1:-1]))


def grow(X, y, opts=R4.BASE_OPTIONS, seed=0, **kw):
    o = freeze_oracle(MLPClassifier((16,), max_iter=500, random_state=seed).fit(X, y), X, builder="t")
    with o.scope("t"):
        return v4_tree_class(TrepanOriginalClassifier, opts)(**dict(BUDGET, **kw), random_state=seed).fit(X, oracle=o), o


SEM = V4Semantics(groups=((0, 1, 2), (3, 4, 5)), source="owl", immutable=(1,), constraints=OwlConstraints((Interval(0, -1.5, 1.5),)))


@pytest.fixture(scope="module")
def dataset():
    X, y = make(220)
    ds, cls = AT.dataset_from_arrays(X, [["baixo", "medio", "alto"][c] for c in y], NAMES, "zq")
    return ds, cls


@pytest.fixture(scope="module")
def plain(dataset):
    return R4.run_reloaded_v4(dataset[0], None, seed=7, config=fast_cfg())


@pytest.fixture(scope="module")
def full(dataset):
    opts = R4.ReloadedV4Options(owl_oblique=True, hybrid_teacher=True, anchored=True, conformal=True)
    return R4.run_reloaded_v4(dataset[0], None, seed=7, config=fast_cfg(), semantics=SEM, options=opts)


# ==================================================================================================== base v4
def test_every_option_is_off_by_default():
    o = R4.ReloadedV4Options()
    assert not any(v for f, v in dataclasses.asdict(o).items() if f != "conformal_alpha") and not o.needs_ontology


def test_base_v4_is_exactly_the_campaign_arm_and_baselines_are_v343(dataset, plain):
    from validation.benchmark import eval_v4_42 as E
    ds = dataset[0]
    assert E.arm_options("g3a_l") == R4.BASE_OPTIONS and E.arm_params("g3a_l") == {}
    with AT.oracle_builder(R4.DEFAULT_ORACLE):
        ref = E.make_runner(fast_cfg(), "f3", V4Semantics(), [1, 2, 3, 4, 5])
        ref.arms = [a for a in ref.arms if a.arm_id in R4.BASELINES + ("g3a_l",)]
        ref = ref.run(ds, None)
        old = AT.V34Runner(fast_cfg())
        old.arms = [a for a in old.arms if a.arm_id in R4.BASELINES]
        old = old.run(ds, None)
    p = plain.result.predictions
    assert np.array_equal(p["pred__base_v4"], ref.predictions["pred__g3a_l"])
    rows = {r["arm"]: r for r in plain.result.rows}
    assert rows["base_v4"]["oracle_queries"] == next(r for r in ref.rows if r["arm"] == "g3a_l")["oracle_queries"]
    from validation.benchmark import equivalence as eq
    pick = lambda f: f[f["arm"].isin(R4.BASELINES)].reset_index(drop=True)
    assert not eq.compare_frames(pick(plain.frame)[old.frame().columns], pick(old.frame()))
    for arm in R4.BASELINES:
        assert np.array_equal(p[f"pred__{arm}"], old.predictions[f"pred__{arm}"])


def test_no_option_changes_baselines_or_base_v4(plain, full):
    a, b = plain.result.predictions, full.result.predictions
    for arm in R4.BASELINES + (R4.BASE_ARM,):
        assert np.array_equal(a[f"pred__{arm}"], b[f"pred__{arm}"]), arm
    assert "pred__v4_owl" in b and "pred__v4_owl" not in a and not full.result.skipped
    assert len(set(full.frame["oracle_id"].dropna())) == 1                              # os extras não trazem outro Oracle para a tabela
    assert not plain.extras and plain.conformal is None


def test_models_and_context_are_the_evaluated_ones(dataset, full):
    X, test = dataset[0].X, full.result.predictions["test_row_index"].to_numpy()
    for arm in ("trepan_original", "base_v4", "v4_owl"):
        assert np.array_equal(full.models[arm].predict(X[test]), full.result.predictions[f"pred__{arm}"])
    c = full.context
    assert np.array_equal(c.X_train, X[c.train_index]) and not set(c.train_index) & set(test)
    assert np.array_equal(c.oracle.predict(X[test]), full.result.predictions["pred__mlp_original"])


def test_owl_arm_without_structure_is_not_run(dataset):
    out = R4.run_reloaded_v4(dataset[0], None, seed=7, config=fast_cfg(tuning=False), options=R4.ReloadedV4Options(owl_oblique=True, hybrid_teacher=True))
    assert "v4_owl" not in out.models and out.extras["owl_oblique"]["not_run"] == "sem ontologia"
    assert out.extras["hybrid_teacher"]["reason"] == "sem grupos OWL"


def test_separate_experiments_are_marked_and_outside_the_table(full):
    for k in ("hybrid_teacher", "anchored"):
        assert full.extras[k]["state"] == "SEPARATE_EXPERIMENT_NOT_IN_HIERARCHY"
    assert set(full.frame["arm"]) == {*R4.BASELINES, "base_v4", "v4_owl"}
    assert full.extras["hybrid_teacher"]["oracle_id"] != full.context.oracle.oracle_id


def test_capture_unit_restores_the_runner(dataset):
    import core.benchmark.runner as RB
    before = RB.freeze_oracle
    with R4.capture_unit() as seen:
        assert RB.freeze_oracle is not before
    assert RB.freeze_oracle is before and seen == {} and R4.context_from_capture(seen) is None


# ==================================================================================================== 7a conformal
def test_conformal_quantile_and_groups():
    assert conformal_quantile(np.arange(1, 10) / 10, 0.1) == 0.9 and conformal_quantile(np.arange(8), 0.1) == math.inf
    assert conformal_quantile([], 0.1) == math.inf
    g = leaf_groups({1: 200, 2: 5, 3: 90}, 300, 100, 0.1)                               # mínimo 54 linhas de ajuste; a folha 2 arrasta a 3
    assert g == {1: 1, 2: -1, 3: -1}
    assert leaf_groups({1: 200, 3: 100}, 300, 100, 0.1) == {1: 1, 3: 3}


def test_split_is_disjoint_and_ignores_labels():
    f, v = split_train(100, 3)
    assert len(v) == 25 and not set(f) & set(v) and len(f) + len(v) == 100
    with pytest.raises(ValueError):
        split_train(3, 0)


def test_conformal_reaches_the_target_coverage_and_keeps_point_predictions():
    """Cobertura marginal ≥ 1 − α em repetições independentes, incluindo com rótulos ruidosos."""
    hits = []
    for seed in range(12):
        X, y = make(2300, seed=seed)
        flip = np.random.default_rng(seed).random(len(y)) < 0.15
        y = np.where(flip, (y + 1) % 3, y)
        Xt, yt = X[:300], y[:300]
        unit = fit_calibration_unit(Xt, yt, fit_mlp=lambda a, b: MLPClassifier((8,), max_iter=200, random_state=0).fit(a, b), budget_for=lambda n: dict(BUDGET),
                                    options=R4.BASE_OPTIONS, seed=seed)
        c = LeafConformal(0.1).fit(unit, Xt, yt, range(3))
        point = np.zeros(2000, dtype=int)
        sets = c.predict_sets(X[300:], point)
        assert all(0 in s for s in sets)                                               # a previsão pontual entra sempre
        P = c._scores(X[300:])
        q = np.asarray([c.quantiles_[g] for g in c._group_of(terminal_ids(unit.tree, X[300:]))])
        hits.append(np.mean(P[np.arange(2000), y[300:]] <= q + 1e-12))                 # sem a ajuda da previsão pontual
    assert np.mean(hits) >= 0.9 - 2 * np.std(hits, ddof=1) / np.sqrt(len(hits))
    assert np.mean(hits) < 0.99                                                        # não é trivial (conjuntos completos)


def test_conformal_never_sees_the_test_and_reports_it(full):
    r = full.extras["conformal"]
    n_train = len(full.context.X_train)
    assert r["test_used"] is False and r["calibration_rows"] + r["fit_rows"] == n_train and r["test"]["descriptive_only"]
    assert sum(g["rows"] for g in r["by_leaf"]) == n_train and full.conformal is not None
    X = full.context.X_train[:20]
    point = full.models["base_v4"].predict(X)
    assert all(p in s for p, s in zip(point, full.conformal.predict_sets(X, point)))


def test_unseen_class_in_calibration_is_never_silently_excluded():
    X, y = make(120, k=2)
    tree, _ = grow(X[:90], y[:90])
    unit = CalibrationUnit(tree, np.arange(90), np.arange(90, 120))
    c = LeafConformal(0.1).fit(unit, X, np.where(np.arange(120) >= 110, 7, y), [0, 1, 7])
    assert any(7 in s for s in c.predict_sets(X, tree.predict(X)))


# ==================================================================================================== 6 AS-ancorado
def test_beta_zero_is_the_tree_and_unknown_beta_is_rejected():
    X, y = make()
    tree, _ = grow(X, y)
    a = AN.AnchoredTree(tree, X, y, 0.0)
    assert np.array_equal(a.predict(X), tree.predict(X)) and np.allclose(a.predict_proba(X), tree.predict_proba(X))
    with pytest.raises(ValueError):
        AN.AnchoredTree(tree, X, y, 0.3)


def test_anchoring_only_acts_on_uncertain_supported_leaves():
    X, y = make(400)
    tree, _ = grow(X, y, max_nodes=3)
    a = AN.AnchoredTree(tree, X, (y + 1) % 3, 0.5)
    P, Q = tree.predict_proba(X), a.predict_proba(X)
    s = np.sort(P, axis=1)
    sure = s[:, -1] - s[:, -2] >= AN.TAU
    assert np.allclose(P[sure], Q[sure]) and (~sure).any() and not np.allclose(P[~sure], Q[~sure])
    assert np.allclose(Q.sum(axis=1), 1.0)


def test_beta_is_chosen_on_the_training_validation_only_and_ties_go_to_zero():
    X, y = make(300)
    tree, _ = grow(X[:200], y[:200], max_nodes=1)
    unit = CalibrationUnit(tree, np.arange(200), np.arange(200, 300))
    r = AN.select_beta0(unit, X, np.asarray(unit.tree.predict(X)))                     # rótulos = previsões: todos os β₀ empatam
    assert r["beta0"] == 0.0 and r["test_used"] is False and r["validation_rows"] == 100


# ==================================================================================================== 7c Se–Então–Exceção
@pytest.mark.parametrize("opts", [AS4Options(), AS4Options(sampler="gmm", oblique="free"), R4.BASE_OPTIONS], ids=["original", "obliquos", "base_v4"])
@pytest.mark.parametrize("k,seed", [(2, 1), (3, 2), (4, 3)])
def test_rules_are_equivalent_to_the_tree(opts, k, seed):
    X, y = make(260, k=k, seed=seed)
    tree, _ = grow(X, y, opts, seed)
    rules = NE.tree_rules(tree)
    Z = np.random.default_rng(seed).normal(scale=1.5, size=(1500, 6))
    assert np.array_equal(NE.rules_predict(rules, Z), tree.predict(Z)) and np.array_equal(NE.rules_predict(rules, X), tree.predict(X))
    assert sum(r.support for r in rules) == len(X)
    text = NE.rules_text(tree, NAMES, ["um", "dois", "tres", "quatro"][:k])
    assert "SE " in text and "ENTÃO " in text and "x0" not in text


def test_v1_linear_leaves_are_supported(dataset):
    from core.benchmark.semantic import GroupSemanticProvider
    out = AT.run_as_trepan(dataset[0], GroupSemanticProvider({"A": NAMES[:3], "B": NAMES[3:]}), seed=7, config=fast_cfg())
    for arm in ("trepan_original", "o_soft_ll", "as_trepan"):
        t = out.models[arm]
        assert np.array_equal(NE.rules_predict(NE.tree_rules(t), dataset[0].X), t.predict(dataset[0].X)), arm


def test_oblique_text_uses_original_units():
    from core.v4.oblique_splits import ObliqueLiteral, ObliqueTest
    lit = ObliqueLiteral((0, 2), (1.0, -0.5), (10.0, 4.0), (2.0, 0.25), 0.3)
    coefs, t = NE.linear_form(lit)
    X = np.random.default_rng(0).normal(5, 4, size=(400, 3))
    assert np.array_equal(sum(a * X[:, j] for j, a in coefs) > t, lit.evaluate(X))
    assert NE.clause_text(ObliqueTest(1, (lit,)), False, ["a", "b", "c"]) == "0.5·a - 2·c ≤ -2.7"


def test_mofn_and_interval_wording():
    from core.trepan_original import Literal, MofNTest
    t = MofNTest(2, (Literal(0, 1.0), Literal(1, 2.0, False), Literal(2, 3.0)))
    assert NE.clause_text(t, True, NAMES) == "pelo menos 2 de 3 condições [v0 > 1; v1 ≤ 2; v2 > 3]"
    assert NE.clause_text(t, False, NAMES).startswith("menos de 2 de 3 condições")
    one = lambda th, g=True: MofNTest(1, (Literal(0, th, g),))
    assert NE.conditions_text([(one(1.0), True), (one(5.0), False), (one(2.0), True)], NAMES) == ["2 < v0 ≤ 5"]


def test_instance_explanation_names_the_prediction_and_counterside():
    X, y = make()
    tree, _ = grow(X, y)
    cls = ["um", "dois", "tres"]
    for i in range(12):
        text = NE.explain_instance(tree, X[i], NAMES, cls)
        assert f"prevê a classe {cls[int(tree.predict(X[i:i + 1])[0])]}" in text and "Exceções" in text


# ==================================================================================================== 7b contrafactuais
def test_counterfactuals_flip_the_tree_and_respect_every_constraint(full, dataset):
    tree, c = full.models["base_v4"], full.context
    found = 0
    for i in range(25):
        x = dataset[0].X[i]
        r = owl_counterfactuals(tree, c.X_train, x, feature_names=NAMES, semantics=c.semantics, extra_immutable=(2,), oracle=c.oracle)
        assert r["audit"]["test_used"] is False and set(r["audit"]["immutable"]) == {"v1", "v2"}
        for q in r["candidates"]:
            found += 1
            assert tree.predict(q["x"].reshape(1, -1))[0] == q["prediction"] != r["prediction"]
            assert q["x"][1] == x[1] and q["x"][2] == x[2] and q["contract"]["accepted"]
            assert abs(x[0]) > 1.5 or abs(q["x"][0]) <= 1.5
            assert {h["feature"] for h in q["changes"]} == {NAMES[j] for j in np.flatnonzero(q["x"] != x)}
    assert found >= 10


def test_counterfactual_desired_class_and_impossible_request(full, dataset):
    tree, c, x = full.models["base_v4"], full.context, dataset[0].X[0]
    now = int(tree.predict(x.reshape(1, -1))[0])
    want = next(k for k in np.unique(tree.predict(c.X_train)).tolist() if k != now)
    r = owl_counterfactuals(tree, c.X_train, x, feature_names=NAMES, desired=want)
    assert r["candidates"] and all(q["prediction"] == want for q in r["candidates"])
    with pytest.raises(ValueError):
        owl_counterfactuals(tree, c.X_train, x, feature_names=NAMES, desired=now)
    none = owl_counterfactuals(tree, c.X_train, x, feature_names=NAMES, extra_immutable=range(6))
    assert none["candidates"] == []


def test_encoded_attributes_change_as_a_block_with_observed_values():
    rng = np.random.default_rng(4)
    n, lev = 300, None
    lev = rng.integers(0, 3, n)
    X = np.column_stack([rng.normal(size=n), np.eye(3)[lev], rng.integers(20, 80, n)])
    y = ((lev == 1) | (X[:, 4] > 60)).astype(int)
    names = ["a", "cor__x", "cor__y", "cor__z", "idade"]
    enc = {"encoded_feature_names": names, "origins": [{"name": m, "source_column": m.split("__")[0]} for m in names]}
    blocks = blocks_from_encoding(enc, names)
    assert blocks == [[1, 2, 3]]
    tree, _ = grow(X, y, max_features_per_node=5)
    seen = 0
    for i in range(20):
        for q in owl_counterfactuals(tree, X, X[i], feature_names=names, blocks=blocks)["candidates"]:
            seen += 1
            assert sorted(q["x"][1:4]) == [0, 0, 1] and q["x"][4] == round(q["x"][4])
    assert seen > 0


def test_counterfactuals_never_change_whether_a_value_is_missing():
    """Defeito visto no fluxo real com dados mistos: sugeria «idade ausente». O estado de ausência fica o da instância."""
    from core.v4.owl_counterfactuals import missing_indicators
    rng = np.random.default_rng(5)
    n = 300
    miss = rng.random(n) < 0.3
    X = np.column_stack([np.where(miss, 0.0, rng.normal(50, 10, n)), miss.astype(float), rng.normal(size=n), rng.normal(size=n)])
    y = (miss | (X[:, 2] > 0.7)).astype(int)                                           # a ausência é o caminho mais curto para a outra classe
    names = ["idade", "idade__missing", "a", "b"]
    enc = {"encoded_feature_names": names, "origins": [{"source_column": "idade", "role": "value"}, {"source_column": "idade", "role": "missing_indicator"},
                                                       {"source_column": "a", "role": "value"}, {"source_column": "b", "role": "value"}]}
    miss_cols = missing_indicators(enc, names)
    assert miss_cols == [1]
    tree, _ = grow(X, y, max_features_per_node=4)
    kw = dict(feature_names=names, blocks=blocks_from_encoding(enc, names))
    changed = lambda i, **k: [q for q in owl_counterfactuals(tree, X, X[i], **kw, **k)["candidates"] if q["x"][1] != X[i, 1]]
    assert sum(len(changed(i)) for i in range(40)) > 0                                 # sem a regra, acontece
    got = [q for i in range(40) for q in owl_counterfactuals(tree, X, X[i], **kw, missing=miss_cols)["candidates"]]
    assert got and not any(changed(i, missing=miss_cols) for i in range(40))


OWL = """<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
 xmlns:owl="http://www.w3.org/2002/07/owl#" xmlns:xsd="http://www.w3.org/2001/XMLSchema#" xml:base="http://example.org/t43" xmlns="http://example.org/t43#">
<owl:Ontology rdf:about="http://example.org/t43"/>
<owl:AnnotationProperty rdf:about="#immutable"/>
<owl:Class rdf:about="#ConceptA"/><owl:Class rdf:about="#ConceptB"/>
%s
</rdf:RDF>"""


def write_owl(path, names=NAMES, immutable=("v1",)):
    """OWL real: dois conceitos-pai, um intervalo afirmado em cada propriedade e a anotação ``immutable``."""
    rng = ('<rdfs:range><rdfs:Datatype><owl:onDatatype rdf:resource="http://www.w3.org/2001/XMLSchema#double"/><owl:withRestrictions rdf:parseType="Collection">'
           '<rdf:Description><xsd:minInclusive rdf:datatype="http://www.w3.org/2001/XMLSchema#double">-100</xsd:minInclusive></rdf:Description>'
           '</owl:withRestrictions></rdfs:Datatype></rdfs:range>')
    flag = '<immutable rdf:datatype="http://www.w3.org/2001/XMLSchema#boolean">true</immutable>'
    body = "\n".join(f'<owl:DatatypeProperty rdf:about="#{n}"><rdfs:label>{n}</rdfs:label><rdfs:domain rdf:resource="#Concept{"A" if i < len(names) / 2 else "B"}"/>'
                     f'{rng}{flag if n in immutable else ""}</owl:DatatypeProperty>' for i, n in enumerate(names))
    Path(path).write_text(OWL % body, encoding="utf-8")
    return str(path)


def test_real_owl_gives_groups_intervals_and_immutables(tmp_path):
    sem = semantics_from_owl(write_owl(tmp_path / "t.owl"), NAMES)
    assert sem.source == "owl", sem.reason
    assert sem.groups == ((0, 1, 2), (3, 4, 5)) and len(sem.constraints.intervals) == 6 and sem.immutable == (1,)
    assert semantics_from_owl(write_owl(tmp_path / "u.owl", immutable=()), NAMES).immutable == ()


def test_owl_describes_attributes_not_encoded_columns(tmp_path):
    cols = [("v0", "v0", "numeric", "value"), ("v0__missing", "v0", "numeric", "missing_indicator"), ("v1__a", "v1", "nominal", "value"),
            ("v1__b", "v1", "nominal", "value"), ("v2", "v2", "numeric", "value"), ("v3", "v3", "numeric", "value"), ("v4", "v4", "numeric", "value"),
            ("v5__a", "v5", "nominal", "value"), ("v5__b", "v5", "nominal", "value")]
    origins = [dict(zip(("name", "source_column", "kind", "role"), c)) for c in cols]
    sem = semantics_from_owl(write_owl(tmp_path / "t.owl"), [c[0] for c in cols], origins=origins)
    assert sem.source == "owl", sem.reason
    assert sem.groups == ((0, 2, 3, 4), (5, 6, 7, 8)) and sem.immutable == (2, 3)
    assert {i.feature for i in sem.constraints.intervals} == {0, 4, 5, 6}


def test_semantic_enrichment_is_only_a_training_diagnostic(tmp_path, dataset, plain):
    out = R4.run_reloaded_v4(dataset[0], write_owl(tmp_path / "t.owl"), seed=7, config=fast_cfg(),
                             options=R4.ReloadedV4Options(semantic_enrichment=True))
    r = out.extras["semantic_enrichment"]
    assert r["decision"] and r["test_used"] is False and r["oracle_changed"] is False
    assert out.context.oracle.oracle_id == plain.context.oracle.oracle_id
    assert np.array_equal(out.result.predictions["pred__base_v4"], plain.result.predictions["pred__base_v4"])
    json.dumps(r)
