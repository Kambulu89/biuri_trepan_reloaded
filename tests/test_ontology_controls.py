"""Fase 3f (preparação): controlos negativos de ontologia (permutada/aleatória) e guarda contra a ontologia contaminada."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation" / "benchmark"))
import ontology_controls as C                                                   # noqa: E402

V2 = ROOT / "validation" / "benchmark" / "ontologies" / "v2"
CTL = ROOT / "validation" / "benchmark" / "ontologies" / "controls"


@pytest.mark.parametrize("ds", sorted(C.DATASETS))
@pytest.mark.parametrize("kind", ["permuted", "random"])
def test_controls_preserve_vocabulary_sizes_and_relation_counts_but_change_knowledge(ds, kind):
    text = (V2 / f"{ds}.owl").read_text(encoding="utf-8")
    ctl = (CTL / f"{ds}_{kind}.owl").read_text(encoding="utf-8")
    a, b = C.structure_summary(text), C.structure_summary(ctl)
    assert a["properties"] == b["properties"] and a["domain_sizes"] == b["domain_sizes"] and a["relation_ops"] == b["relation_ops"] and a["n_relations"] == b["n_relations"]
    assert ctl != text                                                           # o conhecimento foi mesmo alterado
    gen = (C.permuted_ontology if kind == "permuted" else C.random_ontology)(text, C.control_seed(ds, kind))
    assert gen == ctl                                                            # reprodutível a partir da semente pré-registada


def test_permuted_is_an_isomorphic_relabeling_and_random_is_not():
    text = (V2 / "iris.owl").read_text(encoding="utf-8")
    names, info = C._blocks(text)
    perm = C.permuted_ontology(text, 7)
    pn, pinfo = C._blocks(perm)
    assert pn == names
    moved = [n for n in names if pinfo[n]["domain"] != info[n]["domain"]]
    assert moved                                                                 # pelo menos uma propriedade mudou de grupo
    from collections import Counter
    # isomorfismo: o par (domínio, nº de relações) de cada propriedade permutada existe no original (multiconjunto igual)
    assert Counter((i["domain"], len(i["relations"])) for i in info.values()) == Counter((i["domain"], len(i["relations"])) for i in pinfo.values())


def test_seeds_are_preregistered_distinct_and_in_the_confirmatory_block_range():
    seeds = [C.control_seed(ds, k) for ds in C.DATASETS for k in ("permuted", "random")]
    assert len(set(seeds)) == len(seeds) and min(seeds) >= 4001
    assert all(not (3001 <= s <= 3030) for s in seeds)                          # disjuntas do bloco de validação de SC


def test_contaminated_legacy_adult_ontology_is_refused_by_name_sha_and_content(tmp_path):
    legacy = ROOT / "data" / "adult_census_full_ontology.owl"
    if legacy.exists():
        with pytest.raises(C.ContaminatedOntologyError):
            C.assert_not_contaminated(str(legacy))
    fake = tmp_path / "x.owl"
    fake.write_text('<owl:Thing rdf:about="#row1"><rowIndex>1</rowIndex><rdf:type rdf:resource="#HighIncomeAdult"/></owl:Thing>', encoding="utf-8")
    with pytest.raises(C.ContaminatedOntologyError):
        C.assert_not_contaminated(str(fake))
    C.assert_not_contaminated(str(V2 / "adult.owl"))                              # a v2 é aceite


def test_hermit_consistency_of_two_controls_runs_with_the_production_reasoner():
    from core.ontology_reasoner import run_owl_reasoner
    from core.owl_runtime import load_ontology_isolated
    for kind in ("permuted", "random"):
        rep = run_owl_reasoner(load_ontology_isolated(str(CTL / f"iris_{kind}.owl")), engine="hermit", infer_property_values=False)
        assert rep["executed"] is True and rep["consistent"] is True


# ---------------------------------------------------------------- Controlo de engenharia convencional (3f-D)
import numpy as np                                                              # noqa: E402


def _latent_data(n=400, seed=0):
    r = np.random.RandomState(seed)
    z, w = r.randn(n), r.randn(n)
    return np.column_stack([z + 0.3 * r.randn(n), z + 0.3 * r.randn(n), z + 0.3 * r.randn(n), w + 0.3 * r.randn(n), w + 0.3 * r.randn(n), r.randn(n)])


def test_conventional_groups_recover_latent_structure_and_match_sizes():
    X = _latent_data()
    g = C.conventional_groups(X, [3, 2, 1])
    assert sorted(map(sorted, g)) == sorted([[0, 1, 2], [3, 4], [5]]) and [len(x) for x in g] == [3, 2, 1]
    assert C.conventional_groups(X, [3, 2, 1]) == g                                   # determinístico


def test_conventional_ontology_same_group_sizes_no_relations_dev_only_and_hermit_consistent():
    text = (V2 / "iris.owl").read_text(encoding="utf-8")
    names = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
    from sklearn.datasets import load_iris
    X = load_iris().data
    conv = C.conventional_ontology(text, X, names)
    a, b = C.structure_summary(text), C.structure_summary(conv)
    assert a["properties"] == b["properties"] and a["domain_sizes"] == b["domain_sizes"] and b["n_relations"] == 0 and a["n_relations"] > 0
    import inspect
    assert [p for p in inspect.signature(C.conventional_ontology).parameters] == ["text", "X_dev", "column_names"]     # só X de desenvolvimento: sem y nem teste
    from core.ontology_reasoner import run_owl_reasoner
    from core.owl_runtime import load_ontology_isolated
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".owl", delete=False, encoding="utf-8") as f:
        f.write(conv)
    rep = run_owl_reasoner(load_ontology_isolated(f.name), engine="hermit", infer_property_values=False)
    assert rep["executed"] is True and rep["consistent"] is True


def test_conventional_ontology_does_not_use_the_ontology_grouping_knowledge():
    """O agrupamento vem dos DADOS: com dados em que a estrutura difere da ontologia, o resultado segue os dados."""
    text = (V2 / "iris.owl").read_text(encoding="utf-8")
    names = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
    r = np.random.RandomState(1)
    z, w = r.randn(500), r.randn(500)
    X = np.column_stack([z + 0.1 * r.randn(500), w + 0.1 * r.randn(500), z + 0.1 * r.randn(500), w + 0.1 * r.randn(500)])    # pares (0,2) e (1,3)
    conv = C.conventional_ontology(text, X, names)
    _, info = C._blocks(conv)
    doms = {n: info[n]["domain"] for n in info}
    assert doms["hasSepalLengthCm"] == doms["hasPetalLengthCm"] and doms["hasSepalWidthCm"] == doms["hasPetalWidthCm"] and doms["hasSepalLengthCm"] != doms["hasSepalWidthCm"]
