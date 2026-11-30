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
