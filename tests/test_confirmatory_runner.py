"""Fase 3f: preparação de unidades (ARFF baralhado por semente, OWL por variante) e gerador sintético."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "validation" / "benchmark")]
import reloaded_v2_confirmatory_runner as R                                      # noqa: E402
import ontology_controls as C                                                    # noqa: E402


def _arff_rows(path):
    lines = open(path, encoding="utf-8").read().split("@data\n", 1)[1].strip().split("\n")
    return [l.split(",") for l in lines]


def test_prepare_all_variants_shuffle_by_seed_and_keep_class_counts():
    d1, d2 = tempfile.mkdtemp(), tempfile.mkdtemp()
    a1, o1, m1 = R.prepare("iris", 4001, "correct", d1)
    a2, o2, _ = R.prepare("iris", 4002, "correct", d2)
    r1, r2 = _arff_rows(a1), _arff_rows(a2)
    assert len(r1) == len(r2) == 150 and r1 != r2                                   # semente diferente ⇒ ordem diferente
    from collections import Counter
    assert Counter(r[-1] for r in r1) == Counter(r[-1] for r in r2)                  # mesmas classes
    assert m1["dev_rows_expected"] == 105
    for v in ("permuted", "random", "conventional"):
        a, o, _ = R.prepare("iris", 4001, v, tempfile.mkdtemp())
        assert os.path.exists(o) and C.structure_summary(open(o, encoding="utf-8").read())["properties"] == C.structure_summary(open(o1, encoding="utf-8").read())["properties"]


def test_conventional_variant_uses_only_the_dev_split_the_gui_will_use(monkeypatch):
    seen = {}
    real = C.conventional_ontology

    def spy(text, X_dev, names):
        seen["n"] = len(X_dev)
        return real(text, X_dev, names)

    monkeypatch.setattr(C, "conventional_ontology", spy)
    R.prepare("iris", 4003, "conventional", tempfile.mkdtemp())
    assert seen["n"] == 105                                                          # 70 % de 150 (a partição estratificada 70/30 da GUI), nunca o teste


def test_contaminated_adult_ontology_cannot_be_prepared(monkeypatch):
    monkeypatch.setattr(C, "V2", str(ROOT / "data"))
    # aponta o diretório «v2» para data/: o ficheiro legado 'adult_census_full_ontology.owl' nunca é escolhido por nome, mas qualquer tentativa de usar um OWL com instâncias falha
    with pytest.raises(Exception):
        C.assert_not_contaminated(str(ROOT / "data" / "adult_census_full_ontology.owl"))


def test_synthetic_latent_is_new_data_per_seed_and_its_ontology_matches_the_generator():
    import validation.benchmark.datasets_synthetic_latent as syn
    X1, y1, n, _, _ = syn.generate(4001)
    X2, y2, _, _, _ = syn.generate(4002)
    assert X1.shape == (300, 9) and not np.array_equal(X1, X2) and set(np.unique(y1)) <= {0, 1}
    text = (ROOT / "validation" / "benchmark" / "ontologies" / "v2" / "synthetic_latent.owl").read_text(encoding="utf-8")
    s = C.structure_summary(text)
    assert s["domain_sizes"] == [2, 3, 4] and len(s["properties"]) == 9
    for k in ("permuted", "random"):
        ctl = (ROOT / "validation" / "benchmark" / "ontologies" / "controls" / f"synthetic_latent_{k}.owl").read_text(encoding="utf-8")
        assert C.structure_summary(ctl)["domain_sizes"] == s["domain_sizes"] and ctl != text


def test_wave_queue_is_the_preregistered_subset_v21():
    import reloaded_v2_wave_queue as Q
    w1, w2, w3 = Q.units(1), Q.units(2), Q.units(3)
    allu = w1 + w2 + w3
    assert len(set(allu)) == len(allu) and not set(w1) & set(w2) and not set(w1) & set(w3) and not set(w2) & set(w3)
    assert all(u[1] in range(4001, 4006) for u in w1 + w2) and all(u[1] in range(4006, 4011) for u in w3)
    assert not [u for u in allu if u[0] in ("iris", "wine") and (u[3] != "MLP" or u[4])]                    # iris/wine só Nível 1
    assert not [u for u in w3 if u[3] != "MLP" or u[4]]                                                      # sintético 4006–4010 só Nível 1
    assert not [u for u in allu if (u[3] != "MLP" or u[4]) and u[0] == "synthetic_latent" and u[1] > 4005]
    per = {ds: len([u for u in allu if u[0] == ds]) for ds in Q.WAVES[1]["datasets"] + Q.WAVES[2]["datasets"]}
    assert per["breast_cancer"] == 50 and per["german_credit"] == 50 and per["digits"] == 12 and per["adult"] == 50 and per["iris"] == 20 and per["wine"] == 20
    # as 4 primeiras unidades de cada vaga são de (dataset, semente) distintos e são o braço «primer» (correta/MLP)
    for w in (w1, w2):
        first4 = w[:4]
        assert len({(u[0], u[1]) for u in first4}) == 4 and all(u[2:] == ("correct", "MLP", 0) for u in first4)
    total = len(allu)
    assert total == 272, total
    assert not [u for u in allu if u[0] == "digits" and (u[1] > 4003 or u[3] != "MLP" or u[4])]      # digits reduzido: 4001–4003, só Nível 1
    assert R.REDUCED_M == {"digits": 1}
