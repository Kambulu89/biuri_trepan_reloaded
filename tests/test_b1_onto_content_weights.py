"""B1 (protótipo, flag): peso das colunas derivadas pelo conteúdo da OWL. Desligado por omissão (pesos fixos por prefixo);
ligado, a ontologia real e as de controlo (mapeamento baralhado, rótulos permutados, grupos aleatórios) dão pesos diferentes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.arff_io import read_arff
from core.onto_content_weights import content_gain_weights
from core.ontology_processor import OntologyProcessor
from core.ontology_quality import OntologyQualityGate
from core.semantic_controls import shuffle_accepted_matches

pytest.importorskip("owlready2")
from core.owl_runtime import load_ontology_isolated  # noqa: E402

D = Path(__file__).resolve().parents[1] / "experiments" / "ontology_enrichment_study" / "synthetic"


@pytest.fixture(scope="module")
def train():
    df = read_arff(str(D / "s1_seed1.arff"))
    df = df[0] if isinstance(df, tuple) else df
    X = df.drop(columns=[df.columns[-1]])                 # o alvo nunca é usado
    return X.sample(frac=0.7, random_state=0)


def _fit(train, owl, shuffle=False):
    onto = load_ontology_isolated(str(D / owl))
    matches = [d.__dict__ for d in OntologyQualityGate().match_features(list(train.columns), onto)]
    if shuffle:
        matches = shuffle_accepted_matches(matches, seed=0)
    return OntologyProcessor(onto).fit(train, accepted_matches=[m for m in matches if m.get("accepted")], log=False)


def _weights(proc):
    names = [s["name"] for s in proc.feature_specs_]
    audit = content_gain_weights(names, proc.feature_specs_, proc.column_entity_map_, proc._entity_by_name(),
                                 proc.quality_gate._candidate_score, 2.5, coherence=proc.source_coherence_)
    return np.array([audit[n]["weight"] for n in names])


def test_real_ontology_gets_higher_weights_than_every_control(train):
    real = _weights(_fit(train, "s1_seed1_correct.owl"))
    controls = {"mapeamento baralhado": _weights(_fit(train, "s1_seed1_correct.owl", shuffle=True)),
                "rótulos permutados": _weights(_fit(train, "s1_seed1_perm.owl")),
                "grupos aleatórios": _weights(_fit(train, "s1_seed1_rand.owl"))}
    assert real.min() >= 1.0 and real.max() <= 2.5
    for name, w in controls.items():
        assert w.mean() < real.mean() - 0.3, (name, w.mean(), real.mean())


def test_coherence_is_audit_only_and_does_not_change_the_transform(train):
    proc = _fit(train, "s1_seed1_correct.owl")
    assert set(proc.source_coherence_) <= {s["name"] for s in proc.feature_specs_}
    assert all("coherence" not in s for s in proc.feature_specs_)
    assert all(0.0 <= v <= 1.0 for v in proc.source_coherence_.values())


def test_extractor_flag_off_keeps_the_fixed_prefix_weight(train):
    from core.trepan_reloaded_extractor import TrepanReloadedExtractor
    ext = TrepanReloadedExtractor(onto_feature_bias_weight=2.5)
    ext.ontology_processor = _fit(train, "s1_seed1_correct.owl")
    names = list(train.columns) + [s["name"] for s in ext.ontology_processor.feature_specs_]
    assert ext.onto_weight_source == "prefix"
    w = ext._build_feature_gain_weights(names)
    onto = [i for i, n in enumerate(names) if n.startswith("onto_")]
    assert np.all(w[onto] == 2.5)
    ext.onto_weight_source = "ontology_content"
    w2 = ext._build_feature_gain_weights(names)
    assert not np.array_equal(w2[onto], w[onto]) and ext.onto_content_weight_audit_
    base = [i for i, n in enumerate(names) if not n.startswith("onto_")]
    assert np.array_equal(w2[base], w[base])                  # colunas originais não mudam
