"""Fase 3e: a porta de polaridade está ligada onde o motor agrega features irmãs (OntologyProcessor → hierarchical_aggregate)."""
import numpy as np
import pandas as pd

from core.ontology_processor import OntologyProcessor
from core.owl_runtime import load_ontology_isolated
from core.semantic_polarity import PolarityConfig

XS = "http://www.w3.org/2001/XMLSchema#"
PROPS = {"hasA": "a", "hasB": "b", "hasC": "c", "hasD": "d"}


def _onto(tmp_path):
    body = "".join(f'<owl:DatatypeProperty rdf:about="#{e}"><rdfs:domain rdf:resource="#Parent"/><rdfs:range rdf:resource="{XS}decimal"/>'
                   f'<rdfs:label rdf:datatype="{XS}string">{l}</rdfs:label></owl:DatatypeProperty>\n' for e, l in PROPS.items())
    text = f'''<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
         xmlns:owl="http://www.w3.org/2002/07/owl#" xml:base="http://example.org/pol" xmlns="http://example.org/pol#">
<owl:Ontology rdf:about="http://example.org/pol"/>
<owl:Class rdf:about="#Parent"/>
{body}</rdf:RDF>'''
    p = tmp_path / "pol.owl"
    p.write_text(text, encoding="utf-8")
    return load_ontology_isolated(str(p))


def _frame(signs, n=600, seed=0):
    r = np.random.RandomState(seed)
    X = r.randn(n, 4)
    score = sum(s * X[:, i] for i, s in enumerate(signs))
    y = (score + 0.8 * r.randn(n) > 0).astype(int)
    df = pd.DataFrame(X, columns=list(PROPS.values()))
    df["target"] = y
    return df


def _matches():
    return [{"feature": l, "entity_name": e, "accepted": True} for e, l in PROPS.items()]


def _fit(tmp_path, signs, **kw):
    onto = _onto(tmp_path)
    proc = OntologyProcessor(onto, **kw).fit(_frame(signs), target_column="target", accepted_matches=_matches(), log=False)
    return proc


def _has_aggregate(proc):
    return any(s["kind"] == "hierarchical_aggregate" for s in proc.feature_specs_)


def test_gate_off_keeps_previous_behaviour_even_with_opposite_effects(tmp_path):
    proc = _fit(tmp_path, (1, -1, 1, -1))
    assert _has_aggregate(proc) and proc.polarity_audit_ == []


def test_gate_on_vetoes_aggregation_of_opposite_effect_siblings(tmp_path):
    proc = _fit(tmp_path, (1, -1, 1, -1), polarity_gate=True)
    assert not _has_aggregate(proc)
    assert proc.polarity_audit_ and proc.polarity_audit_[0]["decision"] == "vetoed" and proc.polarity_audit_[0]["dominant_share"] < 0.8
    assert "onto_Parent_aggregate" not in proc.output_features_


def test_gate_on_allows_coherent_siblings(tmp_path):
    proc = _fit(tmp_path, (1, 1, 1, 1), polarity_gate=True)
    assert _has_aggregate(proc) and proc.polarity_audit_[0]["decision"] == "aggregated"
    assert "onto_Parent_aggregate" in proc.output_features_


def test_gate_without_target_labels_does_not_veto_and_says_so(tmp_path):
    onto = _onto(tmp_path)
    df = _frame((1, -1, 1, -1)).drop(columns=["target"])
    proc = OntologyProcessor(onto, polarity_gate=True).fit(df, accepted_matches=_matches(), log=False)
    assert _has_aggregate(proc) and proc.polarity_audit_[0]["decision"] == "not_evaluated_no_target_labels"


def test_custom_polarity_config_is_used(tmp_path):
    strict = _fit(tmp_path, (1, 1, 1, 0.12), polarity_gate=True, polarity_config=PolarityConfig(eps=0.2))
    assert not _has_aggregate(strict)                       # irmão fraco (|e| < eps) bloqueia a agregação


def test_explicit_polarity_labels_path_used_by_the_gui_and_length_check(tmp_path):
    import pytest
    onto = _onto(tmp_path)
    df = _frame((1, -1, 1, -1))
    labels = df["target"].to_numpy()
    feats = df.drop(columns=["target"])
    proc = OntologyProcessor(onto, polarity_gate=True).fit(feats, accepted_matches=_matches(), log=False, polarity_labels=labels)
    assert not _has_aggregate(proc) and proc.polarity_audit_[0]["decision"] == "vetoed"
    with pytest.raises(ValueError):
        OntologyProcessor(onto, polarity_gate=True).fit(feats, accepted_matches=_matches(), log=False, polarity_labels=labels[:-1])
