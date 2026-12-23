"""Estrutura semântica que 3b e 1b recebem: grupos por conceito-pai e restrições afirmadas, lidos de uma OWL validada."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

from core.v4.owl_projection import OwlConstraints, constraints_from_ontology


@dataclass(frozen=True)
class V4Semantics:
    groups: Tuple[Tuple[int, ...], ...] = ()          # índices de coluna por conceito-pai (só grupos com ≥ 2 colunas)
    constraints: OwlConstraints = field(default_factory=OwlConstraints)
    source: str = "none"
    reason: str = ""


def groups_from_labels(labels: Sequence[Optional[str]]) -> Tuple[Tuple[int, ...], ...]:
    """Rótulo de grupo por coluna (``None`` = sem grupo) → tuplos de índices com ≥ 2 colunas, por ordem da primeira coluna."""
    by = {}
    for j, g in enumerate(labels):
        if g is not None and str(g).lower() not in ("general", "none", ""):
            by.setdefault(str(g), []).append(j)
    return tuple(tuple(v) for v in by.values() if len(v) >= 2)


def semantics_from_owl(path: str, feature_names: Sequence[str], reasoner_engine: str = "hermit") -> V4Semantics:
    """Carrega, verifica (reasoner + quality gate) e lê a OWL. Ausente, inválida ou rejeitada → estrutura vazia com o motivo (S0/S1)."""
    names = [str(n) for n in feature_names]
    if not path:
        return V4Semantics(reason="sem ontologia")
    try:
        from core.benchmark.semantic import JUNK_GROUPS
        from core.ontology_quality import OntologyQualityGate
        from core.ontology_reasoner import run_owl_reasoner
        from core.ontology_semantic_graph import OntologySemanticGraph
        from core.owl_runtime import load_ontology_isolated
        onto = load_ontology_isolated(str(path))
        reasoner = run_owl_reasoner(onto, engine=reasoner_engine, infer_property_values=True, debug=0)
        report = OntologyQualityGate().evaluate(names, onto, reasoner_report=reasoner, require_reasoner=True)
    except Exception as exc:  # noqa: BLE001 - uma OWL inválida nunca derruba a extração: fica o Original equivalente
        return V4Semantics(reason=f"OWL inválida: {type(exc).__name__}: {exc}")
    if not report.accepted:
        return V4Semantics(reason=f"rejeitada pelo quality gate: {report.issues}")
    graph = OntologySemanticGraph.from_ontology(onto, accepted_matches=[m for m in report.matches if m.get("accepted")])
    labels = []
    for nm in names:
        gl = [g for g in (graph.feature_groups.get(nm) or []) if not str(g).startswith("<class") and g not in JUNK_GROUPS]
        labels.append(gl[-1] if gl else None)
    return V4Semantics(groups_from_labels(labels), constraints_from_ontology(onto, graph, names), "owl")
