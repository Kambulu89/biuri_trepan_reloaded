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
    immutable: Tuple[int, ...] = ()                   # 7b: colunas com a anotação afirmada «imutável» (só para contrafactuais)


IMMUTABLE_ANNOTATIONS = ("immutable", "isimmutable", "imutavel", "notactionable")      # nome local, sem maiúsculas nem separadores


def immutable_columns(ontology, graph, feature_names: Sequence[str]) -> Tuple[int, ...]:
    """Colunas cuja entidade OWL tem uma anotação ``immutable``/``notActionable`` = ``true``. Nada se deduz do nome da variável."""
    marks = [a for a in ontology.annotation_properties() if str(a.name).lower().replace("_", "").replace("-", "") in IMMUTABLE_ANNOTATIONS]
    if not marks:
        return ()
    yes = lambda v: v is True or str(v).strip().lower() in ("true", "1")
    flagged = {str(e.name) for e in list(ontology.data_properties()) + list(ontology.object_properties()) + list(ontology.classes())
               if any(yes(v) for a in marks for v in a[e])}
    return tuple(j for j, nm in enumerate(feature_names) if str(graph.entity_for_feature(nm)) in flagged)


def groups_from_labels(labels: Sequence[Optional[str]]) -> Tuple[Tuple[int, ...], ...]:
    """Rótulo de grupo por coluna (``None`` = sem grupo) → tuplos de índices com ≥ 2 colunas, por ordem da primeira coluna."""
    by = {}
    for j, g in enumerate(labels):
        if g is not None and str(g).lower() not in ("general", "none", ""):
            by.setdefault(str(g), []).append(j)
    return tuple(tuple(v) for v in by.values() if len(v) >= 2)


def semantics_from_owl(path: str, feature_names: Sequence[str], reasoner_engine: str = "hermit", origins: Optional[Sequence[dict]] = None) -> V4Semantics:
    """Carrega, verifica (reasoner + quality gate) e lê a OWL. Ausente, inválida ou rejeitada → estrutura vazia com o motivo (S0/S1).

    ``origins`` (auditoria EC11, uma entrada por coluna): a ontologia descreve atributos, não colunas codificadas. Os grupos e os imutáveis
    herdam-se do atributo, os indicadores de falta ficam fora dos grupos e os intervalos só se aplicam a colunas numéricas."""
    columns = [str(n) for n in feature_names]
    if origins is not None and len(origins) != len(columns):
        raise ValueError("origins precisa de uma entrada por coluna.")
    source = columns if origins is None else [str(o["source_column"]) for o in origins]
    numeric = columns if origins is None else [s if o.get("kind") == "numeric" and o.get("role") == "value" else "" for s, o in zip(source, origins)]
    names = list(dict.fromkeys(source))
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
    by_name = {}
    for nm in names:
        gl = [g for g in (graph.feature_groups.get(nm) or []) if not str(g).startswith("<class") and g not in JUNK_GROUPS]
        by_name[nm] = gl[-1] if gl else None
    labels = [by_name[s] if origins is None or origins[j].get("role") == "value" else None for j, s in enumerate(source)]
    groups = tuple(g for g in groups_from_labels(labels) if len({source[j] for j in g}) >= 2)       # um só atributo codificado não é um conceito
    return V4Semantics(groups, constraints_from_ontology(onto, graph, numeric), "owl", immutable=immutable_columns(onto, graph, source))
