"""B1 (P06, protótipo isolado por flag): peso de ganho das colunas derivadas da OWL a partir do CONTEÚDO da ontologia.

Hoje qualquer coluna ``onto_*`` recebe o mesmo peso fixo (``onto_feature_bias_weight``, 2,5 por omissão) só por causa do
prefixo, e uma ontologia permutada recebe o mesmo bónus. Aqui o peso de cada coluna derivada é

    w = 1 + (W − 1) · q,     q = correspondência × coerência  (∈ [0, 1])

* correspondência = média, sobre as colunas de origem, da pontuação nome da coluna ↔ entidade OWL mapeada, RECALCULADA pelo
  quality gate a partir do mapeamento atual (nunca copiada de um relatório): baixa se o mapeamento coluna→entidade estiver baralhado;
* coerência = média de |correlação| entre as colunas de origem no TREINO, sem rótulos (``OntologyProcessor.source_coherence_``;
  1 para features com uma só origem): baixa se a OWL agrupar colunas que nos dados não variam em conjunto (ontologia com rótulos
  permutados ou grupos aleatórios, que a correspondência por nome não deteta).

``W`` é o peso máximo configurado. Genérico: sem nomes de datasets, rótulos ou resultados. Nada aqui é usado sem a flag do extrator.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import numpy as np


def derived_feature_quality(
    sources: Sequence[str],
    column_entity_map: Mapping[str, str],
    entities_by_name: Mapping[str, Any],
    scorer: Callable[[str, Any], float],
) -> Optional[float]:
    """Qualidade média (∈ [0, 1]) da correspondência coluna→entidade das colunas de origem; None se nenhuma estiver mapeada."""
    scores = []
    for column in sources:
        entity = entities_by_name.get(column_entity_map.get(str(column), ""))
        if entity is None:
            continue
        scores.append(float(np.clip(scorer(str(column), entity), 0.0, 1.0)))
    return float(np.mean(scores)) if scores else None


def content_gain_weights(
    feature_names: Sequence[str],
    specs: Sequence[Mapping[str, Any]],
    column_entity_map: Mapping[str, str],
    entities_by_name: Mapping[str, Any],
    scorer: Callable[[str, Any], float],
    max_weight: float,
    coherence: Optional[Mapping[str, float]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Peso por feature derivada (só as que têm especificação com ``sources``/``source``), com a qualidade usada (auditoria)."""
    by_name = {str(s.get("name")): s for s in specs}
    out: Dict[str, Dict[str, Any]] = {}
    for name in map(str, feature_names):
        spec = by_name.get(name)
        if spec is None:
            continue
        sources = list(spec.get("sources") or ([spec["source"]] if spec.get("source") else []))
        match = derived_feature_quality(sources, column_entity_map, entities_by_name, scorer)
        coh = 1.0 if len(sources) < 2 else float((coherence or {}).get(name, 0.0))
        q = None if match is None else match * coh
        weight = 1.0 if q is None else 1.0 + (float(max_weight) - 1.0) * q
        out[name] = {"weight": float(weight), "quality": q, "match": match, "coherence": coh, "sources": sources, "kind": spec.get("kind")}
    return out
