"""7b (v4.3): contrafactuais plausíveis de uma instância com as restrições AFIRMADAS na OWL (imutáveis, intervalos, disjunções).

Explica a ÁRVORE escolhida: o contrafactual muda a previsão dela. Não muda nenhum modelo. A concordância do Oracle reporta-se à parte.
Mundo aberto: só conta como violação o que contradiz um axioma que a própria instância cumpre. Não há afirmação causal.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from core.counterfactual_contract import validate_counterfactual_candidate
from core.plausible_counterfactuals import generate_instance_boundary_counterfactuals

METHOD = "PLAUSIBLE-OWL"
METHOD_LABEL = "Fronteira plausível + restrições OWL"
DENSITY_QUANTILE = 0.99                  # distância ao treino aceite: até este quantil das distâncias entre linhas de treino vizinhas


def blocks_from_encoding(encoding: Optional[Dict[str, Any]], feature_names: Sequence[str]) -> List[List[int]]:
    """Colunas codificadas do mesmo atributo de origem (auditoria EC11), que têm de mudar juntas."""
    column = {str(n): j for j, n in enumerate(feature_names)}
    by: Dict[str, List[int]] = {}
    for name, o in zip((encoding or {}).get("encoded_feature_names") or [], (encoding or {}).get("origins") or []):
        if str(name) in column:
            by.setdefault(str(o.get("source_column")), []).append(column[str(name)])
    return [b for b in by.values() if len(b) > 1]


def missing_indicators(encoding: Optional[Dict[str, Any]], feature_names: Sequence[str]) -> List[int]:
    """Colunas EC11 que só dizem se o valor está ausente: o estado delas nunca muda num contrafactual."""
    column = {str(n): j for j, n in enumerate(feature_names)}
    return [column[str(n)] for n, o in zip((encoding or {}).get("encoded_feature_names") or [], (encoding or {}).get("origins") or [])
            if o.get("role") == "missing_indicator" and str(n) in column]


def _density_limit(X: np.ndarray) -> float:
    """Quantil global das distâncias ao vizinho mais próximo (variáveis em desvios-padrão)."""
    from sklearn.neighbors import NearestNeighbors
    Z = X / (np.std(X, axis=0) + 1e-9)
    dist, _ = NearestNeighbors(n_neighbors=2).fit(Z).kneighbors(Z)
    return float(np.quantile(dist[:, 1], DENSITY_QUANTILE)) + 1e-9


def owl_counterfactuals(tree, X_train, x, *, feature_names: Sequence[str], semantics=None, extra_immutable: Sequence[int] = (), desired=None,
                        blocks: Optional[Sequence[Sequence[int]]] = None, missing: Sequence[int] = (), oracle=None,
                        max_results: int = 5) -> Dict[str, Any]:
    """Candidatos aceites pelo contrato, com as alterações por variável. ``semantics`` = ``None`` ou sem OWL: só os imutáveis pedidos."""
    X, x = np.asarray(X_train, dtype=float), np.asarray(x, dtype=float).ravel()
    names = [str(n) for n in feature_names]
    axioms = [a for a in (semantics.constraints.axioms if semantics is not None else ()) if not a.violated(x.reshape(1, -1))[0]]
    owl_immutable = tuple(semantics.immutable) if semantics is not None else ()

    def valid(rows):
        out = np.ones(len(rows), dtype=bool)
        for a in axioms:
            out &= ~a.violated(rows)
        return out

    found, audit = generate_instance_boundary_counterfactuals(tree, X, x, desired=desired, immutable=sorted({*owl_immutable, *map(int, extra_immutable)}),
                                                              blocks=blocks, state_columns=missing, row_validator=valid, max_results=max(4 * int(max_results), 1))
    limit = _density_limit(X)
    accepted, rejected = [], []
    for c in found:
        check = validate_counterfactual_candidate(tree, x, c["x"], expected_n_features=len(names), minimum_confidence=0.0,
                                                  semantic_valid=bool(valid(c["x"].reshape(1, -1))[0]), density_ok=c["manifold_distance"] <= limit)
        rec = dict(c, prediction=check["teacher_prediction_after"], contract=check,
                   changes=[{"feature": names[j], "original": float(x[j]), "counterfactual": float(c["x"][j])}
                            for b in c["changed"] for j in b if c["x"][j] != x[j]],
                   oracle_prediction=None if oracle is None else np.asarray(oracle.predict(c["x"].reshape(1, -1)))[0])
        (accepted if check["accepted"] else rejected).append(rec)
    audit.update(owl_axioms_asserted=len(semantics.constraints.axioms) if semantics is not None else 0, owl_axioms_applied=len(axioms),
                 owl_immutable=[names[j] for j in owl_immutable], user_immutable=[names[int(j)] for j in extra_immutable],
                 owl_source=getattr(semantics, "source", "none"), owl_reason=getattr(semantics, "reason", ""),
                 rejected_by_contract=len(rejected), immutable=[names[j] for j in audit["immutable"]])
    return {"method": METHOD, "prediction": audit["source_class"], "candidates": accepted[: int(max_results)], "rejected": rejected, "audit": audit}


__all__ = ["owl_counterfactuals", "blocks_from_encoding", "missing_indicators", "METHOD", "METHOD_LABEL"]
