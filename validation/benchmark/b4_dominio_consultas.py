"""B4 (P10) — medição das consultas ao oráculo fora do domínio OWL declarado. Não altera o núcleo.

A restrição já existe no Reloaded histórico: ``semantic_query_projection=True`` (por omissão) projeta cada consulta no domínio OWL
(``xsd:integer`` → arredondamento; ``min/maxInclusive`` → recorte) antes do oráculo. Falta medir (critério do plano):
  1. que fração das consultas do TREPAN Original (que não usa a OWL) cai fora do domínio declarado;
  2. o efeito da projeção na fidelidade do Reloaded (``semantic_query_projection`` True vs False, mesmo oráculo e semente).

Funções puras e reutilizáveis; a campanha só corre com pré-registo e autorização.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np


class RecordingOracle:
    """Envolve um oráculo e regista as linhas de cada consulta (respostas intactas)."""

    def __init__(self, oracle: Any):
        self._oracle = oracle
        self.batches: List[np.ndarray] = []
        self.classes_ = getattr(oracle, "classes_", None)

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        self.batches.append(X.copy())
        return self._oracle.predict(X)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        self.batches.append(X.copy())
        return self._oracle.predict_proba(X)

    def queries(self, n_features: int) -> np.ndarray:
        return np.vstack(self.batches) if self.batches else np.empty((0, n_features))


def out_of_domain_report(queries: np.ndarray, constraints, feature_names: Sequence[str]) -> Dict[str, Any]:
    """Fração de consultas inválidas e, por feature restringida, a fração de valores fora do domínio."""
    Q = np.asarray(queries, dtype=float)
    out: Dict[str, Any] = {"n_queries": int(len(Q)), "constrained_features": 0, "per_feature": {}}
    if constraints is None or not getattr(constraints, "is_active", False) or not len(Q):
        out.update(fraction_invalid_rows=0.0 if len(Q) else None)
        return out
    valid = constraints.sample_validity_mask(Q)
    out["fraction_invalid_rows"] = float(1.0 - valid.mean())
    out["constrained_features"] = len(constraints.specs)
    names = list(map(str, feature_names))
    for j, spec in constraints.specs.items():
        col = Q[:, j]
        bad = np.zeros(len(col), dtype=bool)
        if spec["low"] is not None:
            bad |= col < spec["low"]
        if spec["high"] is not None:
            bad |= col > spec["high"]
        if spec["integer"]:
            bad |= ~np.isclose(col, np.round(col), atol=1e-9)
        out["per_feature"][names[j] if j < len(names) else str(j)] = float(bad.mean())
    return out
