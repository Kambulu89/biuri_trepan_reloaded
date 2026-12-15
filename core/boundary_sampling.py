"""v3.2 — membership queries perto da fronteira do oráculo (genérico, sem conhecimento do dataset).

Uma fração das consultas de um nó parte das linhas reais do nó com **menor margem** do oráculo (``p₁ − p₂``, as duas maiores probabilidades)
e perturba-as com ruído gaussiano com a **covariância local** (k vizinhos reais mais próximos, em unidades padronizadas pelo desvio do nó).
Opcionalmente a covariância é **mascarada** (``cov_mask``; p. ex. blocos por grupo OWL — decidido pelo chamador, nunca aqui). As linhas geradas
são ajustadas a valores observados nas colunas discretas, projetadas pelo chamador (``project``) e só depois filtradas pelas restrições do
caminho do nó; nunca se devolve uma linha que viole as restrições. O orçamento não aumenta: o chamador completa com o sorteio normal.

Determinismo: todo o acaso vem do ``rng`` recebido (o chamador usa um gerador dedicado, para não alterar os outros fluxos aleatórios).
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Sequence

import numpy as np

MAX_ROUNDS = 20


def oracle_margin(proba: np.ndarray) -> np.ndarray:
    """``p₁ − p₂`` por linha (1 com uma só classe)."""
    p = np.asarray(proba, dtype=float)
    if p.ndim != 2 or p.shape[1] < 2:
        return np.ones(len(p))
    top = np.sort(p, axis=1)
    return top[:, -1] - top[:, -2]


def boundary_anchor_indices(margin: np.ndarray, quantile: float) -> np.ndarray:
    """Índices das ``ceil(quantile·n)`` linhas (mínimo 1) de menor margem; desempate estável pela ordem das linhas."""
    n = len(margin)
    if n == 0:
        return np.empty(0, dtype=int)
    m = max(1, int(math.ceil(float(quantile) * n)))
    return np.argsort(np.asarray(margin, dtype=float), kind="stable")[: min(m, n)]


def _snap(rows: np.ndarray, discrete_values: Sequence[Optional[np.ndarray]]) -> np.ndarray:
    for j, values in enumerate(discrete_values):
        if values is None or len(values) == 0:
            continue
        v = np.asarray(values, dtype=float)                     # ordenados (np.unique no ajuste do modelo marginal)
        pos = np.clip(np.searchsorted(v, rows[:, j]), 1, len(v) - 1) if len(v) > 1 else np.zeros(len(rows), dtype=int)
        if len(v) > 1:
            left, right = v[pos - 1], v[pos]
            rows[:, j] = np.where(np.abs(rows[:, j] - left) <= np.abs(right - rows[:, j]), left, right)
        else:
            rows[:, j] = v[0]
    return rows


def _factor(cov: np.ndarray) -> np.ndarray:
    """Fator ``F`` com ``F Fᵀ = cov`` (PSD; valores próprios negativos numéricos cortados a 0)."""
    w, V = np.linalg.eigh(0.5 * (cov + cov.T))
    return V * np.sqrt(np.clip(w, 0.0, None))


def boundary_queries(
    real_X: np.ndarray,
    proba: np.ndarray,
    n: int,
    accepts: Callable[[np.ndarray], np.ndarray],
    rng: np.random.Generator,
    *,
    margin_quantile: float = 0.2,
    k: int = 20,
    cov_mask: Optional[np.ndarray] = None,
    discrete_values: Optional[Sequence[Optional[np.ndarray]]] = None,
    project: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> tuple[np.ndarray, Dict[str, object]]:
    """Até ``n`` consultas de fronteira que satisfazem ``accepts``; devolve ``(linhas, auditoria)``."""
    X = np.asarray(real_X, dtype=float)
    d = X.shape[1] if X.ndim == 2 else 0
    audit: Dict[str, object] = {"requested": int(n), "generated": 0, "rejected": 0, "anchors": 0, "k": 0,
                                "margin_anchor_mean": None, "masked": cov_mask is not None, "reason": "ok"}
    if n <= 0 or len(X) < 2:
        audit["reason"] = "too_few_real_rows" if n > 0 else "none_requested"
        return np.empty((0, d)), audit
    margin = oracle_margin(proba)
    anchors = boundary_anchor_indices(margin, margin_quantile)
    kk = int(min(int(k), len(X) - 1))
    audit.update(anchors=int(len(anchors)), k=kk, margin_anchor_mean=float(np.mean(margin[anchors])))
    scale = np.std(X, axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    Z = X / scale
    factors: Dict[int, np.ndarray] = {}

    def factor_of(a: int) -> np.ndarray:
        f = factors.get(a)
        if f is None:
            dist = np.sum((Z - Z[a]) ** 2, axis=1)
            order = np.argsort(dist, kind="stable")
            nn = order[order != a][:kk]
            cov = np.cov(X[nn].T, ddof=1) if len(nn) >= 2 else np.zeros((d, d))
            cov = np.atleast_2d(cov)
            if cov_mask is not None:
                cov = cov * cov_mask
            f = factors[a] = _factor(cov)
        return f

    out: list[np.ndarray] = []
    remaining = int(n)
    for _ in range(MAX_ROUNDS):
        if remaining <= 0:
            break
        pick = anchors[rng.integers(0, len(anchors), size=remaining)]
        noise = rng.standard_normal((remaining, d))
        rows = np.empty((remaining, d))
        for i, a in enumerate(pick):
            rows[i] = X[a] + factor_of(int(a)) @ noise[i]
        if discrete_values is not None:
            rows = _snap(rows, discrete_values)
        if project is not None:
            rows = np.asarray(project(rows), dtype=float)
        ok = np.asarray(accepts(rows), dtype=bool)
        audit["rejected"] = int(audit["rejected"]) + int((~ok).sum())
        if ok.any():
            take = rows[ok][:remaining]
            out.append(take)
            remaining -= len(take)
    rows = np.vstack(out) if out else np.empty((0, d))
    audit["generated"] = int(len(rows))
    if remaining > 0:
        audit["reason"] = "constraints_rejected_some"
    return rows, audit


def group_covariance_mask(groups: Sequence[Optional[str]]) -> Optional[np.ndarray]:
    """Máscara de covariância por blocos de grupo (diagonal sempre 1). ``None`` se nenhum grupo tem ≥ 2 features (sem estrutura a impor)."""
    g = [None if v in (None, "") else str(v) for v in groups]
    if not any(g.count(v) > 1 for v in g if v is not None):
        return None
    d = len(g)
    mask = np.eye(d)
    for i in range(d):
        for j in range(d):
            if i != j and g[i] is not None and g[i] == g[j]:
                mask[i, j] = 1.0
    return mask


__all__ = ["oracle_margin", "boundary_anchor_indices", "boundary_queries", "group_covariance_mask"]
