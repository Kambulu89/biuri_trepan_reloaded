"""5a (v4): conceitos acoplados descobertos no MLP (docs/v4_nextgen/PREREGISTO_V4_42.md §2.2).

Trilha AS: é uma PSEUDO-ontologia. Os grupos vêm das derivadas do oráculo, nunca de uma OWL, e nenhum ganho seu se atribui à ontologia.

Duas variáveis pertencem ao mesmo conceito se as derivadas das probabilidades do oráculo em ordem a elas forem proporcionais nas linhas de treino
(o que acontece quando só atuam através de uma soma ponderada comum). O nº de conceitos escolhe-se pela silhueta e a partição só se usa se for
estável entre duas metades das linhas. Não usa rótulos reais nem teste.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

STEP = 0.1                  # passo da diferença central, em desvios-padrão
MIN_STABILITY = 0.5         # índice de Rand ajustado mínimo entre as duas metades
SOURCE = "mlp_concepts"


@dataclass(frozen=True)
class DiscoveredConcepts:
    groups: Tuple[Tuple[int, ...], ...] = ()
    stability: float = 0.0
    silhouette: float = 0.0
    oracle_rows: int = 0
    reason: str = ""
    source: str = SOURCE
    ontological: bool = False


def probability_gradients(oracle, X: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """(variáveis, linhas, classes − 1): derivadas centrais das probabilidades do oráculo."""
    sd = X.std(axis=0)
    out = []
    for j in cols:
        hi, lo = X.copy(), X.copy()
        hi[:, j] += STEP * sd[j]
        lo[:, j] -= STEP * sd[j]
        out.append((np.asarray(oracle.predict_proba(hi)) - np.asarray(oracle.predict_proba(lo)))[:, :-1])
    return np.asarray(out)


def _distance(G: np.ndarray) -> np.ndarray:
    G = G.reshape(len(G), -1)
    norm = np.linalg.norm(G, axis=1, keepdims=True)
    G = G / np.where(norm > 0, norm, 1.0)
    D = np.clip(1.0 - np.abs(G @ G.T), 0.0, None)
    D = np.round(0.5 * (D + D.T), 12)
    np.fill_diagonal(D, 0.0)
    return D


def _partition(D: np.ndarray, k=None):
    """(rótulos, silhueta); sem ``k``, o nº de grupos de maior silhueta (empate: menos grupos)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from sklearn.metrics import silhouette_score
    tree = linkage(squareform(D, checks=False), method="average")
    best = (None, -np.inf)
    for q in ([k] if k else range(2, len(D))):
        lab = fcluster(tree, t=q, criterion="maxclust")
        if not 2 <= len(np.unique(lab)) < len(D):
            continue
        s = float(silhouette_score(D, lab, metric="precomputed"))
        if s > best[1] + 1e-12:
            best = (lab, s)
    return best


def discover_concepts(oracle, X, random_state: int = 0) -> DiscoveredConcepts:
    from sklearn.metrics import adjusted_rand_score
    from core.v4.semantics import groups_from_labels
    X = np.asarray(X, dtype=float)
    if not hasattr(oracle, "predict_proba"):
        return DiscoveredConcepts(reason="oráculo sem predict_proba")
    with np.errstate(invalid="ignore"):
        cols = np.flatnonzero(np.isfinite(X).all(axis=0) & (X.std(axis=0) > 1e-12))
    if len(cols) < 3 or len(X) < 4:
        return DiscoveredConcepts(reason="variáveis ou linhas insuficientes")
    G = probability_gradients(oracle, X, cols)
    rows = int(2 * len(cols) * len(X))
    active = np.linalg.norm(G.reshape(len(G), -1), axis=1) > 1e-12
    G, cols = G[active], cols[active]
    if len(cols) < 3:
        return DiscoveredConcepts(oracle_rows=rows, reason="o oráculo depende de menos de 3 variáveis")
    lab, sil = _partition(_distance(G))
    if lab is None:
        return DiscoveredConcepts(oracle_rows=rows, reason="sem partição")
    order = np.random.default_rng(random_state).permutation(len(X))
    k = len(np.unique(lab))
    halves = [_partition(_distance(G[:, np.sort(h)]), k)[0] for h in (order[: len(X) // 2], order[len(X) // 2:])]
    stab = 0.0 if any(h is None for h in halves) else float(adjusted_rand_score(*halves))
    if stab < MIN_STABILITY:
        return DiscoveredConcepts(stability=stab, silhouette=sil, oracle_rows=rows, reason="partição instável")
    labels = [None] * X.shape[1]
    for j, c in zip(cols, lab):
        labels[j] = f"C{c}"
    return DiscoveredConcepts(groups_from_labels(labels), stab, sil, rows)
