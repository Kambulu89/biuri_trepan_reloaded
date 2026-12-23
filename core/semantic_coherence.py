"""Manifest v2, Fase 3e — métrica de coerência semântica ``SC``, índice de alinhamento ontologia×dados ``A``/``z`` e salvaguarda ``ONTOLOGY_NOT_ALIGNED``.

Definições (Manifest v2 §7; só usam as linhas de desenvolvimento ``D`` SEM rótulos e sem teste):
  1. ``ρ_ij`` = correlação de Spearman entre as features ``i, j`` em ``D``;
  2. coesão de grupo ``G(g) = média_{i<j: g(i)=g(j)=g} |ρ_ij|`` (0 se |g| < 2);
  3. alinhamento ``A(O,D) = Σ_g w_g·G(g) / Σ_g w_g`` com ``w_g = C(|g|,2)``; ``z = (A − μ_perm)/σ_perm`` sobre 200 permutações dos rótulos de grupo
     que preservam os tamanhos (diagnóstico da qualidade da ontologia nos dados; ``z < 2`` ⇒ ``ONTOLOGY_NOT_ALIGNED``);
  4. coerência de uma divisão: m-of-n com ≥ 2 literais (features distintas) ⇒ ``c = max(0, média_{a<b} σ_ab·|ρ_ab|)`` se TODAS as features estão no mesmo grupo
     (senão 0), com ``σ_ab = +1`` se ``d_a·d_b·sinal(ρ_ab) > 0`` (``d = +1`` se ``x > t``, ``−1`` se ``x ≤ t``) e ``−1`` caso contrário; divisão de uma feature ⇒ ``c = G(g(f))``
     (0 sem grupo);
  5. ``SC(T,O,D) = média`` de ``c`` sobre os nós internos (0 sem nós internos).
``SC`` discrimina ontologias (correta vs permutada/aleatória); NÃO prova que o Reloaded melhora a coerência: reporta-se ``ΔSC(R − O_T)`` à parte.

Dataset-agnóstico: só recebe matrizes, a lista de grupos por feature (``None`` = sem grupo) e um modelo com ``root_`` (árvore do TREPAN).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Z_ALIGNED_MIN = 2.0
N_PERMUTATIONS = 200
STATUS_NOT_ALIGNED = "ONTOLOGY_NOT_ALIGNED"
STATUS_ALIGNED = "ONTOLOGY_ALIGNED"


def spearman_matrix(X) -> np.ndarray:
    """Matriz de correlação de Spearman (ranks médios; colunas constantes ⇒ 0 fora da diagonal)."""
    from scipy.stats import rankdata

    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 3:
        raise ValueError("spearman_matrix exige ≥ 3 linhas e 2 dimensões.")
    R = np.column_stack([rankdata(X[:, j]) for j in range(X.shape[1])])
    R = R - R.mean(axis=0)
    norm = np.sqrt((R ** 2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        C = (R.T @ R) / np.outer(norm, norm)
    C = np.nan_to_num(C, nan=0.0)
    np.fill_diagonal(C, 1.0)
    return C


def group_cohesion(groups: Sequence[Optional[str]], rho: np.ndarray) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for name in sorted({g for g in groups if g is not None}):
        idx = [i for i, g in enumerate(groups) if g == name]
        out[name] = float(np.mean([abs(rho[i, j]) for a, i in enumerate(idx) for j in idx[a + 1:]])) if len(idx) >= 2 else 0.0
    return out


def _alignment_value(groups: Sequence[Optional[str]], rho: np.ndarray) -> float:
    coh = group_cohesion(groups, rho)
    sizes = {n: sum(1 for g in groups if g == n) for n in coh}
    w = {n: s * (s - 1) / 2.0 for n, s in sizes.items()}
    tot = sum(w.values())
    return float(sum(coh[n] * w[n] for n in coh) / tot) if tot > 0 else float("nan")


def _permuted(groups: Sequence[Optional[str]], rng: np.random.Generator) -> List[Optional[str]]:
    idx = [i for i, g in enumerate(groups) if g is not None]
    labels = [groups[i] for i in idx]
    rng.shuffle(labels)
    out: List[Optional[str]] = [None] * len(groups)
    for i, lab in zip(idx, labels):
        out[i] = lab
    return out


def alignment(groups: Sequence[Optional[str]], rho: np.ndarray, *, n_permutations: int = N_PERMUTATIONS, seed: int = 0) -> Dict[str, Any]:
    """``A``, ``z`` e estado de alinhamento. Sem pares intra-grupo (``A`` indefinido) ⇒ ``z = 0`` e ``ONTOLOGY_NOT_ALIGNED``."""
    obs = _alignment_value(groups, rho)
    if not np.isfinite(obs):
        return {"A": float("nan"), "z": 0.0, "mu_perm": float("nan"), "sd_perm": float("nan"), "n_permutations": 0, "status": STATUS_NOT_ALIGNED, "degenerate": True}
    rng = np.random.default_rng(int(seed))
    null = np.asarray([_alignment_value(_permuted(groups, rng), rho) for _ in range(int(n_permutations))], dtype=float)
    mu, sd = float(null.mean()), float(null.std())
    degenerate = sd < 1e-9
    z = 0.0 if degenerate else float((obs - mu) / sd)
    return {"A": float(obs), "z": z, "mu_perm": mu, "sd_perm": sd, "n_permutations": int(n_permutations),
            "status": STATUS_ALIGNED if z >= Z_ALIGNED_MIN else STATUS_NOT_ALIGNED, "degenerate": bool(degenerate)}


def split_coherence(test, groups: Sequence[Optional[str]], rho: np.ndarray, cohesion: Optional[Dict[str, float]] = None) -> float:
    """Coerência ``c(s)`` de uma divisão (``test``: MofNTest com ``literals`` de ``feature``/``greater``)."""
    cohesion = cohesion if cohesion is not None else group_cohesion(groups, rho)
    lits = list(test.literals)
    if hasattr(lits[0], "features"):               # corte oblíquo (v4): como um m-of-n sobre as suas variáveis, com o sinal do peso
        from types import SimpleNamespace
        lits = [SimpleNamespace(feature=j, greater=(w > 0) == lits[0].greater) for j, w in zip(lits[0].features, lits[0].weights)]
    feats = [int(l.feature) for l in lits]
    if len(lits) >= 2:
        gs = {groups[f] for f in feats}
        if len(gs) != 1 or None in gs:
            return 0.0
        pairs = []
        for a in range(len(lits)):
            for b in range(a + 1, len(lits)):
                if feats[a] == feats[b]:
                    continue
                da = 1 if lits[a].greater else -1
                db = 1 if lits[b].greater else -1
                r = rho[feats[a], feats[b]]
                s = 1.0 if (da * db * np.sign(r)) > 0 else -1.0
                pairs.append(s * abs(r))
        return max(0.0, float(np.mean(pairs))) if pairs else 0.0
    g = groups[feats[0]]
    return float(cohesion.get(g, 0.0)) if g is not None else 0.0


def internal_tests(model) -> list:
    out, stack = [], [model.root_]
    while stack:
        node = stack.pop()
        if getattr(node, "test", None) is None:
            continue
        out.append(node.test)
        stack.extend([node.true_child, node.false_child])
    return out


def tree_coherence(model, groups: Sequence[Optional[str]], rho: np.ndarray) -> float:
    """``SC`` de uma árvore ajustada (média de ``c(s)`` sobre nós internos; 0 sem nós internos)."""
    tests = internal_tests(model)
    if not tests:
        return 0.0
    cohesion = group_cohesion(groups, rho)
    return float(np.mean([split_coherence(t, groups, rho, cohesion) for t in tests]))


def assess(model, groups: Sequence[Optional[str]], X_dev, *, seed: int = 0) -> Dict[str, Any]:
    """Relato completo para uma árvore: ``SC``, ``A``, ``z`` e estado. ``z < 2`` ⇒ o objetivo de coerência fica DESLIGADO (``enabled=False``)."""
    rho = spearman_matrix(X_dev)
    al = alignment(groups, rho, seed=seed)
    return {"SC": tree_coherence(model, groups, rho), **al, "enabled": al["status"] == STATUS_ALIGNED}


def coherence_vector(models: Sequence[Any], groups: Sequence[Optional[str]], X_dev, *, seed: int = 0) -> Tuple[List[float], Dict[str, Any]]:
    """SC de vários modelos sob a mesma ontologia/dados; se a ontologia não estiver alinhada devolve zeros (objetivo desligado) e o relato."""
    rho = spearman_matrix(X_dev)
    al = alignment(groups, rho, seed=seed)
    if al["status"] != STATUS_ALIGNED:
        return [0.0] * len(models), {**al, "enabled": False}
    return [tree_coherence(m, groups, rho) for m in models], {**al, "enabled": True}


__all__ = ["spearman_matrix", "group_cohesion", "alignment", "split_coherence", "tree_coherence", "assess", "coherence_vector", "internal_tests",
           "STATUS_NOT_ALIGNED", "STATUS_ALIGNED", "Z_ALIGNED_MIN", "N_PERMUTATIONS"]
