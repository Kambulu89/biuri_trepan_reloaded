"""7a (v4.3): predição conformal por folha (split conformal com calibração em ``val_fold`` do treino).

Pontuação ``1 − p(classe)`` da árvore da unidade de calibração (``core/v4/calibration_unit.py``). O quantil é calculado por folha; as folhas com
poucas linhas de AJUSTE juntam-se num grupo comum (a decisão não olha para ``val_fold``). O conjunto final junta sempre a classe prevista pela
árvore avaliada, por isso a previsão pontual não muda e a cobertura só pode subir.

Garantia (linhas permutáveis): P(rótulo real ∈ conjunto) ≥ 1 − α em cada grupo de folhas, em média sobre as amostras de calibração.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np

from core.v4.calibration_unit import CalibrationUnit, terminal_ids

DEFAULT_ALPHA = 0.10


def conformal_quantile(scores, alpha: float) -> float:
    """Quantil ⌈(n+1)(1−α)⌉ das pontuações; infinito (conjunto completo) se ``n`` não chegar."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = math.ceil((len(s) + 1) * (1.0 - float(alpha)) - 1e-9)
    return float(s[k - 1]) if 1 <= k <= len(s) else math.inf


def leaf_groups(fit_counts: Dict[int, int], n_fit: int, n_val: int, alpha: float) -> Dict[int, int]:
    """folha → grupo (o próprio id, ou −1 = grupo comum). Cada grupo deve esperar ≥ 2·(1−α)/α linhas de calibração."""
    need = 2.0 * (1.0 - alpha) / alpha * n_fit / max(1, n_val)              # em linhas de ajuste
    own = sorted((i for i, c in fit_counts.items() if c >= need), key=lambda i: (fit_counts[i], i))
    pooled = sum(c for i, c in fit_counts.items() if i not in own)
    while own and 0 < pooled < need:
        pooled += fit_counts[own.pop(0)]
    return {i: (i if i in own else -1) for i in fit_counts}


class LeafConformal:
    def __init__(self, alpha: float = DEFAULT_ALPHA):
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha deve estar em ]0; 1[.")
        self.alpha = float(alpha)

    def fit(self, unit: CalibrationUnit, X_train, y_train, classes: Sequence[Any]) -> "LeafConformal":
        X, y = np.asarray(X_train, dtype=float), np.asarray(y_train)
        self.unit_, self.classes_ = unit, np.asarray(list(classes))
        fit_leaf = terminal_ids(unit.tree, X[unit.fit_index])
        counts = {int(i): int(c) for i, c in zip(*np.unique(fit_leaf, return_counts=True))}
        self.groups_ = leaf_groups(counts, len(unit.fit_index), len(unit.val_index), self.alpha)
        Xv, yv = X[unit.val_index], y[unit.val_index]
        S = self._scores(Xv)
        own = S[np.arange(len(yv)), [int(np.flatnonzero(self.classes_ == c)[0]) for c in yv]]
        g = self._group_of(terminal_ids(unit.tree, Xv))
        self.quantiles_ = {k: conformal_quantile(own[g == k], self.alpha) for k in sorted(set(self.groups_.values()) | {-1})}
        self.audit_ = {"alpha": self.alpha, "calibration_rows": int(len(yv)), "fit_rows": int(len(unit.fit_index)), "test_used": False,
                       "guarantee": "P(rótulo real ∈ conjunto) ≥ 1 − α por grupo de folhas, com linhas permutáveis",
                       "groups": [{"group": "comum" if k == -1 else int(k), "leaves": sorted(i for i, v in self.groups_.items() if v == k),
                                   "calibration_rows": int((g == k).sum()), "threshold": q} for k, q in self.quantiles_.items()]}
        return self

    def _group_of(self, leaves) -> np.ndarray:
        return np.asarray([self.groups_.get(int(i), -1) for i in leaves], dtype=int)

    def _scores(self, X) -> np.ndarray:
        """1 − p por linha e classe; uma classe que a árvore de calibração nunca viu tem p = 0."""
        P = np.asarray(self.unit_.tree.predict_proba(X), dtype=float)
        out = np.ones((len(P), len(self.classes_)))
        for j, c in enumerate(np.asarray(self.unit_.tree.classes_).tolist()):
            out[:, np.flatnonzero(self.classes_ == c)] = 1.0 - P[:, [j]]
        return out

    def predict_mask(self, X, point_predictions) -> np.ndarray:
        """Matriz booleana linha × classe. ``point_predictions`` são as da árvore avaliada e entram sempre no conjunto."""
        X, point = np.asarray(X, dtype=float), np.asarray(point_predictions)
        if len(X) != len(point):
            raise ValueError("uma previsão pontual por linha.")
        q = np.asarray([self.quantiles_[k] for k in self._group_of(terminal_ids(self.unit_.tree, X))])
        return (self._scores(X) <= q[:, None] + 1e-12) | (self.classes_[None, :] == point[:, None])

    def predict_sets(self, X, point_predictions) -> List[list]:
        return [self.classes_[m].tolist() for m in self.predict_mask(X, point_predictions)]

    def describe(self, X, y, point_predictions) -> Dict[str, Any]:
        """Cobertura e tamanho observados (só descritivo; não decide nada)."""
        m = self.predict_mask(X, point_predictions)
        hit = [bool(row[self.classes_ == c].any()) for row, c in zip(m, np.asarray(y))]
        size = m.sum(axis=1)
        return {"n": int(len(m)), "coverage": float(np.mean(hit)), "mean_size": float(size.mean()), "singletons": float(np.mean(size == 1)),
                "target": 1.0 - self.alpha, "descriptive_only": True}

    def by_leaf(self, tree, X) -> List[Dict[str, Any]]:
        """Tamanho médio do conjunto em cada folha da árvore avaliada, nas linhas ``X`` (descritivo)."""
        ids, size = terminal_ids(tree, X), self.predict_mask(X, tree.predict(X)).sum(axis=1)
        return [{"leaf": int(i), "rows": int((ids == i).sum()), "mean_size": float(size[ids == i].mean()),
                 "singletons": float(np.mean(size[ids == i] == 1))} for i in np.unique(ids)]


__all__ = ["LeafConformal", "conformal_quantile", "leaf_groups", "DEFAULT_ALPHA"]
