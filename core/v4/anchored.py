"""6 (v4.3): AS-ancorado — ancoragem das folhas em rótulos reais (v3.3), desligada por omissão (β₀ = 0).

EXPERIMENTO SEPARADO. Usa rótulos reais no extrator, o que o contrato proíbe no Reloaded. Nunca entra na hierarquia de fidelidade, nunca
substitui o AS-TREPAN nem o Reloaded, e nunca se atribui à ontologia.

Pós-ajuste, em cada folha com ``n`` linhas reais: ``β = β₀·n/(n+k)·(1 − margem)`` se ``margem < τ`` e ``n ≥ s_min``; senão β = 0. O alvo é
``(1 − β)·p_árvore + β·frequência dos rótulos reais na folha``. A estrutura da árvore não muda.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from core.v4.calibration_unit import CalibrationUnit, terminal_ids

STATE = "SEPARATE_EXPERIMENT_NOT_IN_HIERARCHY"
BETA0_GRID = (0.0, 0.25, 0.5)
TAU = 0.5
S_MIN = 5
K_SHRINK = 10.0


class AnchoredTree:
    """Invólucro só de leitura sobre uma árvore já ajustada. ``beta0 = 0`` devolve exatamente as previsões da árvore."""

    def __init__(self, tree, X_real, y_real, beta0: float = 0.0):
        if float(beta0) not in BETA0_GRID:
            raise ValueError(f"beta0 deve ser um de {BETA0_GRID}.")
        self.tree, self.beta0 = tree, float(beta0)
        y = np.asarray(y_real)
        self.classes_ = np.unique(np.concatenate([np.asarray(tree.classes_), y]))
        ids = terminal_ids(tree, X_real)
        self.leaf_ = {int(i): (int((ids == i).sum()), np.asarray([np.mean(y[ids == i] == c) for c in self.classes_])) for i in np.unique(ids)}

    def predict_proba(self, X) -> np.ndarray:
        P = np.zeros((len(X), len(self.classes_)))
        P[:, np.searchsorted(self.classes_, np.asarray(self.tree.classes_))] = self.tree.predict_proba(X)
        if self.beta0 == 0.0:
            return P
        top = np.sort(P, axis=1)
        margin = top[:, -1] - (top[:, -2] if P.shape[1] > 1 else 0.0)
        for r, i in enumerate(terminal_ids(self.tree, X)):
            n, freq = self.leaf_.get(int(i), (0, None))
            if n >= S_MIN and margin[r] < TAU:
                b = self.beta0 * n / (n + K_SHRINK) * (1.0 - margin[r])
                P[r] = (1.0 - b) * P[r] + b * freq
        return P

    def predict(self, X) -> np.ndarray:
        return np.asarray(self.tree.predict(X)) if self.beta0 == 0.0 else self.classes_[self.predict_proba(X).argmax(axis=1)]


def select_beta0(unit: CalibrationUnit, X_train, y_train) -> Dict[str, Any]:
    """β₀ pela accuracy em ``val_fold`` (só treino); em empate, o menor."""
    X, y = np.asarray(X_train, dtype=float), np.asarray(y_train)
    f, v = unit.fit_index, unit.val_index
    acc = {b: float(np.mean(AnchoredTree(unit.tree, X[f], y[f], b).predict(X[v]) == y[v])) for b in BETA0_GRID}
    return {"beta0": max(BETA0_GRID, key=lambda b: (acc[b], -b)), "validation_accuracy": acc, "validation_rows": int(len(v)), "test_used": False}


def anchored_record(anchored: AnchoredTree, oracle_predictions, X, y) -> Dict[str, Any]:
    p, base = anchored.predict(X), np.asarray(anchored.tree.predict(X))
    return {"state": STATE, "beta0": anchored.beta0, "uses_real_labels": True, "accuracy_real_labels": float(np.mean(p == np.asarray(y))),
            "fidelity_to_oracle_descriptive": float(np.mean(p == np.asarray(oracle_predictions))), "changed_predictions": int(np.sum(p != base))}


__all__ = ["AnchoredTree", "select_beta0", "anchored_record", "BETA0_GRID", "STATE", "TAU", "S_MIN", "K_SHRINK"]
