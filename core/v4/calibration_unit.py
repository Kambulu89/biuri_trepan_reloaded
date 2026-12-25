"""Unidade de calibração (v4.3): MLP + árvore v4 ajustados só em ``T \\ val_fold``, partilhada por 7a (conformal) e 6 (AS-ancorado).

A árvore avaliada usa todo o treino, por isso as suas previsões em linhas do treino são otimistas. Aqui ajusta-se outro MLP e outra árvore sem
ver ``val_fold``. O orçamento é o fixo do executor (sem o tuning estrutural, que viu ``val_fold``). O teste nunca entra.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict

import numpy as np

VALIDATION_FRACTION = 0.25


@dataclass
class CalibrationUnit:
    tree: Any
    fit_index: np.ndarray           # linhas do treino usadas no ajuste
    val_index: np.ndarray           # ``val_fold``: linhas do treino que nem o MLP nem a árvore viram


def split_train(n: int, seed: int, val_fraction: float = VALIDATION_FRACTION):
    """Partição aleatória simples (sem estratificar, para as linhas de ``val_fold`` ficarem permutáveis com as novas)."""
    if not 0.0 < float(val_fraction) < 1.0 or n < 4:
        raise ValueError("a calibração precisa de ≥ 4 linhas e de uma fração em ]0; 1[.")
    order = np.random.default_rng(np.random.SeedSequence([int(seed) & 0xFFFFFFFF, 0x43])).permutation(int(n))
    k = min(n - 2, max(1, int(round(n * float(val_fraction)))))
    return np.sort(order[k:]), np.sort(order[:k])


def fit_calibration_unit(X, y, *, fit_mlp: Callable, budget_for: Callable[[int], Dict[str, Any]], options, semantics=None, seed: int = 42,
                         val_fraction: float = VALIDATION_FRACTION) -> CalibrationUnit:
    """``fit_mlp(X, y)`` devolve o MLP ajustado; ``budget_for(n)`` o orçamento estrutural fixo para ``n`` linhas."""
    from core.as_trepan_v4 import v4_tree_class
    from core.scientific_experiment_contract import freeze_oracle
    from core.trepan_original import TrepanOriginalClassifier
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    fit_i, val_i = split_train(len(y), seed, val_fraction)
    if len(np.unique(y[fit_i])) < 2:
        raise ValueError("as linhas de ajuste da calibração têm uma só classe.")
    oracle = freeze_oracle(fit_mlp(X[fit_i], y[fit_i]), X[fit_i], builder="v4_calibration_unit")
    cls = v4_tree_class(TrepanOriginalClassifier, options, semantics)
    with oracle.scope("v4_calibration_unit"):
        tree = cls(**budget_for(len(fit_i)), random_state=int(seed)).fit(X[fit_i], oracle=oracle)
    return CalibrationUnit(tree, fit_i, val_i)


def terminal_ids(tree, X) -> np.ndarray:
    """Folha (nó terminal, contando com as folhas lineares) de cada linha."""
    X = np.asarray(X, dtype=float)
    leaf = tree.__dict__.get("sparse_leaf_")
    find = tree._leaf if leaf is None else lambda row: leaf._terminal_node(row.reshape(1, -1))
    return np.asarray([int(find(row).node_id) for row in X], dtype=int)
