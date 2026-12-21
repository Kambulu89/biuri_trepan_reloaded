"""2 (v4, trilha AS — NÃO ontológica): poda de custo-complexidade calibrada em validação interna + refinamento do erro residual.

Funções puras sobre a árvore do TREPAN (nós ``_Node`` com ``test``, ``false_child``, ``true_child``, ``reach``, ``fidelity``,
``distribution``); a ligação ao ``fit`` está em ``core.as_trepan_v4``.

* **Custo de um nó como folha:** ``R(t) = reach(t) · (1 − fidelity(t))`` — exatamente as quantidades do critério best-first do TREPAN
  Original (a sua prioridade ``Reach(n)·E(n)``), estimadas no conjunto de decisão do nó (linhas reais + consultas ao oráculo).
* **Elo mais fraco (CART, adaptado):** ``g(t) = (R(t) − R(T_t)) / (|folhas(T_t)| − 1)``; a sequência de α e de subárvores obtém-se podando
  repetidamente o nó de menor ``g``.
* **Escolha de α** (``choose_alpha``): na validação interna (linhas reais nunca usadas no crescimento da árvore), fidelidade ao oráculo
  — **nunca rótulos reais**. Fica o MAIOR α cuja fidelidade em validação é ≥ à da árvore sem poda (menos nós sem perda).
* **Refinamento do erro residual:** a árvore cresce com um orçamento extra de nós; o best-first do Original gasta-o nos nós de maior
  ``Reach·E``; a poda por validação remove depois o que não melhora a fidelidade em validação.

Dataset-agnóstico: só quantidades da árvore e do oráculo.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

_EPS = 1e-12


def _internal_nodes(root, pruned: frozenset = frozenset()) -> List:
    """Nós internos alcançáveis da raiz sem atravessar nós podados (os podados contam como folhas)."""
    out, stack = [], [root]
    while stack:
        n = stack.pop()
        if n.test is not None and id(n) not in pruned:
            out.append(n)
            stack.extend((n.false_child, n.true_child))
    return out


def _leaf_cost(n) -> float:
    return float(n.reach) * (1.0 - float(n.fidelity))


def _subtree_stats(n, pruned: set) -> Tuple[float, int]:
    """(R(T_t), nº de folhas) da subárvore de ``n`` com os nós em ``pruned`` tratados como folhas."""
    if n.test is None or id(n) in pruned:
        return _leaf_cost(n), 1
    a, la = _subtree_stats(n.false_child, pruned)
    b, lb = _subtree_stats(n.true_child, pruned)
    return a + b, la + lb


def pruning_sequence(root) -> List[Tuple[float, frozenset]]:
    """Sequência do elo mais fraco: lista de (α, conjunto de ids de nós podados), começando em (0, ∅)."""
    pruned: set = set()
    seq = [(0.0, frozenset())]
    alpha = 0.0
    while True:
        cands = []
        for n in _internal_nodes(root, frozenset(pruned)):
            r_sub, leaves = _subtree_stats(n, pruned)
            if leaves <= 1:
                continue
            g = (_leaf_cost(n) - r_sub) / (leaves - 1)
            cands.append((g, n))
        if not cands:
            break
        g_min = min(c[0] for c in cands)
        alpha = max(alpha, g_min)
        for g, n in cands:
            if g <= g_min + _EPS:
                pruned.add(id(n))
        seq.append((float(alpha), frozenset(pruned)))
    return seq


def predict_pruned(tree, root, X, pruned: frozenset) -> np.ndarray:
    """Previsão da árvore com os nós em ``pruned`` tratados como folhas (sem alterar a árvore)."""
    X = np.asarray(X, dtype=float)
    out = np.empty(len(X), dtype=object)
    for i, row in enumerate(X):
        n, r = root, row.reshape(1, -1)
        while n.test is not None and id(n) not in pruned:
            n = n.true_child if bool(n.test.evaluate(r)[0]) else n.false_child
        out[i] = tree.classes_[int(np.argmax(n.distribution))]
    return np.asarray(out.tolist())


def choose_alpha(tree, X_val, y_oracle_val) -> Dict[str, object]:
    """Maior α da sequência com fidelidade em validação ≥ à da árvore sem poda."""
    root = tree.root_
    seq = pruning_sequence(root)
    fids = [float(np.mean(predict_pruned(tree, root, X_val, p) == y_oracle_val)) for _, p in seq]
    base = fids[0]
    best = 0
    for i, f in enumerate(fids):
        if f >= base - _EPS:
            best = i
    return {"alpha": float(seq[best][0]), "sequence_alphas": [float(a) for a, _ in seq], "val_fidelities": fids,
            "val_fidelity_unpruned": base, "val_fidelity_chosen": fids[best]}


def prune_at_alpha(tree, alpha: float) -> Dict[str, int]:
    """Poda in-place todos os nós cujo elo mais fraco é ≤ α (sequência da própria árvore)."""
    root = tree.root_
    chosen = frozenset()
    for a, p in pruning_sequence(root):
        if a <= alpha + _EPS:
            chosen = p
    nodes_before = _count(root)
    targets, stack = [], [root]                      # só os nós podados mais altos (os descendentes saem com eles)
    while stack:
        n = stack.pop()
        if n.test is None:
            continue
        if id(n) in chosen:
            targets.append(n)
        else:
            stack.extend((n.false_child, n.true_child))
    removed = 0
    for n in targets:
        removed += _count(n) - 1
        n.test = None
        n.false_child = None
        n.true_child = None
        n.prediction = tree.classes_[int(np.argmax(n.distribution))]
        n.stop_reason = "v4_validation_pruned"
        n.stop_detail = {"alpha": float(alpha)}
    return {"nodes_before": int(nodes_before), "nodes_after": int(_count(root)), "removed": int(removed)}


def _count(n) -> int:
    return 1 if n.test is None else 1 + _count(n.false_child) + _count(n.true_child)
