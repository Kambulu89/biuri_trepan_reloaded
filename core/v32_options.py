"""v3.2 — ligação semântica com porta estatística contra o Original equivalente (P1–P3, pré-registo v3.2, decisões D-a e D-b).

* **P3 — elegibilidade:** ``z(O, D) ≥ 2`` (``core.semantic_coherence.alignment``: Spearman, 200 permutações), calculado SÓ nas linhas de
  treino e nas features originais. Abaixo disso a ontologia conta como não alinhada e a saída é o Original equivalente (estado S2), sem
  gastar orçamento de porta.
* **P1 — alternativa da porta = Original equivalente** (``O_soft`` no espaço original, com a mesma configuração não ontológica), e não o
  mesmo modelo com λ = 0 no espaço enriquecido.
* **P2 — margem:** K dobras internas (só treino); Δ_k = (acc + fid)_Reloaded − (acc + fid)_Original equivalente por dobra; o Reloaded só
  é aceite se ``média(Δ) − t(0,95; K−1)·EP > 0`` (EP = desvio-padrão amostral/√K). Empate ou evidência insuficiente ⇒ Original equivalente.
  A decisão usa aritmética EXATA (frações): ``média > 0`` e ``média² > t²·var/K``. Δacc e Δfid registam-se em separado.

Genérico: só recebe vetores de previsões/rótulos, matrizes e listas de grupos; nada depende da identidade do dataset.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from core import semantic_coherence as _sc
from core.v31_options import gate_folds  # noqa: F401  (as mesmas dobras determinísticas da v3.1)

GATE_K = 5
Z_MIN = 2.0
T_ONE_SIDED_95 = {1: "6.314", 2: "2.920", 3: "2.353", 4: "2.132", 5: "2.015", 6: "1.943", 7: "1.895", 8: "1.860", 9: "1.833"}


def t_critical(df: int) -> Fraction:
    """t unilateral a 95 % (3 casas decimais, tabela fixa: a regra não depende da versão do scipy)."""
    if int(df) not in T_ONE_SIDED_95:
        raise ValueError(f"t crítico só tabelado para 1 ≤ g.l. ≤ 9 (recebido {df}).")
    return Fraction(T_ONE_SIDED_95[int(df)])


def alignment_eligibility(X_train: np.ndarray, groups: Sequence[Optional[str]], *, seed: int, z_min: float = Z_MIN) -> Dict[str, Any]:
    """P3: alinhamento da ontologia com as linhas de TREINO (features originais). ``eligible`` ⇔ ``z ≥ z_min``."""
    X = np.asarray(X_train, dtype=float)
    if X.ndim != 2 or len(groups) != X.shape[1]:
        raise ValueError("groups tem de ter um elemento por coluna de X_train.")
    res = _sc.alignment(list(groups), _sc.spearman_matrix(X), seed=int(seed))
    return {"z": float(res["z"]), "A": float(res["A"]) if np.isfinite(res["A"]) else None, "status": res["status"],
            "degenerate": bool(res["degenerate"]), "z_min": float(z_min), "eligible": bool(float(res["z"]) >= float(z_min)),
            "n_permutations": int(res["n_permutations"]), "computed_on": "train_rows_original_features"}


def fold_record(k: int, y_val: np.ndarray, ref_val: np.ndarray, pred_candidate: np.ndarray, pred_fallback: np.ndarray,
                n_fit: int) -> Dict[str, Any]:
    """Uma dobra da porta, com frações exatas (``_exact``) e floats para os brutos."""
    y_val, ref_val = np.asarray(y_val), np.asarray(ref_val)
    pc, pf = np.asarray(pred_candidate), np.asarray(pred_fallback)
    n = len(y_val)
    if n == 0 or len(pc) != n or len(pf) != n or len(ref_val) != n:
        raise ValueError("dobra vazia ou previsões com tamanho incompatível.")
    acc_c, fid_c = Fraction(int(np.sum(pc == y_val)), n), Fraction(int(np.sum(pc == ref_val)), n)
    acc_f, fid_f = Fraction(int(np.sum(pf == y_val)), n), Fraction(int(np.sum(pf == ref_val)), n)
    d_acc, d_fid = acc_c - acc_f, fid_c - fid_f
    return {"k": int(k), "n_fit": int(n_fit), "n_val": int(n), "acc_reloaded": float(acc_c), "fid_reloaded": float(fid_c),
            "acc_fallback": float(acc_f), "fid_fallback": float(fid_f), "delta_acc": float(d_acc), "delta_fid": float(d_fid),
            "delta": float(d_acc + d_fid), "_exact": (d_acc, d_fid)}


def lcb_decision(folds: List[Dict[str, Any]]) -> Dict[str, Any]:
    """P2: aceita o Reloaded sse ``média(Δ) − t(0,95; K−1)·EP > 0`` (exato). Devolve também as médias de Δacc e Δfid."""
    if len(folds) < 2:
        raise ValueError("a porta precisa de ≥ 2 dobras.")
    d_acc = [f["_exact"][0] for f in folds]
    d_fid = [f["_exact"][1] for f in folds]
    deltas = [a + b for a, b in zip(d_acc, d_fid)]
    K = len(deltas)
    mean = sum(deltas, Fraction(0)) / K
    var = sum(((d - mean) ** 2 for d in deltas), Fraction(0)) / (K - 1)
    t = t_critical(K - 1)
    accept = bool(mean > 0 and mean * mean > t * t * var / K)
    se = math.sqrt(float(var) / K)
    return {"k": K, "mean_delta": float(mean), "mean_delta_acc": float(sum(d_acc, Fraction(0)) / K),
            "mean_delta_fid": float(sum(d_fid, Fraction(0)) / K), "sd_delta": math.sqrt(float(var)), "se_delta": se,
            "t_critical": float(t), "lcb": float(mean) - float(t) * se, "accept_reloaded": accept,
            "tie_or_insufficient": not accept}


def public_folds(folds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{k: v for k, v in f.items() if k != "_exact"} for f in folds]


def random_groups(groups: Sequence[Optional[str]], seed: int) -> List[Optional[str]]:
    """Controlo «grupos aleatórios»: cada feature recebe um de G grupos ao acaso (G = nº de grupos distintos da ontologia, mínimo 1)."""
    G = max(1, len({g for g in groups if g not in (None, "")}))
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x6A])
    return [f"rand_{int(i)}" for i in rng.integers(0, G, size=len(groups))]


__all__ = ["GATE_K", "Z_MIN", "t_critical", "alignment_eligibility", "fold_record", "lcb_decision", "public_folds", "random_groups", "gate_folds"]
