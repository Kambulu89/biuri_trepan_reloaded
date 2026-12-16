"""v3.4 — porta D1 (pré-registo ``docs/v3_nextgen/PREREGISTO_ABLACAO_V34.md`` §2).

Porta P1–P3 da v3.2 (K = 5, t(0,95; 4) = 2,132, aritmética exata, z ≥ 2 só no treino) com a **fidelidade medida fora das linhas de treino**:
em cada dobra, ``S_k`` = ``FIDSAMPLE_FACTOR·n_val`` pontos sorteados (sem restrições) do ``FeatureDistributionModel`` do TREPAN ajustado SÓ
às linhas ``train_fold`` da dobra, rotulados pelo oráculo. ``acc`` usa as linhas reais ``val_fold``; ``fid`` usa ``S_k``. ``Δ_k = Δacc + Δfid``.

Genérico: matrizes, vetores e sementes; nada depende da identidade do dataset.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict

import numpy as np

from core.trepan_original import FeatureDistributionModel
from core.v32_options import GATE_K, Z_MIN, alignment_eligibility, gate_folds, lcb_decision, public_folds, random_groups  # noqa: F401

FIDSAMPLE_FACTOR = 5


def fidsample_seed(seed: int, k: int) -> int:
    return int(np.random.SeedSequence([int(seed) & 0xFFFFFFFF, 0xD1, int(k)]).generate_state(1)[0])


def fidelity_sample(X_fit_fold: np.ndarray, n_val: int, seed: int, k: int) -> np.ndarray:
    """``S_k``: sorteio do modelo de distribuição ajustado SÓ a ``X_fit_fold`` (nunca à validação nem ao teste)."""
    X = np.asarray(X_fit_fold, dtype=float)
    if X.ndim != 2 or len(X) == 0 or int(n_val) <= 0:
        raise ValueError("fidelity_sample exige X_fit_fold 2D não vazia e n_val > 0.")
    model = FeatureDistributionModel(random_state=fidsample_seed(seed, k)).fit(X)
    return np.asarray(model.draw(FIDSAMPLE_FACTOR * int(n_val)), dtype=float)


def fold_record_d1(k: int, y_val, pred_c_val, pred_f_val, oracle_s, pred_c_s, pred_f_s, n_fit: int) -> Dict[str, Any]:
    """Uma dobra da porta D1: Δacc nas linhas reais de validação; Δfid na amostra ``S_k`` do oráculo (frações exatas)."""
    y_val, pcv, pfv = (np.asarray(a) for a in (y_val, pred_c_val, pred_f_val))
    o, pcs, pfs = (np.asarray(a) for a in (oracle_s, pred_c_s, pred_f_s))
    n, m = len(y_val), len(o)
    if n == 0 or m == 0 or len(pcv) != n or len(pfv) != n or len(pcs) != m or len(pfs) != m:
        raise ValueError("dobra vazia ou previsões com tamanho incompatível.")
    acc_c, acc_f = Fraction(int(np.sum(pcv == y_val)), n), Fraction(int(np.sum(pfv == y_val)), n)
    fid_c, fid_f = Fraction(int(np.sum(pcs == o)), m), Fraction(int(np.sum(pfs == o)), m)
    d_acc, d_fid = acc_c - acc_f, fid_c - fid_f
    return {"k": int(k), "n_fit": int(n_fit), "n_val": int(n), "n_fidsample": int(m), "acc_reloaded": float(acc_c),
            "fid_reloaded": float(fid_c), "acc_fallback": float(acc_f), "fid_fallback": float(fid_f), "delta_acc": float(d_acc),
            "delta_fid": float(d_fid), "delta": float(d_acc + d_fid), "_exact": (d_acc, d_fid)}


__all__ = ["FIDSAMPLE_FACTOR", "fidsample_seed", "fidelity_sample", "fold_record_d1", "GATE_K", "Z_MIN", "alignment_eligibility",
           "gate_folds", "lcb_decision", "public_folds", "random_groups"]
