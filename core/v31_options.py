"""Opções v3.1 da extração na GUI (desligadas por omissão; ligadas só por opção explícita do utilizador).

Com ``enabled=False`` nada muda: ``original_kwargs()`` e ``reloaded_kwargs()`` devolvem ``{}`` e o B1 fica na fonte histórica (prefixo).
Com ``enabled=True`` aplica a configuração do pré-registo aprovado (docs/v3_nextgen/PREREGISTO_ABLACAO_V31.md), de forma agnóstica:

* ganho híbrido G = (1−η)·IG_hard + η·IG_soft com η₀ e n₀ = S_min no **Original e no Reloaded** (O_soft / R_soft): a camada suave não é
  ontológica, por isso nunca é dada só ao Reloaded (a comparação continua a ser contra o Original equivalente);
* no Reloaded: B1 (peso das ``onto_*`` pelo conteúdo da correspondência OWL), calibração ``bounded`` (λ_cap), ``depth_decay`` (γ),
  espelhamento desligado (como nos braços científicos) e porta K-fold contra λ = 0 nas linhas de treino (accuracy + fidelidade).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, Optional

import numpy as np


@dataclass(frozen=True)
class V31Options:
    enabled: bool = False
    hybrid_gain_eta0: float = 0.5
    lambda_cap: float = 0.40
    schedule: str = "depth_decay"
    gamma: float = 0.7
    gate_k: int = 3
    b1_content_weights: bool = True

    def __post_init__(self):
        if self.hybrid_gain_eta0 < 0 or self.lambda_cap < 0 or not (0.0 < self.gamma <= 1.0) or self.gate_k < 2:
            raise ValueError(f"V31Options inválidas: {self}")

    def original_kwargs(self) -> Dict[str, Any]:
        if not self.enabled:
            return {}
        return {"hybrid_gain_eta0": float(self.hybrid_gain_eta0), "hybrid_gain_n0": None}

    def reloaded_kwargs(self) -> Dict[str, Any]:
        if not self.enabled:
            return {}
        return dict(self.original_kwargs(), semantic_calibration="bounded", semantic_lambda_cap=float(self.lambda_cap),
                    semantic_lambda_schedule=self.schedule, semantic_lambda_gamma=float(self.gamma),
                    mirror_when_no_semantic_effect=False)

    def onto_weight_source(self) -> str:
        return "ontology_content" if (self.enabled and self.b1_content_weights) else "prefix"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def gate_folds(y: np.ndarray, k: int, seed: int):
    """Dobras internas determinísticas: estratificadas quando todas as classes têm ≥ k linhas; senão KFold."""
    from sklearn.model_selection import KFold, StratifiedKFold
    y = np.asarray(y)
    _, counts = np.unique(y, return_counts=True)
    stratified = bool(counts.min() >= k)
    splitter = StratifiedKFold(k, shuffle=True, random_state=seed) if stratified else KFold(k, shuffle=True, random_state=seed)
    return [(np.asarray(tr), np.asarray(va)) for tr, va in splitter.split(np.zeros((len(y), 1)), y)], stratified


def lambda0_gate(fit_predict: Callable[[np.ndarray, np.ndarray, float], np.ndarray], X: np.ndarray, y: np.ndarray,
                 reference_predict: Callable[[np.ndarray], np.ndarray], *, k: int = 3, seed: int = 42,
                 lam: float = 1.0) -> Dict[str, Any]:
    """Porta contra λ = 0 só no treino. ``fit_predict(train_idx, val_idx, λ)`` ajusta o modelo com ``semantic_lambda=λ`` nas linhas
    ``train_idx`` e devolve as previsões em ``val_idx``; ``reference_predict`` dá o oráculo nas mesmas linhas. Usa λ = 0 se a média de
    (accuracy + fidelidade) com λ for MENOR do que com λ = 0 (empate ⇒ mantém λ)."""
    X = np.asarray(X)
    y = np.asarray(y)
    folds, stratified = gate_folds(y, k, seed)
    rows, s_lam, s_0 = [], [], []
    for i, (tr, va) in enumerate(folds):
        ref = np.asarray(reference_predict(X[va]))
        p_l, p_0 = np.asarray(fit_predict(tr, va, float(lam))), np.asarray(fit_predict(tr, va, 0.0))
        n = len(va)
        a_l, f_l, a_0, f_0 = (Fraction(int(np.sum(p_l == y[va])), n), Fraction(int(np.sum(p_l == ref)), n),
                              Fraction(int(np.sum(p_0 == y[va])), n), Fraction(int(np.sum(p_0 == ref)), n))
        s_lam.append(a_l + f_l); s_0.append(a_0 + f_0)          # aritmética EXATA: um empate nunca é decidido por arredondamento
        rows.append({"k": i, "n_fit": int(len(tr)), "n_val": int(n), "acc_lambda": float(a_l), "fid_lambda": float(f_l),
                     "acc_lambda0": float(a_0), "fid_lambda0": float(f_0)})
    exact_l, exact_0 = sum(s_lam) / len(s_lam), sum(s_0) / len(s_0)
    use0 = bool(exact_l < exact_0)
    score_l, score_0 = float(exact_l), float(exact_0)
    return {"k": int(k), "stratified": stratified, "score_lambda": score_l, "score_lambda0": score_0, "use_lambda0": use0, "tie": bool(exact_l == exact_0),
            "semantic_lambda_effective": 0.0 if use0 else float(lam), "folds": rows, "test_used": False}


def resolve(options: Optional[V31Options]) -> V31Options:
    return options if isinstance(options, V31Options) else V31Options()
