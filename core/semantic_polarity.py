"""Manifest v2, Fase 3e — verificação de POLARIDADE antes de agregar features irmãs sob o conceito pai (§8).

Agregar irmãos (somar features padronizadas de um mesmo conceito pai) só é admissível se os irmãos «puxam» a classe no MESMO sentido; irmãos de efeitos opostos
cancelar-se-iam e destruiriam informação. A agregação só é aceite se TODAS as condições se verificarem, nas linhas do nó:
  1. ``≥ share_min`` (0,80) do peso ``Σ|e_i|`` tem o mesmo sinal e ``min_i |e_i| ≥ eps`` (``e_i`` = correlação de Pearson de ``x_i`` com o indicador da classe-alvo ``c*``);
  2. o sinal de cada ``e_i`` é estável em ``≥ stability_min`` (0,90) de ``n_bootstrap`` (200) reamostragens bootstrap do nó;
  3. ``IG(agregado) ≥ max_i IG(x_i) − tau`` (ganho de informação do melhor limiar).
``c*`` = a classe com maior ``Σ_i |corr(x_i, 1[y=c])|`` (dataset-agnóstico; coincide com a classe positiva em problemas binários).
A função NÃO agrega por si: devolve a decisão e, só se aceite, a coluna agregada (soma das features padronizadas, sem inversão de sinais).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class PolarityConfig:
    share_min: float = 0.80
    eps: float = 0.05
    stability_min: float = 0.90
    n_bootstrap: int = 200
    tau: float = 0.01
    seed: int = 0

    def validate(self) -> None:
        if not (0.5 < self.share_min <= 1.0) or self.eps < 0 or not (0.5 < self.stability_min <= 1.0) or self.n_bootstrap < 20 or self.tau < 0:
            raise ValueError("PolarityConfig inválida.")


@dataclass
class PolarityDecision:
    accepted: bool
    reasons: List[str]
    target_class: Any = None
    effects: List[float] = field(default_factory=list)
    dominant_share: float = 0.0
    min_abs_effect: float = 0.0
    sign_stability: List[float] = field(default_factory=list)
    ig_aggregate: Optional[float] = None
    ig_best_single: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def _corr_with_indicator(X: np.ndarray, ind: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0)
    ic = ind - ind.mean()
    den = np.sqrt((Xc ** 2).sum(axis=0) * (ic ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (Xc * ic[:, None]).sum(axis=0) / den
    return np.nan_to_num(r, nan=0.0)


def _entropy(y: np.ndarray) -> float:
    _, c = np.unique(y, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def information_gain(score: np.ndarray, y: np.ndarray, max_thresholds: int = 64) -> float:
    """Ganho de informação (entropia) do melhor limiar ``score > t`` (candidatos: quantis/pontos médios)."""
    score, y = np.asarray(score, dtype=float), np.asarray(y)
    u = np.unique(score)
    if len(u) < 2:
        return 0.0
    cand = (u[:-1] + u[1:]) / 2.0
    if len(cand) > max_thresholds:
        cand = np.quantile(score, np.linspace(0.02, 0.98, max_thresholds))
    h0, n, best = _entropy(y), len(y), 0.0
    for t in np.unique(cand):
        m = score > t
        k = int(m.sum())
        if k == 0 or k == n:
            continue
        best = max(best, h0 - (k / n) * _entropy(y[m]) - ((n - k) / n) * _entropy(y[~m]))
    return float(best)


def _target_class(X: np.ndarray, y: np.ndarray):
    classes = np.unique(y)
    scores = [float(np.abs(_corr_with_indicator(X, (y == c).astype(float))).sum()) for c in classes]
    return classes[int(np.argmax(scores))]


def polarity_check(X_node, y_node, siblings: Sequence[int], config: PolarityConfig = PolarityConfig()) -> PolarityDecision:
    """Decide se os irmãos ``siblings`` (índices de colunas) podem agregar-se sob o pai nas linhas do nó (``y_node`` = rótulos do oráculo/reais do nó)."""
    config.validate()
    X = np.asarray(X_node, dtype=float)[:, list(siblings)]
    y = np.asarray(y_node)
    reasons: List[str] = []
    if len(siblings) < 2 or len(y) < 10 or len(np.unique(y)) < 2:
        return PolarityDecision(False, ["sem informação suficiente (≥ 2 irmãos, ≥ 10 linhas e ≥ 2 classes) para agregar"])
    c_star = _target_class(X, y)
    ind = (y == c_star).astype(float)
    e = _corr_with_indicator(X, ind)
    abs_e = np.abs(e)
    pos, neg = float(abs_e[e > 0].sum()), float(abs_e[e < 0].sum())
    tot = pos + neg
    share = (max(pos, neg) / tot) if tot > 0 else 0.0
    min_abs = float(abs_e.min())
    ok = True
    if share < config.share_min:
        ok = False
        reasons.append(f"polaridade mista: só {share:.0%} do peso tem o mesmo sinal (< {config.share_min:.0%})")
    if min_abs < config.eps:
        ok = False
        reasons.append(f"efeito mínimo {min_abs:.3f} < eps {config.eps}")
    rng = np.random.default_rng(config.seed)
    n = len(y)
    same = np.zeros(X.shape[1])
    for _ in range(config.n_bootstrap):
        idx = rng.integers(0, n, n)
        eb = _corr_with_indicator(X[idx], ind[idx])
        same += (np.sign(eb) == np.sign(e)) & (e != 0)
    stab = (same / config.n_bootstrap).tolist()
    if min(stab) < config.stability_min:
        ok = False
        reasons.append(f"sinal instável em bootstrap (mín. {min(stab):.0%} < {config.stability_min:.0%})")
    Z = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
    agg = Z.sum(axis=1)
    ig_agg = information_gain(agg, y)
    ig_best = max(information_gain(X[:, j], y) for j in range(X.shape[1]))
    if ig_agg < ig_best - config.tau:
        ok = False
        reasons.append(f"IG(agregado) {ig_agg:.4f} < max IG(irmão) {ig_best:.4f} − tau {config.tau}")
    if ok:
        reasons.append("polaridade coerente, estável e sem perda de informação: agregação admissível")
    return PolarityDecision(accepted=ok, reasons=reasons, target_class=c_star.item() if hasattr(c_star, "item") else c_star, effects=e.tolist(),
                            dominant_share=share, min_abs_effect=min_abs, sign_stability=stab, ig_aggregate=ig_agg, ig_best_single=ig_best)


def aggregate_siblings(X_node, y_node, siblings: Sequence[int], config: PolarityConfig = PolarityConfig()) -> Tuple[Optional[np.ndarray], PolarityDecision]:
    """Coluna agregada (soma das features padronizadas; sem inverter sinais) SÓ se a verificação de polaridade aceitar; caso contrário ``None``."""
    d = polarity_check(X_node, y_node, siblings, config)
    if not d.accepted:
        return None, d
    X = np.asarray(X_node, dtype=float)[:, list(siblings)]
    sd = np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
    return ((X - X.mean(axis=0)) / sd).sum(axis=1), d


__all__ = ["PolarityConfig", "PolarityDecision", "polarity_check", "aggregate_siblings", "information_gain"]
