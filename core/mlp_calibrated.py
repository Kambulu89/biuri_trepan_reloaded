"""Oracles opcionais O1 (``factory_balanced_calibrated``) e O2 (``optimized_acc``).

Pré-registo: ``docs/v3_nextgen/PREREGISTO_ORACULO_CALIBRADO.md`` (fixado antes desta implementação). Ambos são **não ontológicos** e
globais (sem nada por dataset). O Oracle resultante é congelado e consultado por TODOS os braços, como os restantes Oracles. Nenhum usa
dados de teste. Os Oracles existentes (``factory``, ``factory_balanced``, ``optimized``) não são alterados por este módulo.

A assinatura das duas funções é a de ``core.benchmark.runner.fit_mlp``: ``(X, y, seed, trials=0, inner_splits=3) -> (modelo, info)``.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.mlp_balanced import DEFAULT_THRESHOLD, balanced_resample, imbalance_ratio
from core.mlp_factory import adaptive_mlp_profile, build_mlp_for_data

ORACLE_O1 = "factory_balanced_calibrated"
ORACLE_O2 = "optimized_acc"

# O2: grelha global fixada no pré-registo
O2_HIDDEN = ((16,), (32,), (32, 16), (64, 32))
O2_ALPHA = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


class PriorCorrectedClassifier(ClassifierMixin, BaseEstimator):
    """MLP treinado com classes equilibradas + correção de prior de Bayes: ``p_adj(c|x) ∝ p_bal(c|x) · π_train(c)``.

    ``estimator_`` é o Pipeline ajustado (códigos 0..k−1); ``prior_`` são as frequências do treino ORIGINAL, pela ordem de ``classes_``.
    Sem parâmetros livres. ``predict`` = argmax de ``predict_proba`` (é isto que as árvores consultam)."""

    def __init__(self):
        pass

    @classmethod
    def from_fitted(cls, estimator, classes, prior) -> "PriorCorrectedClassifier":
        obj = cls()
        obj.estimator_ = estimator
        obj.classes_ = np.asarray(classes)
        obj.prior_ = np.asarray(prior, dtype=float)
        obj.n_features_in_ = getattr(estimator, "n_features_in_", None)
        return obj

    def predict_proba(self, X):
        p = np.asarray(self.estimator_.predict_proba(X), dtype=float) * self.prior_
        s = p.sum(axis=1, keepdims=True)
        s[s <= 0] = 1.0
        return p / s

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def fit_mlp_balanced_calibrated(X, y, seed: int, trials: int = 0, inner_splits: int = 3, *,
                                threshold: float = DEFAULT_THRESHOLD) -> Tuple[Any, Dict[str, Any]]:
    """O1. ``r_train < threshold``: exatamente o ``factory`` (``build_mlp_for_data(X, y).fit(X, y)``, como ``fit_mlp`` sem pesquisa).
    ``r_train ≥ threshold``: perfil do MLP decidido pelo treino ORIGINAL, ajuste ao treino sobre-amostrado (``balanced_resample``, a mesma
    semente) e correção de prior com as frequências do treino original. ``trials``/``inner_splits`` não são usados (sem pesquisa)."""
    t0 = time.perf_counter()
    X = np.asarray(X)
    y = np.asarray(y)
    ratio = imbalance_ratio(y)
    info: Dict[str, Any] = {"trials": 0, "oracle_builder": ORACLE_O1, "imbalance_ratio_train": float(ratio),
                            "threshold": float(threshold)}
    if ratio < threshold:
        model = build_mlp_for_data(X, y, random_state=seed).fit(X, y)
        info.update(selection="adaptive_factory_default", calibrated=False, train_time=time.perf_counter() - t0)
        return model, info
    classes, y_int = np.unique(y, return_inverse=True)
    prior = np.bincount(y_int, minlength=len(classes)) / float(len(y_int))
    pipe = build_mlp_for_data(X, y_int, random_state=seed)                      # perfil pelo n ORIGINAL (não pelo sobre-amostrado)
    Xb, yb, audit = balanced_resample(X, y_int, seed=int(seed), threshold=threshold)
    pipe.fit(Xb, yb)
    model = PriorCorrectedClassifier.from_fitted(pipe, classes, prior)
    mlp = pipe.named_steps["mlp"]
    info.update(selection="balanced_resample_prior_corrected", calibrated=True, resampling=audit,
                profile_n=int(len(y)), solver=mlp.solver, prior_train={str(c): float(p) for c, p in zip(classes, prior)},
                train_time=time.perf_counter() - t0)
    return model, info


def _n_params(d: int, hidden: Tuple[int, ...], k: int) -> int:
    sizes = [d, *hidden, 1 if k == 2 else k]
    return int(sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:])))


def o2_candidates(n: int, d: int, k: int, ratio: float, seed: int) -> List[Dict[str, Any]]:
    """Grelha O2 completa: camadas × alpha × solver {perfil adaptativo do treino completo, lbfgs}; repetidos contam uma vez.
    Os parâmetros são fixados a partir do treino COMPLETO e usados tal e qual nos folds internos e no ajuste final."""
    profile = dict(adaptive_mlp_profile(n, d, k, imbalance_ratio=ratio, random_state=seed).params)
    small = dict(adaptive_mlp_profile(2, d, k, imbalance_ratio=ratio, random_state=seed).params)   # modelo de parâmetros lbfgs
    out, seen = [], set()
    for base in (profile, small):
        for h in O2_HIDDEN:
            for a in O2_ALPHA:
                p = dict(base, hidden_layer_sizes=h, alpha=a)
                if p.get("solver") == "lbfgs":
                    p.pop("learning_rate_init", None)
                    p["early_stopping"] = False
                key = repr(sorted(p.items()))
                if key not in seen:
                    seen.add(key)
                    out.append(p)
    return out


def _pipeline(params: Dict[str, Any]) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("mlp", MLPClassifier(**params))])


def fit_mlp_optimized_acc(X, y, seed: int, trials: int = 0, inner_splits: int = 3) -> Tuple[Any, Dict[str, Any]]:
    """O2. Toda a grelha pré-registada, selecionada pela ACCURACY média na CV interna estratificada (só treino). Empate: menos parâmetros,
    depois menor ``alpha``. ``trials`` não é usado (a grelha é sempre completa)."""
    from core.benchmark.splits import inner_folds
    t0 = time.perf_counter()
    X = np.asarray(X)
    y = np.asarray(y)
    classes, y_int = np.unique(y, return_inverse=True)
    n, d, k = len(y), X.shape[1], len(classes)
    cands = o2_candidates(n, d, k, imbalance_ratio(y), int(seed))
    folds = list(inner_folds(y, n_splits=inner_splits, seed=seed))
    scored = []
    for i, p in enumerate(cands):
        sc = [accuracy_score(y_int[va], _pipeline(p).fit(X[tr], y_int[tr]).predict(X[va])) for tr, va in folds]
        scored.append((-float(np.mean(sc)), _n_params(d, tuple(p["hidden_layer_sizes"]), k), float(p["alpha"]), i))
    scored.sort()
    best = cands[scored[0][3]]
    pipe = _pipeline(best).fit(X, y_int)
    model = _LabelMapped.from_fitted(pipe, classes)
    info = {"trials": len(cands), "oracle_builder": ORACLE_O2, "selection": "grid_inner_cv_accuracy",
            "chosen": str({"solver": best["solver"], "hidden_layer_sizes": tuple(best["hidden_layer_sizes"]), "alpha": best["alpha"]}),
            "inner_cv_accuracy": -scored[0][0], "grid_size": len(cands), "train_time": time.perf_counter() - t0}
    return model, info


class _LabelMapped(ClassifierMixin, BaseEstimator):
    """Pipeline treinado com códigos 0..k−1 que expõe os rótulos originais (``adam`` + early stopping falha com rótulos de texto)."""

    def __init__(self):
        pass

    @classmethod
    def from_fitted(cls, estimator, classes) -> "_LabelMapped":
        obj = cls()
        obj.estimator_ = estimator
        obj.classes_ = np.asarray(classes)
        obj.n_features_in_ = getattr(estimator, "n_features_in_", None)
        return obj

    def predict_proba(self, X):
        return np.asarray(self.estimator_.predict_proba(X), dtype=float)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


__all__ = ["ORACLE_O1", "ORACLE_O2", "O2_HIDDEN", "O2_ALPHA", "PriorCorrectedClassifier", "fit_mlp_balanced_calibrated",
           "fit_mlp_optimized_acc", "o2_candidates"]
