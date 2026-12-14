"""Cache exata de consultas ao oráculo (Manifest v2, Fase 3b) — uma instância por *fold* (= um oráculo aninhado/final fixo).

Propriedades (todas testadas):
  * chave matemática exata = bytes da linha (float64, C-contígua); o oráculo de uma instância é fixo, logo ``f(x)`` é uma função pura de ``x``;
  * a resposta devolvida é idêntica à que o oráculo devolveria (a cache nunca altera um ajuste: só evita pedidos repetidos);
  * **otimização ``predict`` a partir de ``predict_proba``**: se o oráculo tem ``predict_proba`` e ``classes_`` e passa a verificação de contrato
    ``predict(X) == classes_[argmax(predict_proba(X))]`` numa amostra de sonda, ``predict`` é servido da mesma chamada única de ``predict_proba``
    (sem segunda consulta). Se o contrato falhar (ou faltar API), ``predict`` e ``predict_proba`` têm caches separadas (fallback);
  * contabilidade auditável: linhas *lógicas* pedidas (o que um ajuste consumiria sem cache), linhas *físicas* efetivamente enviadas ao oráculo,
    acertos, e linhas gastas na sonda de contrato (sempre contadas nas físicas).

Dataset-agnóstico: só vê matrizes.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

PROBE_ROWS = 256


def _row_keys(X: np.ndarray):
    a = np.ascontiguousarray(X, dtype=np.float64)
    return [a[i].tobytes() for i in range(a.shape[0])]


class CachedOracle:
    """Envolve um oráculo; ``predict_proba`` só existe se o oráculo interno o tiver (preserva ``hasattr``)."""

    def __init__(self, inner, *, probe_rows: int = PROBE_ROWS, use_argmax_contract: bool = True):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_probe_rows", int(probe_rows))
        object.__setattr__(self, "_use_contract", bool(use_argmax_contract))
        object.__setattr__(self, "_proba", {})        # chave -> vetor de probabilidades
        object.__setattr__(self, "_pred", {})         # chave -> rótulo (só no fallback, ou predições servidas pelo oráculo)
        object.__setattr__(self, "_contract", None)   # None = por verificar; True/False
        object.__setattr__(self, "stats", {"logical_rows": 0, "physical_rows": 0, "hits": 0, "probe_rows": 0,
                                           "logical_predict_rows": 0, "logical_proba_rows": 0, "physical_predict_rows": 0, "physical_proba_rows": 0})

    # ---- delegação (classes_, n_features_in_, ...) ----
    def __getattr__(self, name):
        if name.startswith("__") or name in ("_inner", "_probe_rows", "_use_contract", "_proba", "_pred", "_contract", "stats"):
            raise AttributeError(name)
        inner = object.__getattribute__(self, "_inner")
        if name == "predict_proba":
            if not hasattr(inner, "predict_proba"):
                raise AttributeError(name)
            return self._predict_proba
        return getattr(inner, name)

    # ---- contrato argmax ----
    @property
    def argmax_contract(self) -> Optional[bool]:
        return self._contract

    def _check_contract(self, X: np.ndarray) -> bool:
        inner = self._inner
        if not (self._use_contract and hasattr(inner, "predict_proba") and hasattr(inner, "classes_")):
            object.__setattr__(self, "_contract", False)
            return False
        probe = np.ascontiguousarray(X[: self._probe_rows], dtype=np.float64)
        try:
            p = np.asarray(inner.predict_proba(probe))
            y = np.asarray(inner.predict(probe))
            ok = bool(p.ndim == 2 and p.shape[1] == len(inner.classes_) and np.array_equal(y, np.asarray(inner.classes_)[np.argmax(p, axis=1)]))
        except Exception:
            ok = False
            p = None
        self.stats["probe_rows"] += 2 * len(probe)             # a sonda consulta o oráculo duas vezes (proba e predict): sempre contabilizada
        self.stats["physical_rows"] += 2 * len(probe)
        if ok:                                                  # aproveita as respostas da sonda (idênticas às do oráculo)
            for k, row in zip(_row_keys(probe), p):
                self._proba.setdefault(k, np.array(row, copy=True))
        object.__setattr__(self, "_contract", ok)
        return ok

    # ---- API de oráculo ----
    def _proba_rows(self, X: np.ndarray, *a, **k) -> np.ndarray:
        """Probabilidades com cache; só as linhas únicas em falta vão ao oráculo (uma chamada). Atualiza físicas e acertos, não as lógicas."""
        keys = _row_keys(X)
        first: Dict[bytes, int] = {}
        uniq = [i for i, key in enumerate(keys) if key not in self._proba and first.setdefault(key, i) == i]
        if uniq:
            out = np.asarray(self._inner.predict_proba(X[uniq], *a, **k))
            self.stats["physical_rows"] += len(uniq)
            self.stats["physical_proba_rows"] += len(uniq)
            for i, row in zip(uniq, out):
                self._proba[keys[i]] = np.array(row, copy=True)
        self.stats["hits"] += len(keys) - len(uniq)
        return np.vstack([self._proba[key] for key in keys]) if keys else np.zeros((0, 0))

    def _predict_proba(self, X, *a, **k):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            return self._inner.predict_proba(X, *a, **k)
        if self._contract is None:
            self._check_contract(X)
        self.stats["logical_rows"] += len(X)
        self.stats["logical_proba_rows"] += len(X)
        return self._proba_rows(X, *a, **k)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            return self._inner.predict(X)
        if self._contract is None:
            self._check_contract(X)
        self.stats["logical_rows"] += len(X)
        self.stats["logical_predict_rows"] += len(X)
        if self._contract:                                     # servido da chamada única de predict_proba (sem 2.ª consulta)
            return np.asarray(self._inner.classes_)[np.argmax(self._proba_rows(X), axis=1)]
        keys = _row_keys(X)
        first: Dict[bytes, int] = {}
        uniq = [i for i, key in enumerate(keys) if key not in self._pred and first.setdefault(key, i) == i]
        if uniq:
            out = np.asarray(self._inner.predict(X[uniq]))
            self.stats["physical_rows"] += len(uniq)
            self.stats["physical_predict_rows"] += len(uniq)
            for i, y in zip(uniq, out):
                self._pred[keys[i]] = y
        self.stats["hits"] += len(keys) - len(uniq)
        return np.asarray([self._pred[key] for key in keys])

    # ---- relato ----
    def summary(self) -> Dict[str, Any]:
        s = dict(self.stats)
        s["hit_rate"] = (s["hits"] / s["logical_rows"]) if s["logical_rows"] else None
        s["argmax_contract"] = self._contract
        s["unique_rows_cached"] = len(self._proba) + len(self._pred)
        return s


__all__ = ["CachedOracle", "PROBE_ROWS"]
