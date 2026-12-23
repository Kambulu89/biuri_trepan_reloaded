"""3a/3b (v4): cortes oblíquos esparsos ``Σ w_j·z(x_j) > t`` com 2–3 variáveis (docs/v4_nextgen/PREREGISTO_V4_41C.md §2.1).

Um só algoritmo; os dois modos só diferem nos SUPORTES ADMISSÍVEIS:
* ``free`` (3a, trilha AS, NÃO ontológica): todos os pares e trios;
* ``owl``  (3b, trilha R): só pares e trios dentro do mesmo conceito-pai OWL.

O Original corre primeiro, sem alterações; o corte oblíquo só substitui o seu melhor teste se o ganho de informação for maior e compensar os
bits extra (MDL). Rótulos: sempre os do oráculo. Dataset-agnóstico: todas as constantes são globais.
"""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from core.trepan_original import MofNTest, _information_gain

N_THRESHOLDS = 24            # o mesmo teto de limiares por candidato do Original
L1_C = 0.1                   # regularização da ordenação L1 (global)
WEIGHT_PRECISION = 2


@dataclass(frozen=True)
class ObliqueLiteral:
    """``Σ w_j·(x_j − c_j)/s_j > t``. Não tem ``feature`` de propósito: código que suponha uma só variável falha à vista."""

    features: Tuple[int, ...]
    weights: Tuple[float, ...]
    centers: Tuple[float, ...]
    scales: Tuple[float, ...]
    threshold: float
    greater: bool = True

    def project(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = np.zeros(len(X))
        for j, w, c, s in zip(self.features, self.weights, self.centers, self.scales):
            out = out + w * ((X[:, j] - c) / s)          # elemento a elemento: o mesmo valor para uma linha ou para a matriz inteira
        return out

    def evaluate(self, X) -> np.ndarray:
        v = self.project(X)
        return v > self.threshold if self.greater else v <= self.threshold

    def negate(self) -> "ObliqueLiteral":
        return ObliqueLiteral(self.features, self.weights, self.centers, self.scales, self.threshold, not self.greater)

    def expression(self, feature_names: Optional[Sequence[str]] = None) -> str:
        names = feature_names or []
        terms = []
        for i, (j, w) in enumerate(zip(self.features, self.weights)):
            sign = "-" if w < 0 else ("+" if i else "")
            terms.append(f"{sign}{' ' if i else ''}{abs(w):g}*z({names[j] if j < len(names) else f'x{j}'})")
        return " ".join(terms)

    def text(self, feature_names: Optional[Sequence[str]] = None) -> str:
        return f"{self.expression(feature_names)} {'>' if self.greater else '<='} {self.threshold:.6g}"


@dataclass(frozen=True)
class ObliqueTest(MofNTest):
    """Teste isolado (1-of-1) com um literal oblíquo."""

    def text(self, feature_names: Optional[Sequence[str]] = None) -> str:
        return f"1-of-1({self.literals[0].text(feature_names)})"


def literal_features(literal) -> Tuple[int, ...]:
    """Variáveis de um literal, axial (uma) ou oblíquo (várias)."""
    feats = getattr(literal, "features", None)
    return tuple(int(j) for j in feats) if feats is not None else (int(literal.feature),)


def test_literal_count(test) -> int:
    """Literais de um teste para medir complexidade: um corte oblíquo de k variáveis conta k."""
    return sum(len(literal_features(l)) for l in test.literals)


test_literal_count.__test__ = False      # não é um teste do pytest


def admissible_supports(n_features: int, groups: Optional[Sequence[Sequence[int]]], max_arity: int) -> list:
    """Uma matriz de índices por aridade (2..max_arity). ``groups=None``: todas as combinações; senão, só dentro de cada grupo."""
    pools = [range(int(n_features))] if groups is None else [sorted({int(j) for j in g}) for g in groups]
    out = []
    for k in range(2, int(max_arity) + 1):
        combos = sorted({c for p in pools for c in itertools.combinations(p, k)})
        if combos:
            out.append(np.asarray(combos, dtype=np.intp))
    return out


def l1_importance(Z: np.ndarray, y: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Σ|w| de regressões logísticas L1 um-contra-todos, por variável (0 nas inutilizáveis)."""
    from sklearn.linear_model import LogisticRegression
    imp = np.zeros(Z.shape[1])
    cols = np.flatnonzero(usable)
    classes = np.unique(y)
    if len(cols) == 0 or len(classes) < 2:
        return imp
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c in (classes[1:] if len(classes) == 2 else classes):
            m = LogisticRegression(penalty="l1", C=L1_C, solver="liblinear", random_state=0, max_iter=200).fit(Z[:, cols], y == c)
            imp[cols] += np.abs(m.coef_[0])
    return np.round(imp, 10)


def ordered_supports(supports: list, importance: np.ndarray, usable: np.ndarray, cap: int) -> list:
    """Os ``cap`` suportes de maior Σ importância (empate: menos variáveis, depois ordem lexicográfica)."""
    scores, arity, refs = [], [], []
    for a, idx in enumerate(supports):
        ok = np.flatnonzero(usable[idx].all(axis=1))
        scores.append(np.round(importance[idx[ok]].sum(axis=1), 9))
        arity.append(np.full(len(ok), idx.shape[1]))
        refs.append(np.column_stack([np.full(len(ok), a), ok]))
    if not scores or not sum(map(len, scores)):
        return []
    s, k, r = np.concatenate(scores), np.concatenate(arity), np.concatenate(refs)
    order = np.lexsort((np.arange(len(s)), k, -s))[: int(cap)]
    return [tuple(int(j) for j in supports[r[o, 0]][r[o, 1]]) for o in order]


def class_scatter(Z: np.ndarray, y: np.ndarray):
    """(dispersão dentro, dispersão entre) das classes, normalizadas por N."""
    mean, n = Z.mean(axis=0), len(Z)
    within, between = np.zeros((Z.shape[1],) * 2), np.zeros((Z.shape[1],) * 2)
    for c in np.unique(y):
        Zc = Z[y == c]
        mu = Zc.mean(axis=0)
        R = Zc - mu
        within += R.T @ R / n
        between += len(Zc) / n * np.outer(mu - mean, mu - mean)
    return within, between


def lda_direction(within: np.ndarray, between: np.ndarray, support: Sequence[int], n: int) -> Optional[Tuple[float, ...]]:
    """Primeira discriminante com encolhimento k/(n+k); maior peso = 1 em módulo, sinal canónico, 2 algarismos significativos."""
    from scipy.linalg import eigh
    ix = np.ix_(support, support)
    k = len(support)
    g = k / float(n + k)
    W = (1 - g) * within[ix] + (g * np.trace(within[ix]) / k + 1e-10) * np.eye(k)
    try:
        val, vec = eigh(between[ix], W)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not np.isfinite(val[-1]) or val[-1] <= 1e-12:
        return None
    w = vec[:, -1]
    w = w / w[int(np.argmax(np.round(np.abs(w) / np.abs(w).max(), 9)))]
    return tuple(float(f"{v:.{WEIGHT_PRECISION}g}") for v in w)


def oblique_bits(n_admissible: int, k: int, n: int) -> float:
    return float(np.log2(max(1, n_admissible)) + (k - 1) * 0.5 * np.log2(n) + np.log2(N_THRESHOLDS))


def original_bits(test: MofNTest, n_features: int) -> float:
    m = len(test.literals)
    return float(m * (np.log2(n_features) + np.log2(N_THRESHOLDS)) + (np.log2(m) if m > 1 else 0.0))


class ObliqueSplitMixin:
    """Liga 3a/3b no gancho ``_best_mofn_search`` do Original. ``_v4_groups``: ``None`` = 3a; tuplo de grupos = 3b."""

    _v4_groups = None

    def fit(self, X, *args, **kwargs):
        A = np.asarray(X, dtype=float)
        with np.errstate(invalid="ignore"):
            self._v4_center, sd = A.mean(axis=0), A.std(axis=0)
        self._v4_usable = np.isfinite(A).all(axis=0) & (sd > 1e-12)
        self._v4_scale = np.where(self._v4_usable, sd, 1.0)
        self._v4_supports = admissible_supports(A.shape[1], self._v4_groups, self._v4_options.oblique_max_arity)
        self._v4_n_admissible = int(sum(len(s) for s in self._v4_supports))
        self.v4_oblique_audit_ = {"mode": self._v4_options.oblique, "admissible_supports": self._v4_n_admissible, "nodes_searched": 0,
                                  "candidates_fitted": 0, "accepted": 0, "rejected_gain": 0, "rejected_mdl": 0, "uses_real_labels": False}
        out = super().fit(X, *args, **kwargs)
        self.__dict__.pop("_v4_supports", None)
        self.v4_oblique_audit_["final_supports"] = [list(t.literals[0].features) for _, t in self.iter_splits() if isinstance(t, ObliqueTest)]
        return out

    def _best_mofn_search(self, X, y):
        best = super()._best_mofn_search(X, y)
        if best is None or not self._v4_n_admissible:
            return best
        found = self._v4_best_oblique(np.asarray(X, dtype=float), y)
        a = self.v4_oblique_audit_
        a["nodes_searched"] += 1
        if found is None:
            return best
        test, gain, bits = found
        base = _information_gain(y, self._mofn_mask(best[0], X), self.classes_)
        if gain <= base + 1e-12:
            a["rejected_gain"] += 1
            return best
        if len(y) * (gain - base) <= bits - original_bits(best[0], X.shape[1]):
            a["rejected_mdl"] += 1
            return best
        a["accepted"] += 1
        return test, float(gain)

    def _v4_best_oblique(self, X, y):
        """Entre os suportes ajustados, o de maior ``N·IG − L``."""
        n = len(y)
        usable = self._v4_usable & np.isfinite(X).all(axis=0)
        Z = np.where(usable, (X - self._v4_center) / self._v4_scale, 0.0)
        supports = ordered_supports(self._v4_supports, l1_importance(Z, y, usable), usable, self._v4_options.oblique_max_candidates)
        if not supports:
            return None
        within, between = class_scatter(Z, y)
        best, best_value = None, -np.inf
        for s in supports:
            w = lda_direction(within, between, s, n)
            if w is None:
                continue
            self.v4_oblique_audit_["candidates_fitted"] += 1
            probe = ObliqueLiteral(s, w, tuple(float(self._v4_center[j]) for j in s), tuple(float(self._v4_scale[j]) for j in s), 0.0)
            v = probe.project(X)
            order = np.argsort(v, kind="stable")
            thresholds = self._boundary_thresholds(v[order], y[order])
            if len(thresholds) > N_THRESHOLDS:
                thresholds = [thresholds[i] for i in np.unique(np.linspace(0, len(thresholds) - 1, N_THRESHOLDS).round().astype(int))]
            bits = oblique_bits(self._v4_n_admissible, len(s), n)
            for t in thresholds:
                mask = v > t
                n_true = int(np.count_nonzero(mask))
                if n_true < self.min_samples_leaf or n - n_true < self.min_samples_leaf:
                    continue
                gain = _information_gain(y, mask, self.classes_)
                value = n * gain - bits
                if value > best_value + 1e-9:
                    best_value = value
                    best = (ObliqueTest(1, (ObliqueLiteral(s, w, probe.centers, probe.scales, float(t)),)), gain, bits)
        return best
