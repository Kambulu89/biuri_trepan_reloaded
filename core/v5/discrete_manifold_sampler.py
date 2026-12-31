"""Frente 1 da v4.5 (NÃO ontológica): amostrador para dados discretos e mistos (docs/v5/PLANO_V5.md §3).

Mistura de classes latentes: ``p(x) = Σ_k π_k · Π_j Cat(x_j | θ_kj) · N(x_cont | μ_k, Σ_k)``.

* Colunas 0/1 que somam sempre 1 no treino formam um bloco one-hot e contam como UMA variável categórica.
* Tipos: discreta se a deteção do Original o disser no treino completo ou nas linhas de ajuste. Só se geram valores observados no ajuste.
* Nº de componentes por BIC em ``1..teto`` (o teto da v4). Suavização de Dirichlet simétrica com massa total 1 por variável e componente.
* Caminho até ao nó: os testes de uma variável condicionam-se de forma exata. Nas discretas restringem-se os níveis e corrigem-se os pesos dos
  componentes. Nas contínuas, a mais restritiva de cada componente sorteia-se da normal truncada e as outras por rejeição, o que
  mantém exata a distribuição condicionada. m-de-n e oblíquos: rejeição. Todas as linhas são verificadas antes de sair.
* Região sem massa ou demasiado rara: o mesmo recurso marginal da v4, contado em ``n_marginal_fallback_``.

Não usa rótulos, nem os do Oracle. Mesma interface do ``ManifoldDistributionModel``.
"""
from __future__ import annotations

import dataclasses
from typing import List, Optional, Tuple

import numpy as np
from scipy.special import logsumexp, ndtr, ndtri

from core.trepan_original import ConstraintSet, FeatureDistributionModel, Literal

_REG = 1e-3                # regularização da covariância no espaço padronizado (a da v4)
_STD_FLOOR = 1e-9
_DIRICHLET_MASS = 1.0
_MAX_ITER, _TOL = 100, 1e-4


@dataclasses.dataclass(frozen=True)
class FeatureSchema:
    discrete: Tuple[bool, ...]
    blocks: Tuple[Tuple[int, ...], ...]

    @property
    def has_discrete(self) -> bool:
        return any(self.discrete)


def onehot_blocks(X: np.ndarray) -> Tuple[Tuple[int, ...], ...]:
    """Grupos disjuntos de ≥ 2 colunas 0/1, não constantes, com exatamente um 1 por linha. Primeiro colunas seguidas, depois as restantes."""
    n = len(X)
    binary = [j for j in range(X.shape[1]) if np.isin(X[:, j], (0.0, 1.0)).all() and 0 < X[:, j].sum() < n]
    B = {j: X[:, j] == 1.0 for j in binary}
    used, blocks = set(), []

    def grow(start, candidates, stop_at_overlap):
        union, cols = B[start].copy(), [start]
        for j in candidates:
            if (union & B[j]).any():
                if stop_at_overlap:
                    return None
                continue
            union |= B[j]
            cols.append(j)
            if union.all():
                return tuple(cols)
        return None

    for contiguous in (True, False):
        for i in binary:
            if i in used:
                continue
            rest = [j for j in binary if j > i and j not in used]
            if contiguous:
                rest = [j for pos, j in enumerate(rest) if j == i + 1 + pos]
            block = grow(i, rest, contiguous)
            if block:
                blocks.append(block)
                used.update(block)
    return tuple(sorted(blocks))


def infer_schema(X: np.ndarray) -> FeatureSchema:
    discrete = tuple(bool(f.discrete) for f in FeatureDistributionModel().fit(X).features_)
    return FeatureSchema(discrete, onehot_blocks(X))


def _truncated_normal(rng, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """N(0,1) em ]a; b], pela inversa da CDF, sempre na cauda inferior (onde a CDF tem precisão)."""
    flip = a > 0
    lo, hi = np.where(flip, -b, a), np.where(flip, -a, b)
    p, q = ndtr(lo), ndtr(hi)
    z = np.clip(ndtri(p + rng.random(len(a)) * (q - p)), lo, hi)
    return np.where(flip, -z, z)


def _interval_mass(a, b):
    flip = np.asarray(a) > 0
    return ndtr(np.where(flip, -np.asarray(a), b)) - ndtr(np.where(flip, -np.asarray(b), a))


class DiscreteManifoldModel:
    """Mistura de classes latentes com a interface do ``ManifoldDistributionModel``."""

    kind = "mixed"

    def __init__(self, schema: FeatureSchema, random_state: int = 42, max_components: int = 5):
        if int(max_components) < 1:
            raise ValueError("max_components deve ser ≥ 1.")
        self.schema, self.random_state, self.max_components = schema, int(random_state), int(max_components)

    # ------------------------------------------------------------------ ajuste
    def fit(self, X) -> "DiscreteManifoldModel":
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) == 0 or X.shape[1] != len(self.schema.discrete):
            raise ValueError("DiscreteManifoldModel exige uma matriz 2D não vazia com as colunas do esquema.")
        self.marginal_ = FeatureDistributionModel(random_state=self.random_state).fit(X)
        self.features_, self.training_columns_ = self.marginal_.features_, self.marginal_.training_columns_
        self.n_features_in_, self.n_fit_rows_ = X.shape[1], int(len(X))
        self._rng = np.random.default_rng(self.random_state)
        in_block = {j for b in self.schema.blocks for j in b}
        discrete = [j for j in range(X.shape[1]) if self.schema.discrete[j] or self.features_[j].discrete]
        self._groups: List[Tuple[int, ...]] = list(self.schema.blocks) + [(j,) for j in discrete if j not in in_block]
        self._cont = np.array([j for j in range(X.shape[1]) if j not in in_block and j not in set(discrete)], dtype=int)
        Z = X.copy()
        for j in range(Z.shape[1]):                                  # não finitos → valor mais frequente (discretas) ou mediana (contínuas)
            bad = ~np.isfinite(Z[:, j])
            if bad.any():
                col = self.training_columns_[j]
                values, counts = np.unique(col, return_counts=True)
                Z[bad, j] = float(np.median(col)) if j in self._cont else values[np.argmax(counts)]
        self._levels, dummies = [], []
        for g in self._groups:
            levels, code = np.unique(Z[:, list(g)], axis=0, return_inverse=True)
            self._levels.append(levels)
            dummies.append(np.eye(len(levels))[np.asarray(code).reshape(-1)])
        self._slices = np.cumsum([0] + [len(v) for v in self._levels])
        D = np.hstack(dummies) if dummies else np.zeros((len(Z), 0))
        C = Z[:, self._cont]
        self._mu = C.mean(axis=0)
        self._sd = np.maximum(C.std(axis=0), _STD_FLOOR)
        self._select(D, (C - self._mu) / self._sd)
        return self

    def _select(self, D: np.ndarray, S: np.ndarray) -> None:
        n, pc = S.shape
        per_component = (D.shape[1] - len(self._groups)) + pc + pc * (pc + 1) // 2
        best, self.bic_ = None, np.inf
        for k in range(1, max(1, min(self.max_components, n // (pc + 2))) + 1):
            params, loglik = self._em(D, S, k)
            bic = -2.0 * loglik + ((k - 1) + k * per_component) * np.log(n)
            if bic < self.bic_ - 1e-9:
                best, self.bic_ = params, float(bic)
        self._w, self._theta, self._means, self._chols = best
        self.n_components_ = len(self._w)

    def _m_step(self, D, S, R):
        nk = R.sum(axis=0) + 1e-12
        theta = R.T @ D
        for a, b in zip(self._slices[:-1], self._slices[1:]):
            theta[:, a:b] = (theta[:, a:b] + _DIRICHLET_MASS / (b - a)) / (nk[:, None] + _DIRICHLET_MASS)
        means = (R.T @ S) / nk[:, None]
        chols = np.empty((len(nk), S.shape[1], S.shape[1]))
        for k in range(len(nk)):
            d = S - means[k]
            chols[k] = np.linalg.cholesky((R[:, k, None] * d).T @ d / nk[k] + _REG * np.eye(S.shape[1])) if S.shape[1] else 0.0
        return nk / nk.sum(), theta, means, chols

    @staticmethod
    def _log_joint(D, S, params):
        w, theta, means, chols = params
        out = D @ np.log(theta).T + np.log(w)
        if S.shape[1]:
            from scipy.linalg import solve_triangular
            for k in range(len(w)):
                z = solve_triangular(chols[k], (S - means[k]).T, lower=True)
                out[:, k] -= 0.5 * (z ** 2).sum(axis=0) + np.log(np.diag(chols[k])).sum() + 0.5 * S.shape[1] * np.log(2 * np.pi)
        return out

    def _em(self, D, S, k):
        n = len(S)
        if k == 1:
            params = self._m_step(D, S, np.ones((n, 1)))
            return params, float(self._log_joint(D, S, params).sum())
        from sklearn.cluster import KMeans
        F = np.hstack([(D - D.mean(axis=0)), S])
        distinct = len(np.unique(F, axis=0))
        if distinct < k:
            return self._em(D, S, 1)
        labels = KMeans(n_clusters=k, n_init=1, random_state=self.random_state).fit_predict(F)
        params, previous = self._m_step(D, S, np.eye(k)[labels]), -np.inf
        for _ in range(_MAX_ITER):
            joint = self._log_joint(D, S, params)
            norm = logsumexp(joint, axis=1)
            loglik = float(norm.sum())
            if abs(loglik - previous) < _TOL * n:
                break
            previous = loglik
            params = self._m_step(D, S, np.exp(joint - norm[:, None]))
        return params, float(logsumexp(self._log_joint(D, S, params), axis=1).sum())

    # ------------------------------------------------------------------ amostragem
    def _condition(self, constraints: ConstraintSet):
        """(pesos, θ, variável contínua truncada por componente, limites padronizados), ou ``None`` se a região não tiver massa."""
        K, pc = len(self._w), len(self._cont)
        lo, hi = np.full(self.n_features_in_, -np.inf), np.full(self.n_features_in_, np.inf)
        literals = [lit for lit in constraints.hard_literals() if isinstance(lit, Literal)]
        for lit in literals:
            if lit.greater:
                lo[lit.feature] = max(lo[lit.feature], lit.threshold)
            else:
                hi[lit.feature] = min(hi[lit.feature], lit.threshold)
        theta, w = self._theta.copy(), self._w.copy()
        for g, levels, a, b in zip(self._groups, self._levels, self._slices[:-1], self._slices[1:]):
            cols = list(g)
            allowed = ((levels > lo[cols]) & (levels <= hi[cols])).all(axis=1)
            if not allowed.all():
                theta[:, a:b] *= allowed
                mass = theta[:, a:b].sum(axis=1)
                w = w * mass
                theta[:, a:b] /= np.where(mass > 0, mass, 1.0)[:, None]
        pick = np.full(K, -1)
        a = (lo[self._cont] - self._mu) / self._sd
        b = (hi[self._cont] - self._mu) / self._sd
        if (np.isfinite(a) | np.isfinite(b)).any():
            sd = np.sqrt((self._chols ** 2).sum(axis=2))
            A, B = (a - self._means) / sd, (b - self._means) / sd
            mass = np.where(b > a, _interval_mass(A, B), 0.0)
            pick = mass.argmin(axis=1)
            w = w * mass[np.arange(K), pick]
        else:
            A = B = np.zeros((K, pc))
        total = w.sum()
        return None if not (np.isfinite(total) and total > 0) else (w / total, theta, pick, A, B)

    def _sample(self, n: int, state) -> np.ndarray:
        w, theta, pick, A, B = state
        out = np.empty((n, self.n_features_in_), dtype=float)
        comp = self._rng.choice(len(w), size=n, p=w)
        U = self._rng.random((n, len(self._groups)))
        E = self._rng.standard_normal((n, len(self._cont)))
        for k in np.unique(comp):
            rows = np.flatnonzero(comp == k)
            for i, (g, levels, a, b) in enumerate(zip(self._groups, self._levels, self._slices[:-1], self._slices[1:])):
                p = theta[k, a:b]
                positive = np.flatnonzero(p > 0)                     # um nível proibido nunca sai, nem por arredondamento da CDF
                cdf = p[positive].cumsum()
                code = positive[np.minimum(cdf.searchsorted(U[rows, i] * cdf[-1], side="right"), len(positive) - 1)]
                out[np.ix_(rows, list(g))] = levels[code]
            if len(self._cont):
                L, z = self._chols[k], E[rows] @ self._chols[k].T
                j = pick[k]
                if j >= 0:                                           # x | x_j ∈ I: desloca-se x pela regressão em x_j
                    cov_j = L @ L[j]
                    t = _truncated_normal(self._rng, np.full(len(rows), A[k, j]), np.full(len(rows), B[k, j])) * np.sqrt(cov_j[j])
                    z = z + np.outer(t - z[:, j], cov_j / cov_j[j])
                out[np.ix_(rows, self._cont)] = (self._means[k] + z) * self._sd + self._mu
        return out

    def _draw_unconstrained(self, n: int) -> np.ndarray:
        return self._sample(n, self._condition(ConstraintSet()))

    def draw(self, n: int, constraints: Optional[ConstraintSet] = None) -> np.ndarray:
        if n <= 0:
            return np.empty((0, self.n_features_in_), dtype=float)
        constraints = constraints or ConstraintSet()
        state, accepted, remaining = self._condition(constraints), [], int(n)
        for batch_min, factor, rounds in ((64, 1, 8), (64, 6, 72), (128, 12, 160)):   # o esquema da v4; as primeiras voltas sem excesso
            for _ in range(rounds if state is not None else 0):
                if remaining <= 0:
                    break
                size = max(batch_min, remaining * factor)
                batch = self._sample(size, state)
                keep = batch[constraints.accepts(batch)]
                self.n_drawn_ = getattr(self, "n_drawn_", 0) + size
                self.n_rejected_ = getattr(self, "n_rejected_", 0) + (size - len(keep))
                if len(keep):
                    accepted.append(keep[:remaining])
                    remaining -= len(accepted[-1])
        if remaining > 0:
            accepted.append(self.marginal_.draw(remaining, constraints))
            self.n_marginal_fallback_ = getattr(self, "n_marginal_fallback_", 0) + remaining
        return np.vstack(accepted)[:n]

    def differs_from(self, reference, X_local, alpha: float = 0.10) -> bool:
        return self.marginal_.differs_from(reference, X_local, alpha=alpha)


__all__ = ["DiscreteManifoldModel", "FeatureSchema", "infer_schema", "onehot_blocks"]
