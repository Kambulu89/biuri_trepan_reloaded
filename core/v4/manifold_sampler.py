"""1a (v4, trilha AS — NÃO ontológica): amostragem de consultas condicionada à variedade dos dados.

O DrawInstance do TREPAN Original (``FeatureDistributionModel``) sorteia cada variável de forma INDEPENDENTE (marginais KDE/frequências), o
que gera consultas fora da variedade dos dados reais (a ``porta-d1`` mediu-o: fidelidade em S_k muito abaixo da fidelidade no teste). Este
módulo oferece dois modelos com a MESMA interface do ``FeatureDistributionModel`` (``fit``, ``draw``, ``_draw_unconstrained``,
``n_features_in_``, ``features_``, ``training_columns_``, ``differs_from``, contadores ``n_drawn_``/``n_rejected_``):

* ``copula`` — cópula gaussiana: marginais empíricas (quantil interpolado + ruído gaussiano com a largura de banda KDE do Original, isto é,
  a mesma marginal suavizada) e dependência pela correlação de Spearman das linhas de ajuste, convertida para Pearson
  (``2·sin(π·ρ_s/6)``), encolhida para a identidade com ``λ = d/(n+d)`` e projetada para definida positiva.
* ``gmm`` — mistura gaussiana sobre as variáveis padronizadas, nº de componentes escolhido por BIC em ``1..teto`` (teto global).

Variáveis discretas (a deteção é a do Original): na cópula, inversa da CDF empírica (só valores observados); no GMM, arredonda-se para o
valor observado mais próximo (a regra de arredondamento da medida ML da ``porta-d1`` §2). Restrições do caminho: rejeição em lotes, como no
Original; se a região for demasiado rara para o modelo de variedade, o resto do lote vem do modelo marginal do Original sobre as MESMAS
linhas (contado em ``n_marginal_fallback_``; nunca se devolve uma linha que viole as restrições).

Dataset-agnóstico: nenhuma constante depende da identidade, dimensão ou nº de classes do dataset; o teto de componentes e o mínimo de linhas
são parâmetros globais de ``AS4Options``.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.special import ndtr
from scipy.stats import rankdata

from core.trepan_original import ConstraintSet, FeatureDistributionModel

KINDS = ("copula", "gmm")
_EIG_FLOOR = 1e-6          # piso dos valores próprios da correlação (definida positiva)
_STD_FLOOR = 1e-9
_GMM_REG = 1e-3            # regularização da covariância no espaço padronizado


def _spearman_to_pearson(rho_s: np.ndarray) -> np.ndarray:
    return 2.0 * np.sin(np.pi * rho_s / 6.0)


def _nearest_psd_corr(R: np.ndarray) -> np.ndarray:
    R = 0.5 * (R + R.T)
    w, V = np.linalg.eigh(R)
    R = (V * np.maximum(w, _EIG_FLOOR)) @ V.T
    d = np.sqrt(np.clip(np.diag(R), _EIG_FLOOR, None))
    R = R / np.outer(d, d)
    np.fill_diagonal(R, 1.0)
    return R


class ManifoldDistributionModel:
    """Modelo conjunto (cópula gaussiana ou GMM) com a interface do ``FeatureDistributionModel``."""

    def __init__(self, kind: str = "copula", random_state: int = 42, gmm_max_components: int = 5):
        if kind not in KINDS:
            raise ValueError(f"kind deve ser um de {KINDS}.")
        if int(gmm_max_components) < 1:
            raise ValueError("gmm_max_components deve ser ≥ 1.")
        self.kind = kind
        self.random_state = int(random_state)
        self.gmm_max_components = int(gmm_max_components)

    # ------------------------------------------------------------------ ajuste
    def fit(self, X) -> "ManifoldDistributionModel":
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("ManifoldDistributionModel exige uma matriz 2D não vazia.")
        # Marginais e deteção de variáveis discretas: exatamente as do Original (também serve de recurso nas regiões raras).
        self.marginal_ = FeatureDistributionModel(random_state=self.random_state).fit(X)
        self.n_features_in_ = X.shape[1]
        self.features_ = self.marginal_.features_
        self.training_columns_ = self.marginal_.training_columns_
        self._rng = np.random.default_rng(self.random_state)
        Z = X.copy()
        for j in range(Z.shape[1]):                                  # não finitos → mediana da coluna (só para estimar a dependência)
            bad = ~np.isfinite(Z[:, j])
            if bad.any():
                Z[bad, j] = float(np.median(self.training_columns_[j]))
        self.n_fit_rows_ = int(len(Z))
        self.discrete_ = np.array([f.discrete for f in self.features_], dtype=bool)
        if self.kind == "copula":
            self._fit_copula(Z)
        else:
            self._fit_gmm(Z)
        return self

    def _fit_copula(self, Z: np.ndarray) -> None:
        n, d = Z.shape
        if n >= 3 and d >= 2:
            ranks = np.column_stack([rankdata(Z[:, j]) for j in range(d)])
            const = np.ptp(Z, axis=0) == 0
            with np.errstate(invalid="ignore", divide="ignore"):
                rho_s = np.corrcoef(ranks, rowvar=False)
            rho_s = np.nan_to_num(np.atleast_2d(rho_s), nan=0.0)
            rho_s[const, :] = 0.0
            rho_s[:, const] = 0.0
            R = _spearman_to_pearson(rho_s)
            np.fill_diagonal(R, 1.0)
        else:
            R = np.eye(d)
        lam = d / float(n + d)                                       # encolhimento para a identidade (amostras pequenas)
        self.shrinkage_ = float(lam)
        self.corr_ = _nearest_psd_corr((1.0 - lam) * R + lam * np.eye(d))
        self._chol = np.linalg.cholesky(self.corr_)
        self._sorted = [np.sort(c) for c in self.training_columns_]
        self._cdf = [None if not f.discrete else np.asarray(f.probabilities, float).cumsum() / np.sum(f.probabilities) for f in self.features_]

    def _fit_gmm(self, Z: np.ndarray) -> None:
        from sklearn.mixture import GaussianMixture
        n, d = Z.shape
        self._mu = Z.mean(axis=0)
        self._sd = np.maximum(Z.std(axis=0), _STD_FLOOR)
        S = (Z - self._mu) / self._sd
        k_max = max(1, min(self.gmm_max_components, n // (d + 1)))
        best, best_bic = None, np.inf
        for k in range(1, k_max + 1):
            gm = GaussianMixture(n_components=k, covariance_type="full", reg_covar=_GMM_REG, random_state=self.random_state, n_init=1)
            gm.fit(S)
            bic = gm.bic(S)
            if bic < best_bic - 1e-12:
                best, best_bic = gm, bic
        self.gmm_components_ = int(best.n_components)
        self.gmm_bic_ = float(best_bic)
        self._w = np.asarray(best.weights_, float) / np.sum(best.weights_)
        self._means = np.asarray(best.means_, float)
        self._chols = np.asarray([np.linalg.cholesky(c) for c in best.covariances_])
        self._observed = [np.unique(c) if f.discrete else None for c, f in zip(self.training_columns_, self.features_)]

    # ------------------------------------------------------------------ amostragem
    def _draw_unconstrained(self, n: int) -> np.ndarray:
        d = self.n_features_in_
        if self.kind == "copula":
            U = ndtr(self._rng.standard_normal((n, d)) @ self._chol.T)
            out = np.empty((n, d), dtype=float)
            for j in range(d):
                u = U[:, j]
                spec = self.features_[j]
                if spec.discrete:
                    idx = np.minimum(self._cdf[j].searchsorted(u, side="right"), len(spec.values) - 1)
                    out[:, j] = spec.values[idx]
                else:
                    s = self._sorted[j]
                    pos = u * (len(s) - 1)
                    out[:, j] = np.interp(pos, np.arange(len(s)), s) + self._rng.normal(0.0, spec.bandwidth, size=n)
            return out
        comp, E = self._gmm_noise(n)
        return self._gmm_columns(comp, E, np.arange(d))

    def _gmm_noise(self, n: int):
        return self._rng.choice(len(self._w), size=n, p=self._w), self._rng.standard_normal((n, self.n_features_in_))

    def _gmm_columns(self, comp: np.ndarray, E: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Só as colunas ``cols`` das linhas (``comp``, ``E``): componente a componente, sem copiar uma matriz d×d por linha."""
        out = np.empty((len(comp), len(cols)), dtype=float)
        for k in range(len(self._w)):
            rows = np.flatnonzero(comp == k)
            if len(rows):
                out[rows] = self._means[k][cols] + np.einsum("ij,nj->ni", self._chols[k][cols], E[rows])
        out = out * self._sd[cols] + self._mu[cols]
        for c in np.flatnonzero(self.discrete_[cols]):
            obs, v = self._observed[cols[c]], out[:, c]
            if len(obs) > 1:
                pos = np.clip(obs.searchsorted(v), 1, len(obs) - 1)
                left, right = obs[pos - 1], obs[pos]
                out[:, c] = np.where(np.abs(v - left) <= np.abs(right - v), left, right)
            else:
                out[:, c] = obs[0]
        return out

    def _draw_accepted(self, n: int, constraints: ConstraintSet) -> np.ndarray:
        """As linhas aceites de ``_draw_unconstrained(n)``, com os mesmos valores e o mesmo fluxo aleatório. No GMM, as linhas testam-se só com
        as variáveis do caminho e as restantes colunas calculam-se apenas nas aceites."""
        if self.kind != "gmm" or not constraints.clauses:
            batch = self._draw_unconstrained(n)
            return batch[constraints.accepts(batch)]
        from core.v4.oblique_splits import literal_features
        cols = np.unique([j for test, _ in constraints.clauses for lit in test.literals for j in literal_features(lit)]).astype(int)
        comp, E = self._gmm_noise(n)
        probe = np.full((n, self.n_features_in_), np.nan)            # uma variável fora de ``cols`` seria NaN e nunca passaria por válida
        probe[:, cols] = self._gmm_columns(comp, E, cols)
        keep = np.flatnonzero(constraints.accepts(probe))
        return self._gmm_columns(comp[keep], E[keep], np.arange(self.n_features_in_))

    def draw(self, n: int, constraints: Optional[ConstraintSet] = None) -> np.ndarray:
        if n <= 0:
            return np.empty((0, self.n_features_in_), dtype=float)
        constraints = constraints or ConstraintSet()
        accepted, remaining = [], int(n)
        for batch_min, factor, rounds in ((64, 6, 80), (128, 12, 160)):     # o mesmo esquema de lotes do Original
            for _ in range(rounds):
                if remaining <= 0:
                    break
                size = max(batch_min, remaining * factor)
                keep = self._draw_accepted(size, constraints)
                self.n_drawn_ = getattr(self, "n_drawn_", 0) + size
                self.n_rejected_ = getattr(self, "n_rejected_", 0) + (size - len(keep))
                if len(keep):
                    take = keep[:remaining]
                    accepted.append(take)
                    remaining -= len(take)
        if remaining > 0:                                            # região rara para a variedade: recurso ao DrawInstance marginal do Original
            accepted.append(self.marginal_.draw(remaining, constraints))
            self.n_marginal_fallback_ = getattr(self, "n_marginal_fallback_", 0) + remaining
        return np.vstack(accepted)[:n]

    def differs_from(self, reference, X_local, alpha: float = 0.10) -> bool:
        return self.marginal_.differs_from(reference, X_local, alpha=alpha)
