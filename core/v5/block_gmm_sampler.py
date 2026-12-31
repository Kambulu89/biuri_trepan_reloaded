"""Frente 1b da v4.5 (NÃO ontológica): o GMM da v4 com blocos one-hot válidos (docs/v5/FRENTE1B_GMM_BLOCOS.md).

Só muda a passagem de números reais a 0/1: em cada bloco one-hot fica a 1 a coluna com o maior valor antes do arredondamento, entre as que
têm algum 1 nas linhas de ajuste. Ajuste, componentes, fluxo aleatório e restantes colunas são os da v4. Nas regiões
raras, o recurso marginal sorteia cada bloco inteiro; sem linhas válidas, o nó fica folha pela regra do Original.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from core.trepan_original import ConstraintSet
from core.v4.manifold_sampler import ManifoldDistributionModel


EMPTY_ROUNDS = 10                         # lotes seguidos, desde o início, sem uma única linha aceite → a região não tem massa neste modelo


def _reject(sample, model, n: int):
    """Lotes por rejeição com os tamanhos do Original; desiste cedo se os primeiros ``EMPTY_ROUNDS`` lotes não aceitarem nada."""
    accepted, remaining, done = [], int(n), 0
    for batch_min, factor, rounds in ((64, 6, 80), (128, 12, 160)):
        for _ in range(rounds):
            if remaining <= 0 or (done >= EMPTY_ROUNDS and not accepted):
                return accepted, remaining
            size = max(batch_min, remaining * factor)
            keep = sample(size)
            done += 1
            model.n_drawn_ = getattr(model, "n_drawn_", 0) + size
            model.n_rejected_ = getattr(model, "n_rejected_", 0) + (size - len(keep))
            if len(keep):
                accepted.append(keep[:remaining])
                remaining -= len(accepted[-1])
    return accepted, remaining


class BlockGMMModel(ManifoldDistributionModel):
    def __init__(self, blocks: Sequence[Tuple[int, ...]], random_state: int = 42, gmm_max_components: int = 5):
        super().__init__("gmm", random_state=random_state, gmm_max_components=gmm_max_components)
        self.blocks = tuple(np.asarray(b, dtype=int) for b in blocks)

    def fit(self, X):
        super().fit(X)
        self._rows = np.asarray(X, dtype=float)
        return self

    def _fallback(self, size: int, constraints: ConstraintSet) -> np.ndarray:
        """Marginais do Original, mas com cada bloco sorteado inteiro de uma linha observada: nunca junta nem apaga categorias."""
        Z = self.marginal_._draw_unconstrained(size)
        for block in self.blocks:
            Z[:, block] = self._rows[self._rng.integers(0, len(self._rows), size)][:, block]
        return Z[constraints.accepts(Z)]

    def draw(self, n: int, constraints: Optional[ConstraintSet] = None) -> np.ndarray:
        """Como na v4, mas uma região sem linhas válidas lança o ``RuntimeError`` do Original, que faz do nó uma folha."""
        if n <= 0:
            return np.empty((0, self.n_features_in_), dtype=float)
        constraints = constraints or ConstraintSet()
        accepted, remaining = _reject(lambda size: self._draw_accepted(size, constraints), self, n)
        if remaining > 0:
            extra, missing = _reject(lambda size: self._fallback(size, constraints), self, remaining)
            if missing > 0:
                raise RuntimeError("Não foi possível gerar membership queries com blocos válidos nesta região; pode ser vazia ou demasiado rara.")
            accepted += extra
            self.n_marginal_fallback_ = getattr(self, "n_marginal_fallback_", 0) + remaining
        return np.vstack(accepted)[:n]

    def _active(self, block: np.ndarray) -> np.ndarray:
        """Colunas do bloco com alguma linha ativa no nó; sem nenhuma, o bloco fica a zeros, como nas linhas do nó."""
        return np.asarray([self._observed[j] is None or self._observed[j].max() > 0 for j in block], dtype=bool)

    def _winner(self, comp: np.ndarray, E: np.ndarray, block: np.ndarray) -> np.ndarray:
        """Coluna ativa de cada linha: a de maior valor do GMM, nas unidades originais, antes de arredondar."""
        seen = block[self._active(block)]
        raw = np.empty((len(comp), len(seen)))
        for k in range(len(self._w)):
            rows = np.flatnonzero(comp == k)
            if len(rows):
                raw[rows] = self._means[k][seen] + np.einsum("ij,nj->ni", self._chols[k][seen], E[rows])
        return seen[(raw * self._sd[seen] + self._mu[seen]).argmax(axis=1)]

    def _gmm_columns(self, comp: np.ndarray, E: np.ndarray, cols: np.ndarray) -> np.ndarray:
        out = super()._gmm_columns(comp, E, cols)
        for block in self.blocks:
            at = np.flatnonzero(np.isin(cols, block))
            if len(at) and len(comp) and self._active(block).any():
                out[:, at] = np.asarray(cols)[at] == self._winner(comp, E, block)[:, None]
        return out


__all__ = ["BlockGMMModel"]
