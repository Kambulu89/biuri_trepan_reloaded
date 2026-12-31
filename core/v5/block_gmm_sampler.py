"""Frente 1b da v4.5 (NÃO ontológica): o GMM da v4 com blocos one-hot válidos (docs/v5/FRENTE1B_GMM_BLOCOS.md).

Só muda a passagem de números reais a 0/1: em cada bloco one-hot fica a 1 a coluna com o maior valor antes do arredondamento, entre as que
têm algum 1 nas linhas de ajuste. Ajuste, componentes, fluxo aleatório e restantes colunas são os da v4. O recurso marginal das regiões
raras é o da v4 e não conhece blocos; as linhas que ele gera estão contadas em ``n_marginal_fallback_``.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from core.v4.manifold_sampler import ManifoldDistributionModel


class BlockGMMModel(ManifoldDistributionModel):
    def __init__(self, blocks: Sequence[Tuple[int, ...]], random_state: int = 42, gmm_max_components: int = 5):
        super().__init__("gmm", random_state=random_state, gmm_max_components=gmm_max_components)
        self.blocks = tuple(np.asarray(b, dtype=int) for b in blocks)

    def _active(self, block: np.ndarray) -> np.ndarray:
        """Colunas do bloco com alguma linha ativa no nó; sem nenhuma (linhas vindas do sorteio marginal de recurso) o bloco fica a zeros."""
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
