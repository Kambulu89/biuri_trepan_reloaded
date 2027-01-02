"""Geradores sintéticos do DEV da frente 1. Cada um devolve ``(X, impossible)``: ``impossible(Z)`` marca as linhas que o gerador nunca produz.

As dependências não têm a forma de uma mistura de classes latentes, exceto em ``latent_binary`` (o caso favorável, identificado no relatório).
"""
from __future__ import annotations

import numpy as np


def _none(Z):
    return np.zeros(len(Z), dtype=bool)


def _onehot(code, k):
    return np.eye(k)[code]


def chain_binary(rng, n, d=16):
    """Cadeia de Markov 0/1: cada variável copia a anterior com probabilidade 0,85. A dependência espalha-se por todas."""
    X = np.empty((n, d))
    X[:, 0] = rng.random(n) < 0.4
    for j in range(1, d):
        X[:, j] = np.where(rng.random(n) < 0.85, X[:, j - 1], 1 - X[:, j - 1])
    return X, _none


def implied_binary(rng, n, d=12):
    """Pares (a, b) em que b = 1 obriga a = 1, com uma variável comum que os liga."""
    common = rng.random(n) < 0.5
    a = rng.random((n, d // 2)) < np.where(common, 0.8, 0.25)[:, None]
    b = a & (rng.random((n, d // 2)) < 0.5)
    X = np.empty((n, d))
    X[:, 0::2], X[:, 1::2] = a, b
    return X, lambda Z: ((Z[:, 1::2] > 0.5) & (Z[:, 0::2] < 0.5)).any(axis=1)


def latent_binary(rng, n, d=16):
    """Três classes latentes: o modelo da frente 1 está bem especificado (caso favorável)."""
    theta = rng.uniform(0.05, 0.95, size=(3, d))
    return (rng.random((n, d)) < theta[rng.integers(0, 3, n)]).astype(float), _none


def onehot_blocks_data(rng, n, sizes=(3, 4, 5)):
    """Três categóricas em one-hot; cada uma depende da anterior."""
    code, parts = rng.integers(0, sizes[0], n), []
    parts.append(_onehot(code, sizes[0]))
    for k in sizes[1:]:
        code = np.where(rng.random(n) < 0.7, code % k, rng.integers(0, k, n))
        parts.append(_onehot(code, k))
    edges = np.cumsum((0,) + tuple(sizes))
    return np.hstack(parts), lambda Z: np.any([np.abs(Z[:, a:b].sum(axis=1) - 1) > 1e-9 for a, b in zip(edges[:-1], edges[1:])], axis=0)


def mixed(rng, n):
    """Quatro contínuas correlacionadas, uma categórica one-hot (3) e três binárias; as discretas dependem das contínuas."""
    A = np.array([[1, 0, 0, 0], [0.7, 0.7, 0, 0], [0, 0.4, 0.9, 0], [-0.5, 0, 0.3, 0.8]])
    C = rng.standard_normal((n, 4)) @ A.T
    code = np.digitize(C[:, 0] + 0.5 * rng.standard_normal(n), (-0.5, 0.6))
    b = rng.random((n, 3)) < 1 / (1 + np.exp(-2 * C[:, 1:4]))
    return np.hstack([C, _onehot(code, 3), b]), lambda Z: np.abs(Z[:, 4:7].sum(axis=1) - 1) > 1e-9


def ordinal(rng, n, d=8):
    """Ordinais de 5 níveis com dependência monótona: o caso em que tratar os níveis como números é razoável."""
    Z = 0.7 * rng.standard_normal((n, 1)) + 0.7 * rng.standard_normal((n, d))
    return np.digitize(Z, (-1.0, -0.3, 0.3, 1.0)).astype(float), _none


def onehot_many(rng, n, k=8):
    """Uma categórica de 8 níveis muito desiguais (a mais rara com cerca de 2 %) e outra de 3 que depende dela."""
    p = 0.65 ** np.arange(k)
    code = rng.choice(k, size=n, p=p / p.sum())
    other = np.where(rng.random(n) < 0.75, code % 3, rng.integers(0, 3, n))
    return np.hstack([_onehot(code, k), _onehot(other, 3)]), lambda Z: (np.abs(Z[:, :k].sum(axis=1) - 1) > 1e-9) | (np.abs(Z[:, k:].sum(axis=1) - 1) > 1e-9)


def onehot_independent(rng, n, sizes=(4, 4, 4)):
    """Três categóricas uniformes e independentes: não há dependência que o amostrador possa aproveitar."""
    edges = np.cumsum((0,) + tuple(sizes))
    return np.hstack([_onehot(rng.integers(0, k, n), k) for k in sizes]), \
        lambda Z: np.any([np.abs(Z[:, a:b].sum(axis=1) - 1) > 1e-9 for a, b in zip(edges[:-1], edges[1:])], axis=0)


def onehot_continuous(rng, n):
    """Uma categórica de 5 níveis que desloca três contínuas, e duas binárias soltas."""
    code = rng.choice(5, size=n, p=(0.35, 0.25, 0.2, 0.12, 0.08))
    shift = np.array([[0, 0, 0], [2, 0, -1], [0, 2, 1], [-2, 1, 0], [1, -2, 2]], dtype=float)
    C = shift[code] + rng.standard_normal((n, 3))
    return np.hstack([C, _onehot(code, 5), rng.random((n, 2)) < 0.4]), lambda Z: np.abs(Z[:, 3:8].sum(axis=1) - 1) > 1e-9


# frente 1b: geradores com blocos one-hot. Os três primeiros são novos (não entraram na exploração).
BLOCK_SCENARIOS = {"onehot_many": onehot_many, "onehot_independent": onehot_independent, "onehot_continuous": onehot_continuous,
                   "onehot": onehot_blocks_data, "mixed": mixed}

SCENARIOS = {"chain_binary": chain_binary, "implied_binary": implied_binary, "latent_binary": latent_binary,
             "onehot": onehot_blocks_data, "mixed": mixed, "ordinal": ordinal}


# ---------------------------------------------------------------- frente 2: problemas multiclasse, (X, y)
def multiclass_regions(rng, n, k=5, d=6):
    """K classes por protótipos (dois por classe) em d dimensões: muitas fronteiras locais."""
    centers = np.random.default_rng(1000 * k + d).normal(0, 1.6, size=(2 * k, d))
    X = rng.standard_normal((n, d)) * 1.2
    return X, ((X[:, None, :] - centers[None]) ** 2).sum(axis=2).argmin(axis=1) % k


def multiclass_rare(rng, n, k=5, d=6):
    """Classes por faixas de um índice não linear, com pesos muito desiguais (a mais rara com 4 %)."""
    X = rng.standard_normal((n, d))
    index = X[:, 0] + 0.8 * X[:, 1] * X[:, 2] - 0.5 * X[:, 3]
    share = np.array([0.45, 0.25, 0.16, 0.10, 0.04])[:k]
    return X, np.digitize(index, np.quantile(index, np.cumsum(share / share.sum())[:-1]))


def multiclass_null(rng, n, k=5, d=6):
    """Rótulos independentes de X: nada há para aprender."""
    return rng.standard_normal((n, d)), rng.integers(0, k, n)


def _labels(rng, X, k, blocks):
    """K classes equilibradas por quantis de um índice com efeitos por coluna, uma interação e ruído; ``blocks`` pares de colunas que interagem."""
    Z = X - X.mean(axis=0)
    index = Z @ np.linspace(1.5, -1.0, X.shape[1]) + sum(3.0 * Z[:, a] * Z[:, b] for a, b in blocks)
    index = index / index.std() + 0.25 * rng.standard_normal(len(X))
    return np.digitize(index, np.quantile(index, np.arange(1, k) / k))


def _with_labels(make, k, pairs):
    def generate(rng, n):
        X = make(rng, n)[0].astype(float)
        return X, _labels(rng, X, k, pairs)
    return generate


# nome → gerador (rng, n) → (X, y) da campanha DEV das frentes 1 e 2
DEV_PROBLEMS = {
    "binary_chain": _with_labels(chain_binary, 2, ((0, 8), (3, 12))),
    "onehot": _with_labels(onehot_blocks_data, 3, ((0, 4), (3, 8))),
    "onehot_many": _with_labels(onehot_many, 2, ((0, 9), (2, 8))),
    "mixed": _with_labels(mixed, 3, ((0, 1), (4, 8))),
    "regions_k3": lambda rng, n: multiclass_regions(rng, n, 3),
    "regions_k5": lambda rng, n: multiclass_regions(rng, n, 5),
    "regions_k7": lambda rng, n: multiclass_regions(rng, n, 7),
    "rare_k5": multiclass_rare,
    "null_k5": multiclass_null,
}
