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


SCENARIOS = {"chain_binary": chain_binary, "implied_binary": implied_binary, "latent_binary": latent_binary,
             "onehot": onehot_blocks_data, "mixed": mixed, "ordinal": ordinal}
