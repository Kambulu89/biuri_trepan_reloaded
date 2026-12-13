"""Aceleração exata (otimização 4): p-valor do χ² 2×2 igual bit a bit ao de chi2_contingency(correction=False), incluindo erros."""
import itertools

import numpy as np
import pytest

import core.trepan_original as T

chi2_contingency = pytest.importorskip("scipy.stats").chi2_contingency


def _out(fn, t):
    try:
        return ("ok", float(fn(t)))
    except ValueError:
        return ("erro",)


def test_bit_identical_to_scipy_on_all_small_tables_and_random_large_ones():
    tables = [np.array([[a, b], [c, d]], float) for a, b, c, d in itertools.product(range(9), repeat=4)]
    rng = np.random.default_rng(1)
    tables += [rng.integers(0, 30000, 4).reshape(2, 2).astype(float) for _ in range(3000)]
    for t in tables:
        if np.any(t.sum(0) == 0) or np.any(t.sum(1) == 0):
            continue                                   # o TREPAN nunca chama o teste com margens nulas
        assert _out(T._chi2_2x2_pvalue, t) == _out(lambda x: chi2_contingency(x, correction=False)[1], t), t.tolist()


def test_guard_falls_back_to_scipy_when_behaviour_differs(monkeypatch):
    monkeypatch.setattr(T, "_CHI2_FAST_PATH_OK", None)
    assert T._chi2_fast_path_verified() is True
    monkeypatch.setattr(T, "_CHI2_FAST_PATH_OK", None)
    monkeypatch.setattr(T, "_chi2_2x2_pvalue", lambda t: 0.5)
    assert T._chi2_fast_path_verified() is False
