"""Aceleração exata (otimização 2): amostragem de colunas discretas igual a Generator.choice(p=...), incluindo o estado do gerador."""
import pickle

import numpy as np

from core.trepan_original import FeatureDistributionModel


def _reference_columns(model, j, n, seed_state):
    rng = np.random.default_rng(); rng.bit_generator.state = seed_state
    spec = model.features_[j]
    return rng.choice(spec.values, size=n, replace=True, p=spec.probabilities), rng.bit_generator.state


def test_discrete_columns_match_generator_choice_and_rng_state():
    meta = np.random.default_rng(7)
    X = np.column_stack([meta.integers(0, k, 600) for k in (2, 3, 5, 9, 15)] + [meta.normal(size=600)])
    model = FeatureDistributionModel(random_state=11).fit(X)
    discrete = [j for j, f in enumerate(model.features_) if f.discrete]
    assert len(discrete) == 5
    for _ in range(20):
        for j in discrete:
            n = int(meta.integers(1, 2000))
            state = model._rng.bit_generator.state
            expected, expected_state = _reference_columns(model, j, n, state)
            got = model._sample_column(j, n)
            assert np.array_equal(got, expected) and got.dtype == expected.dtype
            assert model._rng.bit_generator.state == expected_state


def test_cache_never_persisted():
    X = np.column_stack([np.arange(100) % 3, np.arange(100) % 2]).astype(float)
    model = FeatureDistributionModel(random_state=1).fit(X)
    model._sample_column(0, 10)
    assert "_discrete_cdf_cache" in model.__dict__
    assert "_discrete_cdf_cache" not in pickle.loads(pickle.dumps(model)).__dict__


def test_fast_path_is_verified_in_this_environment_and_falls_back_otherwise(monkeypatch):
    import core.trepan_original as T
    monkeypatch.setattr(T, "_DISCRETE_FAST_PATH_OK", None)
    assert T._discrete_fast_path_verified() is True
    # Simula uma versão do NumPy cujo algoritmo interno difere: a verificação falha e a amostragem usa ``choice``.
    monkeypatch.setattr(T, "_DISCRETE_FAST_PATH_OK", None)
    monkeypatch.setattr(T, "_fast_discrete_draw", lambda rng, values, p, n: values[np.zeros(n, dtype=int)])
    assert T._discrete_fast_path_verified() is False
    X = np.column_stack([np.arange(300) % 4, np.arange(300) % 3]).astype(float)
    model = FeatureDistributionModel(random_state=5).fit(X)
    state = model._rng.bit_generator.state
    expected, expected_state = _reference_columns(model, 0, 50, state)
    assert np.array_equal(model._sample_column(0, 50), expected) and model._rng.bit_generator.state == expected_state
