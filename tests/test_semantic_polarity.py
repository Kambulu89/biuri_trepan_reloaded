"""Fase 3e: verificação de polaridade antes de agregar irmãos (§8)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.semantic_polarity import PolarityConfig, aggregate_siblings, information_gain, polarity_check      # noqa: E402


def _siblings(n, seed, signs=(1, 1), strength=(1.0, 1.0), noise=1.0):
    r = np.random.RandomState(seed)
    x = r.randn(n, len(signs))
    score = sum(s * k * x[:, i] for i, (s, k) in enumerate(zip(signs, strength)))
    y = (score + noise * r.randn(n) > 0).astype(int)
    return x, y


def test_opposite_effects_never_merge_property():
    """Irmãos de efeitos opostos (mesma força) NUNCA se fundem — 60 casos aleatórios (sementes, n, força, ruído)."""
    rng = np.random.RandomState(0)
    for s in range(60):
        n = int(rng.randint(150, 800)); k = float(rng.uniform(0.5, 2.0)); noise = float(rng.uniform(0.3, 1.5))
        X, y = _siblings(n, s, signs=(1, -1), strength=(k, k), noise=noise)
        col, d = aggregate_siblings(X, y, [0, 1], PolarityConfig(seed=s))
        assert col is None and d.accepted is False, (s, d.dominant_share, d.reasons)
        assert d.dominant_share < 0.80


def test_aligned_siblings_merge_with_stable_sign_and_no_information_loss():
    X, y = _siblings(600, 1, signs=(1, 1), strength=(1.0, 1.0), noise=0.7)
    col, d = aggregate_siblings(X, y, [0, 1])
    assert d.accepted and col is not None and col.shape == (600,)
    assert d.dominant_share >= 0.8 and min(d.sign_stability) >= 0.9 and d.ig_aggregate >= d.ig_best_single - 0.01
    assert np.allclose(col, ((X - X.mean(0)) / X.std(0)).sum(axis=1))                       # soma padronizada, sem inverter sinais


def test_weak_sibling_is_rejected_by_eps():
    r = np.random.RandomState(2)
    x1 = r.randn(500); x2 = r.randn(500)                                                       # x2 sem efeito
    y = (x1 + 0.5 * r.randn(500) > 0).astype(int)
    d = polarity_check(np.column_stack([x1, x2]), y, [0, 1], PolarityConfig(eps=0.1, tau=10.0, stability_min=0.5001))
    assert not d.accepted and d.min_abs_effect < 0.1 and any("eps" in s for s in d.reasons)


def test_unstable_sign_rejected_by_bootstrap():
    """Irmão sem efeito real (só ruído) com o IG desligado (tau alto): a instabilidade do sinal em bootstrap barra a agregação na grande maioria dos casos."""
    rejected_by_stability = 0
    for s in range(40):
        r = np.random.RandomState(100 + s)
        n = 80
        x1 = r.randn(n); x2 = r.randn(n)
        y = (x1 + 0.6 * r.randn(n) > 0).astype(int)
        d = polarity_check(np.column_stack([x1, x2]), y, [0, 1], PolarityConfig(eps=0.0, share_min=0.5001, tau=10.0))
        rejected_by_stability += int((not d.accepted) and min(d.sign_stability) < 0.9 and any("instável" in z for z in d.reasons))
    assert rejected_by_stability >= 30


def test_information_gate_blocks_dilution():
    r = np.random.RandomState(4)
    n = 800
    x1 = r.randn(n); x2 = r.randn(n)
    y = (x1 + 0.1 * r.randn(n) > 0).astype(int)                                               # x1 quase determina y; x2 é ruído
    d = polarity_check(np.column_stack([x1, x2]), y, [0, 1], PolarityConfig(eps=0.0, share_min=0.5001, stability_min=0.5001))
    assert not d.accepted and d.ig_aggregate < d.ig_best_single - 0.01
    assert any("IG(agregado)" in s for s in d.reasons)


def test_multiclass_target_class_and_insufficient_info():
    r = np.random.RandomState(5)
    n = 600
    x1 = r.randn(n); x2 = r.randn(n)
    y = np.where(x1 + x2 > 1, 2, np.where(x1 + x2 < -1, 0, 1))
    d = polarity_check(np.column_stack([x1, x2]), y, [0, 1])
    assert d.target_class in (0, 1, 2) and d.accepted
    assert not polarity_check(np.ones((5, 2)), np.array([0, 1, 0, 1, 0]), [0, 1]).accepted
    assert not polarity_check(np.random.randn(100, 2), np.zeros(100), [0, 1]).accepted


def test_determinism_and_config_validation():
    X, y = _siblings(300, 6, signs=(1, 1))
    a, b = polarity_check(X, y, [0, 1]), polarity_check(X, y, [0, 1])
    assert a.to_dict() == b.to_dict()
    with pytest.raises(ValueError):
        PolarityConfig(share_min=0.4).validate()
    assert information_gain(np.arange(10.0), (np.arange(10) > 4).astype(int)) == pytest.approx(1.0)
