"""Fase 3e: métrica SC, alinhamento z, ONTOLOGY_NOT_ALIGNED."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core.semantic_coherence import (                                                       # noqa: E402
    STATUS_ALIGNED, STATUS_NOT_ALIGNED, alignment, assess, coherence_vector, group_cohesion, spearman_matrix, split_coherence, tree_coherence,
)
from core.trepan_original import Literal, MofNTest                                          # noqa: E402


def _data(n=400, seed=0):
    r = np.random.RandomState(seed)
    z, w = r.randn(n), r.randn(n)
    X = np.column_stack([z + 0.4 * r.randn(n), z + 0.4 * r.randn(n), z + 0.4 * r.randn(n), w + 0.4 * r.randn(n), w + 0.4 * r.randn(n), r.randn(n)])
    return X


GROUPS = ["A", "A", "A", "B", "B", None]


def test_spearman_matches_scipy_and_handles_constants():
    from scipy.stats import spearmanr
    X = _data()
    assert np.allclose(spearman_matrix(X), spearmanr(X).statistic, atol=1e-10)
    Xc = X.copy(); Xc[:, 2] = 1.0
    R = spearman_matrix(Xc)
    assert np.all(R[2, :2] == 0) and R[2, 2] == 1.0 and np.isfinite(R).all()


def test_group_cohesion_definition():
    X = _data()
    rho = spearman_matrix(X)
    coh = group_cohesion(GROUPS, rho)
    assert coh["A"] == pytest.approx(np.mean([abs(rho[0, 1]), abs(rho[0, 2]), abs(rho[1, 2])]))
    assert coh["B"] == pytest.approx(abs(rho[3, 4]))
    assert group_cohesion(["A", None, None, None, None, None], rho) == {"A": 0.0}                # |g| < 2 ⇒ 0


def test_alignment_correct_vs_permuted_and_status():
    X = _data()
    rho = spearman_matrix(X)
    good = alignment(GROUPS, rho, seed=1)
    assert good["z"] >= 2 and good["status"] == STATUS_ALIGNED and good["n_permutations"] == 200
    bad_groups = ["A", "B", "A", "B", "A", None]                                                # mistura features de latentes diferentes
    bad = alignment(bad_groups, rho, seed=1)
    assert bad["z"] < 2 and bad["status"] == STATUS_NOT_ALIGNED
    assert alignment(GROUPS, rho, seed=1) == alignment(GROUPS, rho, seed=1)                      # determinístico
    degenerate = alignment(["A", None, None, None, None, None], rho)
    assert degenerate["status"] == STATUS_NOT_ALIGNED and degenerate["degenerate"] is True


def test_split_coherence_polarity_and_groups():
    X = _data()
    rho = spearman_matrix(X)
    coh = group_cohesion(GROUPS, rho)
    assert rho[0, 1] > 0.5
    same_dir = MofNTest(1, (Literal(0, 0.0, True), Literal(1, 0.0, True)))                      # x0>t e x1>t com correlação positiva ⇒ polaridade consistente
    opposite = MofNTest(1, (Literal(0, 0.0, True), Literal(1, 0.0, False)))                     # sentidos opostos com correlação positiva ⇒ inconsistente ⇒ max(0, −|ρ|)=0
    cross = MofNTest(1, (Literal(0, 0.0, True), Literal(3, 0.0, True)))                         # grupos diferentes ⇒ 0
    ungrouped = MofNTest(1, (Literal(5, 0.0, True),))
    single = MofNTest(1, (Literal(3, 0.0, True),))
    assert split_coherence(same_dir, GROUPS, rho, coh) == pytest.approx(abs(rho[0, 1]))
    assert split_coherence(opposite, GROUPS, rho, coh) == 0.0
    assert split_coherence(cross, GROUPS, rho, coh) == 0.0
    assert split_coherence(ungrouped, GROUPS, rho, coh) == 0.0
    assert split_coherence(single, GROUPS, rho, coh) == pytest.approx(coh["B"])
    neg = MofNTest(1, (Literal(0, 0.0, True), Literal(1, 0.0, False)))
    Xneg = X.copy(); Xneg[:, 1] = -Xneg[:, 1]                                                    # correlação negativa: sentidos opostos tornam-se consistentes
    rn = spearman_matrix(Xneg)
    assert split_coherence(neg, GROUPS, rn, group_cohesion(GROUPS, rn)) == pytest.approx(abs(rn[0, 1]))


class _Node:
    def __init__(self, test=None, t=None, f=None):
        self.test, self.true_child, self.false_child = test, t, f


class _Tree:
    def __init__(self, root):
        self.root_ = root


def test_tree_coherence_mean_over_internal_nodes_and_zero_without_splits():
    X = _data()
    rho = spearman_matrix(X)
    coh = group_cohesion(GROUPS, rho)
    leaf = _Node()
    t1 = MofNTest(1, (Literal(0, 0.0, True), Literal(1, 0.0, True)))
    t2 = MofNTest(1, (Literal(5, 0.0, True),))
    tree = _Tree(_Node(t1, _Node(t2, leaf, leaf), leaf))
    assert tree_coherence(tree, GROUPS, rho) == pytest.approx((abs(rho[0, 1]) + 0.0) / 2)
    assert tree_coherence(_Tree(leaf), GROUPS, rho) == 0.0


def test_assess_disables_objective_when_not_aligned_and_coherence_vector_zeroes():
    X = _data()
    leaf = _Node()
    tree = _Tree(_Node(MofNTest(1, (Literal(0, 0.0, True), Literal(1, 0.0, True))), leaf, leaf))
    ok = assess(tree, GROUPS, X, seed=1)
    assert ok["enabled"] is True and ok["SC"] > 0.5
    bad = assess(tree, ["A", "B", "A", "B", "A", None], X, seed=1)
    assert bad["enabled"] is False and bad["status"] == STATUS_NOT_ALIGNED
    vec, rep = coherence_vector([tree, tree], ["A", "B", "A", "B", "A", None], X, seed=1)
    assert vec == [0.0, 0.0] and rep["enabled"] is False
    vec2, rep2 = coherence_vector([tree, tree], GROUPS, X, seed=1)
    assert vec2[0] == vec2[1] > 0.5 and rep2["enabled"] is True


def test_sc_is_label_free_and_uses_only_given_rows():
    """SC e z dependem só de X de desenvolvimento: trocar rótulos/teste não os altera (a interface nem os recebe)."""
    import inspect
    from core import semantic_coherence as sc
    for fn in (sc.assess, sc.alignment, sc.tree_coherence, sc.coherence_vector):
        assert not [p for p in inspect.signature(fn).parameters if p in ("y", "y_dev", "labels", "X_test", "test")]
