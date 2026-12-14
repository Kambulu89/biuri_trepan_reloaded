"""Aceleração exata (otimização 3): a cache de máscaras/votos do m-of-n não muda árvores, regras, previsões nem consultas ao oráculo."""
import numpy as np
import pytest

from core.trepan_original import MofNTest, TrepanOriginalClassifier


class _NoCache(TrepanOriginalClassifier):
    """Referência: a versão anterior avaliava sempre ``test.evaluate(X)``."""

    def _mofn_mask(self, test, X):
        return test.evaluate(X)


class _Oracle:
    def __init__(self, w):
        self.w = w; self.classes_ = np.array([0, 1, 2]); self.calls = 0

    def predict(self, X):
        self.calls += 1
        z = np.asarray(X) @ self.w
        return np.digitize(z, [-0.5, 0.5])


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_trees_identical_with_and_without_cache(seed):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.normal(size=300), rng.integers(0, 4, 300), rng.normal(size=300), rng.integers(0, 2, 300), rng.normal(size=300)])
    w = rng.normal(size=5)
    kw = dict(max_nodes=15, max_n=3, beam_width=2, random_state=seed, min_sample=150)
    oa, ob = _Oracle(w), _Oracle(w)
    a = TrepanOriginalClassifier(**kw).fit(X, oracle=oa)
    b = _NoCache(**kw).fit(X, oracle=ob)
    assert a.export_rules() == b.export_rules()
    Xt = rng.normal(size=(200, 5))
    assert np.array_equal(a.predict(Xt), b.predict(Xt))
    assert oa.calls == ob.calls and a.membership_queries_ == b.membership_queries_
    assert "_mofn_cache_" not in a.__dict__                      # nenhum estado da procura fica no objeto


def test_votes_match_column_stack_definition():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(120, 4))
    from core.trepan_original import Literal
    lits = tuple(Literal(j, float(rng.normal()), bool(j % 2)) for j in range(4))
    clf = TrepanOriginalClassifier()
    clf._mofn_cache_ = {"X": X, "masks": {}, "votes": {}, "literals": {}}
    for m in range(1, 5):
        for k in range(1, 5):
            t = MofNTest(m, lits[:k])
            if m <= k:
                assert np.array_equal(clf._mofn_mask(t, X), t.evaluate(X))
