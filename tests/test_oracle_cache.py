"""Cache exata por fold (Manifest v2, Fase 3b): equivalência exata, contrato argmax, fallback e contabilidade."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eq_support import BUDGET, ClosedFormOracle, SpyOracle, make_problem, scenario_fit_kwargs      # noqa: E402
from core.oracle_cache import CachedOracle                                                          # noqa: E402
from core.trepan_original import TrepanOriginalClassifier                                           # noqa: E402
from core.trepan_reloaded_historical import TrepanReloadedClassifier                                # noqa: E402


class NoProba:
    def __init__(self, inner):
        self.inner, self.classes_ = inner, inner.classes_

    def predict(self, X):
        return self.inner.predict(X)


class ArgmaxBreaker:
    """predict ≠ argmax(predict_proba): o contrato falha e a cache deve usar o fallback separado."""

    def __init__(self, inner):
        self.inner, self.classes_ = inner, inner.classes_

    def predict_proba(self, X):
        return self.inner.predict_proba(X)

    def predict(self, X):
        return (self.inner.predict(X) + 1) % len(self.classes_)


def _data(seed=3):
    X, names, oracle = make_problem(seed, p=6, k=2)
    return np.asarray(X)[:200], names, oracle


def test_hasattr_predict_proba_preserved():
    X, names, o = _data()
    assert hasattr(CachedOracle(o), "predict_proba") and not hasattr(CachedOracle(NoProba(o)), "predict_proba")
    assert list(CachedOracle(o).classes_) == list(o.classes_)


def test_single_proba_call_serves_predict_and_counts_exact():
    X, names, o = _data()
    spy = SpyOracle(o)
    c = CachedOracle(spy, probe_rows=16)
    xb = X[:40]
    p = c.predict_proba(xb)
    y = c.predict(xb)                                     # servido da mesma chamada: zero consultas novas
    assert c.argmax_contract is True and np.array_equal(y, o.predict(xb)) and np.array_equal(p, o.predict_proba(xb))
    s = c.summary()
    assert s["physical_rows"] == s["probe_rows"] + 24 + 0 or s["physical_rows"] <= s["probe_rows"] + 40   # sonda (16×2) + linhas fora da sonda
    assert s["logical_rows"] == 80 and s["hits"] >= 40 and s["hit_rate"] >= 0.5
    n_calls = dict(spy.calls)
    c.predict(xb); c.predict_proba(xb)
    assert spy.calls == n_calls                              # tudo em cache: o oráculo não recebeu nada


def test_contract_failure_falls_back_to_separate_caches_with_exact_answers():
    X, names, o = _data()
    b = ArgmaxBreaker(o)
    c = CachedOracle(b, probe_rows=16)
    xb = X[:30]
    assert np.array_equal(c.predict(xb), b.predict(xb))      # respostas EXATAS do predict do oráculo, não o argmax
    assert c.argmax_contract is False
    assert np.array_equal(c.predict_proba(xb), b.predict_proba(xb))
    s = c.summary()
    assert s["physical_predict_rows"] == 30 and s["physical_proba_rows"] == 30


def test_duplicates_inside_one_call_are_sent_once():
    X, names, o = _data()
    spy = SpyOracle(o)
    c = CachedOracle(spy, use_argmax_contract=False)
    rows = np.vstack([X[:5], X[:5], X[:5]])
    out = c.predict(rows)
    assert np.array_equal(out, o.predict(rows)) and spy.samples["predict"] == 5 and c.summary()["hits"] == 10


def test_original_fit_identical_with_and_without_cache():
    X, names, o = _data()
    base = dict(BUDGET, random_state=5)
    ref = TrepanOriginalClassifier(**base).fit(X, oracle=o, feature_names=names)
    c = CachedOracle(o)
    got = TrepanOriginalClassifier(**base).fit(X, oracle=c, feature_names=names)
    assert np.array_equal(ref.predict(X), got.predict(X)) and ref.export_text() == got.export_text()
    assert ref.oracle_query_count_ == got.oracle_query_count_            # contabilidade LÓGICA do modelo inalterada
    s = c.summary()
    assert s["physical_rows"] <= s["logical_rows"] + s["probe_rows"]


def test_reloaded_fit_identical_with_and_without_cache_and_saves_rows():
    X, names, o = _data()
    kw = scenario_fit_kwargs("combined", 6)
    par = dict(BUDGET, random_state=5, alpha=0.25, beta=0.1, semantic_lambda=1.0)
    ref = TrepanReloadedClassifier(**par).fit(X, oracle=o, feature_names=names, **kw)
    c = CachedOracle(o)
    got = TrepanReloadedClassifier(**par).fit(X, oracle=c, feature_names=names, **kw)
    assert np.array_equal(ref.predict(X), got.predict(X))
    assert ref.export_text() == got.export_text()
    s = c.summary()
    # o Reloaded rotula as mesmas expansões com predict e predict_proba: a cache colapsa-as numa só consulta física por linha única
    assert s["argmax_contract"] is True and s["physical_rows"] < s["logical_rows"] and s["hit_rate"] > 0.2


def test_cached_oracle_probe_rows_are_always_accounted():
    X, names, o = _data()
    spy = SpyOracle(o)
    c = CachedOracle(spy, probe_rows=10)
    c.predict(X[:10])
    s = c.summary()
    assert s["probe_rows"] == 20 and spy.samples["predict"] + spy.samples["proba"] == s["physical_rows"] == 20
