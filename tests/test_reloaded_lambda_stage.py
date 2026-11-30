"""Contratos do estágio Λ único (Manifest v2, Fase 3b)."""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eq_support import BUDGET, make_problem, scenario_fit_kwargs                                   # noqa: E402
from core.reloaded_lambda_stage import LambdaStageConfig, plan_k, run_lambda_stage, stratified_folds  # noqa: E402
from core.reloaded_selector import STATUS_INSUFFICIENT, SelectorConfig                              # noqa: E402

SC = SelectorConfig(lambdas=(0.5, 1.0), calibrations=(None,), n_bootstrap=200, random_state=3)


def _data(seed=3, n=210):
    X, names, oracle = make_problem(seed, p=6, k=2)
    X = np.asarray(X)[:n]
    rng = np.random.default_rng(seed)
    yo = np.asarray(oracle.predict(X))
    y = np.where(rng.random(len(yo)) < 0.80, yo, 1 - yo)
    return X, y, names


def _factory(Xf, yf):
    return LogisticRegression(max_iter=500).fit(Xf, yf)


def _run(**over):
    X, y, names = _data()
    kw = dict(feature_names=names, base_params=dict(BUDGET, random_state=3), reloaded_params=dict(alpha=0.25, beta=0.1),
              reloaded_fit_kwargs=scenario_fit_kwargs("combined", 6), oracle_factory=_factory, config=LambdaStageConfig(selector=SC))
    kw.update(over)
    return run_lambda_stage(X, y, _factory(X, y), **kw), (X, y)


def test_no_c45_in_interface():
    for fn in (run_lambda_stage,):
        assert not [p for p in inspect.signature(fn).parameters if "c45" in p.lower()]
    assert not [f for f in LambdaStageConfig.__dataclass_fields__ if "c45" in f.lower()]


def test_stratified_folds_partition_and_balance():
    y = np.array([0] * 100 + [1] * 50)
    fs = stratified_folds(y, 3, 7)
    allidx = np.concatenate(fs)
    assert sorted(allidx.tolist()) == list(range(150)) and len(set(allidx.tolist())) == 150
    for f in fs:
        assert abs(np.mean(y[f] == 1) - 1 / 3) < 0.05
    assert all(np.array_equal(a, b) for a, b in zip(fs, stratified_folds(y, 3, 7)))


def test_plan_k_is_deterministic_and_monotone():
    kw = dict(n_candidates=6, r_assumed=4.5)
    assert plan_k(3, q_fold_physical=10_000, b_max_rows=2_000_000, **kw) == (3, "k_requested")      # 3·10k·28 = 840k
    k, why = plan_k(3, q_fold_physical=30_000, b_max_rows=2_000_000, **kw)                           # 3·30k·28 = 2,52M > 2M ⇒ 2 (1,68M)
    assert k == 2 and why == "k_reduced_3_to_2"
    k, why = plan_k(3, q_fold_physical=60_000, b_max_rows=2_000_000, **kw)                           # 2·60k·28 = 3,36M ⇒ 1
    assert k == 1 and why == "k_reduced_3_to_1"
    assert plan_k(3, q_fold_physical=10**9, b_max_rows=2_000_000, **kw)[0] == 1                       # nunca abaixo de 1
    assert plan_k(3, q_fold_physical=10_000, b_max_rows=2_000_000, **kw) == plan_k(3, q_fold_physical=10_000, b_max_rows=2_000_000, **kw)


def test_end_to_end_accounting_consistent():
    res, (X, y) = _run()
    a = res.accounting
    assert a["k_used"] == 3 and a["n_candidates"] == 2 and a["n_fits"] == 9 and a["pooled_selection_rows"] == len(y)    # cada linha prevista uma vez
    assert a["oracle_nested"] is True and res.selection.oracle_nested is True
    assert a["physical_rows"] == res.selection.selection_oracle_queries > 0 and a["physical_rows"] <= a["logical_rows"] + a["probe_rows"]
    assert a["within_b_max"] is True and a["cache_hit_rate"] is not None and a["target_28_qO"] > 0
    assert res.status in ("SELECTED_SEMANTIC", "MIRRORED_ORIGINAL", STATUS_INSUFFICIENT)
    assert res.chosen_params["semantic_lambda"] in (0.0, 0.5, 1.0)
    json.dumps(res.to_dict(), default=str)


def test_cache_does_not_change_the_decision_and_saves_rows():
    on, _ = _run()
    off, _ = _run(config=LambdaStageConfig(selector=SC, use_cache=False))
    assert on.status == off.status and on.chosen_params == off.chosen_params
    assert [(r.name, r.accuracy, r.fidelity, r.margin) for r in on.selection.rows] == [(r.name, r.accuracy, r.fidelity, r.margin) for r in off.selection.rows]
    assert on.accounting["physical_rows"] < off.accounting["physical_rows"] and on.accounting["cache_hit_rate"] > 0.0


def test_determinism():
    a, _ = _run()
    b, _ = _run()
    assert json.dumps(a.to_dict(), sort_keys=True, default=str) == json.dumps(b.to_dict(), sort_keys=True, default=str)


def test_contamination_refused_without_nested_oracle():
    X, y, names = _data()
    from eq_support import make_problem as mp
    _, _, orc = mp(3, p=6, k=2)
    y_self = np.asarray(orc.predict(X))                   # rótulos = oráculo: acordo 100 % ⇒ seleção não independente
    res = run_lambda_stage(X, y_self, orc, feature_names=names, base_params=dict(BUDGET, random_state=3), reloaded_params=dict(alpha=0.25, beta=0.1),
                           reloaded_fit_kwargs=scenario_fit_kwargs("combined", 6), oracle_factory=None, config=LambdaStageConfig(selector=SC))
    assert res.status == STATUS_INSUFFICIENT and res.chosen_params["semantic_lambda"] == 0.0 and res.selection.oracle_nested is False


def test_budget_guard_reduces_k_and_flags_exhaustion():
    res, _ = _run(config=LambdaStageConfig(selector=SC, b_max_rows=1500, r_assumed=0.001))
    a = res.accounting
    assert a["k_used"] < 3 and (a["k_reason"].startswith("k_reduced") or a["budget_exhausted"])
    assert a["pooled_selection_rows"] < 210                                        # só dobras COMPLETAS entram na decisão
    tiny, _ = _run(config=LambdaStageConfig(selector=SC, b_max_rows=1))
    assert tiny.accounting["k_used"] == 1 and tiny.accounting["within_b_max"] is False and tiny.status in ("SELECTED_SEMANTIC", "MIRRORED_ORIGINAL", STATUS_INSUFFICIENT)


def test_nested_oracle_factory_trains_only_on_the_fit_partition_and_refuses_non_refittable():
    from core.trepan_reloaded_extractor import _AlignedOracleView, nested_oracle_factory
    X, y, names = _data()
    final = LogisticRegression(max_iter=500).fit(X, y)
    view = _AlignedOracleView(None, final, names)
    fac = nested_oracle_factory(view)
    assert fac is not None
    Xf, yf = X[:120], y[:120]
    nested = fac(Xf, yf)
    ref = LogisticRegression(max_iter=500).fit(Xf, yf)
    assert isinstance(nested, _AlignedOracleView) and np.array_equal(nested.predict(X), ref.predict(X))           # treinado SÓ em (Xf, yf)
    assert not np.array_equal(nested.predict_proba(X), final.predict_proba(X))                                       # ≠ oráculo final (viu mais linhas)
    assert nested_oracle_factory(_AlignedOracleView(None, object(), names)) is None                                 # não clonável ⇒ sem fábrica
    assert nested_oracle_factory(final) is None                                                                      # só adaptadores conhecidos
