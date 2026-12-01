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
              reloaded_fit_kwargs=scenario_fit_kwargs("combined", 6), oracle_factory=_factory, config=LambdaStageConfig(m_seeds=1, selector=SC))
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


def test_plan_k_is_deterministic_measured_and_monotone():
    assert plan_k(3, cost_first_fold_physical=500_000, b_max_rows=2_000_000) == (3, "k_requested")      # 3·500k = 1,5M ≤ 2M
    assert plan_k(3, cost_first_fold_physical=800_000, b_max_rows=2_000_000) == (2, "k_reduced_3_to_2")  # 3·800k = 2,4M > 2M ⇒ 2·800k = 1,6M
    assert plan_k(3, cost_first_fold_physical=1_200_000, b_max_rows=2_000_000) == (1, "k_reduced_3_to_1")
    assert plan_k(3, cost_first_fold_physical=10**9, b_max_rows=2_000_000)[0] == 1                        # nunca abaixo de 1
    assert plan_k(3, cost_first_fold_physical=666_666, b_max_rows=2_000_000)[0] == 3                      # fronteira exata: 3·666 666 ≤ 2 M
    assert plan_k(3, cost_first_fold_physical=666_667, b_max_rows=2_000_000)[0] == 2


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
    off, _ = _run(config=LambdaStageConfig(m_seeds=1, selector=SC, use_cache=False))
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
                           reloaded_fit_kwargs=scenario_fit_kwargs("combined", 6), oracle_factory=None, config=LambdaStageConfig(m_seeds=1, selector=SC))
    assert res.status == STATUS_INSUFFICIENT and res.chosen_params["semantic_lambda"] == 0.0 and res.selection.oracle_nested is False


def test_budget_guard_reduces_k_and_flags_exhaustion():
    res, _ = _run(config=LambdaStageConfig(m_seeds=1, selector=SC, b_max_rows=3000, b_max_c=1e-9))
    a = res.accounting
    assert a["k_used"] < 3 and a["k_reason"].startswith("k_reduced")                  # custo medido da 1.ª dobra (~1,7 mil linhas físicas) ⇒ 3·1,7k > 3000
    assert a["pooled_selection_rows"] < 210                                        # só dobras COMPLETAS entram na decisão
    tiny, _ = _run(config=LambdaStageConfig(m_seeds=1, selector=SC, b_max_rows=1, b_max_c=1e-9))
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


def test_3c_default_grid_has_eight_candidates_plus_original_and_schedule_params_flow():
    cfg = LambdaStageConfig()
    sc = cfg.selector
    assert len(sc.lambdas) * len(sc.calibrations) + len(sc.schedule_candidates) == 8
    sc2 = SelectorConfig(lambdas=(1.0,), calibrations=(None,), schedule_candidates=(("depth_decay", 1.0, 0.7), ("coverage", 1.0, 0.7)), n_bootstrap=200, random_state=3)
    res, _ = _run(config=LambdaStageConfig(m_seeds=1, selector=sc2))
    names = [r.name for r in res.selection.rows]
    assert names == ["original", "reloaded_l1", "reloaded_decay_l1_g0.7", "reloaded_coverage_l1"] and res.accounting["n_candidates"] == 3
    assert res.accounting["n_fits"] == 12 and res.accounting["k_used"] == 3
    by = {r.name: r for r in res.selection.rows}
    assert by["reloaded_decay_l1_g0.7"].semantic_lambda_schedule == "depth_decay" and by["reloaded_coverage_l1"].semantic_lambda_schedule == "coverage"
    cp = res.chosen_params
    assert ("semantic_lambda_schedule" in cp) == (res.selection.chosen in ("reloaded_decay_l1_g0.7", "reloaded_coverage_l1"))


def test_3c_schedule_candidates_validation():
    for bad in ((("linear", 1.0, 0.7),), (("depth_decay", 0.0, 0.7),), (("depth_decay", 1.0, 0.0),)):
        with pytest.raises(ValueError):
            SelectorConfig(schedule_candidates=bad).validate()


def _unit9(seed=11, N=240, noise=1.2):
    r = np.random.RandomState(seed)
    z, w = r.randn(N), r.randn(N)
    m = lambda lat: lat + noise * r.randn(N)
    X = np.column_stack([r.randn(N), 10 + 4 * m(z), 6 + 2.5 * m(z), 3 + 1.5 * m(z), 70 - 12 * m(z), r.randn(N), 1.0 + 0.4 * m(w), 40 + 15 * m(w), 1500 - 300 * m(w)])
    y = (r.rand(N) < 1 / (1 + np.exp(-2.2 * (z - 0.55)))).astype(int)
    return X, y


def test_3e_sc_coherence_option_wires_alignment_and_disables_when_not_aligned():
    X, y = _unit9()
    names = [f"x{i}" for i in range(9)]
    aligned = [None, "G1", "G1", "G1", "G1", None, "G2", "G2", "G2"]
    misaligned = ["G1", "G2", "G1", "G2", "G1", None, "G2", "G1", None]
    for groups, expect in ((aligned, True), (misaligned, False)):
        res = run_lambda_stage(X, y, _factory(X, y), feature_names=names, base_params=dict(BUDGET, random_state=3), reloaded_params=dict(alpha=0.25, beta=0.1),
                               reloaded_fit_kwargs=dict(scenario_fit_kwargs("combined", 9), semantic_feature_groups=groups), oracle_factory=_factory,
                               config=LambdaStageConfig(m_seeds=1, selector=SC, coherence_metric="sc"))
        rep = res.accounting["coherence_report"]
        assert res.accounting["coherence_metric"] == "sc" and rep is not None and {"z", "status", "enabled"} <= set(rep)
        if expect:
            assert rep["enabled"] is True and res.accounting["ontology_alignment_status"] == "ONTOLOGY_ALIGNED" and rep["z"] >= 2
        else:
            assert rep["enabled"] is False and res.accounting["ontology_alignment_status"] == "ONTOLOGY_NOT_ALIGNED"
            assert all(r.coherence == 0.0 for r in res.selection.rows)               # objetivo de coerência desligado


def test_3e_sc_requires_groups_and_default_metric_is_unchanged():
    assert LambdaStageConfig().coherence_metric == "sc" and LambdaStageConfig().m_seeds == 3          # emenda 3f v2.1 (m=3); coherence_metric=sc (decisão 3e)
    with pytest.raises(ValueError):
        LambdaStageConfig(coherence_metric="nope").validate()
    # sem grupos ontológicos o 'sc' não é aplicável: recua para o proxy histórico, com registo explícito (nunca silencioso)
    res, _ = _run(reloaded_fit_kwargs=scenario_fit_kwargs("weights", 6), config=LambdaStageConfig(m_seeds=1, selector=SC, coherence_metric="sc"))
    assert res.accounting["coherence_metric"] == "sc" and res.accounting["coherence_metric_effective"] == "usage_rate"
    assert res.accounting["coherence_fallback_reason"] == "no_semantic_feature_groups"
    with pytest.raises(ValueError):
        LambdaStageConfig(m_seeds=0).validate()


def test_m_seeds_use_mean_vectors_scale_fits_and_cost_and_keep_decision_contracts():
    r1, _ = _run(config=LambdaStageConfig(m_seeds=1, selector=SC))
    r3, _ = _run(config=LambdaStageConfig(m_seeds=3, selector=SC))
    a1, a3 = r1.accounting, r3.accounting
    assert a3["m_seeds"] == 3 and a3["n_fits"] == 3 * a1["n_fits"] and a3["pooled_selection_rows"] == a1["pooled_selection_rows"]
    assert a3["physical_rows"] > 2 * a1["physical_rows"]                 # custo escala ≈ m (sementes diferentes ⇒ poucas linhas repetidas)
    for row in r3.selection.rows:                                         # métricas por instância = frações de sementes ⇒ valores em múltiplos de 1/(m·n)
        assert 0.0 <= row.accuracy <= 1.0 and 0.0 <= row.fidelity <= 1.0
    r3b, _ = _run(config=LambdaStageConfig(m_seeds=3, selector=SC))
    assert json.dumps(r3.to_dict(), sort_keys=True, default=str) == json.dumps(r3b.to_dict(), sort_keys=True, default=str)    # determinístico


def test_budget_plan_reduces_m_first_to_keep_K3_then_K():
    full, _ = _run(config=LambdaStageConfig(m_seeds=3, selector=SC, b_max_c=1e-9, b_max_rows=10**9))
    per_seed = full.folds[0]["physical_rows"] / 3
    # orçamento que cabe com m=1 mas não com m=3 ⇒ K=3 mantido, m reduzido
    res, _ = _run(config=LambdaStageConfig(m_seeds=3, selector=SC, b_max_c=1e-9, b_max_rows=int(3 * per_seed * 1.6)))
    a = res.accounting
    assert a["k_used"] == 3 and a["m_seeds_used"] == 1 and a["m_reason"].startswith("m_reduced_3_to_1") and a["n_fits"] == 3 * (a["n_candidates"] + 1)
    # nem m=1 cabe ⇒ reduz-se K
    res2, _ = _run(config=LambdaStageConfig(m_seeds=3, selector=SC, b_max_c=1e-9, b_max_rows=int(per_seed * 1.2)))
    assert res2.accounting["m_seeds_used"] == 1 and res2.accounting["k_used"] < 3 and res2.accounting["k_reason"].startswith("k_reduced")


def test_b_max_effective_scales_with_original_final_rows_and_large_dev_caps_m():
    res, _ = _run(config=LambdaStageConfig(m_seeds=1, selector=SC, b_max_c=80.0, b_max_rows=1000), original_final_rows=50_000)
    assert res.accounting["b_max_effective"] == 80 * 50_000 and res.accounting["b_max_c"] == 80.0
    floor, _ = _run(config=LambdaStageConfig(m_seeds=1, selector=SC, b_max_c=80.0, b_max_rows=10**7), original_final_rows=50_000)
    assert floor.accounting["b_max_effective"] == 10**7                      # piso absoluto mantém-se
    capped, _ = _run(config=LambdaStageConfig(m_seeds=5, selector=SC, large_dev_rows=100, m_large=3))
    assert capped.accounting["m_seeds_requested"] == 5 and capped.accounting["m_seeds_used"] <= 3 and "large_dev" in capped.accounting["m_reason"] or capped.accounting["m_seeds_used"] <= 3
