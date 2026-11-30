"""Contratos da Fase 3a (Manifest v2): EQ por braço, orçamento em linhas totais, teste só no fim, blocos de sementes disjuntos."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from eq_support import BUDGET, SpyOracle, make_problem, scenario_fit_kwargs      # noqa: E402
from core.reloaded_selector import SelectorConfig                                  # noqa: E402
from core.reloaded_lambda_stage import LambdaStageConfig                           # noqa: E402
from core.reloaded_v2_protocol import (                                            # noqa: E402
    SEED_BLOCKS, array_digest, evaluate_unit, fit_original_T, fit_original_tuned_equal_rows, rows_of,
)
from core.trepan_original import TrepanOriginalClassifier                          # noqa: E402
from core.trepan_reloaded_historical import TrepanReloadedClassifier               # noqa: E402

MANIFEST = json.loads((ROOT / "validation" / "benchmark" / "RELOADED_MANIFEST_v2.json").read_text())


def _problem(seed=3, n_dev=200, n_test=300):
    X, names, oracle = make_problem(seed, p=6, k=2)
    X = np.asarray(X)
    rng = np.random.default_rng(seed)
    yo = np.asarray(oracle.predict(X))
    y = np.where(rng.random(len(yo)) < 0.85, yo, 1 - yo)
    return X[:n_dev], y[:n_dev], X[n_dev:n_dev + n_test], y[n_dev:n_dev + n_test], names, oracle


def _tree_text(m):
    return m.export_text() if hasattr(m, "export_text") else str(m)


# ---------------------------------------------------------------- manifest / sementes
def test_seed_blocks_disjoint_and_declared():
    a, b = MANIFEST["seeds"]["metric_validation_SC"], MANIFEST["seeds"]["confirmatory_study"]
    assert a == "3001-3030" and b == "4001-4030" and MANIFEST["seeds"]["blocks_disjoint"] is True
    sc = set(range(SEED_BLOCKS["metric_validation_SC"][0], SEED_BLOCKS["metric_validation_SC"][1] + 1))
    cf = set(range(SEED_BLOCKS["confirmatory"][0], SEED_BLOCKS["confirmatory"][1] + 1))
    dev = set(SEED_BLOCKS["dev_already_observed"])
    assert not (sc & cf) and not (sc & dev) and not (cf & dev)


def test_manifest_budget_and_delta_policy():
    assert MANIFEST["budget"]["o_t_tuned_equalised_in"] == "total_queried_rows" and MANIFEST["budget"]["absolute_limit_rows"] == 2_000_000
    g = MANIFEST["gate"]
    assert g["delta_primary"] == 0.0 and g["delta_secondary"] == 0.01 and 0.05 in g["delta_forbidden"]
    assert MANIFEST["rules"]["c45_in_internal_decision"] is False and MANIFEST["rules"]["test_set_used_for_selection"] is False


# ---------------------------------------------------------------- EQ por braço
def test_arm_O_T_is_canonical_original_and_counts_rows_exactly():
    Xd, yd, _, _, names, oracle = _problem()
    spy = SpyOracle(oracle)
    m, rows = fit_original_T(Xd, spy, base_params=dict(BUDGET, random_state=5), feature_names=names)
    ref = TrepanOriginalClassifier(**dict(BUDGET, random_state=5)).fit(Xd, oracle=oracle, feature_names=names)
    assert _tree_text(m) == _tree_text(ref) and np.array_equal(m.predict(Xd), ref.predict(Xd))
    assert rows == rows_of(ref)
    assert rows == spy.samples["predict"] + spy.samples["proba"]          # contabilidade do modelo == linhas que o oráculo realmente recebeu


def test_rows_of_reloaded_matches_oracle_spy_exactly():
    Xd, yd, _, _, names, oracle = _problem()
    spy = SpyOracle(oracle)
    r = TrepanReloadedClassifier(**dict(BUDGET, random_state=5), alpha=0.25, beta=0.1, semantic_lambda=1.0).fit(
        Xd, oracle=spy, feature_names=names, **scenario_fit_kwargs("combined", 6))
    assert rows_of(r) == spy.samples["predict"] + spy.samples["proba"] > 0


def test_arm_R_lambda0_equals_O_T_rules_predictions_and_queries():
    Xd, yd, Xt, _, names, oracle = _problem()
    sp_o, sp_r = SpyOracle(oracle), SpyOracle(oracle)
    o = TrepanOriginalClassifier(**dict(BUDGET, random_state=7)).fit(Xd, oracle=sp_o, feature_names=names)
    r = TrepanReloadedClassifier(**dict(BUDGET, random_state=7), semantic_lambda=0.0).fit(Xd, oracle=sp_r, feature_names=names, **scenario_fit_kwargs("combined", 6))
    assert np.array_equal(o.predict(Xt), r.predict(Xt))
    assert sp_o.samples == sp_r.samples and sp_o.calls == sp_r.calls
    assert sp_o.stream_digest() == sp_r.stream_digest()


def test_arm_O_T_tuned_first_variant_is_O_T_and_chosen_is_reproducible():
    Xd, yd, Xt, _, names, oracle = _problem()
    base = dict(BUDGET, random_state=11)
    o_t, rows_o = fit_original_T(Xd, oracle, base_params=base, feature_names=names)
    res = fit_original_tuned_equal_rows(Xd, yd, oracle, budget_rows=rows_o * 6, base_params=base, feature_names=names, final_rows_reserved=rows_o)
    assert res.n_variants >= 1 and res.variants[0]["seed"] == 11
    fresh = TrepanOriginalClassifier(**dict(base, random_state=res.chosen_seed)).fit(Xd, oracle=oracle, feature_names=names)
    assert np.array_equal(res.model.predict(Xt), fresh.predict(Xt)) and _tree_text(res.model) == _tree_text(fresh)
    if res.chosen_seed == 11:
        assert np.array_equal(res.model.predict(Xt), o_t.predict(Xt))


def test_arm_O_T_tuned_budget_in_total_rows_not_in_number_of_fits():
    Xd, yd, _, _, names, oracle = _problem()
    base = dict(BUDGET, random_state=11)
    _, rows_o = fit_original_T(Xd, oracle, base_params=base, feature_names=names)
    for mult in (1, 3, 8):
        res = fit_original_tuned_equal_rows(Xd, yd, oracle, budget_rows=rows_o * mult, base_params=base, feature_names=names, final_rows_reserved=rows_o)
        assert res.rows_total <= res.budget_rows or res.n_variants == 0     # nunca excede o orçamento em linhas
        assert res.overshoot == 0 or res.n_variants == 0
    big = fit_original_tuned_equal_rows(Xd, yd, oracle, budget_rows=rows_o * 8, base_params=base, feature_names=names, final_rows_reserved=rows_o)
    small = fit_original_tuned_equal_rows(Xd, yd, oracle, budget_rows=rows_o * 3, base_params=base, feature_names=names, final_rows_reserved=rows_o)
    assert big.n_variants >= small.n_variants and big.rows_total >= small.rows_total


def test_arm_O_T_tuned_tiny_budget_degenerates_to_O_T():
    Xd, yd, Xt, _, names, oracle = _problem()
    base = dict(BUDGET, random_state=11)
    o_t, rows_o = fit_original_T(Xd, oracle, base_params=base, feature_names=names)
    res = fit_original_tuned_equal_rows(Xd, yd, oracle, budget_rows=rows_o, base_params=base, feature_names=names, final_rows_reserved=rows_o)
    assert res.n_variants == 0 and res.chosen_seed == 11 and np.array_equal(res.model.predict(Xt), o_t.predict(Xt))


# ---------------------------------------------------------------- procedimento §9
def _run_unit(**over):
    Xd, yd, Xt, yt, names, oracle = _problem()
    yo_t = np.asarray(oracle.predict(Xt))
    kw = dict(X_dev=Xd, y_dev=yd, X_test=Xt, y_test=yt, oracle_final=oracle, y_oracle_test_teacher=yo_t, y_oracle_test_frozen_mlp=yo_t,
              feature_names=names, base_params=dict(BUDGET, random_state=3), reloaded_params=dict(alpha=0.25, beta=0.1),
              reloaded_fit_kwargs=scenario_fit_kwargs("combined", 6),
              config=LambdaStageConfig(m_seeds=1, selector=SelectorConfig(lambdas=(0.5, 1.0), calibrations=(None,), n_bootstrap=200, random_state=3)), n_bootstrap=200,
              dev_ids=np.arange(len(Xd)), test_ids=np.arange(len(Xd), len(Xd) + len(Xt)))
    kw.update(over)
    return evaluate_unit(**kw), kw


def test_procedure_end_to_end_contracts():
    out, kw = _run_unit()
    json.dumps(out, default=str)
    assert out["test_used_for_selection"] is False and out["test_hash"] == array_digest(kw["X_test"]) and out["disjointness_checked_by_ids"]
    r = out["rows"]
    assert r["R_total"] == r["selector"] + r["final_R"]
    assert r["O_T_tuned_total"] <= r["R_total"] or out["O_T_tuned"]["n_variants"] == 0          # orçamento igualado em linhas totais
    assert set(out["level1_R_vs_O_T"]["conditions"]) == {"accuracy_vs_original", "accuracy_vs_c45", "fidelity_vs_original", "fidelity_vs_c45"}
    assert out["level1_R_vs_O_T"]["conditions"]["accuracy_vs_c45"] is None            # sem C4.5 fornecido
    assert out["fidelity_to_frozen_mlp"].keys() >= {"O_T", "O_T_tuned", "R"}
    for arm in ("O_T", "O_T_tuned", "R"):
        c = out["complexity"][arm]
        assert c["internal_nodes"] >= 0 and c["depth"] >= 0 and c["leaves"] == c["internal_nodes"] + 1
    if out["mirrored"]:                                                                # espelhado: R ≡ O_T (EQ), diferenças exatamente 0
        for c in ("accuracy_vs_original", "fidelity_vs_original"):
            assert out["level1_R_vs_O_T"]["conditions"][c]["diff"] == 0.0


def test_procedure_is_deterministic():
    a, _ = _run_unit()
    b, _ = _run_unit()
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def test_procedure_rejects_overlapping_dev_and_test_ids():
    Xd, yd, Xt, yt, names, oracle = _problem()
    with pytest.raises(ValueError):
        _run_unit(dev_ids=np.arange(10), test_ids=np.arange(5, 15))


def test_test_set_never_reaches_selection_or_fits(monkeypatch):
    """Poison: se algum ajuste/seleção tocar nas linhas do teste, o oráculo espião vê-as."""
    Xd, yd, Xt, yt, names, oracle = _problem()
    seen_test_rows = []
    tset = {r.tobytes() for r in np.ascontiguousarray(Xt)}

    class Watch(SpyOracle):
        def _see(self, kind, X):
            a = np.ascontiguousarray(np.asarray(X, dtype=float))
            if a.ndim == 2 and any(row.tobytes() in tset for row in a):
                seen_test_rows.append(kind)
            super()._see(kind, X)

    out, _ = _run_unit(oracle_final=Watch(oracle))
    # o oráculo final só é chamado no teste por quem o pede explicitamente (aqui: nunca dentro de evaluate_unit; as previsões do teste usam os modelos)
    assert seen_test_rows == []
    assert out["test_used_for_selection"] is False


def test_c45_and_historical_callables_are_only_report():
    Xd, yd, Xt, yt, names, oracle = _problem()
    calls = {"c45": 0}

    def c45():
        calls["c45"] += 1
        return np.asarray(yt)            # previsões perfeitas: não podem alterar a seleção

    base, _ = _run_unit()
    with_c45, _ = _run_unit(c45_test_predict=c45)
    assert base["selection"] == with_c45["selection"] and base["rows"]["selector"] == with_c45["rows"]["selector"] and calls["c45"] == 1
    assert with_c45["level1_R_vs_O_T"]["conditions"]["accuracy_vs_c45"] is not None


# ---------------------------------------------------------------- Fase 3b: orçamento FÍSICO igual, cross-fit, sem C4.5, recusa de contaminação
from sklearn.linear_model import LogisticRegression              # noqa: E402


def _nested_factory(Xf, yf):
    return LogisticRegression(max_iter=500).fit(Xf, yf)


def _unit_nested(**over):
    Xd, yd, Xt, yt, names, _ = _problem()
    orc = _nested_factory(Xd, yd)
    kw = dict(X_dev=Xd, y_dev=yd, X_test=Xt, y_test=yt, oracle_final=orc, y_oracle_test_teacher=np.asarray(orc.predict(Xt)),
              feature_names=names, base_params=dict(BUDGET, random_state=3), reloaded_params=dict(alpha=0.25, beta=0.1),
              reloaded_fit_kwargs=scenario_fit_kwargs("combined", 6), oracle_factory=_nested_factory,
              config=LambdaStageConfig(m_seeds=1, selector=SelectorConfig(lambdas=(0.5, 1.0), calibrations=(None,), n_bootstrap=200, random_state=3)), n_bootstrap=200)
    kw.update(over)
    return evaluate_unit(**kw)


def test_3b_equal_physical_budget_between_O_T_tuned_and_R():
    out = _unit_nested()
    r = out["rows"]
    assert out["lambda_stage"]["k_used"] == 3 and out["lambda_stage"]["oracle_nested"] is True and out["selection"]["oracle_nested"] is True
    assert r["R_total"] == r["selector"] + r["final_R"] == out["lambda_stage"]["physical_rows"] + r["final_R"]
    assert r["O_T_tuned_total"] <= r["R_total"] and r["O_T_tuned_overshoot"] == 0           # nunca excede o orçamento FÍSICO do Reloaded
    assert out["O_T_tuned"]["n_variants"] >= 1 and out["lambda_stage"]["cache_hit_rate"] > 0
    assert out["lambda_stage"]["within_b_max"] is True and r["R_total_over_target_28_qO"] > 0
    assert out["test_used_for_selection"] is False


def test_3b_tuned_arm_not_cheaper_than_budget_allows():
    """Igualdade estrita: o braço ajustado usa a quase totalidade do orçamento (não fica muito aquém por construção) quando cabem variantes."""
    out = _unit_nested()
    used, budget = out["rows"]["O_T_tuned_total"], out["rows"]["R_total"]
    worst_variant = max(v for v in [out["O_T_tuned"]["rows_selection_stage"] // max(1, out["O_T_tuned"]["n_variants"])]) or 1
    assert budget - used <= out["O_T_tuned"]["rows_final_fit"] + 2 * worst_variant + 1       # a folga é < 1 variante (+ reserva do ajuste final)


def test_3b_contamination_is_refused_in_the_unit_without_nested_oracle():
    Xd, yd, Xt, yt, names, oracle = _problem()
    y_self = np.asarray(oracle.predict(Xd))
    out = _run_unit(y_dev=y_self, oracle_factory=None)[0]
    assert out["selection"]["status"] == "INSUFFICIENT_EVIDENCE" and out["mirrored"] is True and out["selection"]["oracle_nested"] is False


def test_3b_unit_deterministic_with_nested_oracle():
    a, b = _unit_nested(), _unit_nested()
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
