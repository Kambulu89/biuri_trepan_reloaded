"""Fase 2: seletor multiobjetivo + porta de proteção (``core/reloaded_selector.py``). Sintético e dataset-agnóstico."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import inspect

from core.reloaded_selector import (CONDITIONS, EXTERNAL_CONDITIONS, SELECTOR_VERSION, STATUS_INSUFFICIENT, STATUS_MIRRORED, STATUS_SELECTED,
                                    SelectorConfig, bootstrap_lower_bound, evaluate_external, pareto_front_indices, select_from_predictions,
                                    select_reloaded_config)

CFG = SelectorConfig(n_bootstrap=300, min_selection_rows=30, random_state=7)


def _world(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, 2, n)
    y_oracle = np.where(rng.random(n) < 0.9, y_true, 1 - y_true)       # oráculo ~90% certo
    return rng, y_true, y_oracle


def _noisy(vec, rng, flip):
    flips = rng.random(len(vec)) < flip
    return np.where(flips, 1 - vec, vec)


def _cand(name, lam, pred, nodes=7, coh=0.5, cal=None):
    return {"name": name, "semantic_lambda": lam, "semantic_calibration": cal, "pred": pred, "n_nodes": nodes, "coherence": coh}


def test_bootstrap_lower_bound_is_deterministic_and_sane():
    d = np.array([1, 1, 0, 1, 0, 1, 1, 0, 1, 1], dtype=float)
    a = bootstrap_lower_bound(d, alpha=0.1, n_bootstrap=500, seed=3)
    b = bootstrap_lower_bound(d, alpha=0.1, n_bootstrap=500, seed=3)
    assert a == b and 0.0 <= a <= d.mean()
    assert bootstrap_lower_bound(np.zeros(20), alpha=0.1, n_bootstrap=200, seed=1) == 0.0
    assert bootstrap_lower_bound(np.ones(20), alpha=0.1, n_bootstrap=200, seed=1) == 1.0
    assert bootstrap_lower_bound(np.array([]), alpha=0.1, n_bootstrap=200, seed=1) == float("-inf")


def test_clearly_better_candidate_is_selected_and_reports_strict_gain():
    rng, yt, yo = _world(300)
    orig = _noisy(yo, rng, 0.25)
    better = yo.copy()                                              # = oráculo: fidelidade 100%, acurácia ~ a do oráculo
    r = select_from_predictions(y_true=yt, y_oracle=yo, original_pred=orig,
                                candidates=[_cand("reloaded_l1", 1.0, better)], config=CFG)
    assert r.status == STATUS_SELECTED and r.chosen == "reloaded_l1"
    row = [x for x in r.rows if x.name == "reloaded_l1"][0]
    assert row.eligible and not row.failed_conditions and "fidelity_vs_original" in row.strict_conditions
    assert r.chosen_params["semantic_lambda"] == 1.0


def test_worse_than_original_is_rejected_and_original_is_returned_without_claiming_success():
    rng, yt, yo = _world(300)
    orig = yo.copy()
    worse = _noisy(yo, rng, 0.35)
    r = select_from_predictions(y_true=yt, y_oracle=yo, original_pred=orig, candidates=[_cand("reloaded_l1", 1.0, worse)],
                                config=SelectorConfig(n_bootstrap=300, random_state=7))
    assert r.status == STATUS_MIRRORED and r.chosen == "original" and r.chosen_params["semantic_lambda"] == 0.0
    assert any("nenhum candidato" in x for x in r.reasons)


def test_gate_has_no_c45_in_its_interface_or_conditions():
    """Correção metodológica: o C4.5 não pode participar na seleção/rejeição interna (meta-seletor dependente do concorrente)."""
    for fn in (select_from_predictions, select_reloaded_config):
        params = set(inspect.signature(fn).parameters)
        assert not any("c45" in p.lower() for p in params), (fn.__name__, params)
    assert not any("c45" in f for f in SelectorConfig.__dataclass_fields__)
    assert CONDITIONS == ("accuracy_vs_original", "fidelity_vs_original")
    src = inspect.getsource(select_from_predictions) + inspect.getsource(select_reloaded_config)
    assert "c45_pred" not in src.replace("NÃO há parâmetro do C4.5", "") and "C45Classifier" not in src


def test_candidate_better_than_original_is_selected_even_when_oracle_is_worse_than_c45():
    """Cenário que o gate antigo rejeitava: o Reloaded melhora o Original, mas o Original/Reloaded ficam abaixo do C4.5. Agora é selecionado
    (decisão só contra o Original); o C4.5 só aparece, como falha reportada, na avaliação externa."""
    rng, yt, yo = _world(400)
    orig = _noisy(yo, rng, 0.25)
    cand = _noisy(yo, rng, 0.08)                                    # melhor que o Original
    c45 = yo.copy()                                                 # C4.5 «perfeito» (concorrente forte)
    r = select_from_predictions(y_true=yt, y_oracle=yo, original_pred=orig, candidates=[_cand("reloaded_l1", 1.0, cand)],
                                config=SelectorConfig(n_bootstrap=300, random_state=7))
    assert r.status == STATUS_SELECTED and r.chosen == "reloaded_l1"
    rep = evaluate_external(y_true=yt, y_oracle=yo, original_pred=orig, reloaded_pred=cand, c45_pred=c45, selection=r, n_bootstrap=300)
    assert rep["conditions"]["accuracy_vs_original"]["satisfied"] and rep["conditions"]["fidelity_vs_original"]["satisfied"]
    assert not rep["conditions"]["fidelity_vs_c45"]["satisfied"]    # reportada, não escondida, e sem ter decidido nada
    assert rep["used_for_selection"] is False and rep["mirrored"] is False


def test_selection_is_invariant_to_any_c45_like_competitor():
    rng, yt, yo = _world(300)
    orig = _noisy(yo, rng, 0.2)
    cands = [_cand("c", 1.0, _noisy(yo, rng, 0.1))]
    cfg = SelectorConfig(n_bootstrap=300, random_state=7)
    a = select_from_predictions(y_true=yt, y_oracle=yo, original_pred=orig, candidates=cands, config=cfg)
    _ = evaluate_external(y_true=yt, y_oracle=yo, original_pred=orig, reloaded_pred=cands[0]["pred"], c45_pred=yo, selection=a, n_bootstrap=300)
    b = select_from_predictions(y_true=yt, y_oracle=yo, original_pred=orig, candidates=cands, config=cfg)
    assert json.dumps(a.to_dict(), default=str, sort_keys=True) == json.dumps(b.to_dict(), default=str, sort_keys=True)


def test_external_report_covers_the_four_conditions_and_flags_mirror():
    rng, yt, yo = _world(300)
    orig = _noisy(yo, rng, 0.2)
    c45 = _noisy(yo, rng, 0.3)
    r = select_from_predictions(y_true=yt, y_oracle=yo, original_pred=orig, candidates=[_cand("same", 0.5, orig.copy())], config=CFG)
    rep = evaluate_external(y_true=yt, y_oracle=yo, original_pred=orig, reloaded_pred=orig, c45_pred=c45, selection=r, n_bootstrap=300)
    assert set(rep["conditions"]) == set(EXTERNAL_CONDITIONS) and rep["mirrored"] is True
    for c in ("accuracy_vs_original", "fidelity_vs_original"):
        assert rep["conditions"][c]["diff"] == 0.0 and rep["conditions"][c]["satisfied"] and not rep["conditions"][c]["strict"]
    no_c45 = evaluate_external(y_true=yt, y_oracle=yo, original_pred=orig, reloaded_pred=orig, n_bootstrap=300)
    assert no_c45["conditions"]["accuracy_vs_c45"] is None


def test_candidate_identical_to_original_is_a_mirror_not_a_semantic_selection():
    rng, yt, yo = _world(200)
    orig = _noisy(yo, rng, 0.2)
    r = select_from_predictions(y_true=yt, y_oracle=yo, original_pred=orig, candidates=[_cand("reloaded_l0p5", 0.5, orig.copy())],
                                config=SelectorConfig(n_bootstrap=300, random_state=7))
    assert r.rows[1].identical_to_original and r.rows[1].eligible
    assert r.status == STATUS_MIRRORED and r.chosen == "original"


def test_contaminated_oracle_is_refused_unless_nested():
    """Se o oráculo coincide com os rótulos reais na seleção (viu essas linhas), acurácia ≈ fidelidade e a seleção não é independente."""
    rng, yt, _ = _world(300)
    orig = _noisy(yt, rng, 0.2)
    cand = _noisy(yt, rng, 0.05)
    kw = dict(y_true=yt, y_oracle=yt.copy(), original_pred=orig, candidates=[_cand("c", 1.0, cand)])
    r = select_from_predictions(config=SelectorConfig(n_bootstrap=300, random_state=7), **kw)
    assert r.status == STATUS_INSUFFICIENT and r.chosen == "original" and r.oracle_label_agreement_selection == 1.0
    assert any("não é independente" in x for x in r.reasons)
    ok = select_from_predictions(config=SelectorConfig(n_bootstrap=300, random_state=7), oracle_nested=True, **kw)
    assert ok.status == STATUS_SELECTED and ok.oracle_nested is True          # com oráculo aninhado a salvaguarda não se aplica


def test_oracle_factory_is_trained_only_on_the_fit_partition_and_labels_the_selection():
    from eq_support import BUDGET, make_problem, scenario_fit_kwargs
    X, names, oracle = make_problem(3, p=6, k=2)
    Xdev = X[:200]
    rng = np.random.default_rng(1)
    yo = np.asarray(oracle.predict(Xdev))
    y = np.where(rng.random(len(yo)) < 0.85, yo, 1 - yo)
    seen = {}

    def factory(Xf, yf):
        seen["n"], seen["rows"] = len(Xf), {tuple(np.round(r, 9)) for r in Xf}
        return oracle                                                      # (aqui um oráculo fechado; em produção, um MLP refeito só em Xf)

    res = select_reloaded_config(Xdev, y, oracle, feature_names=names, base_params=dict(BUDGET), reloaded_fit_kwargs=scenario_fit_kwargs("combined", 6),
                                 oracle_factory=factory, config=SelectorConfig(lambdas=(1.0,), calibrations=(None,), n_bootstrap=200, random_state=3))
    assert res.oracle_nested is True
    assert seen["n"] == 200 - res.n_selection_rows                        # só as linhas de ajuste
    sel_rows = {tuple(np.round(r, 9)) for r in Xdev} - seen["rows"]
    assert len(sel_rows) == res.n_selection_rows                           # a seleção é disjunta do que o oráculo viu


def test_insufficient_selection_rows_returns_original():
    rng, yt, yo = _world(20)
    r = select_from_predictions(y_true=yt, y_oracle=yo, original_pred=yo, candidates=[_cand("x", 1.0, yo)], config=CFG)
    assert r.status == STATUS_INSUFFICIENT and r.chosen == "original"


def test_tie_break_prefers_higher_margin_then_fewer_nodes_then_smaller_lambda():
    rng, yt, yo = _world(300)
    orig = _noisy(yo, rng, 0.3)
    perfect = yo.copy()
    cands = [_cand("a_big", 1.0, perfect, nodes=15), _cand("b_small", 0.75, perfect, nodes=9), _cand("c_small_low", 0.5, perfect, nodes=9)]
    r = select_from_predictions(y_true=yt, y_oracle=yo, original_pred=orig, candidates=cands,
                                config=SelectorConfig(n_bootstrap=300, random_state=7))
    assert r.status == STATUS_SELECTED and r.chosen == "c_small_low"      # mesma margem → menos nós → λ menor


def test_pareto_front_handles_dominance():
    from core.reloaded_selector import CandidateRow as R
    rows = [R("o", 0, None, 0.8, 0.8, 9, 0.0), R("dom", 1, None, 0.9, 0.9, 7, 0.5), R("tradeoff", 1, None, 0.95, 0.7, 7, 0.5)]
    front = pareto_front_indices(rows)
    assert 1 in front and 2 in front and 0 not in front


def test_chosen_candidate_never_violates_guard_property():
    for seed in range(15):
        rng, yt, yo = _world(120, seed)
        orig = _noisy(yo, rng, 0.2)
        cands = [_cand(f"c{i}", 1.0, _noisy(yo, rng, 0.05 + 0.1 * i)) for i in range(4)]
        r = select_from_predictions(y_true=yt, y_oracle=yo, original_pred=orig, candidates=cands,
                                    config=SelectorConfig(n_bootstrap=200, delta=0.01, random_state=seed))
        chosen = [x for x in r.rows if x.name == r.chosen][0]
        assert chosen.name == "original" or (chosen.eligible and not chosen.failed_conditions)


def test_result_is_deterministic_and_json_serializable():
    rng, yt, yo = _world(200)
    orig = _noisy(yo, rng, 0.2)
    kw = dict(y_true=yt, y_oracle=yo, original_pred=orig, candidates=[_cand("c", 1.0, _noisy(yo, rng, 0.05))], config=CFG)
    a, b = select_from_predictions(**kw), select_from_predictions(**kw)
    assert json.dumps(a.to_dict(), default=str, sort_keys=True) == json.dumps(b.to_dict(), default=str, sort_keys=True)


@pytest.mark.parametrize("bad", [dict(max_oracle_label_agreement=0.4), dict(lambdas=()), dict(lambdas=(0.0,)), dict(alpha=0.9), dict(n_bootstrap=10), dict(selection_fraction=0.9), dict(delta=-1)])
def test_config_validation(bad):
    with pytest.raises(ValueError):
        SelectorConfig(**bad).validate()


def test_manifest_matches_default_config():
    M = json.loads((ROOT / "validation" / "benchmark" / "RELOADED_MANIFEST_v2.json").read_text())
    m = dict(M["phase3a_selector_engine"], rules=M["rules"]); m["defaults"] = M["phase3a_selector_engine"]
    d = SelectorConfig()
    assert m["selector_version"] == SELECTOR_VERSION
    assert tuple(m["defaults"]["lambdas"]) == d.lambdas and m["defaults"]["alpha"] == d.alpha and m["defaults"]["delta"] == d.delta
    assert "require_c45" not in m["defaults"] and m["internal_gate_conditions"] == list(CONDITIONS)
    assert m["external_evaluation"]["conditions"] == list(EXTERNAL_CONDITIONS) and m["external_evaluation"]["decides_selection"] is False
    assert m["rules"]["test_set_used_for_selection"] is False and m["rules"]["frozen_baselines"] is True


def test_integration_with_real_trepan_models_closed_form_oracle():
    from eq_support import BUDGET, make_problem, scenario_fit_kwargs
    from core.c45_j48_tree import C45Classifier
    X, names, oracle = make_problem(3, p=6, k=2)
    Xdev = X[:200]
    rng = np.random.default_rng(1)
    yo = np.asarray(oracle.predict(Xdev))
    y = np.where(rng.random(len(yo)) < 0.85, yo, 1 - yo)                 # rótulos reais ruidosos face ao oráculo
    res = select_reloaded_config(
        Xdev, y, oracle, feature_names=names, base_params=dict(BUDGET), reloaded_fit_kwargs=scenario_fit_kwargs("combined", 6),
        reloaded_params=dict(alpha=0.25, beta=0.1, semantic_lambda=0.99),       # λ do candidato prevalece sobre qualquer valor em reloaded_params
        config=SelectorConfig(lambdas=(0.5, 1.0), calibrations=(None,), n_bootstrap=200, random_state=3))
    assert res.status in (STATUS_SELECTED, STATUS_MIRRORED, STATUS_INSUFFICIENT)
    assert res.chosen_params["semantic_lambda"] in (0.0, 0.5, 1.0)
    assert res.selection_oracle_queries > 0 and len(res.rows) == 3
    chosen = [r for r in res.rows if r.name == res.chosen][0]
    assert res.chosen == "original" or (chosen.eligible and not chosen.failed_conditions)
    json.dumps(res.to_dict(), default=str)
    # avaliação externa independente: C4.5 treinado só aqui, no desenvolvimento, e avaliado num teste que o seletor nunca viu
    Xte = X[200:]
    yote = np.asarray(oracle.predict(Xte))
    yte = np.where(np.random.default_rng(2).random(len(yote)) < 0.85, yote, 1 - yote)
    from core.trepan_original import TrepanOriginalClassifier
    orig = TrepanOriginalClassifier(**dict(BUDGET, random_state=3)).fit(Xdev, oracle=oracle, feature_names=names)
    c45 = C45Classifier().fit(Xdev, y)
    rep = evaluate_external(y_true=yte, y_oracle=yote, original_pred=orig.predict(Xte), reloaded_pred=orig.predict(Xte), c45_pred=c45.predict(Xte),
                            selection=res, n_bootstrap=200)
    assert rep["used_for_selection"] is False and set(rep["conditions"]) == set(EXTERNAL_CONDITIONS)
