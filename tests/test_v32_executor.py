"""Executor da ablação v3.2: braços base inalterados, P3 (z ≥ 2 no treino), porta P1/P2 contra o Original equivalente com margem exata."""
from __future__ import annotations

import json
from fractions import Fraction

import numpy as np
import pytest

from core import v32_options as O
from core.benchmark.runner import BenchmarkConfig, BenchmarkRunner, TreeBudget, default_arms
from core.benchmark.semantic import GroupSemanticProvider
from core.benchmark.synthetic import make_synthetic
from validation.benchmark import run_v32 as V

CFG = BenchmarkConfig(seeds=(11,), tree=TreeBudget(min_sample=150, max_queries=1500, max_nodes=7, max_depth=4), extra_ablations=False,
                      n_boot=100, inner_cv_splits=2, structure_tuning=False)
BASE = [a for a in default_arms(CFG) if a.group in V.BASE_GROUPS]
R_ARMS = ("r", "r_bnd", "r_bnd_grp", "r_bnd_grp_perm", "r_bnd_grp_rand")


# ---------------------------------------------------------------- regra da porta (exata)
def _fold(d_acc, d_fid):
    return {"_exact": (Fraction(d_acc), Fraction(d_fid))}


def test_t_table_and_rule():
    assert O.t_critical(4) == Fraction("2.132")
    with pytest.raises(ValueError):
        O.t_critical(0)
    # Δ constante positivo ⇒ EP = 0 ⇒ aceita
    assert O.lcb_decision([_fold("1/10", 0)] * 5)["accept_reloaded"] is True
    # média positiva mas ruidosa ⇒ rejeita
    d = O.lcb_decision([_fold("1/10", 0), _fold("-1/10", 0), _fold("2/10", 0), _fold("0", 0), _fold("-1/10", 0)])
    assert d["mean_delta"] > 0 and d["accept_reloaded"] is False and d["lcb"] < 0
    # empate exato ⇒ alternativa
    assert O.lcb_decision([_fold(0, 0)] * 5)["accept_reloaded"] is False
    # Δacc e Δfid médios registados em separado
    m = O.lcb_decision([_fold("1/10", "1/20"), _fold("1/5", 0), _fold("1/10", 0), _fold("1/10", "1/10"), _fold("3/20", 0)])
    assert m["mean_delta_acc"] == pytest.approx(0.13) and m["mean_delta_fid"] == pytest.approx(0.03)


def test_fold_record_and_eligibility():
    r = O.fold_record(0, np.array([0, 1, 1, 0]), np.array([0, 1, 0, 0]), np.array([0, 1, 1, 1]), np.array([0, 0, 0, 0]), n_fit=10)
    assert r["acc_reloaded"] == 0.75 and r["acc_fallback"] == 0.5 and r["delta_acc"] == 0.25 and r["delta_fid"] == -0.25 and r["delta"] == 0.0
    rng = np.random.default_rng(0)
    base = rng.normal(size=(200, 2))
    X = np.column_stack([base[:, j // 4] + 0.3 * rng.normal(size=200) for j in range(8)])     # 2 blocos latentes de 4 features
    good = O.alignment_eligibility(X, ["a"] * 4 + ["b"] * 4, seed=1)
    bad = O.alignment_eligibility(X, ["a", "b"] * 4, seed=1)
    assert good["eligible"] and good["z"] >= 2 and not bad["eligible"] and good["computed_on"] == "train_rows_original_features"
    g = O.random_groups(["a", "a", "b", None, "b"], seed=3)
    assert len(g) == 5 and len(set(g)) <= 2 and g == O.random_groups(["a", "a", "b", None, "b"], seed=3)


# ---------------------------------------------------------------- plano de braços
def test_arm_plan():
    arms, extra, fb = V.v32_arms(CFG)
    ids = [a.arm_id for a in arms]
    assert arms[:4] == BASE and len(ids) == len(set(ids)) == 11
    assert fb == {"r": "o_soft", "r_bnd": "o_soft_bnd", "r_bnd_grp": "o_soft_bnd", "r_bnd_grp_perm": "o_soft_bnd", "r_bnd_grp_rand": "o_soft_bnd"}
    by = {a.arm_id: a for a in arms}
    assert extra["o_soft"] == {"hybrid_gain_eta0": 1.0, "hybrid_gain_n0": None}
    assert extra["o_soft_bnd"] == dict(extra["o_soft"], boundary_query_fraction=0.25, boundary_margin_quantile=0.2, boundary_k=20)
    for a in R_ARMS:
        assert (by[a].family, by[a].tree_space, by[a].calibration, by[a].lambda_cap) == ("trepan_reloaded", "enr", "bounded", 0.40)
    assert by["r_bnd_grp_perm"].semantic == "shuffled" and by["r_bnd_grp"].semantic == "real"
    # cada Reloaded difere da sua alternativa SÓ no que é ontológico (ganho híbrido e fronteira iguais)
    for a in R_ARMS:
        for key in ("hybrid_gain_eta0", "hybrid_gain_n0", "boundary_query_fraction"):
            assert extra[a].get(key, 0.0) == extra[fb[a]].get(key, 0.0), (a, key)


# ---------------------------------------------------------------- execução real (sintético)
def _data():
    return make_synthetic("syn_v32", n_samples=180, n_features=6, n_classes=2, n_groups=2, seed=5)


def _run(monkeypatch, eligible: bool, arms=None):
    real = O.alignment_eligibility

    def forced(X, groups, *, seed, z_min=O.Z_MIN):
        out = real(X, groups, seed=seed, z_min=z_min)
        out["eligible"] = eligible
        return out

    monkeypatch.setattr(V, "alignment_eligibility", forced)
    ds, groups = _data()
    r = V.V32Runner(CFG)
    if arms is not None:
        r.arms = [a for a in r.arms if a.arm_id in arms]
    return r.run(ds, GroupSemanticProvider(groups))


@pytest.fixture(scope="module")
def eligible_run():
    mp = pytest.MonkeyPatch()
    try:
        yield _run(mp, True)
    finally:
        mp.undo()


def test_base_arms_identical_to_benchmark_runner(eligible_run):
    ds, groups = _data()
    base = BenchmarkRunner(CFG, BASE).run(ds, GroupSemanticProvider(groups))
    assert not eligible_run.skipped
    for a in BASE:
        assert np.array_equal(base.predictions[f"pred__{a.arm_id}"], eligible_run.predictions[f"pred__{a.arm_id}"]), a.arm_id


def test_gate_recorded_and_fallback_is_the_equivalent_original(eligible_run):
    f = eligible_run.frame().set_index("arm")
    P = eligible_run.predictions
    for a in R_ARMS:
        r = f.loc[a]
        folds = json.loads(r["v32_gate_folds"])
        assert len(folds) == 5 and sum(x["n_val"] for x in folds) == int(r["n_train"])        # só treino
        assert {"delta_acc", "delta_fid", "delta"} <= set(folds[0])
        assert int(r["v32_gate_oracle_queries"]) > 0
        assert bool(r["v32_gate_accept"]) == bool(r["v32_gate_lcb"] > 0 and r["v32_gate_mean_delta"] > 0)
        if not r["v32_output_is_reloaded"]:                       # S2: saída idêntica ao Original equivalente
            assert r["v32_decision"] == "fallback_gate"
            assert np.array_equal(P[f"pred__{a}"], P[f"pred__{r['v32_fallback_arm']}"]), a
    aud = json.loads(f.loc["o_soft_bnd", "v32_boundary_audit"])
    assert aud["requested"] > 0 and aud["generated"] + aud["filled_by_standard_draw"] == aud["requested"]
    assert json.loads(f.loc["o_soft", "v32_boundary_audit"])["requested"] == 0


def test_ineligible_returns_equivalent_original_without_gate(monkeypatch):
    res = _run(monkeypatch, False, arms={"o_soft", "o_soft_bnd", "r", "r_bnd_grp"})
    f = res.frame().set_index("arm")
    for a, fb in (("r", "o_soft"), ("r_bnd_grp", "o_soft_bnd")):
        assert f.loc[a, "v32_decision"] == "fallback_ineligible" and int(f.loc[a, "v32_gate_oracle_queries"]) == 0
        assert np.array_equal(res.predictions[f"pred__{a}"], res.predictions[f"pred__{fb}"])


def test_report_rebuilds_from_raw_only(eligible_run, tmp_path):
    from validation.benchmark import report_v32 as RV
    from validation.benchmark.raw_store import write_unit
    write_unit(eligible_run, tmp_path, manifest_sha256="test", labels=[0, 1])
    df = RV.load_raw(tmp_path)
    f = eligible_run.frame().set_index("arm")
    for a in RV.ARMS:
        r = df[df["arm"] == a].iloc[0]
        for m in ("accuracy_real_labels", "fidelity_to_oracle", "node_count"):
            assert r[m] == f.loc[a, m], (a, m)
    c = RV.contrasts(df)
    d = c[(c["contraste"] == "R+bnd+grp − O_soft+bnd") & (c["métrica"] == "fid")]["média_datasets"].iloc[0]
    assert d == pytest.approx(f.loc["r_bnd_grp", "fidelity_to_oracle"] - f.loc["o_soft_bnd", "fidelity_to_oracle"])
    text = RV.render(tmp_path)
    assert "Leitura pré-registada" in text and "observed_only" in text and len(RV.hierarchy(df)) == 1
