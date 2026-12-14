"""Executor da ablação v3.1: braços do benchmark inalterados, parâmetros v3.1 só nos braços novos e porta contra λ = 0 só no treino."""
from __future__ import annotations

import json

import numpy as np
import pytest

from core.benchmark.runner import BenchmarkConfig, BenchmarkRunner, TreeBudget, default_arms
from core.benchmark.semantic import GroupSemanticProvider
from core.benchmark.synthetic import make_synthetic
from validation.benchmark import run_v31 as V

CFG = BenchmarkConfig(seeds=(11,), tree=TreeBudget(min_sample=150, max_queries=1500, max_nodes=7, max_depth=4), extra_ablations=False,
                      n_boot=100, inner_cv_splits=2, structure_tuning=False)
BASE = [a for a in default_arms(CFG) if a.group in V.BASE_GROUPS]
GATED = ("r_soft_e05", "r_soft_perm_e05", "r_soft_e10", "r_soft_perm_e10")


def test_arm_plan_matches_the_preregistration():
    arms, extra, gated = V.v31_arms(CFG)
    ids = [a.arm_id for a in arms]
    assert arms[:4] == BASE and len(ids) == len(set(ids)) == 10
    assert set(gated) == set(GATED)
    for a in GATED:                                     # λ = 0 = o MESMO modelo (mesmos parâmetros v3.1) com semantic_lambda = 0
        assert extra[gated[a]] == dict(extra[a], semantic_lambda=0.0)
    by_id = {a.arm_id: a for a in arms}
    for tag, eta0 in (("e05", 0.5), ("e10", 1.0)):
        assert by_id[f"o_soft_{tag}"].family == "trepan_original" and by_id[f"o_soft_{tag}"].tree_space == "orig"
        assert extra[f"o_soft_{tag}"] == {"hybrid_gain_eta0": eta0, "hybrid_gain_n0": None}
        for a_id, sem in ((f"r_soft_{tag}", "real"), (f"r_soft_perm_{tag}", "shuffled")):
            a = by_id[a_id]
            assert (a.family, a.tree_space, a.semantic, a.calibration, a.lambda_cap) == ("trepan_reloaded", "enr", sem, "bounded", 0.40)
            assert extra[a_id] == {"hybrid_gain_eta0": eta0, "hybrid_gain_n0": None,
                                   "semantic_lambda_schedule": "depth_decay", "semantic_lambda_gamma": 0.7}
    assert not any(k in extra for k in ("mlp_original", "c45", "trepan_original", "reloaded_owl_full"))
    assert all(a.arm_id in extra for a in arms[4:])


def test_gate_folds_only_partition_the_training_rows():
    y = np.repeat([0, 1, 2], [10, 8, 6])
    folds, strat = V.gate_folds(y, 3)
    assert strat and len(folds) == 3
    assert sorted(np.concatenate([va for _, va in folds]).tolist()) == list(range(len(y)))
    for tr, va in folds:
        assert not set(tr) & set(va)
    folds2, _ = V.gate_folds(y, 3)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, folds2))          # determinístico
    _, strat_small = V.gate_folds(np.array([0, 0, 0, 0, 1, 1]), 3)                     # classe com < K linhas ⇒ KFold
    assert strat_small is False


def _data():
    return make_synthetic("syn_v31", n_samples=180, n_features=6, n_classes=2, n_groups=2, seed=5)


@pytest.fixture(scope="module")
def runs():
    ds, groups = _data()
    base = BenchmarkRunner(CFG, BASE).run(ds, GroupSemanticProvider(groups))
    ext = V.V31Runner(CFG).run(ds, GroupSemanticProvider(groups))
    return base, ext


def test_benchmark_arms_identical_to_the_benchmark_runner(runs):
    base, ext = runs
    assert not ext.skipped
    for a in BASE:
        assert np.array_equal(base.predictions[f"pred__{a.arm_id}"], ext.predictions[f"pred__{a.arm_id}"]), a.arm_id
    fb, fe = base.frame().set_index("arm"), ext.frame().set_index("arm")
    for a in BASE:
        for c in ("accuracy_real_labels", "fidelity_to_oracle", "node_count", "oracle_id", "oracle_queries"):
            x, y = fb.loc[a.arm_id, c], fe.loc[a.arm_id, c]
            assert (x == y) or (x != x and y != y), (a.arm_id, c)


def test_gate_is_recorded_and_consistent(runs):
    _, ext = runs
    f = ext.frame().set_index("arm")
    for a in GATED:
        r = f.loc[a]
        assert bool(r["v31_gate_use_lambda0"]) == bool(r["v31_gate_score_r_soft"] < r["v31_gate_score_lambda0"])
        assert r["v31_semantic_lambda_effective"] == (0.0 if r["v31_gate_use_lambda0"] else 1.0)
        folds = json.loads(r["v31_gate_folds"])
        assert len(folds) == 3 and sum(x["n_val"] for x in folds) == int(r["n_train"])       # só linhas de treino
        assert int(r["v31_gate_oracle_queries"]) > 0                                        # consultas da porta contabilizadas
    scopes = ext.semantic_report[0]["work"]["oracle_query_samples_per_scope"]
    assert any(k.startswith("gate::r_soft_e05::k") for k in scopes) and any(k.startswith("gate::r_soft_e05::lambda0::k") for k in scopes)


@pytest.mark.parametrize("forced", [True, False])
def test_forced_gate_decision_selects_the_right_model(monkeypatch, forced):
    from core import trepan_reloaded_historical as H
    ds, groups = _data()
    real_gate, real_init, lams = V.V31Runner._gate, H.TrepanReloadedClassifier.__init__, []

    def fake(self, spec, *a, **k):
        g = real_gate(self, spec, *a, **k)
        g["use_lambda0"] = forced
        return g

    def spy(self, *a, **k):
        lams.append(k.get("semantic_lambda", 1.0))
        real_init(self, *a, **k)

    monkeypatch.setattr(V.V31Runner, "_gate", fake)
    monkeypatch.setattr(H.TrepanReloadedClassifier, "__init__", spy)
    r = V.V31Runner(CFG)
    r.arms = [x for x in r.arms if x.arm_id == "r_soft_e05"]
    res = r.run(ds, GroupSemanticProvider(groups))
    assert not res.skipped
    assert lams[:6] == [1.0, 0.0] * 3                   # porta: R_soft e λ = 0 em cada uma das K = 3 dobras
    assert lams[-1] == (0.0 if forced else 1.0) and len(lams) == 7


def test_report_rebuilds_from_raw_only(runs, tmp_path):
    from validation.benchmark.raw_store import write_unit
    from validation.benchmark import report_v31 as RV
    _, ext = runs
    write_unit(ext, tmp_path, manifest_sha256="test", labels=[0, 1])
    df = RV.load_raw(tmp_path)
    f = ext.frame().set_index("arm")
    for a in RV.ARMS:
        r = df[df["arm"] == a].iloc[0]
        for m in ("accuracy_real_labels", "fidelity_to_oracle", "node_count"):
            assert r[m] == f.loc[a, m], (a, m)
    c = RV.contrasts(df)
    d = c[(c["contraste"] == "R_soft(0,5) − O_soft(0,5)") & (c["métrica"] == "acc")]["média_datasets"].iloc[0]
    assert d == pytest.approx(f.loc["r_soft_e05", "accuracy_real_labels"] - f.loc["o_soft_e05", "accuracy_real_labels"])
    text = RV.render(tmp_path)
    assert "Leitura pré-registada" in text and "observed_only" in text and len(RV.hierarchy(df)) == 2
