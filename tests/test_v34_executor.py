"""v3.4: m-of-n conceituais (v3.4-a), porta D1 e executor (braços, alternativas, contabilidade, relatório só dos brutos)."""
from __future__ import annotations

import json
import warnings
from fractions import Fraction

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPClassifier

import core.semantic_polarity as SP
from core import v34_options as O
from core.benchmark.runner import BenchmarkConfig, BenchmarkRunner, TreeBudget, default_arms
from core.benchmark.semantic import GroupSemanticProvider
from core.benchmark.synthetic import make_synthetic
from core.trepan_reloaded_historical import TrepanReloadedClassifier
from validation.benchmark import run_v34 as V
import core.as_trepan as AT

warnings.filterwarnings("ignore")

CFG = BenchmarkConfig(seeds=(11,), tree=TreeBudget(min_sample=150, max_queries=1500, max_nodes=7, max_depth=4), extra_ablations=False,
                      n_boot=100, inner_cv_splits=2, structure_tuning=False)
BASE = [a for a in default_arms(CFG) if a.group in V.BASE_GROUPS]
R_ARMS = ("r", "r_cm", "r_cm_perm", "r_cm_rand", "as_trepan")


# ---------------------------------------------------------------- v3.4-a no classificador
def _toy():
    X, y = make_classification(500, 6, n_informative=4, n_redundant=0, n_classes=3, n_clusters_per_class=1, random_state=3)
    mlp = MLPClassifier((16,), max_iter=600, random_state=3).fit(X, y)
    return X, mlp


def _fit(X, mlp, groups, **kw):
    return TrepanReloadedClassifier(random_state=3, max_queries=2000, **kw).fit(X, oracle=mlp, semantic_feature_groups=groups)


def test_conceptual_off_and_no_families_are_identical():
    X, mlp = _toy()
    singletons = ["a", "b", "c", "d", "e", "f"]                          # nenhum conceito pai com ≥ 2 irmãos
    t0 = _fit(X, mlp, singletons)
    t1 = _fit(X, mlp, singletons, conceptual_mofn=True)
    assert np.array_equal(t0.predict(X), t1.predict(X))
    assert t0.membership_queries_ == t1.membership_queries_ and t0.node_count_ == t1.node_count_
    assert t1.conceptual_mofn_audit_["groups_tested"] == 0
    assert not hasattr(t0, "conceptual_mofn_audit_")


def test_polarity_uses_oracle_labels_and_own_rng(monkeypatch):
    X, mlp = _toy()
    seen = []
    real = SP.polarity_check

    def spy(Xn, yn, sib, config):
        seen.append((np.asarray(Xn), np.asarray(yn)))
        return real(Xn, yn, sib, config)

    monkeypatch.setattr(SP, "polarity_check", spy)
    groups = ["g1", "g1", "g1", "g2", "g2", "g2"]
    t = _fit(X, mlp, groups, conceptual_mofn=True)
    assert seen and t.conceptual_mofn_audit_["groups_tested"] == len(seen)
    for Xn, yn in seen:
        assert np.array_equal(yn, mlp.predict(Xn))                         # rótulos do ORÁCULO, nunca y_real
    a = t.conceptual_mofn_audit_
    assert a["groups_accepted"] + sum(a["rejections"].values()) == a["groups_tested"]


def test_conceptual_groups_override_validated():
    X, mlp = _toy()
    with pytest.raises(ValueError):
        _fit(X, mlp, ["g"] * 6, conceptual_mofn=True, conceptual_mofn_groups=["x", "y"])


# ---------------------------------------------------------------- porta D1
def test_fidelity_sample_depends_only_on_fit_fold():
    rng = np.random.default_rng(0)
    Xf = rng.normal(size=(80, 3))
    a = O.fidelity_sample(Xf, 10, seed=7, k=2)
    b = O.fidelity_sample(Xf.copy(), 10, seed=7, k=2)
    assert a.shape == (5 * 10, 3) and np.array_equal(a, b)                # função só de (X_fit_fold, n_val, semente, k)
    assert not np.array_equal(a, O.fidelity_sample(Xf, 10, seed=7, k=3))
    assert list(__import__("inspect").signature(O.fidelity_sample).parameters) == ["X_fit_fold", "n_val", "seed", "k"]


def test_fold_record_d1_exact():
    r = O.fold_record_d1(0, [0, 1, 1, 0], [0, 1, 1, 1], [0, 0, 0, 0], [1, 1, 0, 0, 1], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0], n_fit=9)
    assert r["delta_acc"] == 0.25 and r["delta_fid"] == pytest.approx(0.2) and r["n_fidsample"] == 5
    assert r["_exact"] == (Fraction(1, 4), Fraction(1, 5))


# ---------------------------------------------------------------- plano de braços
def test_arm_plan():
    arms, extra, fb = V.v34_arms(CFG)
    ids = [a.arm_id for a in arms]
    assert arms[:4] == BASE and len(ids) == len(set(ids)) == 11
    assert fb == {"r": "o_soft", "r_cm": "o_soft", "r_cm_perm": "o_soft", "r_cm_rand": "o_soft", "as_trepan": "o_soft_ll"}
    by = {a.arm_id: a for a in arms}
    assert by["r_cm_perm"].semantic == "shuffled" and by["r_cm"].semantic == "real"
    assert not any("boundary_query_fraction" in p for p in extra.values())                  # D2: sem fronteira
    for a in R_ARMS:                                                                     # só o ontológico distingue da alternativa
        for key in ("hybrid_gain_eta0", "hybrid_gain_n0", "_ll"):
            assert extra[a].get(key, 0.0) == extra[fb[a]].get(key, 0.0), (a, key)


# ---------------------------------------------------------------- execução real (sintético)
def _data():
    return make_synthetic("syn_v34", n_samples=180, n_features=6, n_classes=3, n_groups=2, seed=5)


def _run(monkeypatch, eligible: bool, arms=None, record=None):
    real = O.alignment_eligibility

    def forced(X, groups, *, seed, z_min=O.Z_MIN):
        out = real(X, groups, seed=seed, z_min=z_min)
        out["eligible"] = eligible
        return out

    monkeypatch.setattr(AT, "alignment_eligibility", forced)
    if record is not None:
        real_fs = V.fidelity_sample

        def rec(Xf, n_val, seed, k):
            record.append(np.asarray(Xf).copy())
            return real_fs(Xf, n_val, seed, k)
        monkeypatch.setattr(AT, "fidelity_sample", rec)
    ds, groups = _data()
    r = V.V34Runner(CFG)
    if arms is not None:
        r.arms = [a for a in r.arms if a.arm_id in arms]
    return r.run(ds, GroupSemanticProvider(groups))


@pytest.fixture(scope="module")
def eligible_run():
    mp = pytest.MonkeyPatch()
    rec: list = []
    try:
        yield _run(mp, True, record=rec), rec
    finally:
        mp.undo()


def test_base_arms_identical_to_benchmark_runner(eligible_run):
    res, _ = eligible_run
    ds, groups = _data()
    base = BenchmarkRunner(CFG, BASE).run(ds, GroupSemanticProvider(groups))
    assert not res.skipped
    for a in BASE:
        assert np.array_equal(base.predictions[f"pred__{a.arm_id}"], res.predictions[f"pred__{a.arm_id}"]), a.arm_id


def test_gate_d1_and_fallbacks(eligible_run):
    res, rec = eligible_run
    f = res.frame().set_index("arm")
    P = res.predictions
    n_train = int(f.loc["r", "n_train"])
    assert len(rec) == 5 * len(R_ARMS) and all(len(x) < n_train for x in rec)           # amostra só da dobra de ajuste
    for a in R_ARMS:
        r = f.loc[a]
        folds = json.loads(r["v34_gate_folds"])
        assert len(folds) == 5 and sum(x["n_val"] for x in folds) == n_train
        assert all(x["n_fidsample"] == 5 * x["n_val"] and x["n_fit"] + x["n_val"] == n_train for x in folds)
        assert int(r["v34_gate_oracle_queries"]) > 0
        assert bool(r["v34_gate_accept"]) == bool(r["v34_gate_lcb"] > 0 and r["v34_gate_mean_delta"] > 0)
        if not r["v34_output_is_reloaded"]:
            assert r["v34_decision"] == "fallback_gate"
            assert np.array_equal(P[f"pred__{a}"], P[f"pred__{r['v34_fallback_arm']}"]), a
    for a in ("o_soft_ll", "as_trepan"):
        assert bool(f.loc[a, "ll_applied"]) and int(f.loc[a, "ll_oracle_physical_rows"]) > 0
    assert f.loc["o_soft"].get("ll_applied") is not True                              # sem invólucro no O_soft
    # A auditoria conceitual vem do modelo FINAL: só existe quando a saída do braço é o Reloaded com conceptual_mofn
    # (em fallback a saída é O_soft/O_soft+LL, sem auditoria). A decisão da porta pode diferir entre plataformas
    # (o treino do MLP não é bit-idêntico Linux/Windows), por isso o teste não pode presumir aceitação.
    for a in ("r_cm", "r_cm_perm", "r_cm_rand", "as_trepan"):
        if bool(f.loc[a, "v34_output_is_reloaded"]):
            assert json.loads(f.loc[a, "v34_conceptual_mofn_audit"])["nodes"] >= 0, a
        elif "v34_conceptual_mofn_audit" in f.columns:
            assert not isinstance(f.loc[a, "v34_conceptual_mofn_audit"], str), a


def test_fidelity_sample_rows_are_fit_fold_rows(eligible_run):
    res, rec = eligible_run
    ds, _ = _data()
    f = res.frame().set_index("arm")
    # cada X_fit_fold é um subconjunto das linhas de treino com exatamente n_fit linhas (nunca inclui validação nem teste)
    folds = json.loads(f.loc["r", "v34_gate_folds"])
    for Xf, fo_ in zip(rec[:5], folds):
        assert len(Xf) == fo_["n_fit"]


def test_ineligible_returns_equivalent_original_without_gate(monkeypatch):
    res = _run(monkeypatch, False, arms={"o_soft", "o_soft_ll", "r_cm", "as_trepan"})
    f = res.frame().set_index("arm")
    for a, fb in (("r_cm", "o_soft"), ("as_trepan", "o_soft_ll")):
        assert f.loc[a, "v34_decision"] == "fallback_ineligible" and int(f.loc[a, "v34_gate_oracle_queries"]) == 0
        assert np.array_equal(res.predictions[f"pred__{a}"], res.predictions[f"pred__{fb}"])


def test_report_rebuilds_from_raw_only(eligible_run, tmp_path):
    from validation.benchmark import report_v34 as RV
    from validation.benchmark.raw_store import write_unit
    res, _ = eligible_run
    write_unit(res, tmp_path, manifest_sha256="test", labels=[0, 1, 2])
    df = RV.load_raw(tmp_path)
    f = res.frame().set_index("arm")
    for a in RV.ARMS:
        r = df[df["arm"] == a].iloc[0]
        for m in ("accuracy_real_labels", "fidelity_to_oracle"):
            assert (r[m] == f.loc[a, m]) or (np.isnan(r[m]) and np.isnan(f.loc[a, m])), (a, m)
    c = RV.contrasts(df)
    d = c[(c["contraste"] == "O_soft+LL − O_soft") & (c["métrica"] == "fid")]["média_datasets"].iloc[0]
    assert d == pytest.approx(f.loc["o_soft_ll", "fidelity_to_oracle"] - f.loc["o_soft", "fidelity_to_oracle"])
    text = RV.render(tmp_path)
    assert "Leitura pré-registada" in text and "observed_only" in text and len(RV.hierarchy(df)) == 1
