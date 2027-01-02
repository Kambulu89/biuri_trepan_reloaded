"""Campanha DEV da v4.5: desenho, executor, congelamento e decisão. Nenhuma semente da campanha é usada para treinar."""
import json

import numpy as np
import pytest

from validation.v5 import eval_dev as E, report_dev as RP


def test_design_matches_the_preregistration():
    t = E.tasks()
    assert len(t) == len(set(t)) == 220 and E.COST_SEED not in E.SEEDS and E.SEEDS == tuple(range(9101, 9111))
    assert {p for g in "ABC" for p in E.GROUPS[g]} == set(E.DEV_PROBLEMS)
    assert [s for *_, s in t] == sorted(s for *_, s in t)                              # uma semente completa de cada vez
    text = E.PREREG.read_text(encoding="utf-8")
    assert all(p in text for g in E.GROUPS.values() for p in g) and all(f"`{a}`" in text for a in E.ARMS)


def test_arms_switch_on_exactly_their_fronts():
    on = lambda a: {k for k, v in {"f1_blocks": E.arm_options(a).sampler == "gmm_blocks", "f2_refine": E.arm_options(a).refinement,
                                   "f2_soft": E.arm_options(a).soft_leaves == "shrunk"}.items() if v}
    assert on("base_v4") == on("v4_nodes") == set() and on("v45") == set(RP.OWN)
    assert all(on(a) == {a} for a in RP.OWN) and all(on(c) == set(f) for c, f in E.COMBOS.items())


@pytest.fixture()
def fast(monkeypatch):
    import core.as_trepan as AT
    from test_agnosticism_contract import fast_cfg
    monkeypatch.setattr(AT, "as_trepan_config", lambda seed: fast_cfg(seed=seed))
    monkeypatch.setattr(E, "check_freeze", lambda: "h")
    monkeypatch.setattr(E, "EVAL_ROWS", 300)


def test_one_synthetic_unit_from_the_generator_to_the_stored_predictions(fast, tmp_path):
    secs, rss = E.run_unit(("main", "onehot", 200, E.COST_SEED, str(tmp_path)))
    d = E.unit_dir(tmp_path, "main", "onehot", 200, E.COST_SEED)
    rec = json.loads((d / "result.json").read_text(encoding="utf-8"))
    assert secs > 0 and rec["evaluation"] == "independent_rows" and len(rec["y_true"].split(",")) == 300
    assert set(rec["predictions"]) == set(E.BASELINES + E.ARMS) and set(rec["trees"]) == set(E.ARMS)
    s = RP.scores(rec)
    assert s["mlp_original"][1] == 100
    for a in rec["predictions"]:                                                       # o relatório recalcula o que o executor mediu
        assert s[a][0] == pytest.approx(100 * rec["rows"][a]["accuracy_real_labels"])
        if a != "mlp_original":
            assert s[a][1] == pytest.approx(100 * rec["rows"][a]["fidelity_to_oracle"])
    assert E.run_unit(("main", "onehot", 200, E.COST_SEED, str(tmp_path))) == (None, 0.0)
    E.run_unit(("f1_soft", "onehot", 200, E.COST_SEED, str(tmp_path)))                 # a combinação repete a mesma v4 e o mesmo MLP
    combo = json.loads((E.unit_dir(tmp_path, "f1_soft", "onehot", 200, E.COST_SEED) / "result.json").read_text(encoding="utf-8"))
    assert combo["oracle_id"] == rec["oracle_id"] and all(combo["predictions"][a] == rec["predictions"][a] for a in E.BASELINES + ("base_v4",))


def test_real_data_never_touch_the_external_test(fast, tmp_path, monkeypatch):
    from core.benchmark.splits import make_splits
    seen = {}
    original = E.make_runner

    def spy(*a, **k):
        runner = original(*a, **k)
        run = runner.run

        def wrapped(ds, onto):
            r = run(ds, onto)
            seen.update(y=np.asarray(ds.y), splits=r.splits, pred=r.predictions)
            return r
        runner.run = wrapped
        return runner
    monkeypatch.setattr(E, "make_runner", spy)
    E.run_unit(("main", "iris", None, E.COST_SEED, str(tmp_path)))
    rec = json.loads((E.unit_dir(tmp_path, "main", "iris", None, E.COST_SEED) / "result.json").read_text(encoding="utf-8"))
    outer = make_splits(seen["y"], scheme="holdout", seeds=(E.COST_SEED,), test_size=0.25)[0]
    used = set(int(i) for i in seen["pred"]["test_row_index"])
    assert rec["evaluation"] == "holdout_inside_train" and used and used <= set(outer.train_idx.tolist()) and not used & set(outer.test_idx.tolist())


def test_nothing_runs_or_reports_without_an_intact_freeze(tmp_path, monkeypatch):
    f = tmp_path / "codigo.py"
    f.write_bytes(b"a = 1\n")
    monkeypatch.setattr("validation.benchmark.eval_v4_44.ROOT", tmp_path)              # raiz dos caminhos em ``file_hashes``
    monkeypatch.setattr(E, "FREEZE", tmp_path / "C.json")
    monkeypatch.setattr(E, "frozen_files", lambda: [f])
    for call in (lambda: E.main(["run", "--out", str(tmp_path)]), lambda: RP.report(tmp_path), lambda: E.run_unit(("main", "onehot", 400, 1, str(tmp_path)))):
        with pytest.raises(SystemExit, match="não congelada"):
            call()
    E.write_freeze()
    E.check_freeze()
    with pytest.raises(SystemExit, match="não se reescreve"):
        E.write_freeze()
    with pytest.raises(SystemExit, match="INCOMPLETO: faltam 220"):
        RP.report(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(E, "SEEDS", (1,))
        with pytest.raises(SystemExit, match="seeds"):
            E.check_freeze()
    f.write_bytes(b"a = 2\n")
    with pytest.raises(SystemExit, match="codigo.py"):
        E.check_freeze()


def _worker(args):
    if args[1] == "onehot":
        raise ValueError("erro de código")
    return 1.0, 0.1


def test_the_first_failure_stops_new_launches(tmp_path):
    lines = []
    todo = [("main", p, 400, 1) for p in ("mixed", "onehot", "regions_k3", "regions_k5")]
    failed, stop = E.run_campaign(todo, tmp_path, 1, worker=_worker, log=lambda m, **k: lines.append(m))
    assert failed == [todo[1]] and stop and "2 por lançar" in lines[-1] and len(lines) == 3
    assert "erro de código" in (tmp_path / "falhas.log").read_text(encoding="utf-8")
    assert E.run_campaign([todo[0]], tmp_path, 1, worker=_worker, log=lambda *a, **k: None) == ([], None)


# ------------------------------------------------------------ decisão, com brutos fabricados
def fabricate(root, gain, seconds=None, stage="main", arms=E.ARMS, skip=None):
    """Acertos por braço e grupo: 700 em 1000 mais ``gain[braço][grupo]`` (décimas de pp), com uma variação por semente."""
    for name, n, seed in E.tasks():
        if (name, n, seed) == skip:
            continue
        g = next(k for k, v in E.GROUPS.items() if name in v)
        wobble = 2 * (seed % 5)
        pred = {a: np.r_[np.zeros(700 + wobble + gain.get(a, {}).get(g, 0), int), np.ones(1000, int)][:1000] for a in E.BASELINES + tuple(arms)}
        zero = E.encode(np.zeros(1000, int))
        E.write_unit(E.unit_dir(root, stage, name, n, seed), {
            "study": stage, "unit": E.config_name(name, n), "problem": name, "seed": seed, "freeze_sha256": "h", "oracle_id": "o", "y_true": zero, "oracle_pred": zero,
            "predictions": {a: E.encode(p) for a, p in pred.items()},
            "trees": {a: {"seconds": (seconds or {}).get(a, 1.0), "nodes": 5} for a in arms}})


ALL = {"f1_blocks": {"A": 20}, "f2_refine": {"B": 20}, "f2_soft": {"B": 20}, "v45": {"A": 20, "B": 20}}


@pytest.mark.parametrize("gain, seconds, passed, decision", [
    (ALL, {}, ["f1_blocks", "f2_refine", "f2_soft"], ("v45", None)),
    (dict(ALL, f2_soft={}), {}, ["f1_blocks", "f2_refine"], (None, "f1_refine")),                    # sem ganho
    (dict(ALL, f2_soft={"B": 20, "C": -10}), {}, ["f1_blocks", "f2_refine"], (None, "f1_refine")),   # perde 1 pp noutro grupo: o limite não fica acima
    (dict(ALL, v4_nodes={"B": 20}), {}, ["f1_blocks", "f2_soft"], (None, "f1_soft")),                # o ganho era só de ter mais nós
    (ALL, {"f2_refine": 2.1}, ["f1_blocks", "f2_soft"], (None, "f1_soft")),                          # tempo acima de 2×
    (dict(ALL, v45={"D": -20}), {}, ["f1_blocks", "f2_refine", "f2_soft"], (None, None)),            # as três passam, a v4.5 junta não
    ({"f2_soft": {"B": 20}}, {}, ["f2_soft"], ("f2_soft", None)),
    ({}, {}, [], (None, None))])
def test_the_decision_follows_the_preregistered_rules(tmp_path, monkeypatch, gain, seconds, passed, decision):
    monkeypatch.setattr(RP, "check_freeze", lambda: "h")
    fabricate(tmp_path, gain, seconds)
    _, _, got, choice = RP.outcome(RP.load(tmp_path))
    assert (got, choice) == (passed, decision)
    assert "## Decisão" in RP.report(tmp_path)


def test_partial_foreign_or_altered_results_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(RP, "check_freeze", lambda: "h")
    last = E.tasks()[-1]
    fabricate(tmp_path, ALL, skip=last)
    with pytest.raises(SystemExit, match="faltam 1 de 220"):
        RP.report(tmp_path)
    fabricate(tmp_path / "b", ALL)
    monkeypatch.setattr(RP, "check_freeze", lambda: "outro")
    with pytest.raises(SystemExit, match="outro congelamento"):
        RP.report(tmp_path / "b")
    monkeypatch.setattr(RP, "check_freeze", lambda: "h")
    f = E.unit_dir(tmp_path / "b", "main", *last) / "result.json"
    f.chmod(0o644)
    f.write_bytes(f.read_bytes() + b" ")
    with pytest.raises(SystemExit, match="alterado"):
        RP.report(tmp_path / "b")


def test_only_the_combination_the_report_asks_for_is_accepted(tmp_path, monkeypatch):
    for m in (RP, E):
        monkeypatch.setattr(m, "check_freeze", lambda: "h")
    fabricate(tmp_path, dict(ALL, f2_soft={}))
    with pytest.raises(SystemExit, match="não pede"):
        E.main(["run", "--out", str(tmp_path), "--combo", "f1_soft"])
    with pytest.raises(SystemExit, match="não pede"):
        RP.report(tmp_path, "f1_soft")
    with pytest.raises(SystemExit, match="faltam 220"):
        RP.report(tmp_path, "f1_refine")
    fabricate(tmp_path, {"f1_refine": {"A": 20, "B": 20}}, stage="f1_refine", arms=("base_v4", "f1_refine"))
    assert "**APROVADA**" in RP.report(tmp_path, "f1_refine")
