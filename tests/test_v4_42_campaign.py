"""Executor, fila, commits e relatório da campanha 4.2."""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from validation.benchmark import eval_v4_41c as OLD, eval_v4_42 as V, report_v4_42 as RP

# Estrutura de execuções reais (semente 9001, fora da contagem), sem previsões nem métricas: o relatório testa-se com a forma verdadeira.
SHAPES = json.loads((Path(__file__).parent / "data" / "v4_42_shapes.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------ desenho
def test_design_matches_the_preregistration():
    n = {s: len(V.tasks(s)) for s in V.STUDIES}
    assert n == {"f1": 240, "f2": 200, "f3": 20} and sum(n.values()) == 460
    assert sum(t[1][1] == 1 for t in V.tasks("f2")) == 120
    assert [len(V.BASELINES + V.ARMS[s]) for s in V.STUDIES] == [14, 9, 13]
    f1, f2 = set(V.F1_SEEDS), {s for v in V.F2_SEEDS.values() for s in v}
    old = {s for v in OLD.SEEDS.values() for s in v} | set(OLD.COST_SEED.values())
    assert not (f1 & f2 or (f1 | f2) & old or V.COST_SEED in f1 | f2 | old)


def test_arm_recipes():
    o = {a: V.arm_options(a) for a in V.ARMS["f1"] + ("base_v1",)}
    assert (o["g"].oblique, o["g3a"].oblique, o["R"].oblique, o["R_perm1"].oblique, o["R_mlp"].oblique) == ("off", "free", "free+owl", "free+owl", "free+mlp")
    assert all(x.sampler == "gmm" for x in o.values())
    assert o["base"] == o["g3a_l"] and V.arm_params("base") == V.SOFT and V.arm_params("g3a_l") == {}
    assert o["base_v1"].sparse_leaf == "off" and V.arm_params("base_v1") == {**V.SOFT, "_ll": True}
    assert V.arm_params("r3b") == {} and o["r3b"].sparse_leaf == "off"


def test_only_the_ontology_arms_receive_owl_groups():
    from core.v4.semantics import V4Semantics
    owl, audit = V4Semantics(groups=((0, 1, 2), (3, 4, 5), (6, 7, 8)), source="owl"), {}
    sem = {a: V.arm_semantics(a, owl, 9, [1, 2, 3], audit) for a in V.ARMS["f1"]}
    assert {a for a, s in sem.items() if s is owl} == {"R", "r3b"} and sem["base"] is sem["R_mlp"] is None
    assert all(sem[f"R_perm{m}"].groups != owl.groups and sorted(map(len, sem[f"R_perm{m}"].groups)) == [3, 3, 3] for m in range(3))


def test_f2_rows_are_shuffled_and_reproducible():
    for cfg in ((400, 9, 3), (400, 1, 6)):
        X, y, n = V.make_f2(cfg, 9001)
        assert len(y) == n + 5000 and set(np.unique(y[:n])) == set(range(cfg[2]))
        assert abs(np.mean(y[:n] == 0) - np.mean(y[n:] == 0)) < 0.08
        assert np.array_equal(X, V.make_f2(cfg, 9001)[0])
    assert not np.allclose(V.make_f2((400, 1, 2), 9001)[0][:5], V.make_f2((400, 1, 2), 9002)[0][:5])


def test_holdout_is_inside_the_training_rows_and_equals_the_previous_campaigns():
    from sklearn.model_selection import train_test_split
    y = np.random.default_rng(0).integers(0, 3, 200)
    a, b = V.holdout_split(y, 42)
    rs = int(np.random.SeedSequence([42, 0xD1, 0x48]).generate_state(1)[0])
    t1, h = train_test_split(np.arange(200), train_size=0.75, stratify=y, random_state=rs)
    assert np.array_equal(a, np.sort(t1)) and np.array_equal(b, np.sort(h)) and not set(a) & set(b)


# ------------------------------------------------------------ fila e commits
def _mark(args):
    study, cfg, seed, out, _ = args
    p = Path(out) / f"{V.cfg_name(study, cfg)}_{seed}"
    t0 = time.time()
    time.sleep(0.15)
    if seed == 13:
        raise ValueError("de propósito")
    p.write_text(json.dumps([os.getpid(), t0, time.time()]))
    return 1.0, 9.0 if seed == 99 else 0.1


def _logger(lines):
    return lambda *a, **k: lines.append(" ".join(map(str, a)))


@pytest.mark.parametrize("heavy_first", [False, True])
def test_queue_uses_a_new_process_per_unit_and_one_heavy_unit_at_a_time(tmp_path, heavy_first):
    todo = [("f3", "iris", s) for s in range(4)] + [("f3", "digits", s) for s in range(3)]
    failed, stop = V.run_queue(todo, tmp_path, 3, heavy_first=heavy_first, worker=_mark, log=_logger([]))
    rec = {p.name: json.loads(p.read_text()) for p in tmp_path.iterdir()}
    assert not failed and stop is None and len(rec) == 7 and len({r[0] for r in rec.values()}) == 7
    heavy = sorted(r[1:] for k, r in rec.items() if k.startswith("digits"))
    assert all(heavy[i][1] <= heavy[i + 1][0] for i in range(2))
    assert V.pick(todo, [], heavy_first)[1] == ("digits" if heavy_first else "iris")
    assert V.pick([("f3", "digits", 1)], [("f3", "digits", 0)], heavy_first) is None


def test_queue_reports_failures_and_stops_at_the_memory_limit(tmp_path):
    lines = []
    failed, stop = V.run_queue([("f3", "iris", 13), ("f3", "iris", 1)], tmp_path, 1, worker=_mark, log=_logger(lines))
    assert failed == [("f3", "iris", 13)] and stop is None and any("FALHOU" in x for x in lines)
    failed, stop = V.run_queue([("f3", "wine", s) for s in (99, 1, 2)], tmp_path, 1, worker=_mark, log=_logger(lines))
    assert "9.0 GB" in stop and not (tmp_path / "wine_2").exists() and any("PARAGEM" in x for x in lines)
    failed, stop = V.run_queue([("f3", "breast_cancer", s) for s in (1, 2)], tmp_path, 1, worker=_mark, log=_logger(lines), max_hours=0)
    assert "0 h" in stop and not failed and (tmp_path / "breast_cancer_1").exists() and not (tmp_path / "breast_cancer_2").exists()


def test_peak_memory_is_measured_on_every_platform():
    before = V.peak_rss_gb()
    block = np.ones(40_000_000)                                         # 0,3 GB
    assert 0.02 < before < 60 and V.peak_rss_gb() >= max(before, block.nbytes / 1024 ** 3)


def _git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, encoding="utf-8", check=True).stdout


def test_committer_makes_one_commit_per_finished_unit_and_pushes(tmp_path):
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", "-b", "results/x", str(work))
    for k, v in (("user.email", "t@example.com"), ("user.name", "t"), ("commit.gpgsign", "false")):
        _git(work, "config", k, v)
    _git(work, "remote", "add", "origin", str(remote))
    (work / "outro.txt").write_text("fora")
    out = work / "res"
    for s in (1, 2):
        V.write_unit(V.unit_dir(out, "f3", "iris", s), {"seed": s})
    half = V.unit_dir(out, "f3", "iris", 3)
    half.mkdir(parents=True)
    (half / "result.json").write_text("{}")                             # sem índice: por concluir
    with pytest.raises(SystemExit):
        V.Committer(out, "results/outro")
    c = V.Committer(out, "results/x", "Trailer: sim")
    assert c.commit() == "2 commit(s)" and c.commit() == "0 commit(s)"
    log = _git(remote, "log", "--format=%s|%b", "results/x")
    assert log.count("(concluída)") == 2 and "Trailer: sim" in log
    files = _git(remote, "ls-tree", "-r", "--name-only", "results/x").split()
    assert len(files) == 4 and not any("seed3" in f or "outro" in f for f in files)
    _git(work, "remote", "set-url", "origin", str(tmp_path / "nao_existe"))
    V.write_unit(half.parent / "seed4", {"seed": 4})
    assert "push FALHOU" in c.commit()                                  # fica no commit local; não levanta erro


# ------------------------------------------------------------ relatório
def _fake(root, gains, skip=()):
    rng = np.random.default_rng(0)
    for study in V.STUDIES:
        for st, cfg, seed in V.tasks(study):
            name = V.cfg_name(st, cfg)
            if (name, seed) in skip:
                continue
            n = 1500
            y = rng.integers(0, 2, n)
            noise = {}

            def arm(a):
                g = gains.get((study, a), gains.get(a, 0.0))
                p, k = y.copy(), int(n * (0.30 - g + 0.01 * rng.standard_normal()))
                i = rng.choice(n, k, replace=False)
                p[i] = 1 - p[i]
                return V.encode(p)
            preds = {a: arm(a) for a in V.BASELINES + V.ARMS[study]}
            V.write_unit(V.unit_dir(root, study, name, seed), {**SHAPES[study], "unit": name, "seed": seed, "y_true": V.encode(y),
                                                               "oracle_pred": V.encode(y), "predictions": preds, **noise})


def _verdicts(text):
    return {c[2]: c[-1] for c in ([p.strip() for p in l.split("|")[:-1]] for l in text.splitlines()) if len(c) == 8 and c[2][:1] in "LSRC" and c[2][1:].isdigit()}


def test_real_shapes_cover_every_arm():
    for s in V.STUDIES:
        assert set(SHAPES[s]["trees"]) == set(V.ARMS[s]) and set(SHAPES[s]["rows"]) == set(V.BASELINES + V.ARMS[s])


def test_report_refuses_partial_data_then_applies_hypotheses_and_consequences(tmp_path):
    good = {"g": 0.0, "g3a": 0.02, "g3a_s": 0.04, "g3a_l": 0.04, "base": 0.08, "base_v1": 0.05, "R": 0.12, "R_mlp": 0.08, "r3b": 0.05}
    _fake(tmp_path / "a", good, skip={("iris", 42)})
    text = RP.report(tmp_path / "a")
    assert "F3: 19 de 20" in text and "INCOMPLETO" in text and "pp" not in text
    _fake(tmp_path / "b", good)
    text = RP.report(tmp_path / "b")
    v = _verdicts(text)
    assert set(v) == {"L1", "L2", "L3", "S1", "R1", "R2", "R3", "C1"}
    assert all(v[h] == "suportada" for h in ("L1", "L2", "L3", "S1", "R1", "R2", "R3")) and v["C1"] == "não suportada"
    assert "**Ontologia (3b):** o ganho ontológico mantém-se" in text and "**5a:** C1 não suportada" in text
    assert "Hierarquia conjunta com R como Reloaded (todas as 240 unidades)" in text


def test_report_stops_each_family_at_the_first_failure(tmp_path):
    _fake(tmp_path, {"base": 0.0, "base_v1": -0.05, "R": 0.0, "R_mlp": -0.05})
    v = _verdicts(RP.report(tmp_path))
    assert v["L1"] == "não suportada" and v["L2"] == v["L3"] == "não testada (descritivo)"
    assert v["R1"] == "não suportada" and v["R3"] == "não testada (descritivo)"


def test_scores_and_guard_rule():
    r = {"y_true": "0,0,0,1", "oracle_pred": "0,0,1,1", "predictions": {"a": "0,0,0,0"}}
    assert np.allclose(RP.scores(r)["a"], [75, 50, 50])
    st = lambda acc, fid, ba: {"lcb": np.array([acc, fid, ba], dtype=float)}
    assert RP.passes(st(-3, 0.1, -0.9), "guard") and not RP.passes(st(3, 0.1, -1.1), "guard") and not RP.passes(st(3, -0.1, 0), "guard")
    assert RP.passes(st(0.1, 0.1, -9), "gain") and not RP.passes(st(0.1, -0.1, 9), "gain")


def test_consequences_table():
    hs = ("L1", "L2", "L3", "S1", "R1", "R2", "R3", "C1")
    all_ok, ni = dict.fromkeys(hs, True), dict.fromkeys(RP.NONINFERIORITY, True)
    c = lambda **k: RP.consequences({**all_ok, **k}, ni)
    assert c()["Folhas v2"] == "entram na base v4, nos dois lados"
    assert "só com desequilíbrio < 3:1" in c(L2=False, L3=False)["Folhas v2"] and "desligadas" in c(L1=False)["Folhas v2"]
    assert "fica desligado" in c(S1=False)["O_soft(0,5)"] and "4.1-c" in c(R2=False)["Ontologia (3b)"] and "R3" in c(R3=False)["Ontologia (3b)"]
    bad = RP.consequences(all_ok, dict.fromkeys(ni, False))
    assert all("não entra na base" in v for v in bad.values())


def test_report_detects_tampering(tmp_path):
    d = V.unit_dir(tmp_path, "f3", "iris", 42)
    V.write_unit(d, {"a": 1})
    (d / "result.json").chmod(0o644)
    (d / "result.json").write_text('{"a": 2}')
    with pytest.raises(RuntimeError, match="bruto alterado"):
        RP.load(tmp_path, "f3")
    assert hashlib.sha256(b'{"a": 1}').hexdigest() in (d / "UNIT_SHA256.json").read_text()
