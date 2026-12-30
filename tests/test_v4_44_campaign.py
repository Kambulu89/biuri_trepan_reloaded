"""Executor e relatório da confirmação 4.4, só com dados fabricados: nenhum dataset confirmatório é aberto."""
import itertools
import json

import numpy as np
import pytest
from scipy.stats import rankdata, wilcoxon

from validation.benchmark import eval_v4_42 as OLD, eval_v4_44 as V, report_v4_44 as RP
from validation.confirm import loader as L


# ------------------------------------------------------------ desenho
def test_design_matches_the_preregistration():
    assert len(V.DATASETS) == len(set(V.DATASETS)) == 12 and len(set(V.SEEDS)) == 10
    assert all(len(V.tasks(f)) == 120 for f in V.FAMILIES)
    assert not {"occupancy_detection", "statlog_german_credit", "mushroom"} & set(V.DATASETS)
    text = V.PREREG.read_text(encoding="utf-8")
    assert all(f"`{d}`" in text for d in V.DATASETS)
    assert V.COST_SEED not in V.SEEDS


def test_base_is_the_arm_chosen_in_the_previous_campaign():
    assert V.arm_options("base_v4") == OLD.arm_options("g3a_l")
    assert V.arm_options("v4_owl").oblique == V.arm_options("v4_perm2").oblique == "free+owl" and V.arm_options("v4_mlp").oblique == "free+mlp"
    assert V.ARMS["p"] == ("base_v4",)                                              # a família P não depende de nenhuma ontologia


def test_only_the_ontology_arm_receives_the_owl_groups():
    from core.v4.semantics import V4Semantics
    owl, audit = V4Semantics(groups=((0, 1, 2), (3, 4, 5), (6, 7, 8)), source="owl"), {}
    sem = {a: V.arm_semantics(a, owl, 9, [1, 2, 3], audit) for a in V.ARMS["s"]}
    assert [a for a, s in sem.items() if s is owl] == ["v4_owl"] and sem["base_v4"] is sem["v4_mlp"] is None
    assert all(sem[a].groups != owl.groups for a in V.PERMS)
    assert not V.arm_semantics("v4_perm0", V4Semantics(source="owl"), 9, [1, 2, 3], {}).groups


# ------------------------------------------------------------ dados
def test_subsample_is_stratified_deterministic_and_keeps_small_classes():
    y = np.random.default_rng(0).permutation(np.repeat([0, 1, 2], [9000, 2970, 30]))
    k = V.subsample(y, "a")
    n = np.bincount(y[k])
    assert len(k) == len(set(k)) == 5000 and np.all(np.diff(k) > 0) and n[2] == 30 and abs(n[0] / n[1] - 9000 / 2970) < 0.05
    assert np.array_equal(k, V.subsample(y, "a")) and not np.array_equal(k, V.subsample(y, "b"))
    assert np.array_equal(V.subsample(y[:4000], "a"), np.arange(4000))


@pytest.fixture()
def fake_confirm(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    d = tmp_path / "confirm" / "um"
    (d / "raw").mkdir(parents=True)
    a, b, c = rng.normal(size=160), rng.normal(size=160), rng.integers(0, 3, 160)
    cls = np.where(a + 0.7 * b + (c == 2) > 0.3, "sim", "nao")
    (d / "raw" / "x.csv").write_text("".join(f"{i:.5f},{1e6 * j:.2f},{'pqr'[k]},7,{z}\n" for i, j, k, z in zip(a, b, c, cls)), encoding="utf-8")
    meta = {"dataset_id": "um", "files": [{"path": "raw/x.csv", "sha256": L.sha256_file(d / "raw" / "x.csv")}],
            "format": {"delimiter": ",", "header": False, "columns": ["a", "b", "c", "e", "y"]}, "target": {"name": "y", "classes": ["nao", "sim"]},
            "features": [{"name": "a", "kind": "numeric"}, {"name": "b", "kind": "numeric"}, {"name": "c", "kind": "nominal", "levels": ["p", "q", "r", "nunca_visto"]}, {"name": "e", "kind": "numeric"}]}
    (d / "dictionary.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(L.load_confirm, "__defaults__", (tmp_path / "confirm",))
    monkeypatch.setattr(V, "DATASETS", ("um",))
    monkeypatch.setattr(RP, "DATASETS", ("um",))
    return d


def test_one_unit_from_the_raw_file_to_the_stored_predictions(fake_confirm, tmp_path, monkeypatch):
    """Executor real (oráculo O2, tuning e árvores reais), do ficheiro bruto ao registo."""
    import core.as_trepan as AT
    from test_agnosticism_contract import fast_cfg
    monkeypatch.setattr(AT, "as_trepan_config", lambda seed: fast_cfg(seed=seed))
    monkeypatch.setattr(V, "check_freeze", lambda family: "hash")
    secs, rss = V.run_unit(("p", "um", V.SEEDS[0], str(tmp_path / "out"), False))
    rec = RP.load(tmp_path / "out", "p")[0]
    assert secs > 0 and rec["unit"] == "um" and rec["evaluation"] == "external_test" and rec["data"]["rows_used"] == 160
    assert set(rec["predictions"]) == set(OLD.BASELINES + ("base_v4",)) and rec["trees"]["base_v4"]["nodes"] >= 1
    assert len(rec["y_true"].split(",")) == 40 and rec["owl_groups"] is None
    s = RP.scores(rec)
    assert s["mlp_original"][RP.FID] == 100
    for arm in rec["predictions"]:                                                  # as contas do relatório são as do executor
        assert s[arm][RP.ACC] == pytest.approx(100 * rec["rows"][arm]["accuracy_real_labels"])
    assert V.run_unit(("p", "um", V.SEEDS[0], str(tmp_path / "out"), False)) == (None, 0.0)


def test_one_ontology_unit_uses_the_real_owl_and_the_same_oracle(fake_confirm, tmp_path, monkeypatch):
    import core.as_trepan as AT
    from test_agnosticism_contract import fast_cfg
    from test_v4_43_product import write_owl
    monkeypatch.setattr(AT, "as_trepan_config", lambda seed: fast_cfg(seed=seed))
    monkeypatch.setattr(V, "check_freeze", lambda family: "hash")
    monkeypatch.setattr(V, "OWL_DIR", tmp_path)
    write_owl(tmp_path / "um.owl", names=["a", "b", "c", "e"], immutable=())
    for f in V.FAMILIES:
        V.run_unit((f, "um", V.SEEDS[0], str(tmp_path / "out"), False))
    p, s = RP.load(tmp_path / "out", "p")[0], RP.load(tmp_path / "out", "s")[0]
    assert set(s["predictions"]) == set(OLD.BASELINES + V.ARMS["s"]) and s["owl_groups"] and s["owl_sha256"]
    assert s["oracle_pred"] == p["oracle_pred"] and all(s["predictions"][a] == p["predictions"][a] for a in p["predictions"])       # P não muda por S correr
    assert all(s["controls"][a]["groups"] != s["owl_groups"] for a in V.PERMS)


# ------------------------------------------------------------ congelamento
def test_nothing_runs_or_reports_without_an_intact_freeze(tmp_path, monkeypatch):
    f, owl = tmp_path / "codigo.py", tmp_path / "a.owl"
    f.write_bytes(b"a = 1\r\n")
    monkeypatch.setattr(V, "ROOT", tmp_path)
    monkeypatch.setattr(V, "FREEZE_DIR", tmp_path)
    monkeypatch.setattr(V, "frozen_files", lambda family="s": [f] + [owl] * (family == "s"))
    for call in (lambda: V.main(["run", "--out", str(tmp_path)]), lambda: RP.report(tmp_path, "p"), lambda: V.run_unit(("p", "x", 1, str(tmp_path), False)),
                 lambda: V.write_freeze("s")):
        with pytest.raises(SystemExit, match="não congelada"):
            call()
    V.write_freeze("p")
    f.write_bytes(b"a = 1\n")                                                       # só mudou o fim de linha
    before = V.check_freeze("p")
    with pytest.raises(SystemExit, match="V4_44_S"):                                # D44-d: P congelada e corrida, mas ainda fechada
        RP.report(tmp_path, "p")
    owl.write_bytes(b"<x/>")
    V.write_freeze("s")
    assert V.check_freeze("p") == before != V.check_freeze("s")                     # juntar as ontologias não invalida os brutos de P
    assert "INCOMPLETO" in RP.report(tmp_path, "p")
    with pytest.raises(SystemExit, match="não se reescreve"):
        V.write_freeze("p")
    with monkeypatch.context() as m:
        m.setattr(V, "environment", lambda: {"numpy": "outra"})
        with pytest.raises(SystemExit, match="environment"):
            V.check_freeze("p")
    f.write_bytes(b"a = 2\n")
    with pytest.raises(SystemExit, match="codigo.py"):
        V.check_freeze("p")


# ------------------------------------------------------------ fila
def _mark(args):
    if args[2] == 13:
        raise ValueError("de propósito")
    return 1.0, 9.0 if args[2] == 99 else 0.1


def test_queue_reports_failures_and_stops_at_the_limits():
    lines = []
    log = lambda *a, **k: lines.append(a[0])
    failed, stop = V.run_queue([("p", "um", s) for s in (13, 1)], "x", 2, worker=_mark, log=log)
    assert failed == [("p", "um", 13)] and stop is None and sum("ok" in x for x in lines) == 1
    failed, stop = V.run_queue([("p", "um", s) for s in (99, 1)], "x", 1, worker=_mark, log=log)
    assert "9.0 GB" in stop and any("PARAGEM" in x for x in lines)


# ------------------------------------------------------------ estatística e relatório
def test_exact_wilcoxon():
    rng = np.random.default_rng(0)
    for _ in range(5):
        d = rng.normal(0.3, 1, 12)
        assert RP.wilcoxon_p(d) == pytest.approx(wilcoxon(d, alternative="greater", method="exact").pvalue)
    d = np.array([0, 0, 1, 1, 2, -1, 3])                                            # zeros e empates: enumeração completa
    r = rankdata(np.abs(d))
    w = [sum(ri for ri, s in zip(r[2:], signs) if s) for signs in itertools.product((0, 1), repeat=5)]
    assert RP.wilcoxon_p(d) == pytest.approx(np.mean(np.array(w) >= r[d > 0].sum()))
    assert RP.wilcoxon_p(np.zeros(12)) == 1.0 and RP.wilcoxon_p(np.ones(12)) == pytest.approx(2.0 ** -12)


def _fake(root, family, gain, skip=()):
    rng, n = np.random.default_rng(0), 1500
    for f, d, seed in V.tasks(family):
        if (d, seed) in skip:
            continue
        y = rng.integers(0, 2, n)

        def arm(a):
            p = y.copy()
            i = rng.choice(n, int(n * (0.30 - gain.get(a, 0.0) + 0.01 * rng.standard_normal())), replace=False)
            p[i] = 1 - p[i]
            return V.encode(p)
        arms = V.BASELINES + V.ARMS[family]
        V.write_unit(V.unit_dir(root, f, d, seed), {"study": f, "unit": d, "seed": seed, "freeze_sha256": "h", "y_true": V.encode(y), "oracle_pred": V.encode(y),
                                                    "predictions": {a: arm(a) for a in arms}, "rows": {a: {"node_count": 3} for a in arms},
                                                    "trees": {a: {"literals": 4} for a in V.ARMS[family]}})


def _verdicts(text):
    return {c[1]: c[-1] for c in ([p.strip() for p in x.split("|")[:-1]] for x in text.splitlines()) if len(c) == 10 and c[1][:1] in "PS" and c[1][1:].isdigit()}


@pytest.fixture()
def frozen(monkeypatch):
    monkeypatch.setattr(RP, "check_freeze", lambda family: "h")


def test_report_refuses_partial_data_then_applies_the_order(tmp_path, frozen):
    _fake(tmp_path / "a", "p", {"base_v4": 0.1}, skip={(V.DATASETS[0], V.SEEDS[0])})
    text = RP.report(tmp_path / "a", "p")
    assert "119 de 120" in text and "INCOMPLETO" in text and "pp" not in text
    for name, gain, want in (("b", {"base_v4": 0.1}, ["suportada", "suportada"]), ("c", {"base_v4": 0.1, "c45": 0.1}, ["suportada", "não suportada"]),
                             ("d", {"trepan_original": 0.1, "base_v4": 0.1}, ["não suportada", "não testada (descritivo)"])):
        _fake(tmp_path / name, "p", gain)
        text = RP.report(tmp_path / name, "p")
        assert list(_verdicts(text).values()) == want, text
        assert ("não é ontológico" in text) == (name == "b")


def test_ontology_family(tmp_path, frozen):
    _fake(tmp_path / "a", "s", {"base_v4": 0.05, "v4_owl": 0.1, "v4_mlp": 0.05})
    text = RP.report(tmp_path / "a", "s")
    assert set(_verdicts(text).values()) == {"suportada"} and "há ganho da ontologia" in text and "Hierarquia conjunta" in text
    _fake(tmp_path / "b", "s", {"base_v4": 0.1, "v4_owl": 0.05})
    v = _verdicts(RP.report(tmp_path / "b", "s"))
    assert v == {"S1": "não suportada", "S2": "não testada (descritivo)", "S3": "não testada (descritivo)"}


def test_report_rejects_units_from_another_freeze(tmp_path, frozen, monkeypatch):
    _fake(tmp_path, "p", {})
    monkeypatch.setattr(RP, "check_freeze", lambda family: "outro")
    with pytest.raises(RuntimeError, match="congelado"):
        RP.report(tmp_path, "p")
