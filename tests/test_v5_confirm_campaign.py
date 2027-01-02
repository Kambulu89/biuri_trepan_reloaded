"""Confirmação da v4.5: desenho, dicionários, executor, congelamento e decisão. Nenhum dataset da confirmação treina aqui."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from core.ec11_encoding import DataDictionary
from validation.confirm import loader as LD
from validation.v5 import eval_confirm as E, report_confirm as RP


def test_design_matches_the_preregistration():
    from validation.benchmark.eval_v4_44 import DATASETS as SEEN
    t = E.tasks()
    assert len(E.DATASETS) == len(set(E.DATASETS)) == 16 and len(t) == len(set(t)) == 160 and E.COST_SEED not in E.SEEDS
    assert not set(E.DATASETS) & set(SEEN)                                             # nenhum dataset da 4.4 volta a entrar
    text = E.PREREG.read_text(encoding="utf-8")
    assert all(f"`{d}`" in text for d in E.DATASETS) and all(f"`{a}`" in text for a in E.ARMS)


@pytest.mark.parametrize("name", E.DATASETS)
def test_dictionaries_are_complete(name):
    meta = LD.read_dictionary(LD.CONFIRM_DIR / name)
    d = DataDictionary.from_dict(meta)
    assert meta["dataset_id"] == name and meta["source"]["license"] == "CC BY 4.0" and meta["source"]["doi"] and all(len(f["sha256"]) == 64 for f in meta["files"])
    assert 2 <= len(d.classes) <= 10 and 4 <= len(d.features) <= 200                   # EC3
    audit = json.loads((E.ROOT / "docs" / "v5" / "inspecao_confirmacao" / f"{name}_load_audit.json").read_text(encoding="utf-8"))
    assert audit["EC6_ok"] and min(audit["class_counts"].values()) >= 30 and audit["rows_final"] >= 150
    body = (LD.CONFIRM_DIR / name / LD.DICTIONARY_FILE).read_bytes().replace(b"\r\n", b"\n")   # o git do Windows muda os fins de linha
    assert audit["dictionary_sha256"] == hashlib.sha256(body).hexdigest()


def test_target_codes_are_renamed_before_missing_values_are_read(tmp_path):
    d = tmp_path / "t"
    (d / "raw").mkdir(parents=True)
    (d / "raw" / "t.csv").write_text("1,N\n2,N\n3,B\n4,C\n", encoding="utf-8")
    meta = {"dataset_id": "t", "files": [{"path": "raw/t.csv", "sha256": LD.sha256_file(d / "raw" / "t.csv")}], "format": {"columns": ["a", "k"]},
            "target": {"name": "k", "classes": ["neither", "some"], "map": {"N": "neither", "B": "some", "C": "some"}}, "na_tokens": ["N"],
            "features": [{"name": "a", "kind": "numeric"}]}
    (d / "dictionary.json").write_text(json.dumps(meta), encoding="utf-8")
    assert LD.load_confirm("t", tmp_path)["y"].tolist() == [0, 0, 1, 1]
    with pytest.raises(ValueError, match="sem destino"):
        LD._map_target(pd.DataFrame({"k": ["X"]}), meta["target"])


def test_one_unit_uses_the_external_test_once(tmp_path, monkeypatch):
    import core.as_trepan as AT
    from core.benchmark.splits import make_splits
    from test_agnosticism_contract import fast_cfg
    rng = np.random.default_rng(3)
    X = np.hstack([rng.normal(size=(240, 3)), np.eye(4)[rng.integers(0, 4, 240)]])
    y = (X[:, 0] + X[:, 4] > 0.3).astype(int)
    monkeypatch.setattr(AT, "as_trepan_config", lambda seed: fast_cfg(seed=seed))
    monkeypatch.setattr(E, "check_freeze", lambda: "h")
    monkeypatch.setattr(E, "load_unit", lambda d: (AT.dataset_from_arrays(X, y, [f"x{j}" for j in range(7)], d)[0], None, {"rows_used": 240}))
    E.run_unit(("main", "qualquer", None, E.COST_SEED, str(tmp_path)))
    rec = json.loads((E.unit_dir(tmp_path, "main", "qualquer", None, E.COST_SEED) / "result.json").read_text(encoding="utf-8"))
    test = make_splits(y, scheme="holdout", seeds=(E.COST_SEED,), test_size=0.25)[0].test_idx
    assert rec["evaluation"] == "external_test" and [int(v) for v in rec["y_true"].split(",")] == y[test].tolist()
    assert set(rec["predictions"]) == set(E.BASELINES + E.ARMS) and set(rec["trees"]) == set(E.ARMS)
    assert rec["trees"]["v45"]["refinement"] is not None and rec["trees"]["base_v4"]["refinement"] is None
    assert RP.scores(rec)["mlp_original"][1] == 100
    assert E.run_unit(("main", "qualquer", None, E.COST_SEED, str(tmp_path))) == (None, 0.0)


def test_nothing_runs_or_reports_without_an_intact_freeze(tmp_path, monkeypatch):
    f = tmp_path / "codigo.py"
    f.write_bytes(b"a = 1\n")
    monkeypatch.setattr("validation.benchmark.eval_v4_44.ROOT", tmp_path)
    monkeypatch.setattr(E, "FREEZE", tmp_path / "C.json")
    monkeypatch.setattr(E, "frozen_files", lambda: [f])
    monkeypatch.setattr(E, "load_unit", lambda d: None)
    for call in (lambda: E.main(["run", "--out", str(tmp_path)]), lambda: RP.report(tmp_path), lambda: E.run_unit(("main", "x", None, 1, str(tmp_path)))):
        with pytest.raises(SystemExit, match="não congelada"):
            call()
    E.write_freeze()
    E.check_freeze()
    with pytest.raises(SystemExit, match="não se reescreve"):
        E.write_freeze()
    with pytest.raises(SystemExit, match="INCOMPLETO: faltam 160"):
        RP.report(tmp_path)
    f.write_bytes(b"a = 2\n")
    with pytest.raises(SystemExit, match="codigo.py"):
        E.check_freeze()


def test_gate_then_holm():
    assert RP.decide(0.06, [0.001, 0.001]) == (False, [False, False])                  # sem C1 nada mais se afirma
    assert RP.decide(0.01, [0.02, 0.04]) == (True, [True, True])
    assert RP.decide(0.01, [0.04, 0.02]) == (True, [True, True])                       # a ordem entre C2 e C3 não conta
    assert RP.decide(0.01, [0.03, 0.04]) == (True, [False, False])                     # a menor exige 2,5 %
    assert RP.decide(0.01, [0.3, 0.01]) == (True, [False, True])


def _records(acc, fid):
    """Notas fabricadas: ``acc``/``fid`` são a vantagem da v4.5 sobre cada referência, com ruído pequeno por dataset."""
    out = []
    for i, d in enumerate(E.DATASETS):
        for s in E.SEEDS:
            n = 0.01 * (i + 1)
            sc = {a: np.array([80.0 - acc.get(a, 0) - n, 80.0 - fid.get(a, 0) - n, 80.0]) for a in E.BASELINES + E.ARMS if a != "v45"}
            sc["v45"], sc["mlp_original"] = np.array([80.0, 80.0, 80.0]), np.array([85.0, 100.0, 85.0])
            out.append({"unit": d, "seed": s, "_scores": sc, "trees": {}, "rows": {a: {} for a in E.BASELINES + E.ARMS}})
    return out


def test_decision_needs_both_metrics_and_the_report_states_it(monkeypatch):
    win = {"trepan_original": 2, "c45": 1, "base_v4": 1}
    assert [t["ok"] for t in RP.outcome(_records(win, win))] == [True, True, True]
    lose_fid = RP.outcome(_records(win, dict(win, c45=-1)))
    assert [t["ok"] for t in lose_fid] == [True, False, True] and "não ficou demonstrada; sobre a v4, ficou" in RP.consequence(lose_fid)
    no_gate = RP.outcome(_records(dict(win, trepan_original=-1), win))
    assert [t["ok"] for t in no_gate] == [False] * 3 and [t["tested"] for t in no_gate] == [True, False, False]
    monkeypatch.setattr(RP, "load", lambda root: _records(win, win))
    text = RP.report(None)
    assert "| **total de 16** | 16 | 16 | 0 | 0 |" in text                              # o C4.5 fabricado ganha ao Original
    assert RP.chain(_records({"trepan_original": 1, "c45": 2}, win), E.DATASETS[0]) == (True, True, True)
    assert text.count("| suportada |") == 3 and "Nenhum destes ganhos é ontológico" in text and "não avalia o requisito com OWL" in text
