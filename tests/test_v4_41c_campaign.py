"""Executor, cenários, controlos e relatório da campanha 4.1-c."""
import hashlib
import itertools
import json

import numpy as np
import pytest

from core.v4.owl_projection import Interval
from core.v4.semantics import semantics_from_owl
from validation.benchmark import eval_v4_41c as V, report_v4_41c as RP, v41c_scenarios as S


@pytest.mark.parametrize("kind", S.OWL_KINDS)
def test_owls_are_frozen_and_declare_the_scenario(kind):
    assert S.owl_path(kind).read_text(encoding="utf-8") == S.owl_text(kind)
    d = 24 if kind == "e1" else int(kind[-2:])
    sem = semantics_from_owl(str(S.owl_path(kind)), S.study_names(kind[:2], d))
    size = 3 if kind == "e1" else 2
    assert sem.source == "owl", sem.reason
    assert sem.groups == tuple(tuple(range(g, g + size)) for g in range(0, d, size))
    assert (len(sem.constraints.intervals), len(sem.constraints.disjunctions)) == (d if "interval" in kind else 0, d // 2 if "disjoint" in kind else 0)
    if kind != "e1":
        X, y, n = S.make_e2((300, d, kind.split("_")[1]), 8299)
        assert not sem.constraints.violated(X).any() and len(X) == n + S.EVAL_ROWS
        assert len(S.permuted_constraints(sem.constraints, d, 3).axioms) == len(sem.constraints.axioms)


def test_e1_concepts_are_invisible_to_spearman_and_runs_are_independent():
    for cross in (0, 1):
        X, y, n = S.make_e1((900, 3, cross), 8199)
        R = np.abs(np.corrcoef(X[n:], rowvar=False))
        within = [R[g + a, g + b] for g in range(0, 24, 3) for a, b in itertools.combinations(range(3), 2)]
        assert max(within) < 0.07 and (R[np.triu_indices(24, 1)].max() > 0.5) == bool(cross)
        truth = {frozenset(range(g, g + 3)) for g in range(0, 24, 3)}
        assert not truth & {frozenset(g) for g in S.spearman_groups(X[:n], 8)}
        assert set(np.unique(y)) == {0, 1, 2}
    a, b = S.make_e1((300, 2, 0), 8199)[0], S.make_e1((300, 2, 1), 8199)[0]
    assert not np.allclose(a[:5], b[:5])
    assert np.array_equal(a, S.make_e1((300, 2, 0), 8199)[0])


def test_group_controls():
    groups = tuple(tuple(range(g, g + 3)) for g in range(0, 24, 3))
    p, meta = S.permuted_groups(groups, 24, 11)
    r = S.random_groups(groups, 24, 11)
    assert sorted(map(len, p)) == sorted(map(len, r)) == [3] * 8 and meta["retention"] <= meta["chance"] + 1e-12
    assert p != groups


def test_oracle_gradient_groups_find_a_known_structure():
    class Oracle:
        def predict_proba(self, X):
            s = 1 / (1 + np.exp(-(X[:, 0] - 0.5 * X[:, 1]))) * 1 / (1 + np.exp(-(X[:, 2] + X[:, 3])))
            return np.column_stack([1 - s, s])
    X = np.random.default_rng(0).standard_normal((300, 4))
    g, rows = S.oracle_gradient_groups(Oracle(), X, 2)
    assert set(g) == {(0, 1), (2, 3)} and rows == 2 * 4 * 300


def test_learned_constraints_never_exclude_training_rows():
    X, _, n = S.make_e2((300, 12, "disjoint"), 8299)
    c = S.learned_constraints(X[:n])
    assert not c.violated(X[:n]).any() and all(isinstance(i, Interval) for i in c.intervals) and c.disjunctions


def test_seeds_are_disjoint_and_grids_have_80_runs():
    assert len(V.tasks("e1")) == len(V.tasks("e2")) == 80 and len(V.tasks("e3")) == 20
    assert not set(V.SEEDS["e1"]) & set(V.SEEDS["e2"])
    assert not set(V.COST_SEED.values()) & (set(V.SEEDS["e1"]) | set(V.SEEDS["e2"]))


def _fake(root, study, gains):
    """Brutos fabricados com ganhos conhecidos (testa só a aritmética do relatório)."""
    rng = np.random.default_rng(0)
    for st, cfg, seed in V.tasks(study):
        n = 2000
        y = rng.integers(0, 2, n)

        def arm(a):
            p = y.copy()
            k = int(n * (0.30 - gains.get(a, 0.0) + 0.01 * rng.standard_normal()))
            i = rng.choice(n, k, replace=False)
            p[i] = 1 - p[i]
            return ",".join(map(str, p))
        ys = ",".join(map(str, y))
        preds = {a: arm(a) for a in V.BASELINES + V.ARMS[study]}
        tree = {"nodes": 9, "literals": 9, "oblique_splits": 1, "v4_oblique_audit": {"final_supports": [[0, 1]]},
                "v4_projection_audit": {"axioms_applied": 1, "axioms_asserted": 2}}
        trees = {a: tree for a in V.ARMS[study]}
        if study == "e3":
            trees = {**trees, V.HOLDOUT: {"y_true": ys, "oracle_pred": ys, "predictions": preds}}
        rec = {"unit": V.cfg_name(st, cfg), "seed": seed, "y_true": ys, "oracle_pred": ys, "predictions": preds, "trees": trees,
               "rows": {a: {"node_count": 9} for a in preds}, "controls": {a: {a: {"owl_groups_recovered": 0}} for a in ("g_3b_spearman", "g_3b_oracle")}}
        p = root / "raw" / study / rec["unit"] / f"seed{seed}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec))
        p.with_suffix(".sha256").write_text(hashlib.sha256(p.read_bytes()).hexdigest())


def test_report_refuses_partial_data_then_applies_the_fixed_order(tmp_path):
    _fake(tmp_path, "e1", {"g_3b": 0.06, "g_3b_oracle": 0.09, "g_3a": 0.03})
    first = next((tmp_path / "raw" / "e1").glob("*/seed*.json"))
    text = RP.report(tmp_path)
    assert "E3: INCOMPLETO, 0 de 20" in text and "Consequências" not in text
    assert "| B1 | permutada (média de 3) |" in text
    lines = {l.split(" | ")[0].strip("| "): l for l in text.splitlines() if l.startswith("| B") or l.startswith("| A")}
    assert lines["B2"].endswith("| suportada |") and lines["B4"].endswith("| não suportada |") and "não testada" in lines["B5"]
    _fake(tmp_path, "e3", {})
    _fake(tmp_path, "e2", {})
    text = RP.report(tmp_path)
    assert "- **3b:** B4 não suportada" in text and "P1 não suportada" in text
    first.unlink()
    assert "E1: INCOMPLETO, 79 de 80" in RP.report(tmp_path)


def test_report_detects_tampering(tmp_path):
    _fake(tmp_path, "e3", {})
    p = next((tmp_path / "raw" / "e3").glob("*/seed*.json"))
    p.write_text(p.read_text() + " ")
    with pytest.raises(RuntimeError, match="bruto alterado"):
        RP.report(tmp_path)
