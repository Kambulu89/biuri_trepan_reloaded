"""A2 (Original WIDE) + A5 (réplicas): o executor não altera os braços A–F do benchmark e o WIDE só difere no nº de atributos por nó."""
from __future__ import annotations

import numpy as np
import pytest

from core.benchmark.runner import BenchmarkConfig, BenchmarkRunner, TreeBudget, default_arms
from core.benchmark.semantic import GroupSemanticProvider
from core.benchmark.synthetic import make_synthetic
from validation.benchmark import manifest as mf
from validation.benchmark.run_a2a5 import WIDE_PREFIX, A2A5Runner, a2a5_arms

CFG = BenchmarkConfig(seeds=(11,), tree=TreeBudget(min_sample=150, max_queries=1500, max_nodes=7, max_depth=4), extra_ablations=False,
                      n_boot=100, inner_cv_splits=2, structure_tuning=False)
MAIN = [a for a in default_arms(CFG) if a.group in mf.MAIN_ARM_GROUPS]


def test_arm_plan_keeps_a_to_f_and_adds_replicas_and_wide():
    arms = a2a5_arms(CFG, reps=5)
    ids = [a.arm_id for a in arms]
    assert arms[:len(MAIN)] == MAIN                                         # réplica 0 = braços do benchmark, sem alterações
    assert len(ids) == len(set(ids))
    trepan = [a for a in MAIN if a.group in ("C", "D", "E", "F")]
    assert len(arms) == len(MAIN) + 4 * len(trepan) + 5
    for r in range(1, 5):
        assert {a.seed_offset for a in arms if a.arm_id.endswith(f"_r{r}")} == {1000 * r}
    wide = [a for a in arms if a.arm_id.startswith(WIDE_PREFIX)]
    assert len(wide) == 5 and all(a.family == "trepan_original" and a.group == "" for a in wide)
    assert sorted(a.seed_offset for a in wide) == [0, 1000, 2000, 3000, 4000]


def _run(runner_cls, arms, n_features):
    ds, groups = make_synthetic("syn_a2a5", n_samples=160, n_features=n_features, n_classes=2, n_groups=2, seed=5)
    return runner_cls(CFG, arms).run(ds, GroupSemanticProvider(groups))


@pytest.fixture(scope="module")
def narrow():
    """p = 6 ≤ 12: o limite não corta atributos, logo o WIDE tem de ser exatamente o Original (todas as réplicas)."""
    base = _run(BenchmarkRunner, MAIN, 6)
    ext = _run(A2A5Runner, a2a5_arms(CFG, reps=2), 6)
    return base, ext


def test_a_to_f_identical_to_the_benchmark_runner(narrow):
    base, ext = narrow
    for a in MAIN:
        assert np.array_equal(base.predictions[f"pred__{a.arm_id}"], ext.predictions[f"pred__{a.arm_id}"]), a.arm_id
    cols = ["accuracy_real_labels", "fidelity_to_oracle", "node_count", "oracle_id"]
    fb, fe = base.frame().set_index("arm"), ext.frame().set_index("arm")
    for a in MAIN:
        for c in cols:
            x, y = fb.loc[a.arm_id, c], fe.loc[a.arm_id, c]
            assert (x == y) or (x != x and y != y), (a.arm_id, c)              # NaN (não aplicável) conta como igual


def test_wide_equals_original_when_features_do_not_exceed_the_cap(narrow):
    _, ext = narrow
    p = ext.predictions
    assert np.array_equal(p["pred__trepan_original"], p[f"pred__{WIDE_PREFIX}trepan_original"])
    assert np.array_equal(p["pred__trepan_original_r1"], p[f"pred__{WIDE_PREFIX}trepan_original_r1"])
    f = ext.frame().set_index("arm")
    assert f.loc[f"{WIDE_PREFIX}trepan_original", "max_features_per_node_effective"] == f.loc["trepan_original", "max_features_per_node_effective"]


def test_replicas_share_oracle_and_split():
    ext = _run(A2A5Runner, a2a5_arms(CFG, reps=3), 6)
    f = ext.frame()
    trees = f[f["family"].isin(["trepan_original", "trepan_reloaded"])]
    assert trees["oracle_id"].nunique() == 1 and trees["split_hash"].nunique() == 1
    assert set(trees["replica_seed_offset"]) == {0, 1000, 2000}


def test_wide_uses_all_features_when_they_exceed_the_cap():
    ext = _run(A2A5Runner, [a for a in a2a5_arms(CFG, reps=1) if a.group in ("A", "C") or a.arm_id.startswith(WIDE_PREFIX)], 16)
    f = ext.frame().set_index("arm")
    assert f.loc["trepan_original", "max_features_per_node_effective"] == 12
    assert f.loc[f"{WIDE_PREFIX}trepan_original", "max_features_per_node_effective"] == 16
