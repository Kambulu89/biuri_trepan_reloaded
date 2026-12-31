"""Executor da campanha DEV das frentes 1 e 2 da v4.5 (docs/v5/PLANO_V5.md §6). Por agora só mede custo.

    python -m validation.v5.eval_dev cost --out results/v5/custo_dev --jobs 4        # dados sintéticos; só tempos e RAM, nenhuma métrica

``run`` não existe de propósito: falta o pré-registo da campanha e a ordem do utilizador.
"""
from __future__ import annotations

from validation.benchmark import run as R      # noqa: F401 - PRIMEIRO: fixa o ambiente numérico (igual às campanhas)

import argparse
import contextlib
import dataclasses
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np

from validation.benchmark.eval_porta_d1 import ORACLE
from validation.benchmark.eval_v4_41c import tree_record
from validation.benchmark.eval_v4_42 import BASELINES, peak_rss_gb
from validation.benchmark.eval_v4_44 import run_queue
from validation.v5.synthetics import DEV_PROBLEMS

ARMS = ("base_v4", "v4_nodes", "f1_blocks", "f2_refine", "f2_soft", "v45")
EVAL_ROWS, TRAIN_ROWS = 2000, (400, 1500)
COST_SEED = 9001
# a forma «digits_shape» tem as dimensões do maior conjunto real de regressão (1797 × 64, 10 classes), com dados sintéticos
COST_TASKS = (("digits_shape", 1347), ("regions_k7", 1500), ("rare_k5", 1500), ("onehot", 1500), ("mixed", 1500), ("binary_chain", 1500),
              ("regions_k7", 400), ("onehot", 400), ("mixed", 400), ("regions_k3", 400))


def arm_options(arm):
    from core.v5.options import AS5Options
    return {"base_v4": AS5Options(), "v4_nodes": AS5Options(), "f1_blocks": AS5Options(sampler="gmm_blocks"), "f2_refine": AS5Options(refinement=True),
            "f2_soft": AS5Options(soft_leaves="shrunk"), "v45": AS5Options(sampler="gmm_blocks", refinement=True, soft_leaves="shrunk")}[arm]


class _MoreNodes:
    """Controlo ``v4_nodes``: a árvore da v4 com o orçamento total do refinamento, sem o mecanismo."""

    def fit(self, X, y=None, **kw):
        from core.v5.multiclass_refinement import refined_budget
        from core.v5.options import AS5Options
        base = self.max_nodes, self.max_queries
        self.max_nodes, self.max_queries = refined_budget(*base, AS5Options().refine_fraction)
        try:
            return super().fit(X, y=y, **kw)
        finally:
            self.max_nodes, self.max_queries = base


@contextlib.contextmanager
def arm_trees(arm):
    import core.benchmark.runner as RB
    from core.v5.options import v5_patched_trees
    with v5_patched_trees(arm_options(arm)):
        if arm == "v4_nodes":                         # ``v5_patched_trees`` repõe as classes originais à saída
            RB.TrepanOriginalClassifier = type("TrepanOriginalClassifier", (_MoreNodes, RB.TrepanOriginalClassifier), {})
        yield


def make_data(name: str, n_train: int, seed: int):
    rng = np.random.default_rng([int(seed), int(n_train), int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)])
    if name == "digits_shape":
        n = n_train + 450
        X = np.clip(np.round(6 + 5 * (rng.standard_normal((n, 8)) @ rng.normal(size=(8, 64)) / np.sqrt(8) + 0.5 * rng.standard_normal((n, 64)))), 0, 16)
        index = np.tanh((X - X.mean(axis=0)) @ rng.normal(size=(64, 6)) / 40) @ rng.normal(size=6)
        return X, np.digitize(index, np.quantile(index, np.arange(1, 10) / 10))
    return DEV_PROBLEMS[name](rng, n_train + EVAL_ROWS)


def make_runner(cfg):
    import core.as_trepan as AT

    class DevRunner(AT.V34Runner):
        def _fit_eval_as(self, spec, params_from, args, kwargs, ctx=None):
            if params_from not in ARMS:
                return super()._fit_eval_as(spec, params_from, args, kwargs, ctx)
            t0 = time.perf_counter()
            with arm_trees(params_from):
                row, pred = super()._fit_eval_as(spec, params_from, args, kwargs, ctx)
            tree = AT._LAST_TREE[0]
            self.records[spec.arm_id] = dict(tree_record(tree), seconds=time.perf_counter() - t0,
                                             leaf_audit={k: v for k, v in tree.sparse_leaf_.audit_.items() if k != "leaf_decisions"},
                                             refinement=getattr(tree, "v5_refinement_audit_", None))
            return row, pred

    runner = DevRunner(cfg)
    runner.records = {}
    base = runner._specs["trepan_original"]
    for aid in ARMS:
        sp = dataclasses.replace(base, arm_id=aid, description=f"v4.5 DEV: {aid}")
        runner.arms.append(sp)
        runner._specs[aid], runner.v34_extra[aid] = sp, {}
    runner.v34_extra.setdefault("trepan_original", {})
    want = BASELINES + ARMS
    runner.arms = [a for a in runner.arms if a.arm_id in want]
    if len(runner.arms) != len(want):
        raise RuntimeError(f"braços em falta: {set(want) - {a.arm_id for a in runner.arms}}")
    return runner


def fit_unit(name: str, n_train: int, seed: int, config=None):
    """Treina nas primeiras ``n_train`` linhas e avalia nas restantes, que são independentes."""
    import core.as_trepan as AT
    import core.benchmark.runner as RB
    X, y = make_data(name, n_train, seed)
    ds = AT.dataset_from_arrays(X, y, [f"x{j}" for j in range(X.shape[1])], f"{name}_n{n_train}")[0]
    runner, original = make_runner(config or AT.as_trepan_config(seed)), RB.make_splits

    def fixed(labels, **kw):
        tr, te = np.arange(n_train), np.arange(n_train, len(labels))
        return [dataclasses.replace(original(labels, **kw)[0], train_idx=tr, test_idx=te, split_hash=hashlib.sha256(tr.tobytes() + b"|" + te.tobytes()).hexdigest())]

    RB.make_splits = fixed
    try:
        with AT.oracle_builder(ORACLE):
            result = runner.run(ds, None)
    finally:
        RB.make_splits = original
    if result.skipped:
        raise RuntimeError(f"braços não executados: {result.skipped}")
    return result, runner


def run_unit(args):
    """(segundos, pico de RAM em GB). Só escreve tempos e RAM."""
    from core.benchmark.io import _clean
    name, n_train, seed, out, cost_only = args
    if not cost_only:
        raise SystemExit("a campanha DEV ainda não tem pré-registo aprovado: só se mede custo.")
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    result, runner = fit_unit(name, n_train, seed)
    secs, rss = time.perf_counter() - t0, peak_rss_gb()
    mlp = {r["arm"]: r for r in result.rows}["mlp_original"].get("mlp_training_time")
    path = Path(out) / f"{name}_n{n_train}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean({"unit": name, "n_train": n_train, "seconds": secs, "max_rss_gb": rss, "mlp_seconds": mlp,
                                       "arm_seconds": {a: r["seconds"] for a, r in runner.records.items()}}), indent=1), encoding="utf-8")
    return secs, rss


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("cost",))
    ap.add_argument("--out", default="results/v5/custo_dev")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    failed, stop = run_queue([(*t, COST_SEED) for t in COST_TASKS], a.out, a.jobs, True, worker=run_unit)
    raise SystemExit(1 if failed or stop else 0)


if __name__ == "__main__":
    main()
