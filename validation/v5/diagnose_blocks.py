"""Diagnóstico da frente 1b (docs/v5/FRENTE1B_GMM_BLOCOS.md): GMM da v4 contra GMM com blocos one-hot. Sem árvores, MLP nem rótulos.

    python -m validation.v5.diagnose_blocks --out results/v5/frente1b_diagnostico.csv --jobs 4
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from validation.v5.synthetics import BLOCK_SCENARIOS, SCENARIOS

SAMPLERS = ("gmm_blocks", "gmm", "real")
FIT_ROWS, SEEDS, N_TEST = (100, 800), tuple(range(3001, 3011)), 1000
FIELDS = ("scenario", "n_fit", "path", "seed", "sampler", "distance", "impossible", "fallback")


def _model(name, X, seed):
    from core.v4.manifold_sampler import ManifoldDistributionModel
    from core.v5.block_gmm_sampler import BlockGMMModel
    from core.v5.discrete_manifold_sampler import infer_schema
    return (BlockGMMModel(infer_schema(X).blocks, random_state=seed) if name == "gmm_blocks" else ManifoldDistributionModel("gmm", random_state=seed)).fit(X)


def run_case(case):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from core.trepan_original import ConstraintSet, Literal, MofNTest
    from core.v5.discrete_manifold_sampler import infer_schema
    scenario, n_fit, path, seed = case
    rng = np.random.default_rng([seed, n_fit, sorted(BLOCK_SCENARIOS).index(scenario)])
    X, impossible = BLOCK_SCENARIOS[scenario](rng, n_fit + 12 * N_TEST)
    fit, new = X[:n_fit], X[n_fit:]
    constraints = ConstraintSet()
    if path:                                                       # um nó típico: «não é a categoria mais frequente» do primeiro bloco
        block = list(infer_schema(X).blocks[0])
        constraints.add(MofNTest(1, (Literal(block[int(X[:, block].mean(axis=0).argmax())], 0.5, True),)), False)
        new = new[constraints.accepts(new)]
    reference, fresh = new[:N_TEST], new[N_TEST:2 * N_TEST]
    rows, y = [], np.repeat((0, 1), N_TEST)
    for sampler in SAMPLERS:
        model = None if sampler == "real" else _model(sampler, fit, seed)
        Z = fresh if model is None else model.draw(N_TEST, constraints)
        p = cross_val_predict(HistGradientBoostingClassifier(max_iter=60, random_state=0), np.vstack([reference, Z]), y,
                              cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        rows.append(dict(zip(FIELDS, (scenario, n_fit, path, seed, sampler, abs(float(roc_auc_score(y, p)) - 0.5), float(impossible(Z).mean()),
                                      int(getattr(model, "n_marginal_fallback_", 0))))))
    return rows


def identical_without_blocks():
    """Condição 4: sem blocos one-hot, as amostras são as da v4, byte a byte."""
    from core.v5.discrete_manifold_sampler import infer_schema
    out = {}
    for name in ("chain_binary", "implied_binary", "latent_binary", "ordinal"):
        X = SCENARIOS[name](np.random.default_rng(SEEDS[0]), 300)[0]
        out[name] = not infer_schema(X).blocks and _model("gmm", X, 1).draw(500).tobytes() == _model("gmm_blocks", X, 1).draw(500).tobytes()
    return out


def verdict(rows, identical):
    from scipy.stats import t as student
    get = {(r["scenario"], int(r["n_fit"]), int(r["path"]), int(r["seed"]), r["sampler"]): r for r in rows}
    cells = [(n, p) for n in FIT_ROWS for p in (0, 1)]
    diff = lambda s, n, p, seed: float(get[s, n, p, seed, "gmm"]["distance"]) - float(get[s, n, p, seed, "gmm_blocks"]["distance"])

    def bound(scenarios):
        v = np.array([np.mean([diff(s, n, p, seed) for s in scenarios for n, p in cells]) for seed in SEEDS])
        return float(v.mean()), float(v.mean() - student.ppf(0.95, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))

    new = tuple(BLOCK_SCENARIOS)[:3]
    gain = {s: float(np.mean([diff(s, n, p, seed) for n, p in cells for seed in SEEDS])) for s in BLOCK_SCENARIOS}
    bad = {k: {s: float(np.mean([float(get[s, n, p, seed, k]["impossible"]) for n, p in cells for seed in SEEDS])) for s in BLOCK_SCENARIOS}
           for k in ("gmm", "gmm_blocks")}
    c = (bound(BLOCK_SCENARIOS)[1] > 0 and bound(new)[1] > 0, all(g >= -0.01 for g in gain.values()),
         all(bad["gmm_blocks"][s] <= bad["gmm"][s] for s in BLOCK_SCENARIOS), all(identical.values()))
    return {"gain_lower95_all": bound(BLOCK_SCENARIOS), "gain_lower95_new": bound(new), "gain_by_scenario": gain, "impossible": bad,
            "identical_without_blocks": identical, "conditions": c, "passes": all(c)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    from multiprocessing import get_context
    cases = [(s, n, p, seed) for s in BLOCK_SCENARIOS for n in FIT_ROWS for p in (0, 1) for seed in SEEDS]
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        rows = [r for part in pool.map(run_case, cases) for r in part]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(verdict(rows, identical_without_blocks()), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
