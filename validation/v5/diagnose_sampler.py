"""Diagnóstico da frente 1 (docs/v5/FRENTE1_DIAGNOSTICO.md): linhas geradas contra linhas reais novas. Sem árvores, MLP nem rótulos.

    python -m validation.v5.diagnose_sampler --out results/v5/frente1_diagnostico.csv --jobs 4
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from validation.v5.synthetics import SCENARIOS

SAMPLERS = ("mixed", "gmm", "copula", "marginal", "real")
FIT_ROWS, SEEDS, N_TEST = (100, 800), tuple(range(1001, 1011)), 1000
FIELDS = ("scenario", "n_fit", "seed", "sampler", "auc", "distance", "impossible", "seconds")


def _generate(name, X, seed, fresh):
    from core.trepan_original import FeatureDistributionModel
    from core.v4.manifold_sampler import ManifoldDistributionModel
    from core.v5.discrete_manifold_sampler import DiscreteManifoldModel, infer_schema
    if name == "real":
        return fresh
    model = {"mixed": lambda: DiscreteManifoldModel(infer_schema(X), random_state=seed),
             "marginal": lambda: FeatureDistributionModel(random_state=seed)}.get(name, lambda: ManifoldDistributionModel(name, random_state=seed))()
    return model.fit(X).draw(N_TEST)


def run_case(case):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    scenario, n_fit, seed = case
    rng = np.random.default_rng([seed, n_fit, sorted(SCENARIOS).index(scenario)])
    X, impossible = SCENARIOS[scenario](rng, n_fit + 2 * N_TEST)        # o mesmo gerador (e parâmetros) para ajuste, referência e «real»
    fit, reference, fresh = X[:n_fit], X[n_fit:n_fit + N_TEST], X[n_fit + N_TEST:]
    rows, y = [], np.repeat((0, 1), N_TEST)
    for sampler in SAMPLERS:
        t = time.perf_counter()
        Z = _generate(sampler, fit, seed, fresh)
        seconds = time.perf_counter() - t
        clf = HistGradientBoostingClassifier(max_iter=60, random_state=0)
        p = cross_val_predict(clf, np.vstack([reference, Z]), y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y, p))
        rows.append(dict(zip(FIELDS, (scenario, n_fit, seed, sampler, auc, abs(auc - 0.5), float(impossible(Z).mean()), seconds))))
    return rows


def verdict(rows):
    """As três condições do critério, a partir das linhas brutas."""
    from scipy.stats import t as student
    get = {(r["scenario"], int(r["n_fit"]), int(r["seed"]), r["sampler"]): r for r in rows}
    diff = lambda s, n, seed: float(get[s, n, seed, "gmm"]["distance"]) - float(get[s, n, seed, "mixed"]["distance"])
    per_seed = np.array([np.mean([diff(s, n, seed) for s in SCENARIOS for n in FIT_ROWS]) for seed in SEEDS])
    lower = per_seed.mean() - student.ppf(0.95, len(per_seed) - 1) * per_seed.std(ddof=1) / np.sqrt(len(per_seed))
    gain = {s: float(np.mean([diff(s, n, seed) for n in FIT_ROWS for seed in SEEDS])) for s in SCENARIOS}
    bad = {k: {s: float(np.mean([float(get[s, n, seed, k]["impossible"]) for n in FIT_ROWS for seed in SEEDS])) for s in SCENARIOS} for k in ("gmm", "mixed")}
    c = (bool(lower > 0), all(g >= -0.02 for g in gain.values()), all(bad["mixed"][s] <= bad["gmm"][s] for s in SCENARIOS))
    return {"mean_gain": float(per_seed.mean()), "lower95": float(lower), "gain_by_scenario": gain, "impossible": bad, "conditions": c, "passes": all(c)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")     # herdado pelos processos-filho
    from multiprocessing import get_context
    cases = [(s, n, seed) for s in SCENARIOS for n in FIT_ROWS for seed in SEEDS]
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        rows = [r for part in pool.map(run_case, cases) for r in part]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    import json
    print(json.dumps(verdict(rows), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
