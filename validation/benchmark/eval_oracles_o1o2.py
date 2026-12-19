"""Avaliação pré-registada dos Oracles O1 (factory_balanced_calibrated) e O2 (optimized_acc).

Pré-registo: docs/v3_nextgen/PREREGISTO_ORACULO_CALIBRADO.md (grelha, critérios e métricas fixados antes de correr).

  python -m validation.benchmark.eval_oracles_o1o2 primary   --out results/oracles_o1o2
  python -m validation.benchmark.eval_oracles_o1o2 secondary --out results/oracles_o1o2 [--jobs 4]
  python -m validation.benchmark.eval_oracles_o1o2 report    --out results/oracles_o1o2

Grelha sintética NOVA: n {400, 1200} × razão {1, 4, 9} × K {2, 3} × seeds {101..105} = 60 unidades (12 configurações).
Partição = a do modo AS-TREPAN (holdout 25 %, estratificado, semente da unidade). O teste só é usado para reportar.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

N_GRID = (400, 1200)
RATIO_GRID = (1, 4, 9)
K_GRID = (2, 3)
SEEDS = (101, 102, 103, 104, 105)
SECONDARY_SEED = 101
ORACLES = ("factory", "factory_balanced", "optimized", "factory_balanced_calibrated", "optimized_acc")
N_FEATURES, N_INFORMATIVE, N_REDUNDANT = 40, 20, 10


def config_id(n, r, k):
    return f"n{n}_r{r}_k{k}"


def make_unit(n: int, r: int, k: int, seed: int):
    from sklearn.datasets import make_classification
    w = np.array([r] + [1] * (k - 1), dtype=float)
    w = w / w.sum()
    X, y = make_classification(n, N_FEATURES, n_informative=N_INFORMATIVE, n_redundant=N_REDUNDANT, n_classes=k, weights=list(w),
                               flip_y=0.03, class_sep=1.5, shuffle=False, random_state=seed)
    return X, y


def split_unit(y, seed):
    from core.as_trepan import EVALUATION_TEST_SIZE
    from core.benchmark.splits import make_splits
    return make_splits(y, scheme="holdout", seeds=(seed,), test_size=EVALUATION_TEST_SIZE)[0]


def _metrics(y, p):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score
    return {"accuracy": float(accuracy_score(y, p)), "balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
            "precision_macro": float(precision_score(y, p, average="macro", zero_division=0))}


def fit_oracle(kind, Xtr, ytr, seed):
    """Exatamente como o runner chama: ``RB.fit_mlp(X, y, seed, cfg.mlp_trials, cfg.inner_cv_splits)`` dentro de ``oracle_builder``."""
    import core.as_trepan as AT
    import core.benchmark.runner as RB
    trials = AT.OPTIMIZED_MLP_TRIALS if kind == AT.ORACLE_OPTIMIZED else 0
    with AT.oracle_builder(kind):
        return RB.fit_mlp(Xtr, ytr, seed, trials, 3)


def primary_unit(args):
    n, r, k, seed = args
    warnings.filterwarnings("ignore")
    X, y = make_unit(n, r, k, seed)
    sp = split_unit(y, seed)
    Xtr, ytr, Xte, yte = X[sp.train_idx], y[sp.train_idx], X[sp.test_idx], y[sp.test_idx]
    row = {"config": config_id(n, r, k), "n": n, "ratio": r, "k": k, "seed": seed, "n_train": int(len(ytr)),
           "train_counts": {str(c): int(v) for c, v in zip(*np.unique(ytr, return_counts=True))}, "oracles": {}}
    for kind in ORACLES:
        t0 = time.perf_counter()
        model, info = fit_oracle(kind, Xtr, ytr, seed)
        m = _metrics(yte, np.asarray(model.predict(Xte)))
        m.update(fit_seconds=time.perf_counter() - t0, info={k2: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                                                             for k2, v in info.items()})
        row["oracles"][kind] = m
    return row


def secondary_unit(args):
    n, r, k, kind = args
    warnings.filterwarnings("ignore")
    import core.as_trepan as AT
    from core.benchmark.semantic import GroupSemanticProvider
    seed = SECONDARY_SEED
    X, y = make_unit(n, r, k, seed)
    names = [f"x{i:02d}" for i in range(N_FEATURES)]
    # Ontologia programática genérica fixada antes de correr: 8 grupos de 5 features consecutivas (sem usar rótulos nem o teste).
    prov = GroupSemanticProvider({f"G{g}": names[5 * g:5 * g + 5] for g in range(N_FEATURES // 5)})
    ds, _ = AT.dataset_from_arrays(X, y, names, f"o1o2_{config_id(n, r, k)}")
    t0 = time.perf_counter()
    out = AT.run_as_trepan(ds, prov, seed=seed, oracle=kind)
    return {"config": config_id(n, r, k), "n": n, "ratio": r, "k": k, "seed": seed, "oracle": kind,
            "metrics": out.metrics(), "seconds": time.perf_counter() - t0}


def _run(kind_fn, tasks, out_file, jobs):
    done = set()
    if out_file.exists():
        for line in out_file.read_text().splitlines():
            done.add(json.dumps(json.loads(line)["_key"]))
    todo = [t for t in tasks if json.dumps(list(t)) not in done]
    with out_file.open("a") as fh, ProcessPoolExecutor(max_workers=jobs) as ex:
        for t, row in zip(todo, ex.map(kind_fn, todo)):
            row["_key"] = list(t)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"{time.strftime('%H:%M:%S')} {t}", flush=True)


def report(out_dir: Path) -> str:
    rows = [json.loads(line) for line in (out_dir / "primary.jsonl").read_text().splitlines()]
    lines = ["# Avaliação pré-registada O1/O2 — resultados primários (observed_only)", "",
             f"Unidades: {len(rows)} (pré-registadas: {len(N_GRID) * len(RATIO_GRID) * len(K_GRID) * len(SEEDS)}).", ""]
    cfgs = sorted({r["config"] for r in rows}, key=lambda c: [int(x[1:]) for x in c.split("_")])

    def mean(kind, metric, sel):
        v = [r["oracles"][kind][metric] for r in rows if sel(r)]
        return float(np.mean(v)) if v else float("nan")

    lines += ["| configuração | métrica | factory | factory_balanced | optimized | O1 calibrated | O2 optimized_acc |", "|---|---|---|---|---|---|---|"]
    for c in cfgs:
        for metric in ("accuracy", "balanced_accuracy"):
            vals = " | ".join(f"{100 * mean(k, metric, lambda r, c=c: r['config'] == c):.2f}" for k in ORACLES)
            lines.append(f"| {c} | {metric} | {vals} |")
    lines.append("")
    by_cfg = {c: [r for r in rows if r["config"] == c] for c in cfgs}

    def cfg_mean(c, kind, metric):
        return float(np.mean([r["oracles"][kind][metric] for r in by_cfg[c]]))
    imb = [c for c in cfgs if by_cfg[c][0]["ratio"] >= 4]
    d_acc_o1 = [cfg_mean(c, "factory_balanced_calibrated", "accuracy") - cfg_mean(c, "factory_balanced", "accuracy") for c in imb]
    d_ba_o1 = [cfg_mean(c, "factory_balanced_calibrated", "balanced_accuracy") - cfg_mean(c, "factory", "balanced_accuracy") for c in imb]
    big = [c for c in cfgs if by_cfg[c][0]["n"] == 1200]
    rest = [c for c in cfgs if c not in big]
    d_o2_big = [cfg_mean(c, "optimized_acc", "accuracy") - cfg_mean(c, "optimized", "accuracy") for c in big]
    d_o2_rest = [cfg_mean(c, "optimized_acc", "accuracy") - cfg_mean(c, "optimized", "accuracy") for c in rest]
    o1 = bool(np.mean(d_acc_o1) > 0 and np.mean(d_ba_o1) >= 0)
    o2 = bool(np.mean(d_o2_big) > 0 and np.mean(d_o2_rest) >= 0)
    lines += ["## Critérios pré-registados (média sobre configurações; unidade = configuração)", "",
              f"- O1, razão ≥ 4:1 ({len(imb)} configurações): Δaccuracy vs factory_balanced = {100 * np.mean(d_acc_o1):+.2f} pp "
              f"(> 0 exigido); ΔBA vs factory = {100 * np.mean(d_ba_o1):+.2f} pp (≥ 0 exigido) ⇒ **{'PASSA' if o1 else 'FALHA'}**",
              f"  - por configuração Δacc: " + ", ".join(f"{c} {100 * d:+.2f}" for c, d in zip(imb, d_acc_o1)),
              f"  - por configuração ΔBA vs factory: " + ", ".join(f"{c} {100 * d:+.2f}" for c, d in zip(imb, d_ba_o1)),
              f"- O2: Δaccuracy vs optimized, n = 1200 ({len(big)} configurações) = {100 * np.mean(d_o2_big):+.2f} pp (> 0 exigido); "
              f"restantes ({len(rest)}) = {100 * np.mean(d_o2_rest):+.2f} pp (≥ 0 exigido) ⇒ **{'PASSA' if o2 else 'FALHA'}**",
              f"  - por configuração: " + ", ".join(f"{c} {100 * d:+.2f}" for c, d in zip(big + rest, d_o2_big + d_o2_rest)), ""]
    o1_eq = all(r["oracles"]["factory_balanced_calibrated"]["accuracy"] == r["oracles"]["factory"]["accuracy"] for r in rows if r["ratio"] == 1)
    lines += [f"- Controlo: com razão 1:1 o O1 coincide com o factory em todas as unidades: {o1_eq}", ""]
    sec = out_dir / "secondary.jsonl"
    if sec.exists():
        srows = [json.loads(line) for line in sec.read_text().splitlines()]
        lines += ["## Secundária — modelos completos (seed 101, observed_only; não é critério de aceitação)", "",
                  "| configuração | Oracle | MLP acc | AS-TREPAN acc | TO acc | C4.5 acc | AS-TREPAN fid | TO fid | C4.5 fid | ordem acc AS>TO>C4.5 | fid AS>TO, AS>C4.5 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(srows, key=lambda r: ([int(x[1:]) for x in r["config"].split("_")], ORACLES.index(r["oracle"]))):
            m = r["metrics"]
            g = lambda a, k: m.get(a, {}).get(k)
            f = lambda v: "—" if v is None else f"{100 * v:.1f}"
            acc_ok = None not in (g("as_trepan", "accuracy"), g("trepan_original", "accuracy"), g("c45", "accuracy")) and \
                g("as_trepan", "accuracy") > g("trepan_original", "accuracy") > g("c45", "accuracy")
            fid_ok = None not in (g("as_trepan", "fidelity"), g("trepan_original", "fidelity"), g("c45", "fidelity")) and \
                g("as_trepan", "fidelity") > g("trepan_original", "fidelity") and g("as_trepan", "fidelity") > g("c45", "fidelity")
            lines.append(f"| {r['config']} | {r['oracle']} | {f(g('mlp_original', 'accuracy'))} | {f(g('as_trepan', 'accuracy'))} | "
                         f"{f(g('trepan_original', 'accuracy'))} | {f(g('c45', 'accuracy'))} | {f(g('as_trepan', 'fidelity'))} | "
                         f"{f(g('trepan_original', 'fidelity'))} | {f(g('c45', 'fidelity'))} | {'sim' if acc_ok else 'não'} | {'sim' if fid_ok else 'não'} |")
    text = "\n".join(lines) + "\n"
    (out_dir / "REPORT.md").write_text(text)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("primary", "secondary", "report"))
    ap.add_argument("--out", default="results/oracles_o1o2")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 0))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == "primary":
        tasks = list(itertools.product(N_GRID, RATIO_GRID, K_GRID, SEEDS))
        _run(primary_unit, tasks, out / "primary.jsonl", a.jobs)
    elif a.stage == "secondary":
        tasks = list(itertools.product(N_GRID, RATIO_GRID, K_GRID, ORACLES))
        _run(secondary_unit, tasks, out / "secondary.jsonl", a.jobs)
    else:
        print(report(out))


if __name__ == "__main__":
    sys.exit(main())
