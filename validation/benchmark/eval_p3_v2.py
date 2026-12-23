"""Estudo P3-v2 (docs/v4_nextgen/PREREGISTO_P3_V2.md): o mecanismo R distingue a ontologia certa de uma ontologia permutada coerente?

    python -m validation.benchmark.eval_p3_v2 run    --out results/p3_v2 [--jobs 4] [--only NOME:SEED ...]
    python -m validation.benchmark.eval_p3_v2 report --out results/p3_v2

Sintético estruturado; árvore e oráculo ajustados em n_train linhas e avaliados em EVAL_ROWS linhas independentes da mesma população.
O mecanismo R é exatamente o braço ``r_to`` da porta-d1. O executor só regista previsões e auditorias; as decisões calculam-se no relatório.
"""
from __future__ import annotations

from validation.benchmark import run as R      # PRIMEIRO: fixa o ambiente numérico (igual às campanhas)

import argparse
import dataclasses
import hashlib
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import NormalDist

import numpy as np

from validation.benchmark.eval_porta_d1 import FLIP, GROUP_SIZE, N_GROUPS, N_INFORMATIVE, ORACLE, SIGMA

PREREG = Path(__file__).resolve().parents[2] / "docs" / "v4_nextgen" / "PREREGISTO_P3_V2.md"
GRID = tuple((n, r, k) for n in (400, 1200) for r in (1, 4) for k in (2, 3))
SEEDS = tuple(range(5001, 5011))
COST_SEED = 5999                               # medição de custo, fora da contagem
TRAIN_FRACTION = 0.75                          # n_train = 0,75·n (300/900): o treino completo da porta-d1
EVAL_ROWS = 5000
N_PERM = 3
PERM_ARMS = tuple(f"r_to_permc{m}" for m in range(N_PERM))
CONTROL_ARMS = PERM_ARMS + ("r_to_randc", "r_to_conv")
ARMS = ("mlp_original", "c45", "trepan_original", "r_to") + CONTROL_ARMS
NAMES = [f"x{i:02d}" for i in range(N_GROUPS * GROUP_SIZE)]
GROUPS = {f"G{g}": NAMES[GROUP_SIZE * g:GROUP_SIZE * (g + 1)] for g in range(N_GROUPS)}


def unit_name(cfg) -> str:
    return "p3v2_n{}_r{}_k{}".format(*cfg)


def tasks():
    return [(c, s) for c in sorted(GRID, key=lambda c: -c[0]) for s in SEEDS]


def make_data(cfg, seed: int):
    """(X, y, n_train): primeiro o treino, depois EVAL_ROWS linhas independentes com os mesmos pesos w.

    A sequência aleatória depende da seed E da configuração, por isso as execuções são independentes entre si. Os limiares das classes são
    quantis populacionais de s ~ N(0, |w|²): a amostra de avaliação não influencia o treino."""
    n, r, k = cfg
    ss = np.random.SeedSequence([int(seed), 0x5EE2, int(n), int(r), int(k)])
    rw, rt, re = (np.random.default_rng(c) for c in ss.spawn(3))
    w = rw.normal(size=N_INFORMATIVE)
    props = np.array([r] + [1] * (k - 1), dtype=float)
    cuts = [NormalDist(0.0, float(np.linalg.norm(w))).inv_cdf(float(q)) for q in np.cumsum(props)[:-1] / props.sum()]

    def draw(rng, m):
        z = rng.normal(size=(m, N_GROUPS))
        X = np.repeat(z, GROUP_SIZE, axis=1) + SIGMA * rng.normal(size=(m, N_GROUPS * GROUP_SIZE))
        y = np.digitize(z[:, :N_INFORMATIVE] @ w, cuts)
        flip = rng.random(m) < FLIP
        y[flip] = (y[flip] + rng.integers(1, k, size=int(flip.sum()))) % k
        return X, y

    n_train = int(round(TRAIN_FRACTION * n))
    (Xt, yt), (Xe, ye) = draw(rt, n_train), draw(re, EVAL_ROWS)
    return np.vstack([Xt, Xe]), np.concatenate([yt, ye]), n_train


def control_contexts(cfg, seed: int, Xtr):
    """Contextos semânticos dos controlos, ajustados só no treino: 3 permutações acopladas, grupos aleatórios e grupos por correlação."""
    from core.benchmark.semantic import (ConventionalFeatureProvider, DecoupledRandomOwlProvider, GroupSemanticProvider,
                                         NamePermutedOwlProvider, column_groups, control_validity)
    from core.v32_options import alignment_eligibility
    base = GroupSemanticProvider(GROUPS)
    real = base.build(Xtr, NAMES, seed)
    ds = [int(x) for x in np.random.SeedSequence([int(seed), 0xC7A1, *map(int, cfg)]).generate_state(N_PERM + 2)]
    ctx = {a: NamePermutedOwlProvider(base, ds[m]).build(Xtr, NAMES, seed, real_ctx=real) for m, a in enumerate(PERM_ARMS)}
    ctx["r_to_randc"] = DecoupledRandomOwlProvider(base, ds[N_PERM], ds[N_PERM + 1]).build(Xtr, NAMES, seed, real_ctx=real)
    conv = ConventionalFeatureProvider(N_GROUPS).build(Xtr, NAMES, seed)
    found = conv.info["conventional_groups"]          # grupos descobertos por correlação, entregues ao MESMO mecanismo que os da ontologia
    ctx["r_to_conv"] = GroupSemanticProvider({f"C{i}": g for i, g in enumerate(found)}).build(Xtr, NAMES, seed)
    z = lambda c: float(alignment_eligibility(np.asarray(Xtr, dtype=float), column_groups(c), seed=int(seed))["z"])
    audit = {"r_to": {"z": z(real)}}
    for a, c in ctx.items():
        audit[a] = {"z": z(c), "retention": (c.info.get("perm_meta") or {}).get("retention"), "n_derived": len(c.onto_idx)}
        if a != "r_to_conv":
            v = control_validity(real, c, Xtr)
            if not v["valid"]:
                raise RuntimeError(f"controlo {a} inválido: {v['reasons']}")
    truth = {frozenset(g) for g in GROUPS.values()}
    audit["r_to_conv"]["true_groups_recovered"] = sum(frozenset(g) in truth for g in found)
    return ctx, audit


def make_runner(cfg_bench, contexts):
    import core.as_trepan as AT

    class P3Runner(AT.V34Runner):
        def _run_arm(self, spec, *args, **kw):
            if spec.arm_id in contexts:
                args = list(args)
                args[10] = contexts[spec.arm_id]          # ctx_real → contexto do controlo; tudo o resto igual a ``r_to``
            return super()._run_arm(spec, *args, **kw)

    runner = P3Runner(cfg_bench)
    params = dict(AT.R_SOFT, **AT.CM, hybrid_gain_eta0=0.0)   # = braço ``r_to`` da porta-d1
    for aid in ("r_to",) + tuple(contexts):
        sp = dataclasses.replace(runner._specs["r_cm"], arm_id=aid, description=f"P3-v2: {aid}", control=aid != "r_to")
        runner.arms.append(sp)
        runner._specs[aid], runner.v34_extra[aid] = sp, dict(params)
    want = ("mlp_original", "c45", "trepan_original", "r_to") + tuple(contexts)
    runner.arms = [a for a in runner.arms if a.arm_id in want]
    if len(runner.arms) != len(want):
        raise RuntimeError("braços em falta ou repetidos")
    return runner


def fit_unit(cfg, seed: int):
    import core.as_trepan as AT
    import core.benchmark.runner as RB
    X, y, n_train = make_data(cfg, seed)
    contexts, audit = control_contexts(cfg, seed, X[:n_train])
    from core.benchmark.semantic import GroupSemanticProvider
    ds, _ = AT.dataset_from_arrays(X, y, NAMES, unit_name(cfg))
    original = RB.make_splits

    def fixed_split(labels, **kw):
        sp = original(labels, **kw)[0]
        tr, te = np.arange(n_train), np.arange(n_train, len(labels))
        return [dataclasses.replace(sp, train_idx=tr, test_idx=te, split_hash=hashlib.sha256(tr.tobytes() + b"|" + te.tobytes()).hexdigest())]

    RB.make_splits = fixed_split
    try:
        with AT.oracle_builder(ORACLE):
            result = make_runner(AT.as_trepan_config(seed), contexts).run(ds, GroupSemanticProvider(GROUPS))
    finally:
        RB.make_splits = original
    if result.skipped:
        raise RuntimeError(f"{unit_name(cfg)}/{seed}: braços não executados {result.skipped}")
    return result, audit, n_train


def run_unit(args):
    cfg, seed, out = args
    warnings.filterwarnings("ignore")
    from core.benchmark.io import _clean
    name = unit_name(cfg)
    path = Path(out) / "raw" / name / f"seed{seed}.json"
    if path.exists():
        return name, seed, None
    t0 = time.perf_counter()
    result, audit, n_train = fit_unit(cfg, seed)
    pred, digits = result.predictions, lambda v: "".join(str(int(x)) for x in v)
    oracle_col = next(c for c in pred.columns if c.startswith("oraclepred__"))
    rows = {r["arm"]: r for r in result.rows}
    if set(rows) != set(ARMS):
        raise RuntimeError(f"braços inesperados: {sorted(rows)}")
    secs = time.perf_counter() - t0
    payload = {"unit": name, "config": list(cfg), "seed": int(seed), "n_train": n_train, "n_eval": len(pred), "seconds": secs,
               "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest(), "manifest": result.manifest, "controls": audit,
               "oracle_id": rows["trepan_original"]["oracle_id"], "y_true": digits(pred["y_real"]), "oracle_pred": digits(pred[oracle_col]),
               "predictions": {a: digits(pred[f"pred__{a}"]) for a in ARMS}, "rows": rows}
    body = json.dumps(_clean(payload), ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(body.encode("utf-8"))
    path.with_suffix(".sha256").write_bytes(hashlib.sha256(body.encode("utf-8")).hexdigest().encode())
    tmp.rename(path)                                  # o JSON só aparece completo; existir = unidade concluída
    path.chmod(0o444)
    return name, seed, secs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("run", "report"))
    ap.add_argument("--out", default="results/p3_v2")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="NOME:SEED")
    a = ap.parse_args(argv)
    if a.stage == "report":
        from validation.benchmark.report_p3_v2 import report
        print(report(Path(a.out)))
        return
    todo = [(c, s, a.out) for c, s in tasks()]
    if a.only:
        todo = [(c, s, a.out) for c in GRID for s in SEEDS + (COST_SEED,) if f"{unit_name(c)}:{s}" in set(a.only)]
    with ProcessPoolExecutor(max_workers=a.jobs, max_tasks_per_child=1) as ex:
        futs = {ex.submit(run_unit, t): t for t in todo}
        for f in as_completed(futs):
            c, s, _ = futs[f]
            try:
                secs = f.result()[2]
                print(f"{time.strftime('%H:%M:%S')} {unit_name(c)} seed{s} " + ("já existia" if secs is None else f"ok {secs:.0f}"), flush=True)
            except Exception as e:
                print(f"{time.strftime('%H:%M:%S')} {unit_name(c)} seed{s} FALHOU {e!r}"[:400], flush=True)


if __name__ == "__main__":
    main()
