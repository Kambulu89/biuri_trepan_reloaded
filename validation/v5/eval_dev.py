"""Campanha DEV das frentes 1 e 2 da v4.5 (docs/v5/PREREGISTO_DEV.md).

    python -m validation.v5.eval_dev cost   --out results/v5/custo_dev                       # só tempos e RAM, nenhuma métrica
    python -m validation.v5.eval_dev freeze
    python -m validation.v5.eval_dev run    --out <pasta>/results/v5/dev --branch results/v5-dev     # 220 unidades
    python -m validation.v5.eval_dev report --out <pasta>/results/v5/dev                     # recusa enquanto faltar uma unidade

``--combo`` corre à parte a combinação de duas frentes aprovadas, se só passar uma parte (§3 do pré-registo).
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
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from validation.benchmark.eval_porta_d1 import ORACLE
from validation.benchmark.eval_v4_41c import tree_record
from validation.benchmark.eval_v4_42 import BASELINES, Committer, encode, holdout_split, peak_rss_gb, write_unit
from validation.benchmark.eval_v4_44 import environment, file_hashes, run_queue
from validation.v5.synthetics import DEV_PROBLEMS

ARMS = ("base_v4", "v4_nodes", "f1_blocks", "f2_refine", "f2_soft", "v45")
COMBOS = {"f1_refine": ("f1_blocks", "f2_refine"), "f1_soft": ("f1_blocks", "f2_soft"), "refine_soft": ("f2_refine", "f2_soft")}
EVAL_ROWS, TRAIN_ROWS = 2000, (400, 1500)
SEEDS = tuple(range(9101, 9111))
GROUPS = {"A": ("onehot", "onehot_many", "mixed"), "B": ("regions_k3", "regions_k5", "regions_k7", "rare_k5"), "C": ("binary_chain", "null_k5"),
          "D": ("iris", "wine", "breast_cancer", "digits")}
ROOT = Path(__file__).resolve().parents[2]
PREREG, FREEZE = ROOT / "docs" / "v5" / "PREREGISTO_DEV.md", ROOT / "docs" / "v5" / "CONGELAMENTO_DEV.json"
MAX_RSS_GB = 4.0
COST_SEED = 9001
# a forma «digits_shape» tem as dimensões do maior conjunto real de regressão (1797 × 64, 10 classes), com dados sintéticos
COST_TASKS = (("digits_shape", 1347), ("regions_k7", 1500), ("rare_k5", 1500), ("onehot", 1500), ("mixed", 1500), ("binary_chain", 1500),
              ("regions_k7", 400), ("onehot", 400), ("mixed", 400), ("regions_k3", 400))


def config_name(name, n_train) -> str:
    return name if n_train is None else f"{name}_n{n_train}"


def tasks():
    """(problema, linhas de treino ou None nos reais, semente); uma semente completa de cada vez, as unidades mais lentas primeiro."""
    synth = [(p, n) for n in sorted(TRAIN_ROWS, reverse=True) for g in "CBA" for p in GROUPS[g]]
    return [(p, n, s) for s in SEEDS for p, n in [("digits", None)] + synth + [(p, None) for p in GROUPS["D"] if p != "digits"]]


_FRONTS = {"f1_blocks": {"sampler": "gmm_blocks"}, "f2_refine": {"refinement": True}, "f2_soft": {"soft_leaves": "shrunk"}}


def arm_options(arm):
    from core.v5.options import AS5Options
    fronts = {"base_v4": (), "v4_nodes": (), "v45": tuple(_FRONTS), **COMBOS}.get(arm) if arm not in _FRONTS else (arm,)
    return AS5Options(**{k: v for f in fronts for k, v in _FRONTS[f].items()})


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


def make_runner(cfg, arms=ARMS):
    import core.as_trepan as AT

    class DevRunner(AT.V34Runner):
        def _fit_eval_as(self, spec, params_from, args, kwargs, ctx=None):
            if params_from not in arms:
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
    for aid in arms:
        sp = dataclasses.replace(base, arm_id=aid, description=f"v4.5 DEV: {aid}")
        runner.arms.append(sp)
        runner._specs[aid], runner.v34_extra[aid] = sp, {}
    runner.v34_extra.setdefault("trepan_original", {})
    want = BASELINES + tuple(arms)
    runner.arms = [a for a in runner.arms if a.arm_id in want]
    if len(runner.arms) != len(want):
        raise RuntimeError(f"braços em falta: {set(want) - {a.arm_id for a in runner.arms}}")
    return runner


def load_real(name: str):
    from validation.benchmark import datasets as D
    return D.REGISTRY[name].load()[0]


def fit_unit(name: str, n_train, seed: int, config=None, arms=ARMS):
    """Sintéticos: treina nas primeiras ``n_train`` linhas e avalia nas restantes, independentes. Reais (``n_train`` None): treina em T₁ e
    avalia em H, ambos dentro do treino; o teste externo nunca é previsto nem avaliado."""
    import core.as_trepan as AT
    import core.benchmark.runner as RB
    if n_train is None:
        ds = load_real(name)
    else:
        X, y = make_data(name, n_train, seed)
        ds = AT.dataset_from_arrays(X, y, [f"x{j}" for j in range(X.shape[1])], f"{name}_n{n_train}")[0]
    runner, original = make_runner(config or AT.as_trepan_config(seed), arms), RB.make_splits

    def fixed(labels, **kw):
        sp = original(labels, **kw)[0]
        if n_train is None:
            a, b = holdout_split(np.asarray(labels)[sp.train_idx], seed)
            tr, te = np.asarray(sp.train_idx)[a], np.asarray(sp.train_idx)[b]
        else:
            tr, te = np.arange(n_train), np.arange(n_train, len(labels))
        return [dataclasses.replace(sp, train_idx=tr, test_idx=te, split_hash=hashlib.sha256(tr.tobytes() + b"|" + te.tobytes()).hexdigest())]

    RB.make_splits = fixed
    try:
        with AT.oracle_builder(ORACLE):
            result = runner.run(ds, None)
    finally:
        RB.make_splits = original
    if result.skipped:
        raise RuntimeError(f"braços não executados: {result.skipped}")
    return result, runner


# ---------------------------------------------------------------- congelamento
def frozen_files():
    return sorted([PREREG, *(p for d in ("core", "validation") for p in (ROOT / d).rglob("*.py"))])


def frozen_state() -> dict:
    return {"groups": {k: list(v) for k, v in GROUPS.items()}, "train_rows": list(TRAIN_ROWS), "eval_rows": EVAL_ROWS, "seeds": list(SEEDS), "arms": list(ARMS),
            "environment": environment(), "files": file_hashes(frozen_files())}


def write_freeze() -> dict:
    if FREEZE.exists():
        raise SystemExit(f"{FREEZE.name} já existe: um congelamento não se reescreve")
    out = frozen_state()
    FREEZE.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def check_freeze() -> str:
    """Hash do congelamento, ou erro: nada corre nem se reporta com código, pré-registo, desenho ou versões diferentes dos congelados."""
    if not FREEZE.exists():
        raise SystemExit(f"campanha DEV não congelada: falta {FREEZE.name}")
    body, now = json.loads(FREEZE.read_text(encoding="utf-8")), frozen_state()
    diff = sorted(k for k in set(now["files"]) | set(body["files"]) if now["files"].get(k) != body["files"].get(k))
    diff += [k for k in now if k != "files" and now[k] != body[k]]
    if diff:
        raise SystemExit(f"diferente do congelado: {diff[:10]}")
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- unidades
def unit_dir(out, stage, name, n_train, seed) -> Path:
    return Path(out) / "raw" / stage / config_name(name, n_train) / f"seed{seed}"


def run_cost(args):
    """(segundos, pico de RAM em GB). Só escreve tempos e RAM."""
    from core.benchmark.io import _clean
    name, n_train, seed, out, _cost_only = args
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


def run_unit(args):
    """(segundos ou None se já existia, pico de RAM em GB). ``stage``: "main" ou o nome de uma combinação de ``COMBOS``."""
    from core.benchmark.io import _clean
    stage, name, n_train, seed, out = args
    warnings.filterwarnings("ignore")
    frozen = check_freeze()
    udir = unit_dir(out, stage, name, n_train, seed)
    if (udir / "UNIT_SHA256.json").exists():
        return None, 0.0
    t0 = time.perf_counter()
    arms = ARMS if stage == "main" else ("base_v4", stage)
    result, runner = fit_unit(name, n_train, seed, arms=arms)
    secs, rss = time.perf_counter() - t0, peak_rss_gb()
    rows, pred = {r["arm"]: r for r in result.rows}, result.predictions
    oracle_col = next(c for c in pred.columns if c.startswith("oraclepred__"))
    write_unit(udir, _clean({
        "study": stage, "unit": config_name(name, n_train), "problem": name, "seed": int(seed), "seconds": secs, "max_rss_gb": rss,
        "evaluation": "holdout_inside_train" if n_train is None else "independent_rows", "freeze_sha256": frozen, "manifest": result.manifest,
        "oracle_id": rows["trepan_original"]["oracle_id"], "y_true": encode(pred["y_real"]), "oracle_pred": encode(pred[oracle_col]),
        "predictions": {a: encode(pred[f"pred__{a}"]) for a in BASELINES + tuple(arms)}, "trees": runner.records, "rows": rows}))
    return secs, rss


class DevCommitter(Committer):
    def _git(self, *a, **k):
        return super()._git(*(x.replace("4.2 DEV: unidade", "v4.5 DEV: unidade", 1) for x in a), **k)


def run_campaign(todo, out, jobs, committer=None, worker=run_unit, log=print):
    """Um processo novo por unidade. A primeira falha fica registada e impede novos lançamentos (§4); as unidades a correr acabam."""
    todo, running, failed, stop = list(todo), {}, [], None
    with ProcessPoolExecutor(max_workers=jobs, max_tasks_per_child=1) as ex:
        while running or (todo and not stop):
            while todo and not stop and len(running) < jobs:
                t = todo.pop(0)
                running[ex.submit(worker, (*t, str(out)))] = t
            for f in wait(running, return_when=FIRST_COMPLETED)[0]:
                t = running.pop(f)
                label = f"{time.strftime('%H:%M:%S')} {config_name(*t[1:3])} seed{t[3]}"
                try:
                    secs, rss = f.result()
                except Exception as e:                # noqa: BLE001
                    failed.append(t)
                    stop = stop or "uma unidade falhou"
                    line = f"{label} FALHOU {e!r}"[:600]
                    log(line, flush=True)
                    Path(out).mkdir(parents=True, exist_ok=True)
                    with open(Path(out) / "falhas.log", "a", encoding="utf-8") as fh:
                        fh.write(f"{time.strftime('%Y-%m-%d')} {t[0]} {line}\n")
                    continue
                log(f"{label} " + ("já existia" if secs is None else f"ok {secs:.0f}s {rss:.2f}GB") + (f" | {committer.commit()}" if committer else ""), flush=True)
                if rss > MAX_RSS_GB:
                    stop = stop or f"uma unidade usou {rss:.1f} GB (limite {MAX_RSS_GB:g})"
    log(f"fim: {len(failed)} falhas; {len(todo)} por lançar" + (f"; PARAGEM: {stop}" if stop else ""), flush=True)
    return failed, stop


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("cost", "freeze", "run", "report"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--combo", choices=tuple(COMBOS), default=None)
    ap.add_argument("--branch", default=None, help="ramo results/* onde cada unidade concluída fica num commit")
    ap.add_argument("--trailer", default="", help="linhas finais das mensagens de commit")
    a = ap.parse_args(argv)
    out = Path(a.out or ("results/v5/custo_dev" if a.stage == "cost" else "results/v5/dev"))
    if a.stage == "freeze":
        for name in GROUPS["D"]:                      # os dados têm de carregar antes de congelar; nenhum modelo é treinado
            load_real(name)
        print(len(write_freeze()["files"]), "ficheiros congelados")
        return
    if a.stage == "report":
        from validation.v5.report_dev import report
        print(report(out, a.combo))
        return
    if a.stage == "cost":
        failed, stop = run_queue([(*t, COST_SEED) for t in COST_TASKS], out, a.jobs, True, worker=run_cost)
    else:
        check_freeze()
        if a.combo:                                   # só depois do relatório principal, e só a combinação que ele indica
            from validation.v5.report_dev import required_combo
            if required_combo(out) != a.combo:
                raise SystemExit(f"o relatório principal não pede a combinação {a.combo}")
        committer = DevCommitter(out, a.branch, a.trailer.replace("\\n", "\n")) if a.branch else None
        failed, stop = run_campaign([(a.combo or "main", *t) for t in tasks()], out, a.jobs, committer)
    raise SystemExit(1 if failed or stop else 0)


if __name__ == "__main__":
    main()
