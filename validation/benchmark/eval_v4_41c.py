"""Campanhas DEV 4.1-c (docs/v4_nextgen/PREREGISTO_V4_41C.md): E1 (3a/3b), E3 (3a/3b em dados reais) e E2 (1b), sobre a base O_gmm.

    python -m validation.benchmark.eval_v4_41c run    --study e1 --out results/v4_41c [--jobs 4] [--only NOME:SEED ...]
    python -m validation.benchmark.eval_v4_41c cost   --study e3 --out <pasta>        # só tempos e RAM; fora da contagem
    python -m validation.benchmark.eval_v4_41c report --out results/v4_41c

O executor só regista previsões e auditorias; as decisões calculam-se em ``report_v4_41c``. Nada no núcleo é alterado.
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

import numpy as np

from validation.benchmark import v41c_scenarios as S
from validation.benchmark.eval_porta_d1 import ORACLE, REAL_DATASETS, T1_FRACTION

PREREG = Path(__file__).resolve().parents[2] / "docs" / "v4_nextgen" / "PREREGISTO_V4_41C.md"
SEEDS = {"e1": tuple(range(8101, 8111)), "e2": tuple(range(8201, 8211))}
COST_SEED = {"e1": 8199, "e2": 8299}
N_PERM = 3
BASELINES = ("mlp_original", "c45", "trepan_original")
E1_ARMS = ("o_gmm", "g_3a", "g_3b") + tuple(f"g_3b_perm{m}" for m in range(N_PERM)) + ("g_3b_rand", "g_3b_spearman", "g_3b_oracle")
E2_ARMS = ("o_gmm", "g_1b") + tuple(f"g_1b_perm{m}" for m in range(N_PERM)) + ("g_1b_learned",)
E3_ARMS = ("o_gmm", "g_3a", "g_3b", "g_3b_perm0", "g_3b_oracle")
ARMS = {"e1": E1_ARMS, "e2": E2_ARMS, "e3": E3_ARMS}
HOLDOUT = "v41c_h"                               # E3: registo T₁/H


def cfg_name(study, cfg) -> str:
    if study == "e1":
        return "e1_n{}_k{}_c{}".format(*cfg)
    if study == "e2":
        return "e2_n{}_d{}_{}".format(*cfg)
    return str(cfg)


def tasks(study):
    if study == "e3":
        from validation.benchmark import manifest as mf
        return [(study, d, s) for d in sorted(REAL_DATASETS, key=lambda d: d != "digits") for s in mf.MASTER_SEEDS]
    grid = S.E1_GRID if study == "e1" else S.E2_GRID
    return [(study, c, s) for c in sorted(grid, key=lambda c: -c[0]) for s in SEEDS[study]]


def arm_options(arm):
    from core.as_trepan_v4 import AS4Options
    if arm == "o_gmm":
        return AS4Options(sampler="gmm")
    if arm == "g_3a":
        return AS4Options(sampler="gmm", oblique="free")
    if arm.startswith("g_3b"):
        return AS4Options(sampler="gmm", oblique="owl")
    if arm.startswith("g_1b"):
        return AS4Options(sampler="gmm", owl_projection=True)
    raise ValueError(arm)


def arm_semantics(arm, owl, X, oracle, seeds, audit):
    """Estrutura entregue ao mecanismo de cada braço; os controlos só trocam a origem da estrutura."""
    from core.v4.semantics import V4Semantics
    d = X.shape[1]
    if arm in ("o_gmm", "g_3a"):
        return None
    if arm in ("g_3b", "g_1b"):
        return owl
    if arm.startswith("g_3b_perm"):
        g, audit[arm] = S.permuted_groups(owl.groups, d, seeds[int(arm[-1])])
    elif arm == "g_3b_rand":
        g = S.random_groups(owl.groups, d, seeds[N_PERM])
    elif arm == "g_3b_spearman":
        g = S.spearman_groups(X, len(owl.groups))
    elif arm == "g_3b_oracle":
        with oracle.scope("control::gradient_groups"):
            g, rows = S.oracle_gradient_groups(oracle, X, len(owl.groups))
        audit[arm] = {"oracle_rows": rows}
    elif arm.startswith("g_1b_perm"):
        return V4Semantics(constraints=S.permuted_constraints(owl.constraints, d, seeds[int(arm[-1])]), source=arm)
    elif arm == "g_1b_learned":
        return V4Semantics(constraints=S.learned_constraints(X), source=arm)
    else:
        raise ValueError(arm)
    truth = {frozenset(t) for t in owl.groups}
    audit.setdefault(arm, {}).update(groups=[list(t) for t in g], owl_groups_recovered=sum(frozenset(t) in truth for t in g))
    return V4Semantics(groups=g, source=arm)


def tree_record(tree) -> dict:
    from core.v4.oblique_splits import ObliqueTest, test_literal_count
    tests = [t for _, t in tree.iter_splits()]
    out = {"nodes": int(tree.node_count_), "literals": int(sum(map(test_literal_count, tests))),
           "oblique_splits": sum(isinstance(t, ObliqueTest) for t in tests), "membership_queries": int(tree.membership_queries_)}
    for a in ("v4_oblique_audit_", "v4_projection_audit_", "v4_sampler_audit_"):
        if hasattr(tree, a):
            out[a.strip("_")] = getattr(tree, a)
    return out


def make_runner(cfg_bench, study, owl, control_seeds):
    import core.as_trepan as AT
    import core.benchmark.runner as RB
    from core.as_trepan_v4 import v4_patched_trees
    own = ARMS[study]

    class V41cRunner(AT.V34Runner):
        records: dict = {}
        controls: dict = {}

        def _fit_eval_as(self, spec, params_from, args, kwargs, ctx=None):
            if params_from not in own:
                return super()._fit_eval_as(spec, params_from, args, kwargs, ctx)
            audit = self.controls.setdefault(spec.arm_id, {})
            sem = arm_semantics(params_from, owl, np.asarray(args[1], dtype=float), kwargs["fo"], control_seeds, audit)
            t0 = time.perf_counter()
            with v4_patched_trees(arm_options(params_from), sem):
                row, pred = super()._fit_eval_as(spec, params_from, args, kwargs, ctx)
            self.records[spec.arm_id] = dict(tree_record(AT._LAST_TREE[0]), seconds=time.perf_counter() - t0)
            return row, pred

        def _run_arm(self, spec, *args, **kw):
            if spec.arm_id != HOLDOUT:
                return super()._run_arm(spec, *args, **kw)
            args, extra = list(args[:19]), list(args[19:])
            return self._holdout(spec, args, dict(zip(("fo", "fe", "oracle_train_pred", "structural"), extra), **kw))

        def _holdout(self, spec, args, kw):
            """T₁/H e oráculo aninhado em T₁, iguais aos da porta-d1/4.1-a/4.1-b."""
            from sklearn.model_selection import train_test_split
            from core.scientific_experiment_contract import freeze_oracle
            seed, Xtr, ytr = int(args[16]), np.asarray(args[1]), np.asarray(args[2])
            self._unit_seed = seed
            idx = np.arange(len(ytr))
            rs = int(np.random.SeedSequence([seed & 0xFFFFFFFF, 0xD1, 0x48]).generate_state(1)[0])
            try:
                t1, h = train_test_split(idx, train_size=T1_FRACTION, stratify=ytr, random_state=rs)
            except ValueError:
                t1, h = train_test_split(idx, train_size=T1_FRACTION, random_state=rs)
            t1, h = np.sort(t1), np.sort(h)
            mlp, _ = RB.fit_mlp(Xtr[t1], ytr[t1], seed, self.cfg.mlp_trials, self.cfg.inner_cv_splits)
            fo = freeze_oracle(mlp, Xtr[t1], builder="v41c_nested_t1")
            with fo.scope("v41c::holdout::oracle"):
                ref_1, ref_h = np.asarray(fo.predict(Xtr[t1])), np.asarray(fo.predict(Xtr[h]))
            fa = list(args)
            fa[1:5] = [Xtr[t1], ytr[t1], Xtr[h], ytr[h]]
            fa[12] = {"mlp_original": ref_h}
            fkw = dict(kw, fo=fo, oracle_train_pred=ref_1)
            digits = lambda v: ",".join(str(int(x)) for x in v)
            rec = {"y_true": digits(ytr[h]), "oracle_pred": digits(ref_h), "predictions": {}, "t1_size": len(t1), "h_size": len(h)}
            for a in ("trepan_original",) + own:
                sp = dataclasses.replace(self._specs[a], arm_id=f"holdout::{a}")
                _, p = self._fit_eval_as(sp, a, fa, fkw)
                rec["predictions"][a] = digits(p)
            self.records[HOLDOUT] = rec
            row, pred = self._fit_eval_as(spec, "trepan_original", args, kw)
            row["arm"] = HOLDOUT
            return row, pred

    runner = V41cRunner(cfg_bench)
    runner.records, runner.controls = {}, {}
    base = runner._specs["trepan_original"]
    extra = own + ((HOLDOUT,) if study == "e3" else ())
    for aid in extra:
        sp = dataclasses.replace(base, arm_id=aid, description=f"4.1-c {study}: {aid}")
        runner.arms.append(sp)
        runner._specs[aid], runner.v34_extra[aid] = sp, {}
    runner.v34_extra.setdefault("trepan_original", {})
    want = BASELINES + extra
    runner.arms = [a for a in runner.arms if a.arm_id in want]
    if len(runner.arms) != len(want):
        raise RuntimeError(f"braços em falta: {set(want) - {a.arm_id for a in runner.arms}}")
    return runner


def load_unit(study, cfg, seed):
    """(dataset, caminho OWL, n_treino ou None)."""
    import core.as_trepan as AT
    if study == "e3":
        from validation.benchmark import datasets as D
        spec = D.REGISTRY[cfg]
        return spec.load()[0], str(spec.ontology_path), None
    X, y, n = (S.make_e1 if study == "e1" else S.make_e2)(cfg, seed)
    kind = "e1" if study == "e1" else f"e2_{cfg[2]}_d{cfg[1]}"
    return AT.dataset_from_arrays(X, y, S.study_names(study, X.shape[1]), cfg_name(study, cfg))[0], str(S.owl_path(kind)), n


def fit_unit(study, cfg, seed):
    import core.as_trepan as AT
    import core.benchmark.runner as RB
    from core.v4.semantics import semantics_from_owl
    ds, owl_file, n_train = load_unit(study, cfg, seed)
    owl = semantics_from_owl(owl_file, ds.feature_names)
    if owl.source != "owl" or not (owl.constraints if study == "e2" else owl.groups):
        raise RuntimeError(f"OWL sem estrutura utilizável: {owl.reason}")
    tag = int(hashlib.sha256(cfg_name(study, cfg).encode()).hexdigest()[:8], 16)
    seeds = [int(x) for x in np.random.SeedSequence([int(seed), 0x41C0, tag]).generate_state(N_PERM + 1)]
    runner = make_runner(AT.as_trepan_config(seed), study, owl, seeds)
    original = RB.make_splits

    def fixed(labels, **kw):
        sp = original(labels, **kw)[0]
        tr, te = np.arange(n_train), np.arange(n_train, len(labels))
        return [dataclasses.replace(sp, train_idx=tr, test_idx=te, split_hash=hashlib.sha256(tr.tobytes() + b"|" + te.tobytes()).hexdigest())]

    if n_train is not None:
        RB.make_splits = fixed
    try:
        with AT.oracle_builder(ORACLE):
            result = runner.run(ds, None)            # a OWL só entra pelos mecanismos v4; os baselines nunca a veem
    finally:
        RB.make_splits = original
    if result.skipped:
        raise RuntimeError(f"braços não executados: {result.skipped}")
    return result, runner, owl, owl_file


def run_unit(args):
    study, cfg, seed, out, cost_only = args
    warnings.filterwarnings("ignore")
    from core.benchmark.io import _clean
    name = cfg_name(study, cfg)
    path = Path(out) / ("cost" if cost_only else "raw") / study / name / f"seed{seed}.json"
    if path.exists():
        return study, name, seed, None
    t0 = time.perf_counter()
    result, runner, owl, owl_file = fit_unit(study, cfg, seed)
    secs = time.perf_counter() - t0
    rows = {r["arm"]: r for r in result.rows}
    if cost_only:                                    # nenhuma métrica é escrita
        import resource
        payload = {"unit": name, "seed": seed, "seconds": secs, "max_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576,
                   "arm_seconds": {a: v["seconds"] for a, v in runner.records.items() if "seconds" in v},
                   "row_seconds": {a: r.get("arm_time_s") for a, r in rows.items()}, "mlp_seconds": rows["mlp_original"].get("mlp_training_time")}
    else:
        pred = result.predictions
        digits = lambda v: ",".join(str(int(x)) for x in v)
        oracle_col = next(c for c in pred.columns if c.startswith("oraclepred__"))
        payload = {"study": study, "unit": name, "config": cfg if isinstance(cfg, str) else list(cfg), "seed": int(seed), "seconds": secs,
                   "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest(), "owl_sha256": hashlib.sha256(Path(owl_file).read_bytes()).hexdigest(),
                   "owl": {"groups": [list(g) for g in owl.groups], "intervals": len(owl.constraints.intervals),
                           "disjunctions": len(owl.constraints.disjunctions)},
                   "manifest": result.manifest, "oracle_id": rows["trepan_original"]["oracle_id"], "y_true": digits(pred["y_real"]),
                   "oracle_pred": digits(pred[oracle_col]),
                   "predictions": {a: digits(pred[f"pred__{a}"]) for a in BASELINES + ARMS[study]},
                   "trees": runner.records, "controls": runner.controls, "rows": rows}
    body = json.dumps(_clean(payload), ensure_ascii=False).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(body)
    path.with_suffix(".sha256").write_bytes(hashlib.sha256(body).hexdigest().encode())
    tmp.rename(path)                                 # existir = unidade concluída
    path.chmod(0o444)
    return study, name, seed, secs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("run", "cost", "report"))
    ap.add_argument("--study", choices=("e1", "e2", "e3"))
    ap.add_argument("--out", default="results/v4_41c")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="NOME:SEED")
    a = ap.parse_args(argv)
    if a.stage == "report":
        from validation.benchmark.report_v4_41c import report
        print(report(Path(a.out)))
        return
    if a.study is None:
        ap.error("--study é obrigatório")
    if a.stage == "cost":
        todo = [("e3", "digits", 42)] if a.study == "e3" else [(a.study, max(S.E1_GRID if a.study == "e1" else S.E2_GRID), COST_SEED[a.study])]
    else:
        todo = [t for t in tasks(a.study) if a.only is None or f"{cfg_name(t[0], t[1])}:{t[2]}" in set(a.only)]
    with ProcessPoolExecutor(max_workers=a.jobs, max_tasks_per_child=1) as ex:
        futs = {ex.submit(run_unit, (*t, a.out, a.stage == "cost")): t for t in todo}
        for f in as_completed(futs):
            st, c, s = futs[f]
            try:
                secs = f.result()[3]
                print(f"{time.strftime('%H:%M:%S')} {cfg_name(st, c)} seed{s} " + ("já existia" if secs is None else f"ok {secs:.0f}"), flush=True)
            except Exception as e:                   # noqa: BLE001 - uma falha fica à vista e não derruba as outras unidades
                print(f"{time.strftime('%H:%M:%S')} {cfg_name(st, c)} seed{s} FALHOU {e!r}"[:400], flush=True)


if __name__ == "__main__":
    main()
