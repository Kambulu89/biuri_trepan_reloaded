"""Campanha DEV 4.1-b (docs/v4_nextgen/PREREGISTO_V4_41B.md): poda por validação + refinamento do erro residual sobre a base O_gmm.

  python -m validation.benchmark.eval_v4_41b run    --out results/v4_41b [--jobs 4] [--only NOME:SEED ...]
  python -m validation.benchmark.eval_v4_41b report --out results/v4_41b

Mesmas 60 unidades, mesmo T₁/H e mesmo oráculo aninhado da porta-d1/4.1-a. O executor só REGISTA acertos por linha de H (accuracy e
fidelidade ao oráculo aninhado), nós, tempos e auditorias da poda; as hipóteses calculam-se no relatório, só dos brutos.
Nada no núcleo é alterado: os mecanismos vêm de ``core.as_trepan_v4`` (flags). As unidades UCI não são tocadas.
"""
from __future__ import annotations

from validation.benchmark import run as R      # PRIMEIRO: fixa o ambiente numérico (igual às campanhas)

import argparse
import contextlib
import dataclasses
import hashlib
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from validation.benchmark.eval_v4_41a import (GROUP_SIZE, N_GROUPS, ORACLE, T1_FRACTION, make_structured, tasks, unit_name)

PREREG = Path(__file__).resolve().parents[2] / "docs" / "v4_nextgen" / "PREREGISTO_V4_41B.md"
REFINE_EXTRA_NODES = 16                                      # D41b-a: orçamento global do refinamento


def arm_options():
    from core.as_trepan_v4 import AS4Options
    return {
        "trepan_original": AS4Options(),
        "o_gmm": AS4Options(sampler="gmm"),
        "o_gmm_p": AS4Options(sampler="gmm", validation_pruning=True),
        "o_gmm_pr": AS4Options(sampler="gmm", validation_pruning=True, refine_extra_nodes=REFINE_EXTRA_NODES),
    }


CANDS = ("trepan_original", "o_gmm", "o_gmm_p", "o_gmm_pr")
ARMS = ("mlp_original", "c45") + CANDS + ("v41b",)


@contextlib.contextmanager
def _arm_context(aid):
    from core.as_trepan_v4 import v4_patched_trees
    with v4_patched_trees(arm_options()[aid]):
        yield


def _make_runner(cfg):
    import core.as_trepan as AT

    class V41bRunner(AT.V34Runner):
        def _fit_eval_as(self, spec, params_from, args, kwargs, ctx=None):
            if params_from not in CANDS or params_from == "trepan_original":
                return super()._fit_eval_as(spec, params_from, args, kwargs, ctx)
            with _arm_context(params_from):
                row, pred = super()._fit_eval_as(spec, params_from, args, kwargs, ctx)
            tree = AT._LAST_TREE[0]
            for attr in ("v4_sampler_audit_", "v4_pruning_audit_"):
                au = getattr(tree, attr, None)
                if au is not None:
                    row[attr.rstrip("_")] = json.dumps(au)
            row["v4_options"] = json.dumps(arm_options()[params_from].to_dict())
            return row, pred

        def _run_arm(self, spec, *args, **kw):
            if spec.arm_id != "v41b":
                return super()._run_arm(spec, *args, **kw)
            args, extra = list(args[:19]), list(args[19:])
            kw = dict(zip(("fo", "fe", "oracle_train_pred", "structural"), extra), **kw)
            return self._v41b(spec, args, kw)

        def _v41b(self, spec, args, kw):
            from sklearn.model_selection import train_test_split
            import core.benchmark.runner as RB
            from core.scientific_experiment_contract import freeze_oracle
            seed, Xtr, ytr = int(args[16]), np.asarray(args[1]), np.asarray(args[2])
            self._unit_seed = seed
            idx = np.arange(len(ytr))
            rs = int(np.random.SeedSequence([seed & 0xFFFFFFFF, 0xD1, 0x48]).generate_state(1)[0])   # = porta-d1 / 4.1-a
            try:
                t1, h = train_test_split(idx, train_size=T1_FRACTION, stratify=ytr, random_state=rs)
                strat = True
            except ValueError:
                t1, h = train_test_split(idx, train_size=T1_FRACTION, random_state=rs)
                strat = False
            t1, h = np.sort(t1), np.sort(h)
            assert not (set(t1.tolist()) & set(h.tolist())), "T₁ e H não são disjuntos"
            mlp_t1, _ = RB.fit_mlp(Xtr[t1], ytr[t1], seed, self.cfg.mlp_trials, self.cfg.inner_cv_splits)
            fo_t1 = freeze_oracle(mlp_t1, Xtr[t1], builder="v41b_nested_t1")
            X1, y1, Xh, yh = Xtr[t1], ytr[t1], Xtr[h], ytr[h]
            with fo_t1.scope("v41b::holdout::oracle"):
                ref_1, ref_h = np.asarray(fo_t1.predict(X1)), np.asarray(fo_t1.predict(Xh))
            fa = list(args)
            fa[1:5] = [X1, y1, Xh, yh]
            fa[12] = {"mlp_original": ref_h}
            fkw = dict(kw, fo=fo_t1, oracle_train_pred=ref_1)
            arms = {}
            for a in CANDS:
                t0 = time.perf_counter()
                with _arm_context(a):
                    sp = dataclasses.replace(self._specs[a], arm_id=f"v41b::holdout::{a}")
                    row, p = AT.V34Runner._fit_eval_as(self, sp, a, fa, fkw)
                secs = time.perf_counter() - t0
                tree = AT._LAST_TREE[0]
                p = np.asarray(p)
                arms[a] = {"acc_hits": "".join("1" if v else "0" for v in (p == yh)),
                           "fid_hits": "".join("1" if v else "0" for v in (p == ref_h)),
                           "node_count": row.get("node_count"), "fit_seconds": secs,
                           "pruning_audit": getattr(tree, "v4_pruning_audit_", None)}
            rec = {"t1_stratified": strat, "t1_size": int(len(t1)), "h_size": int(len(h)), "arms": arms,
                   "nested_oracle": {"oracle_id": fo_t1.oracle_id, "frozen_oracle_id": kw["fo"].oracle_id},
                   "leak_check": "ok: H ∩ T₁ = ∅; oráculo aninhado só em T₁; validação da poda dentro de T₁; teste nunca usado"}
            row, pred = self._fit_eval_as(spec, "trepan_original", args, kw)
            row["arm"] = "v41b"
            row["v41b"] = json.dumps(rec)
            return row, pred

    runner = V41bRunner(cfg)
    S = runner._specs
    for aid in CANDS[1:]:
        sp = dataclasses.replace(S["trepan_original"], arm_id=aid, description=f"4.1-b: {arm_options()[aid].to_dict()} (não ontológico)")
        runner.arms.append(sp)
        runner._specs[aid] = sp
        runner.v34_extra[aid] = {}
    sp = dataclasses.replace(S["trepan_original"], arm_id="v41b", description="4.1-b: registo T₁/H (linha = TO)")
    runner.arms.append(sp)
    runner._specs["v41b"] = sp
    runner.arms = [a for a in runner.arms if a.arm_id in ARMS]
    missing = set(ARMS) - {a.arm_id for a in runner.arms}
    if missing:
        raise RuntimeError(f"braços em falta: {missing}")
    return runner


def run_unit(args):
    kind, what, seed, out = args
    warnings.filterwarnings("ignore")
    import core.as_trepan as AT
    from validation.benchmark.raw_store import unit_complete, write_unit
    name = unit_name(kind, what)
    if unit_complete(Path(out), name, seed):
        return name, seed, None, "já existia"
    if kind == "real":
        from validation.benchmark import datasets as D
        spec = D.REGISTRY[what]
        ds, _, classes = spec.load()
        onto = str(spec.ontology_path)
        labels = list(range(len(classes)))
    else:
        from core.benchmark.semantic import GroupSemanticProvider
        n, r, k = what
        X, y = make_structured(n, r, k, seed)
        names = [f"x{i:02d}" for i in range(N_GROUPS * GROUP_SIZE)]
        onto = GroupSemanticProvider({f"G{g}": names[GROUP_SIZE * g:GROUP_SIZE * (g + 1)] for g in range(N_GROUPS)})
        ds, _ = AT.dataset_from_arrays(X, y, names, name)
        labels = list(range(k))
    t0 = time.perf_counter()
    runner = _make_runner(AT.as_trepan_config(seed))
    with AT.oracle_builder(ORACLE):
        result = runner.run(ds, onto)
    if result.skipped:
        raise RuntimeError(f"{name}/{seed}: braços não executados {result.skipped}")
    write_unit(result, Path(out), manifest_sha256=hashlib.sha256(PREREG.read_bytes()).hexdigest(), labels=labels)
    return name, seed, time.perf_counter() - t0, "ok"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("run", "report"))
    ap.add_argument("--out", default="results/v4_41b")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="NOME:SEED (p. ex. iris:42, pd1_n1200_r1_k2:201)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.stage == "run":
        todo = [(k, w, s, str(out)) for k, w, s in tasks()]
        if a.only:
            want = set(a.only)
            todo = [t for t in todo if f"{unit_name(t[0], t[1])}:{t[2]}" in want]
        out.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=a.jobs, max_tasks_per_child=1) as ex:
            futs = {ex.submit(run_unit, t): t for t in todo}
            for f in as_completed(futs):
                name, seed, secs, status = f.result()
                print(f"{time.strftime('%H:%M:%S')} {name} seed{seed} {status} {'' if secs is None else round(secs)}", flush=True)
    else:
        from validation.benchmark.report_v4_41b import report
        print(report(out))


if __name__ == "__main__":
    main()
