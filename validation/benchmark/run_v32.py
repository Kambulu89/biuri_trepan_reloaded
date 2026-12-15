"""Executor da ablação v3.2 (pré-registo ``docs/v3_nextgen/PREREGISTO_ABLACAO_V32.md``).

Braços (todos com η₀ = 1,0 e n₀ = S_min no ganho híbrido, D-e):
  base A/B/C/E inalterados (MLP, C4.5, TREPAN Original canónico, Reloaded v2);
  ``o_soft``            Original + ganho híbrido;
  ``o_soft_bnd``        ``o_soft`` + consultas de fronteira (ρ = 0,25)  — mecanismo NÃO ontológico, por isso também do lado do Original (D-d);
  ``r``                 Reloaded R_soft v3.1 (bounded λcap = 0,40, depth_decay γ = 0,7) + P3 + porta P1/P2 contra ``o_soft``;
  ``r_bnd``             ``r`` + fronteira; alternativa da porta = ``o_soft_bnd``;
  ``r_bnd_grp``         ``r_bnd`` + covariância local por blocos de grupo OWL (mecanismo ontológico);
  ``r_bnd_grp_perm``    o mesmo com a ontologia PERMUTADA (controlo negativo; P3 calcula z com os grupos permutados);
  ``r_bnd_grp_rand``    o mesmo com GRUPOS ALEATÓRIOS na covariância (controlo; ontologia real no resto).

P3: ``z(O, D) ≥ 2`` só no treino ⇒ elegível; senão a saída é a alternativa (Original equivalente), sem porta.
P1/P2: K = 5 dobras internas (só treino); aceita o Reloaded sse ``média(Δ) − t(0,95;4)·EP > 0`` com Δ = (acc + fid) por dobra (exato).
O teste externo nunca entra na porta. Todas as consultas da porta são contabilizadas no FrozenOracle (âmbitos ``gate::…``).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

from validation.benchmark import run as R      # PRIMEIRO: fixa o ambiente numérico
import numpy as np

import core.benchmark.runner as RB
from core.benchmark.runner import ArmSpec, BenchmarkRunner, default_arms
from core.v32_options import (GATE_K, Z_MIN, alignment_eligibility, fold_record, gate_folds, lcb_decision, public_folds,
                              random_groups)
from validation.benchmark import datasets as ds_mod
from validation.benchmark import manifest as mf
from validation.benchmark.raw_store import write_unit

# ---- constantes do pré-registo v3.2
ETA0 = 1.0
LAMBDA_CAP = 0.40
SCHEDULE = "depth_decay"
GAMMA = 0.7
RHO = 0.25
MARGIN_QUANTILE = 0.2
BOUNDARY_K = 20
BASE_GROUPS = ("A", "B", "C", "E")

SOFT = {"hybrid_gain_eta0": ETA0, "hybrid_gain_n0": None}
BND = {"boundary_query_fraction": RHO, "boundary_margin_quantile": MARGIN_QUANTILE, "boundary_k": BOUNDARY_K}
R_SOFT = dict(SOFT, semantic_lambda_schedule=SCHEDULE, semantic_lambda_gamma=GAMMA)


def v32_arms(cfg) -> Tuple[List[ArmSpec], Dict[str, Dict[str, object]], Dict[str, str]]:
    """(braços, parâmetros extra por braço, braço Reloaded → braço alternativo da porta)."""
    base = {a.group: a for a in default_arms(cfg) if a.group in BASE_GROUPS + ("F",)}
    arms = [base[g] for g in BASE_GROUPS]
    extra: Dict[str, Dict[str, object]] = {}
    fallback: Dict[str, str] = {}

    def o_arm(a_id, params, what):
        arms.append(dataclasses.replace(base["C"], arm_id=a_id, group="", role="v32_original_equivalent", description=what))
        extra[a_id] = params

    o_arm("o_soft", dict(SOFT), "v3.2 O_soft: Original + ganho híbrido (η₀=1, n₀=S_min)")
    o_arm("o_soft_bnd", dict(SOFT, **BND), f"v3.2 O_soft + consultas de fronteira (ρ={RHO:g})")

    def r_arm(a_id, src, params, fb, what):
        arms.append(dataclasses.replace(base[src], arm_id=a_id, group="", role="v32_reloaded", calibration="bounded", lambda_cap=LAMBDA_CAP,
                                        description=f"v3.2 {what}; P3 z≥{Z_MIN:g}, porta K={GATE_K} LCB contra {fb}"))
        extra[a_id] = params
        fallback[a_id] = fb

    r_arm("r", "E", dict(R_SOFT), "o_soft", "R_soft v3.1 (OWL real)")
    r_arm("r_bnd", "E", dict(R_SOFT, **BND), "o_soft_bnd", "R_soft + fronteira (OWL real)")
    r_arm("r_bnd_grp", "E", dict(R_SOFT, **BND, boundary_group_covariance=True), "o_soft_bnd", "R_soft + fronteira + covariância por grupo OWL")
    r_arm("r_bnd_grp_perm", "F", dict(R_SOFT, **BND, boundary_group_covariance=True), "o_soft_bnd",
          "R_soft + fronteira + covariância por grupo, OWL PERMUTADA (controlo)")
    r_arm("r_bnd_grp_rand", "E", dict(R_SOFT, **BND, boundary_group_covariance=True, _random_groups=True), "o_soft_bnd",
          "R_soft + fronteira + covariância com GRUPOS ALEATÓRIOS (controlo)")
    return arms, extra, fallback


_LAST_TREE: List[object] = [None]


@contextlib.contextmanager
def _capture_trees():
    """Regista a última árvore TREPAN ajustada pelo runner (só para a auditoria da fronteira; o ajuste não muda)."""
    orig_o, orig_r = RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier

    def spy(cls):
        class Spy(cls):
            def fit(self, *a, **k):
                out = super().fit(*a, **k)
                _LAST_TREE[0] = self
                return out
        Spy.__name__, Spy.__qualname__ = cls.__name__, cls.__qualname__
        return Spy

    RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier = spy(orig_o), spy(orig_r)
    try:
        yield
    finally:
        RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier = orig_o, orig_r


class V32Runner(BenchmarkRunner):
    def __init__(self, config, arms=None, verbose: bool = False):
        arm_list, self.v32_extra, self.v32_fallback = v32_arms(config)
        self._specs = {a.arm_id: a for a in arm_list}
        super().__init__(config, arms or arm_list, verbose)

    # ---- ajuste de um braço com os parâmetros v3.2 (via orçamento → kwargs do classificador)
    def _params(self, arm_id: str, ctx) -> Dict[str, object]:
        p = dict(self.v32_extra.get(arm_id, {}))
        if p.pop("_random_groups", False):
            p["boundary_covariance_groups"] = random_groups(list(ctx.groups), self._unit_seed)
        return p

    def _fit_eval_as(self, spec, params_from: str, args, kwargs, ctx=None):
        args = list(args)
        ctx = ctx if ctx is not None else (args[11] if self._specs[params_from].semantic == "shuffled" else args[10])
        args[15] = dict(args[15], **self._params(params_from, ctx))
        _LAST_TREE[0] = None
        with _capture_trees():
            row, pred = BenchmarkRunner._run_arm(self, spec, *args, **kwargs)
        tree = _LAST_TREE[0]
        if tree is not None and hasattr(tree, "boundary_audit_"):
            row["v32_boundary_audit"] = json.dumps(tree.boundary_audit_)
        return row, pred

    def _fields(self, arm_id: str) -> Dict[str, object]:
        p = self.v32_extra.get(arm_id, {})
        return dict(v32_hybrid_gain_eta0=float(p.get("hybrid_gain_eta0", 0.0)), v32_hybrid_gain_n0="S_min" if "hybrid_gain_eta0" in p else None,
                    v32_boundary_query_fraction=float(p.get("boundary_query_fraction", 0.0)),
                    v32_boundary_group_covariance=bool(p.get("boundary_group_covariance", False)),
                    v32_random_groups=bool(p.get("_random_groups", False)), v32_lambda_schedule=p.get("semantic_lambda_schedule"))

    def _run_arm(self, spec, ds, Xtr, ytr, Xte, yte, Xte_enr, mlp_o, mlp_e, info_o, info_e, ctx_real, ctx_shuf,
                 oracle_preds, infos, selected, budget, seed, labels, minority, fo=None, fe=None,
                 oracle_train_pred=None, structural=None):
        self._unit_seed = int(seed)
        args = [ds, Xtr, ytr, Xte, yte, Xte_enr, mlp_o, mlp_e, info_o, info_e, ctx_real, ctx_shuf,
                oracle_preds, infos, selected, budget, seed, labels, minority]
        kw = dict(fo=fo, fe=fe, oracle_train_pred=oracle_train_pred, structural=structural)
        if spec.arm_id not in self.v32_fallback:
            row, pred = self._fit_eval_as(spec, spec.arm_id, args, kw) if spec.arm_id in self.v32_extra else \
                self._fit_eval_plain(spec, args, kw)
            row.update(self._fields(spec.arm_id))
            return row, pred
        fb_id = self.v32_fallback[spec.arm_id]
        ctx = ctx_shuf if spec.semantic == "shuffled" else ctx_real
        t0 = time.perf_counter()
        elig = alignment_eligibility(np.asarray(Xtr, dtype=float), [ctx.groups[i] for i in ctx.orig_idx], seed=int(seed))
        gate = None
        if elig["eligible"]:
            gate = self._gate(spec, fb_id, args, kw, Xtr, ytr, mlp_o, fo, seed)
        gate_seconds = time.perf_counter() - t0
        use_reloaded = bool(elig["eligible"] and gate["decision"]["accept_reloaded"])
        if use_reloaded:
            row, pred = self._fit_eval_as(spec, spec.arm_id, args, kw)
        else:
            # Original equivalente (S2): o braço alternativo ajustado no treino completo, contabilizado no âmbito deste braço
            row, pred = self._fit_eval_as(dataclasses.replace(self._specs[fb_id], arm_id=spec.arm_id), fb_id, args, kw)
            row["arm"] = spec.arm_id
        row.update(self._fields(spec.arm_id))
        dec = gate["decision"] if gate else {}
        row.update(v32_z=elig["z"], v32_alignment_A=elig["A"], v32_alignment_status=elig["status"], v32_eligible=elig["eligible"],
                   v32_fallback_arm=fb_id, v32_gate_k=(GATE_K if gate else None),
                   v32_gate_stratified=(gate["stratified"] if gate else None),
                   v32_gate_folds=(json.dumps(gate["folds"]) if gate else None),
                   v32_gate_mean_delta=dec.get("mean_delta"), v32_gate_mean_delta_acc=dec.get("mean_delta_acc"),
                   v32_gate_mean_delta_fid=dec.get("mean_delta_fid"), v32_gate_se=dec.get("se_delta"),
                   v32_gate_t=dec.get("t_critical"), v32_gate_lcb=dec.get("lcb"),
                   v32_gate_accept=(dec.get("accept_reloaded") if gate else None),
                   v32_gate_oracle_queries=(gate["oracle_queries"] if gate else 0), v32_gate_seconds=gate_seconds,
                   v32_decision=("reloaded" if use_reloaded else ("fallback_gate" if elig["eligible"] else "fallback_ineligible")),
                   v32_output_is_reloaded=use_reloaded)
        return row, pred

    def _fit_eval_plain(self, spec, args, kw):
        return BenchmarkRunner._run_arm(self, spec, *args, **kw)

    def _gate(self, spec, fb_id, args, kw, Xtr, ytr, mlp_o, fo, seed) -> Dict[str, object]:
        folds, stratified = gate_folds(np.asarray(ytr), GATE_K, int(seed))
        recs = []
        before = {k: int(v["queries"]) for k, v in fo.calls.items()}
        fb_spec = self._specs[fb_id]
        for k, (tr, va) in enumerate(folds):
            Xf, yf, Xv, yv = Xtr[tr], ytr[tr], Xtr[va], ytr[va]
            ref_v = np.asarray(mlp_o.predict(Xv))
            fa = list(args)
            fa[1:5] = [Xf, yf, Xv, yv]
            fa[12] = {"mlp_original": ref_v}
            fkw = dict(kw, oracle_train_pred=np.asarray(mlp_o.predict(Xf)))
            _, pc = self._fit_eval_as(dataclasses.replace(spec, arm_id=f"gate::{spec.arm_id}::k{k}"), spec.arm_id, fa, fkw)
            _, pf = self._fit_eval_as(dataclasses.replace(fb_spec, arm_id=f"gate::{spec.arm_id}::fallback::k{k}"), fb_id, fa, fkw)
            recs.append(fold_record(k, yv, ref_v, pc, pf, n_fit=len(tr)))
        queries = sum(int(v["queries"]) - before.get(name, 0) for name, v in fo.calls.items() if name.startswith(f"gate::{spec.arm_id}::"))
        return {"stratified": stratified, "folds": public_folds(recs), "decision": lcb_decision(recs), "oracle_queries": int(queries)}


def run_unit(dataset_id: str, seed: int, out: Path) -> Path:
    manifest_path = mf.latest_manifest_path()
    verification = mf.verify_manifest(manifest_path, dataset_ids=[dataset_id])
    if not verification["ok"]:
        raise SystemExit(f"Manifesto inválido: {verification['problems']}")
    if seed not in mf.MASTER_SEEDS:
        raise SystemExit(f"Seed {seed} não pertence às master seeds congeladas {mf.MASTER_SEEDS}.")
    spec = ds_mod.REGISTRY[dataset_id]
    ds, _target, classes = spec.load()
    cfg = R.benchmark_config(seed)
    t0 = time.perf_counter()
    result = V32Runner(cfg).run(ds, str(spec.ontology_path) if spec.ontology_path else None)
    if result.skipped:
        raise SystemExit(f"Braços não executados em {dataset_id}/{seed}: {result.skipped}")
    write_unit(result, out, manifest_sha256=verification["manifest_sha256"], labels=list(range(len(classes))))
    meta = {"dataset": dataset_id, "seed": seed, "seconds": time.perf_counter() - t0, "executor": "run_v32",
            "preregistration": "docs/v3_nextgen/PREREGISTO_ABLACAO_V32.md",
            "constants": {"eta0": ETA0, "n0": "S_min", "lambda_cap": LAMBDA_CAP, "schedule": SCHEDULE, "gamma": GAMMA, "rho": RHO,
                          "margin_quantile": MARGIN_QUANTILE, "boundary_k": BOUNDARY_K, "gate_k": GATE_K, "z_min": Z_MIN},
            "manifest_used": manifest_path.name, "frozen_code_drift": verification["frozen_code_drift"],
            "run_code_commit": verification["current_code_commit"]}
    (out / "raw" / dataset_id / f"seed{seed}" / "V32_META.txt").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Ablação v3.2 (uma unidade = dataset × semente).")
    ap.add_argument("--unit", nargs=2, metavar=("DATASET", "SEED"), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run_unit(a.unit[0], int(a.unit[1]), Path(a.out))


if __name__ == "__main__":
    main()
