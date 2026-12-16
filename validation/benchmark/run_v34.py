"""Executor da ablação v3.4.2 (pré-registo ``docs/v3_nextgen/PREREGISTO_ABLACAO_V34.md`` + emendas ``EMENDA_V34_1.md`` e ``EMENDA_V34_2.md``).

v3.4.1 (emenda, decidida após o piloto DEV da seed 42; o código v3.4 original é o commit a8336bb): m-of-n conceituais com polaridade
ALINHADA (``conceptual_mofn_rule="aligned"``) e suporte real mínimo ``max(30, 10·K)`` para folhas lineares em multiclasse. Emenda v3.4.2:
E3 thresholds dos literais conceituais calculados por irmão (``conceptual_mofn_thresholds="per_sibling"``); E4 poda MDL nunca para folha
constante (``prune_to_constant=False``, aplica-se a O_soft+LL e AS-TREPAN por igual).

Braços (η₀ = 1,0 e n₀ = S_min no ganho híbrido; sem fronteira — D2):
  base A/B/C/E inalterados (MLP, C4.5, TREPAN Original canónico, Reloaded v2);
  ``o_soft``       Original + ganho híbrido;
  ``o_soft_ll``    ``o_soft`` + folhas lineares esparsas sob MDL (v3.4-b; NÃO ontológico ⇒ também do lado do Original);
  ``r``            R_soft (OWL real) + P3 + porta D1 contra ``o_soft``;
  ``r_cm``         ``r`` + m-of-n conceituais com polaridade (v3.4-a, ontológico) — braço principal;
  ``r_cm_perm``    o mesmo com a ontologia PERMUTADA (controlo negativo);
  ``r_cm_rand``    o mesmo com GRUPOS ALEATÓRIOS só no m-of-n conceitual (controlo);
  ``as_trepan``    ``r_cm`` + folhas lineares (algoritmo híbrido distinto); alternativa da porta = ``o_soft_ll``.

P3: ``z(O, D) ≥ 2`` só no treino. Porta D1: K = 5 dobras internas (só treino); Δacc nas linhas reais de validação, Δfid numa amostra do oráculo
sorteada SÓ da dobra de ajuste (``core/v34_options.py``); aceita sse ``média(Δ) − t(0,95;4)·EP > 0`` (exato). O teste externo nunca entra na
porta. Todas as consultas (árvores, amostra de fidelidade, folhas lineares) são contabilizadas no FrozenOracle (âmbitos ``gate::…``).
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
from core.sparse_leaf_mdl import SparseLeafMDL
from core.v34_options import (FIDSAMPLE_FACTOR, GATE_K, Z_MIN, alignment_eligibility, fidelity_sample, fold_record_d1, gate_folds,
                              lcb_decision, public_folds, random_groups)
from validation.benchmark import datasets as ds_mod
from validation.benchmark import manifest as mf
from validation.benchmark.raw_store import write_unit

# ---- constantes do pré-registo v3.4
ETA0 = 1.0
LAMBDA_CAP = 0.40
SCHEDULE = "depth_decay"
GAMMA = 0.7
BASE_GROUPS = ("A", "B", "C", "E")

SOFT = {"hybrid_gain_eta0": ETA0, "hybrid_gain_n0": None}
R_SOFT = dict(SOFT, semantic_lambda_schedule=SCHEDULE, semantic_lambda_gamma=GAMMA)
CM = {"conceptual_mofn": True, "conceptual_mofn_rule": "aligned", "conceptual_mofn_thresholds": "per_sibling"}
VERSION = "v3.4.2"
LL_KW = {"min_real_rows_floor": 30, "min_real_rows_per_class": 10, "prune_to_constant": False}


def make_sparse_leaf() -> SparseLeafMDL:
    return SparseLeafMDL(**LL_KW)


def v34_arms(cfg) -> Tuple[List[ArmSpec], Dict[str, Dict[str, object]], Dict[str, str]]:
    """(braços, parâmetros extra por braço, braço Reloaded → braço alternativo da porta)."""
    base = {a.group: a for a in default_arms(cfg) if a.group in BASE_GROUPS + ("F",)}
    arms = [base[g] for g in BASE_GROUPS]
    extra: Dict[str, Dict[str, object]] = {}
    fallback: Dict[str, str] = {}

    def o_arm(a_id, params, what):
        arms.append(dataclasses.replace(base["C"], arm_id=a_id, group="", role="v34_original_equivalent", description=what))
        extra[a_id] = params

    o_arm("o_soft", dict(SOFT), "v3.4 O_soft: Original + ganho híbrido (η₀=1, n₀=S_min)")
    o_arm("o_soft_ll", dict(SOFT, _ll=True), "v3.4 O_soft + folhas lineares esparsas sob MDL (alvo = predict_proba do oráculo)")

    def r_arm(a_id, src, params, fb, what):
        arms.append(dataclasses.replace(base[src], arm_id=a_id, group="", role="v34_reloaded", calibration="bounded", lambda_cap=LAMBDA_CAP,
                                        description=f"v3.4 {what}; P3 z≥{Z_MIN:g}, porta D1 K={GATE_K} LCB contra {fb}"))
        extra[a_id] = params
        fallback[a_id] = fb

    r_arm("r", "E", dict(R_SOFT), "o_soft", "R_soft (OWL real)")
    r_arm("r_cm", "E", dict(R_SOFT, **CM), "o_soft", "R_soft + m-of-n conceituais com polaridade (OWL real)")
    r_arm("r_cm_perm", "F", dict(R_SOFT, **CM), "o_soft", "R_soft + m-of-n conceituais, OWL PERMUTADA (controlo)")
    r_arm("r_cm_rand", "E", dict(R_SOFT, **CM, _random_groups=True), "o_soft", "R_soft + m-of-n conceituais com GRUPOS ALEATÓRIOS (controlo)")
    r_arm("as_trepan", "E", dict(R_SOFT, **CM, _ll=True), "o_soft_ll", "AS-TREPAN: R_soft + m-of-n conceituais + folhas lineares MDL")
    return arms, extra, fallback


_LAST_TREE: List[object] = [None]


@contextlib.contextmanager
def _patched_trees(ll: bool):
    """Regista a última árvore ajustada; com ``ll`` acrescenta o invólucro v3.4-b (pós-ajuste, dentro do âmbito do oráculo do braço)."""
    orig_o, orig_r = RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier

    def spy(cls):
        class Spy(cls):
            def fit(self, X, *a, oracle=None, **k):
                out = super().fit(X, *a, oracle=oracle, **k)
                if ll:
                    self.sparse_leaf_ = make_sparse_leaf().fit(self, oracle)
                _LAST_TREE[0] = self
                return out

            def predict(self, X):
                sl = self.__dict__.get("sparse_leaf_")
                return sl.predict(X) if sl is not None else super().predict(X)
        Spy.__name__, Spy.__qualname__ = cls.__name__, cls.__qualname__
        return Spy

    RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier = spy(orig_o), spy(orig_r)
    try:
        yield
    finally:
        RB.TrepanOriginalClassifier, RB.TrepanReloadedClassifier = orig_o, orig_r


class V34Runner(BenchmarkRunner):
    def __init__(self, config, arms=None, verbose: bool = False):
        arm_list, self.v34_extra, self.v34_fallback = v34_arms(config)
        self._specs = {a.arm_id: a for a in arm_list}
        super().__init__(config, arms or arm_list, verbose)

    def _params(self, arm_id: str, ctx) -> Tuple[Dict[str, object], bool]:
        p = dict(self.v34_extra.get(arm_id, {}))
        ll = bool(p.pop("_ll", False))
        if p.pop("_random_groups", False):
            p["conceptual_mofn_groups"] = random_groups(list(ctx.groups), self._unit_seed)
        return p, ll

    def _fit_eval_as(self, spec, params_from: str, args, kwargs, ctx=None):
        args = list(args)
        ctx = ctx if ctx is not None else (args[11] if self._specs[params_from].semantic == "shuffled" else args[10])
        params, ll = self._params(params_from, ctx)
        args[15] = dict(args[15], **params)
        _LAST_TREE[0] = None
        with _patched_trees(ll):
            row, pred = BenchmarkRunner._run_arm(self, spec, *args, **kwargs)
        tree = _LAST_TREE[0]
        if tree is not None:
            sl = tree.__dict__.get("sparse_leaf_")
            if sl is not None:
                a = sl.audit_
                row.update(ll_applied=True, ll_node_count=a["ll_node_count"], ll_depth=a["ll_depth"], ll_leaves=a["ll_leaves"],
                           ll_linear_leaves=a["ll_linear_leaves"], ll_linear_params=a["ll_linear_params"], ll_nodes_pruned=a["nodes_pruned"],
                           ll_pool_rows=a["pool_rows"], ll_oracle_logical_rows=a["oracle_cache"]["logical_rows"],
                           ll_oracle_physical_rows=a["oracle_cache"]["physical_rows"], ll_real_rows=a["real_rows"],
                           ll_min_real_rows=a["min_real_rows"], ll_linear_blocked_by_support=a["linear_blocked_by_support"],
                           ll_constant_prunes_blocked=a.get("constant_prunes_blocked", 0))
            cm = getattr(tree, "conceptual_mofn_audit_", None)
            if cm is not None:
                row["v34_conceptual_mofn_audit"] = json.dumps(cm)
        return row, pred

    def _fields(self, arm_id: str) -> Dict[str, object]:
        p = self.v34_extra.get(arm_id, {})
        return dict(v34_hybrid_gain_eta0=float(p.get("hybrid_gain_eta0", 0.0)), v34_hybrid_gain_n0="S_min" if "hybrid_gain_eta0" in p else None,
                    v34_conceptual_mofn=bool(p.get("conceptual_mofn", False)), v34_random_groups=bool(p.get("_random_groups", False)),
                    v34_sparse_leaves=bool(p.get("_ll", False)), v34_lambda_schedule=p.get("semantic_lambda_schedule"),
                    v34_version=VERSION, v34_conceptual_mofn_rule=p.get("conceptual_mofn_rule"),
                    v34_conceptual_mofn_thresholds=p.get("conceptual_mofn_thresholds"))

    def _run_arm(self, spec, ds, Xtr, ytr, Xte, yte, Xte_enr, mlp_o, mlp_e, info_o, info_e, ctx_real, ctx_shuf,
                 oracle_preds, infos, selected, budget, seed, labels, minority, fo=None, fe=None,
                 oracle_train_pred=None, structural=None):
        self._unit_seed = int(seed)
        args = [ds, Xtr, ytr, Xte, yte, Xte_enr, mlp_o, mlp_e, info_o, info_e, ctx_real, ctx_shuf,
                oracle_preds, infos, selected, budget, seed, labels, minority]
        kw = dict(fo=fo, fe=fe, oracle_train_pred=oracle_train_pred, structural=structural)
        if spec.arm_id not in self.v34_fallback:
            row, pred = self._fit_eval_as(spec, spec.arm_id, args, kw) if spec.arm_id in self.v34_extra else \
                BenchmarkRunner._run_arm(self, spec, *args, **kw)
            row.update(self._fields(spec.arm_id))
            return row, pred
        fb_id = self.v34_fallback[spec.arm_id]
        ctx = ctx_shuf if spec.semantic == "shuffled" else ctx_real
        t0 = time.perf_counter()
        elig = alignment_eligibility(np.asarray(Xtr, dtype=float), [ctx.groups[i] for i in ctx.orig_idx], seed=int(seed))
        gate = self._gate(spec, fb_id, args, kw, Xtr, ytr, fo, seed) if elig["eligible"] else None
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
        row.update(v34_z=elig["z"], v34_alignment_A=elig["A"], v34_alignment_status=elig["status"], v34_eligible=elig["eligible"],
                   v34_fallback_arm=fb_id, v34_gate_k=(GATE_K if gate else None), v34_gate_fidsample_factor=(FIDSAMPLE_FACTOR if gate else None),
                   v34_gate_stratified=(gate["stratified"] if gate else None),
                   v34_gate_folds=(json.dumps(gate["folds"]) if gate else None),
                   v34_gate_mean_delta=dec.get("mean_delta"), v34_gate_mean_delta_acc=dec.get("mean_delta_acc"),
                   v34_gate_mean_delta_fid=dec.get("mean_delta_fid"), v34_gate_se=dec.get("se_delta"),
                   v34_gate_t=dec.get("t_critical"), v34_gate_lcb=dec.get("lcb"),
                   v34_gate_accept=(dec.get("accept_reloaded") if gate else None),
                   v34_gate_oracle_queries=(gate["oracle_queries"] if gate else 0), v34_gate_seconds=gate_seconds,
                   v34_decision=("reloaded" if use_reloaded else ("fallback_gate" if elig["eligible"] else "fallback_ineligible")),
                   v34_output_is_reloaded=use_reloaded)
        return row, pred

    def _gate(self, spec, fb_id, args, kw, Xtr, ytr, fo, seed) -> Dict[str, object]:
        folds, stratified = gate_folds(np.asarray(ytr), GATE_K, int(seed))
        recs = []
        before = {k: int(v["queries"]) for k, v in fo.calls.items()}
        fb_spec = self._specs[fb_id]
        for k, (tr, va) in enumerate(folds):
            Xf, yf, Xv, yv = Xtr[tr], ytr[tr], Xtr[va], ytr[va]
            S = fidelity_sample(Xf, len(va), int(seed), k)                     # SÓ da dobra de ajuste (D1)
            with fo.scope(f"gate::{spec.arm_id}::fidsample::k{k}"):
                oracle_s = np.asarray(fo.predict(S))
            with fo.scope(f"gate::{spec.arm_id}::val::k{k}"):
                ref_v = np.asarray(fo.predict(Xv))
            with fo.scope(f"gate::{spec.arm_id}::fit_ref::k{k}"):
                ref_f = np.asarray(fo.predict(Xf))
            Xe = np.vstack([Xv, S])
            ye = np.concatenate([np.asarray(yv), oracle_s.astype(np.asarray(yv).dtype, copy=False)])
            fa = list(args)
            fa[1:5] = [Xf, yf, Xe, ye]
            fa[12] = {"mlp_original": np.concatenate([ref_v, oracle_s])}
            fkw = dict(kw, oracle_train_pred=ref_f)
            _, pc = self._fit_eval_as(dataclasses.replace(spec, arm_id=f"gate::{spec.arm_id}::k{k}"), spec.arm_id, fa, fkw)
            _, pf = self._fit_eval_as(dataclasses.replace(fb_spec, arm_id=f"gate::{spec.arm_id}::fallback::k{k}"), fb_id, fa, fkw)
            n = len(va)
            recs.append(fold_record_d1(k, yv, pc[:n], pf[:n], oracle_s, pc[n:], pf[n:], n_fit=len(tr)))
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
    result = V34Runner(cfg).run(ds, str(spec.ontology_path) if spec.ontology_path else None)
    if result.skipped:
        raise SystemExit(f"Braços não executados em {dataset_id}/{seed}: {result.skipped}")
    write_unit(result, out, manifest_sha256=verification["manifest_sha256"], labels=list(range(len(classes))))
    meta = {"dataset": dataset_id, "seed": seed, "seconds": time.perf_counter() - t0, "executor": "run_v34", "version": VERSION,
            "preregistration": "docs/v3_nextgen/PREREGISTO_ABLACAO_V34.md + docs/v3_nextgen/EMENDA_V34_1.md + docs/v3_nextgen/EMENDA_V34_2.md",
            "constants": {"eta0": ETA0, "n0": "S_min", "lambda_cap": LAMBDA_CAP, "schedule": SCHEDULE, "gamma": GAMMA, "gate_k": GATE_K,
                          "z_min": Z_MIN, "fidsample_factor": FIDSAMPLE_FACTOR, "ll": make_sparse_leaf().__dict__,
                          "conceptual_mofn_rule": CM["conceptual_mofn_rule"],
                          "conceptual_mofn_thresholds": CM["conceptual_mofn_thresholds"]},
            "manifest_used": manifest_path.name, "frozen_code_drift": verification["frozen_code_drift"],
            "run_code_commit": verification["current_code_commit"]}
    (out / "raw" / dataset_id / f"seed{seed}" / "V34_META.txt").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Ablação v3.4 (uma unidade = dataset × semente).")
    ap.add_argument("--unit", nargs=2, metavar=("DATASET", "SEED"), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run_unit(a.unit[0], int(a.unit[1]), Path(a.out))


if __name__ == "__main__":
    main()
