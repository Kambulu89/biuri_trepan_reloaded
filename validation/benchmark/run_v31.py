"""Executor da ablação curta v3.1 em DEV (pré-registo aprovado: docs/v3_nextgen/PREREGISTO_ABLACAO_V31.md).

Braços (todos com o MESMO FrozenOracle, a mesma partição, o mesmo orçamento/estrutura do tuning ontology-blind e a mesma semente):

* ``mlp_original`` (A, referência do oráculo), ``c45`` (B), ``trepan_original`` (C = Original), ``reloaded_owl_full`` (E = R_v2);
* ``o_soft_e05`` / ``o_soft_e10``  — Original com ganho híbrido, η₀ ∈ {0,5; 1,0}, n₀ = S_min (``hybrid_gain_n0=None``);
* ``r_soft_e05`` / ``r_soft_e10``  — braço E com calibração ``bounded`` (λ_cap = 0,40), ``depth_decay`` (γ = 0,7), o mesmo ganho
  híbrido do O_soft correspondente e **porta contra λ = 0**;
* ``r_soft_perm_e05`` / ``r_soft_perm_e10`` — igual, com a OWL permutada (controlo negativo, contexto do braço F).

Porta contra λ = 0 (só linhas de treino): validação cruzada interna K = 3 (estratificada quando todas as classes têm ≥ K linhas); em
cada dobra ajusta-se o R_soft e o seu modelo de contributo ontológico nulo — o O_soft com o mesmo η₀ (contrato EQ: Reloaded sem
ontologia ≡ Original; contrato v3.1 λ₀ = 0 ⇒ R_soft ≡ O_soft) — e mede-se accuracy e fidelidade na dobra de validação. Se a média de
(accuracy + fidelidade) do R_soft for MENOR do que a do O_soft, o braço usa λ = 0, i.e. o ajuste final é o O_soft. Empate ⇒ R_soft. A
decisão e as pontuações ficam na linha do braço. O teste externo nunca entra; todas as consultas da porta são contabilizadas no
FrozenOracle em âmbitos próprios (``gate::...``).

Constantes fixadas pelo pré-registo (não se ajustam depois de ver resultados). Nenhum ficheiro congelado é alterado: o executor só
passa valores de parâmetros já existentes. Uso (uma unidade = dataset × semente mestra):
    python -m validation.benchmark.run_v31 --unit iris 42 --out DIR
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

from validation.benchmark import run as R      # PRIMEIRO: fixa o ambiente numérico
import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

from core.benchmark.runner import ArmSpec, BenchmarkRunner, default_arms
from validation.benchmark import datasets as ds_mod
from validation.benchmark import manifest as mf
from validation.benchmark.raw_store import write_unit

# ---- constantes do pré-registo (secção 2)
ETA0 = {"e05": 0.5, "e10": 1.0}
LAMBDA_CAP = 0.40
SCHEDULE = "depth_decay"
GAMMA = 0.7
GATE_K = 3
BASE_GROUPS = ("A", "B", "C", "E")


def _soft_extra(eta0: float) -> Dict[str, object]:
    return {"hybrid_gain_eta0": float(eta0), "hybrid_gain_n0": None}           # n₀ = S_min


def v31_arms(cfg) -> Tuple[List[ArmSpec], Dict[str, Dict[str, object]], Dict[str, str]]:
    """(braços, parâmetros extra por braço, braço com porta → braço O_soft de λ = 0)."""
    base = {a.group: a for a in default_arms(cfg) if a.group in BASE_GROUPS + ("F",)}
    arms = [base[g] for g in BASE_GROUPS]
    extra: Dict[str, Dict[str, object]] = {}
    gated: Dict[str, str] = {}
    for tag, eta0 in ETA0.items():
        o_id = f"o_soft_{tag}"
        arms.append(dataclasses.replace(base["C"], arm_id=o_id, group="", role="v31_o_soft",
                                        description=f"v3.1 O_soft: Original + ganho híbrido (η₀={eta0:g}, n₀=S_min)"))
        extra[o_id] = _soft_extra(eta0)
    for tag, eta0 in ETA0.items():
        for src, prefix, what in (("E", "r_soft", "OWL real"), ("F", "r_soft_perm", "OWL PERMUTADA (controlo negativo)")):
            a_id = f"{prefix}_{tag}"
            arms.append(dataclasses.replace(base[src], arm_id=a_id, group="", role="v31_r_soft", calibration="bounded",
                                            lambda_cap=LAMBDA_CAP,
                                            description=f"v3.1 R_soft: Reloaded + {what}, bounded λcap={LAMBDA_CAP:g}, {SCHEDULE} γ={GAMMA:g}, "
                                                        f"ganho híbrido η₀={eta0:g} n₀=S_min, porta K={GATE_K} contra λ=0"))
            extra[a_id] = dict(_soft_extra(eta0), semantic_lambda_schedule=SCHEDULE, semantic_lambda_gamma=GAMMA)
            gated[a_id] = f"o_soft_{tag}"
    return arms, extra, gated


def gate_folds(y: np.ndarray, seed: int, k: int = GATE_K):
    """Dobras internas determinísticas (só treino). Estratificadas quando todas as classes têm ≥ k linhas; senão KFold (genérico)."""
    _, counts = np.unique(y, return_counts=True)
    stratified = bool(counts.min() >= k)
    splitter = StratifiedKFold(k, shuffle=True, random_state=seed) if stratified else KFold(k, shuffle=True, random_state=seed)
    return [(np.asarray(tr), np.asarray(va)) for tr, va in splitter.split(np.zeros((len(y), 1)), y)], stratified


class V31Runner(BenchmarkRunner):
    """BenchmarkRunner com os parâmetros v3.1 por braço e a porta contra λ = 0 nos braços R_soft."""

    def __init__(self, config, arms=None, verbose: bool = False):
        arm_list, self.v31_extra, self.v31_gated = v31_arms(config)
        super().__init__(config, arms or arm_list, verbose)
        self.arm_by_id = {a.arm_id: a for a in arm_list}

    def _fit_eval(self, spec, args, kwargs):
        return self._fit_eval_as(spec, spec.arm_id, args, kwargs)

    def _run_arm(self, spec, ds, Xtr, ytr, Xte, yte, Xte_enr, mlp_o, mlp_e, info_o, info_e, ctx_real, ctx_shuf,
                 oracle_preds, infos, selected, budget, seed, labels, minority, fo=None, fe=None,
                 oracle_train_pred=None, structural=None):
        args = [ds, Xtr, ytr, Xte, yte, Xte_enr, mlp_o, mlp_e, info_o, info_e, ctx_real, ctx_shuf,
                oracle_preds, infos, selected, budget, seed, labels, minority]
        kw = dict(fo=fo, fe=fe, oracle_train_pred=oracle_train_pred, structural=structural)
        if spec.arm_id not in self.v31_gated:
            row, pred = self._fit_eval(spec, args, kw)
            row.update(self._v31_fields(spec.arm_id))
            return row, pred
        t0 = time.perf_counter()
        gate = self._gate(spec, args, kw, Xtr, ytr, mlp_o, fo, seed)
        gate_seconds = time.perf_counter() - t0
        if gate["use_lambda0"]:
            # λ = 0: o ajuste final é o O_soft do mesmo η₀ (mesmo âmbito de contabilidade do braço)
            final = dataclasses.replace(self.arm_by_id[self.v31_gated[spec.arm_id]], arm_id=spec.arm_id)
            row, pred = self._fit_eval_as(final, self.v31_gated[spec.arm_id], args, kw)
        else:
            row, pred = self._fit_eval(spec, args, kw)
        row.update(self._v31_fields(spec.arm_id))
        row.update(v31_gate_k=GATE_K, v31_gate_stratified=gate["stratified"], v31_gate_score_r_soft=gate["score_r_soft"],
                   v31_gate_score_lambda0=gate["score_lambda0"], v31_gate_use_lambda0=gate["use_lambda0"],
                   v31_gate_decision="lambda0_o_soft" if gate["use_lambda0"] else "r_soft",
                   v31_gate_folds=json.dumps(gate["folds"]), v31_gate_oracle_queries=gate["oracle_queries"],
                   v31_gate_seconds=gate_seconds,
                   v31_effective_model=("o_soft" if gate["use_lambda0"] else "r_soft"))
        return row, pred

    def _fit_eval_as(self, spec, extra_from: str, args, kwargs):
        """Ajuste com o braço ``spec`` (arm_id do braço com porta, para a contabilidade) e os parâmetros extra de ``extra_from``."""
        args = list(args)
        args[15] = dict(args[15], **self.v31_extra.get(extra_from, {}))             # budget + parâmetros v3.1 do braço
        return BenchmarkRunner._run_arm(self, spec, *args, **kwargs)

    def _v31_fields(self, arm_id: str) -> Dict[str, object]:
        ex = self.v31_extra.get(arm_id, {})
        return dict(v31_hybrid_gain_eta0=float(ex.get("hybrid_gain_eta0", 0.0)),
                    v31_hybrid_gain_n0="S_min" if "hybrid_gain_eta0" in ex else None,
                    v31_lambda_schedule=ex.get("semantic_lambda_schedule"),
                    v31_lambda_gamma=ex.get("semantic_lambda_gamma"))

    def _gate(self, spec, args, kw, Xtr, ytr, mlp_o, fo, seed) -> Dict[str, object]:
        folds, stratified = gate_folds(np.asarray(ytr), int(seed))
        lam0_id = self.v31_gated[spec.arm_id]
        cache = self.__dict__.setdefault("_gate_lambda0_cache", {})
        out_folds, s_r, s_0 = [], [], []
        scopes_before = {k: int(v["queries"]) for k, v in fo.calls.items()}
        for k, (tr, va) in enumerate(folds):
            Xf, yf, Xv, yv = Xtr[tr], ytr[tr], Xtr[va], ytr[va]
            ref_v = np.asarray(mlp_o.predict(Xv))
            fold_args = list(args)
            fold_args[1:5] = [Xf, yf, Xv, yv]
            fold_args[12] = {"mlp_original": ref_v}                                    # oracle_preds da dobra
            fold_kw = dict(kw, oracle_train_pred=np.asarray(mlp_o.predict(Xf)))
            _, pr = self._fit_eval_as(dataclasses.replace(spec, arm_id=f"gate::{spec.arm_id}::k{k}"), spec.arm_id, fold_args, fold_kw)
            key = (lam0_id, int(seed), k, id(Xtr))
            if key not in cache:
                lam0 = dataclasses.replace(self.arm_by_id[lam0_id], arm_id=f"gate::{lam0_id}::k{k}")
                cache[key] = (self._fit_eval_as(lam0, lam0_id, fold_args, fold_kw)[1], Xtr)
            p0 = cache[key][0]
            acc_r, fid_r = float(np.mean(pr == yv)), float(np.mean(pr == ref_v))
            acc_0, fid_0 = float(np.mean(p0 == yv)), float(np.mean(p0 == ref_v))
            s_r.append(acc_r + fid_r); s_0.append(acc_0 + fid_0)
            out_folds.append({"k": k, "n_fit": int(len(tr)), "n_val": int(len(va)), "acc_r_soft": acc_r, "fid_r_soft": fid_r,
                              "acc_lambda0": acc_0, "fid_lambda0": fid_0})
        queries = sum(int(v["queries"]) - scopes_before.get(name, 0) for name, v in fo.calls.items()
                      if name.startswith(f"gate::{spec.arm_id}::"))
        score_r, score_0 = float(np.mean(s_r)), float(np.mean(s_0))
        return {"stratified": stratified, "score_r_soft": score_r, "score_lambda0": score_0, "use_lambda0": bool(score_r < score_0),
                "folds": out_folds, "oracle_queries": int(queries)}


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
    result = V31Runner(cfg).run(ds, str(spec.ontology_path) if spec.ontology_path else None)
    if result.skipped:          # o runner regista e salta braços falhados; aqui todos os braços pré-registados são obrigatórios
        raise SystemExit(f"Braços não executados em {dataset_id}/{seed}: {result.skipped}")
    write_unit(result, out, manifest_sha256=verification["manifest_sha256"], labels=list(range(len(classes))))
    meta = {"dataset": dataset_id, "seed": seed, "seconds": time.perf_counter() - t0, "executor": "run_v31",
            "preregistration": "docs/v3_nextgen/PREREGISTO_ABLACAO_V31.md",
            "constants": {"eta0": ETA0, "n0": "S_min", "lambda_cap": LAMBDA_CAP, "schedule": SCHEDULE, "gamma": GAMMA, "gate_k": GATE_K},
            "manifest_used": manifest_path.name, "frozen_code_drift": verification["frozen_code_drift"],
            "run_code_commit": verification["current_code_commit"]}
    (out / "raw" / dataset_id / f"seed{seed}" / "V31_META.txt").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unit", nargs=2, metavar=("DATASET", "SEED"), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    run_unit(a.unit[0], int(a.unit[1]), Path(a.out))
    return 0


if __name__ == "__main__":
    from core.numeric_env import pin_numeric_threads; pin_numeric_threads()
    raise SystemExit(main())
