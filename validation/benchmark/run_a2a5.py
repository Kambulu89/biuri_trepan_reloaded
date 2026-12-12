"""Executor dos itens A2 e A5 do plano de correção (pré-registo: docs/auditoria_missao_master/A2A5_PREREGISTO.md).

A2 — braço «Original WIDE»: TREPAN Original canónico com ``max_features_per_node`` = max(valor do Original, nº de atributos), com a mesma
     configuração estrutural escolhida pelo tuning ontology-blind para a unidade. O Original canónico NÃO é alterado: o braço
     só passa um valor diferente de um parâmetro já existente.
A5 — réplicas: cada braço TREPAN (C, D, E, F e WIDE) corre ``--reps`` vezes com ``random_state = semente + 1000·r``
     (mecanismo ``ArmSpec.seed_offset`` do runner). O MLP/FrozenOracle, a partição e o orçamento são os mesmos em todas as
     réplicas: a aleatoriedade do extrator fica isolada da do MLP. A réplica r=0 é exatamente o braço do benchmark v1.

Nenhum ficheiro congelado é alterado. Uso (uma unidade = dataset × semente mestra):
    python -m validation.benchmark.run_a2a5 --unit iris 42 --out DIR [--reps 5]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import List

from validation.benchmark import run as R      # PRIMEIRO: fixa o ambiente numérico
from core.benchmark.runner import ArmSpec, BenchmarkRunner, default_arms
from validation.benchmark import datasets as ds_mod
from validation.benchmark import manifest as mf
from validation.benchmark.raw_store import write_unit

WIDE_PREFIX = "wide_"
TREPAN_GROUPS = ("C", "D", "E", "F")


def a2a5_arms(cfg, reps: int = 5) -> List[ArmSpec]:
    """Braços A–F do benchmark (réplica 0, sem alterações) + réplicas 1..reps−1 dos TREPAN + WIDE em todas as réplicas."""
    if reps < 1:
        raise ValueError("reps >= 1")
    base = [a for a in default_arms(cfg) if a.group in mf.MAIN_ARM_GROUPS]
    original = next(a for a in base if a.family == "trepan_original")
    arms = list(base)
    for r in range(1, reps):
        arms += [dataclasses.replace(a, arm_id=f"{a.arm_id}_r{r}", seed_offset=1000 * r)
                 for a in base if a.group in TREPAN_GROUPS]
    for r in range(reps):
        arms.append(dataclasses.replace(original, arm_id=f"{WIDE_PREFIX}{original.arm_id}" + (f"_r{r}" if r else ""),
                                        description="A2: Original WIDE (max_features_per_node = max(valor do Original, nº de atributos))",
                                        group="", role="a2_wide", seed_offset=1000 * r))
    return arms


class A2A5Runner(BenchmarkRunner):
    """Igual ao BenchmarkRunner; só os braços ``wide_*`` recebem ``max_features_per_node`` = nº de atributos do treino."""

    def _run_arm(self, spec, ds, Xtr, ytr, Xte, yte, Xte_enr, mlp_o, mlp_e, info_o, info_e, ctx_real, ctx_shuf,
                 oracle_preds, infos, selected, budget, seed, labels, minority, fo=None, fe=None,
                 oracle_train_pred=None, structural=None):
        if spec.arm_id.startswith(WIDE_PREFIX):
            # max(valor do Original, p): só alarga quando o limite cortava atributos. O parâmetro também dimensiona o conjunto de
            # literais do m-of-n (max(8, 3·valor)); com p ≤ valor, reduzi-lo mudaria a árvore sem tirar nenhum corte de atributos.
            budget = dict(budget, max_features_per_node=max(int(budget["max_features_per_node"]), int(Xtr.shape[1])))
        row, pred = super()._run_arm(spec, ds, Xtr, ytr, Xte, yte, Xte_enr, mlp_o, mlp_e, info_o, info_e, ctx_real, ctx_shuf,
                                     oracle_preds, infos, selected, budget, seed, labels, minority, fo=fo, fe=fe,
                                     oracle_train_pred=oracle_train_pred, structural=structural)
        row["max_features_per_node_effective"] = int(budget["max_features_per_node"])
        row["replica_seed_offset"] = int(spec.seed_offset)
        return row, pred


def run_unit(dataset_id: str, seed: int, out: Path, reps: int = 5) -> Path:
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
    result = A2A5Runner(cfg, a2a5_arms(cfg, reps)).run(ds, str(spec.ontology_path) if spec.ontology_path else None)
    write_unit(result, out, manifest_sha256=verification["manifest_sha256"], labels=list(range(len(classes))))
    meta = {"dataset": dataset_id, "seed": seed, "reps": reps, "seconds": time.perf_counter() - t0, "executor": "run_a2a5",
            "manifest_used": manifest_path.name, "frozen_code_drift": verification["frozen_code_drift"],
            "run_code_commit": verification["current_code_commit"]}
    (out / "raw" / dataset_id / f"seed{seed}" / "A2A5_META.txt").write_text(json.dumps(meta, indent=1), encoding="utf-8")   # .txt: fora do índice de integridade (como RUN_META.txt)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unit", nargs=2, metavar=("DATASET", "SEED"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args(argv)
    run_unit(a.unit[0], int(a.unit[1]), Path(a.out), reps=a.reps)
    return 0


if __name__ == "__main__":
    from core.numeric_env import pin_numeric_threads; pin_numeric_threads()
    raise SystemExit(main())
