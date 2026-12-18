"""Executor da ablação v3.4.3 (pré-registo ``docs/v3_nextgen/PREREGISTO_ABLACAO_V34.md`` + emendas ``EMENDA_V34_1.md``, ``EMENDA_V34_2.md`` e ``EMENDA_V34_3.md``).

v3.4.1 (emenda, decidida após o piloto DEV da seed 42; o código v3.4 original é o commit a8336bb): m-of-n conceituais com polaridade
ALINHADA (``conceptual_mofn_rule="aligned"``) e suporte real mínimo ``max(30, 10·K)`` para folhas lineares em multiclasse. Emenda v3.4.2:
E3 thresholds dos literais conceituais calculados por irmão (``conceptual_mofn_thresholds="per_sibling"``); E4 poda MDL nunca para folha
constante (``prune_to_constant=False``, aplica-se a O_soft+LL e AS-TREPAN por igual). Emenda v3.4.3: E5 sem folhas lineares quando o
desequilíbrio previsto pelo Oracle nas linhas reais de treino é ≥ 3:1 (``disable_linear_if_imbalance=3``; idem nos dois lados).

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

A lógica dos braços, da porta D1 e das folhas lineares vive em ``core/as_trepan.py`` (extraída sem alterações para a GUI a poder usar);
este módulo é só o executor da campanha (manifesto, sementes congeladas, gravação dos brutos).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from validation.benchmark import run as R      # PRIMEIRO: fixa o ambiente numérico

from core.as_trepan import (BASE_GROUPS, CM, ETA0, FIDSAMPLE_FACTOR, GAMMA, GATE_K, LAMBDA_CAP, LL_KW, R_SOFT, SCHEDULE, SOFT, VERSION,
                            Z_MIN, V34Runner, alignment_eligibility, fidelity_sample, fold_record_d1, gate_folds, lcb_decision,
                            make_sparse_leaf, public_folds, random_groups, v34_arms)
from validation.benchmark import datasets as ds_mod
from validation.benchmark import manifest as mf
from validation.benchmark.raw_store import write_unit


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
            "preregistration": "docs/v3_nextgen/PREREGISTO_ABLACAO_V34.md + docs/v3_nextgen/EMENDA_V34_1.md + docs/v3_nextgen/EMENDA_V34_2.md + docs/v3_nextgen/EMENDA_V34_3.md",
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


# reexportados (testes e scripts usam ``run_v34.<nome>``; a definição única está em ``core/as_trepan.py``)
__all__ = ["BASE_GROUPS", "CM", "ETA0", "FIDSAMPLE_FACTOR", "GAMMA", "GATE_K", "LAMBDA_CAP", "LL_KW", "R_SOFT", "SCHEDULE", "SOFT", "VERSION",
           "Z_MIN", "V34Runner", "alignment_eligibility", "fidelity_sample", "fold_record_d1", "gate_folds", "lcb_decision", "make_sparse_leaf",
           "public_folds", "random_groups", "v34_arms", "R", "run_unit", "main"]


if __name__ == "__main__":
    main()

