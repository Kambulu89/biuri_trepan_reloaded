"""Confirmação da v4.5 em 16 datasets novos da UCI (docs/v5/PREREGISTO_CONFIRMACAO.md).

    python -m validation.v5.eval_confirm cost   --out docs/v5/custo_confirmacao            # dados sintéticos; só tempos e RAM
    python -m validation.v5.eval_confirm freeze
    python -m validation.v5.eval_confirm run    --out <pasta>/results/v5/confirmacao --branch results/v5-confirmacao
    python -m validation.v5.eval_confirm report --out <pasta>/results/v5/confirmacao

``run`` e ``report`` recusam-se sem congelamento ou com qualquer diferença face a ele; o relatório também, enquanto faltar uma unidade. Partição
externa 75/25 do próprio executor: o teste avalia-se uma vez. Os braços são os da campanha DEV, sem ontologia.
"""
from __future__ import annotations

from validation.benchmark import run as R      # noqa: F401 - PRIMEIRO: fixa o ambiente numérico (igual às campanhas)

import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np

from validation.benchmark.eval_porta_d1 import ORACLE
from validation.benchmark.eval_v4_42 import BASELINES, Committer, encode, peak_rss_gb, write_unit
from validation.benchmark.eval_v4_44 import MAX_ROWS, environment, file_hashes, load_unit
from validation.confirm.build_manifest_v2_draft import confirm_seeds
from validation.v5.eval_dev import make_runner, run_campaign, unit_dir

ROOT = Path(__file__).resolve().parents[2]
PREREG, FREEZE = ROOT / "docs" / "v5" / "PREREGISTO_CONFIRMACAO.md", ROOT / "docs" / "v5" / "CONGELAMENTO_CONFIRMACAO.json"
# Lista da §2, pela ordem do plano; só muda por EC, antes do congelamento.
DATASETS = ("contraceptive_method_choice", "heart_disease", "wheat_seeds", "chess_king_rook_vs_king_pawn", "tic_tac_toe_endgame", "splice_junction_sequences",
            "congressional_voting_records", "naticusdroid_permissions", "student_dropout_and_academic_success", "waveform_generator_v1",
            "wireless_indoor_localization", "pen_based_handwritten_digits", "htru2_pulsar_candidates", "mammographic_mass", "raisin_varieties",
            "diabetic_retinopathy_debrecen")
SEEDS = tuple(confirm_seeds())
ARMS = ("base_v4", "v4_nodes", "v45")
COST_SEED = 9001
# nome → (linhas, numéricas, binárias, nominais × níveis, classes): formas dos conjuntos mais caros, com dados sintéticos
COST_SHAPES = {"nominais_60x4": (3006, 0, 0, (60, 4), 3), "misto_247": (4424, 18, 8, (9, 24), 3), "numerico_16_k10": (5000, 16, 0, (0, 0), 10),
               "binario_86": (5000, 0, 86, (0, 0), 2), "numerico_21_k3": (5000, 21, 0, (0, 0), 3), "pequeno_7": (900, 7, 0, (0, 0), 2)}


def tasks():
    """Uma semente completa de cada vez."""
    return [("main", d, None, s) for s in SEEDS for d in DATASETS]


def cost_data(name):
    """Dados sintéticos com a FORMA de um conjunto; nada aqui vem da UCI."""
    import core.as_trepan as AT
    n, p, b, (q, levels), k = COST_SHAPES[name]
    rng = np.random.default_rng([COST_SEED, sorted(COST_SHAPES).index(name)])
    C = rng.integers(0, max(levels, 1), (n, q))
    X = np.hstack([rng.standard_normal((n, p)), (rng.random((n, b)) < 0.3).astype(float)] + [(C[:, [j]] == np.arange(levels)).astype(float) for j in range(q)])
    Z = np.tanh((X - X.mean(0)) @ rng.normal(size=(X.shape[1], 8)) / np.sqrt(X.shape[1]))
    score = Z @ rng.normal(size=8) + 0.2 * rng.standard_normal(n)
    y = np.searchsorted(np.quantile(score, np.arange(1, k) / k), score)
    return AT.dataset_from_arrays(X, y, [f"x{j}" for j in range(X.shape[1])], name)[0]


def fit(ds, seed, config=None):
    import core.as_trepan as AT
    runner = make_runner(config or AT.as_trepan_config(seed), ARMS)
    with AT.oracle_builder(ORACLE):
        result = runner.run(ds, None)
    if result.skipped:
        raise RuntimeError(f"braços não executados: {result.skipped}")
    return result, runner


# ---------------------------------------------------------------- congelamento
def frozen_files():
    code = [p for d in ("core", "validation") for p in (ROOT / d).rglob("*.py")]
    return sorted([PREREG, *code, *(ROOT / "data" / "confirm" / d / "dictionary.json" for d in DATASETS)])


def frozen_state() -> dict:
    return {"datasets": list(DATASETS), "seeds": list(SEEDS), "arms": list(ARMS), "max_rows": MAX_ROWS, "environment": environment(),
            "files": file_hashes(frozen_files())}


def write_freeze() -> dict:
    if FREEZE.exists():
        raise SystemExit(f"{FREEZE.name} já existe: um congelamento não se reescreve")
    for d in DATASETS:                                # sem modelos: os dados têm de carregar antes de congelar
        load_unit(d)
    out = frozen_state()
    FREEZE.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def check_freeze() -> str:
    if not FREEZE.exists():
        raise SystemExit(f"confirmação não congelada: falta {FREEZE.name}")
    body, now = json.loads(FREEZE.read_text(encoding="utf-8")), frozen_state()
    diff = sorted(k for k in set(now["files"]) | set(body["files"]) if now["files"].get(k) != body["files"].get(k))
    diff += [k for k in now if k != "files" and now[k] != body[k]]
    if diff:
        raise SystemExit(f"diferente do congelado: {diff[:10]}")
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- unidades
def run_cost(args):
    """(segundos, pico de RAM em GB). Só escreve tempos e RAM."""
    from core.benchmark.io import _clean
    _stage, name, _n, seed, out = args
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    result, runner = fit(cost_data(name), seed)
    secs, rss = time.perf_counter() - t0, peak_rss_gb()
    mlp = {r["arm"]: r for r in result.rows}["mlp_original"].get("mlp_training_time")
    path = Path(out) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean({"shape": name, "seconds": secs, "max_rss_gb": rss, "mlp_seconds": mlp,
                                       "arm_seconds": {a: r["seconds"] for a, r in runner.records.items()}}), indent=1), encoding="utf-8")
    return secs, rss


def run_unit(args):
    """(segundos ou None se já existia, pico de RAM em GB)."""
    from core.benchmark.io import _clean
    stage, name, _n, seed, out = args
    warnings.filterwarnings("ignore")
    frozen = check_freeze()
    udir = unit_dir(out, stage, name, None, seed)
    if (udir / "UNIT_SHA256.json").exists():
        return None, 0.0
    t0 = time.perf_counter()
    ds, _origins, data = load_unit(name)
    result, runner = fit(ds, seed)
    secs, rss = time.perf_counter() - t0, peak_rss_gb()
    rows, pred = {r["arm"]: r for r in result.rows}, result.predictions
    oracle_col = next(c for c in pred.columns if c.startswith("oraclepred__"))
    write_unit(udir, _clean({
        "study": stage, "unit": name, "seed": int(seed), "seconds": secs, "max_rss_gb": rss, "evaluation": "external_test", "freeze_sha256": frozen,
        "data": data, "manifest": result.manifest, "oracle_id": rows["trepan_original"]["oracle_id"], "y_true": encode(pred["y_real"]),
        "oracle_pred": encode(pred[oracle_col]), "predictions": {a: encode(pred[f"pred__{a}"]) for a in BASELINES + ARMS}, "trees": runner.records, "rows": rows}))
    return secs, rss


class ConfirmCommitter(Committer):
    def _git(self, *a, **k):                          # os commits de resultados não lançam a CI
        return super()._git(*(x.replace("4.2 DEV: unidade", "v4.5 confirmação [skip ci]: unidade", 1) for x in a), **k)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("cost", "freeze", "run", "report"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--branch", default=None, help="ramo results/* onde cada unidade concluída fica num commit")
    ap.add_argument("--trailer", default="", help="linhas finais das mensagens de commit")
    a = ap.parse_args(argv)
    out = Path(a.out or ("docs/v5/custo_confirmacao" if a.stage == "cost" else "results/v5/confirmacao"))
    if a.stage == "freeze":
        print(len(write_freeze()["files"]), "ficheiros congelados")
        return
    if a.stage == "report":
        from validation.v5.report_confirm import report
        print(report(out))
        return
    if a.stage == "cost":
        failed, stop = run_campaign([("cost", n, None, COST_SEED) for n in COST_SHAPES], out, a.jobs, worker=run_cost)
    else:
        check_freeze()
        committer = ConfirmCommitter(out, a.branch, a.trailer.replace("\\n", "\n")) if a.branch else None
        failed, stop = run_campaign(tasks(), out, a.jobs, committer, worker=run_unit)
    raise SystemExit(1 if failed or stop else 0)


if __name__ == "__main__":
    main()
