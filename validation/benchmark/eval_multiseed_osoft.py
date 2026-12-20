"""Campanha multi-seed pré-registada: η₀ ∈ {0; 0,5; 1} × folhas lineares, Oracle O2 (docs/v3_nextgen/PREREGISTO_MULTISEED_OSOFT.md, Parte A).

  python -m validation.benchmark.eval_multiseed_osoft run    --out results/multiseed_osoft [--jobs 4]
  python -m validation.benchmark.eval_multiseed_osoft report --out results/multiseed_osoft

80 unidades: 12 configurações sintéticas (n {400, 1200} × razão {1, 4, 9} × K {2, 3}) × seeds 101–105, e iris/wine/breast_cancer/digits ×
master seeds. Uma unidade = um ``run_as_trepan`` completo (modo AS-TREPAN, holdout 25 %), escrita com ``raw_store.write_unit``
(brutos só de leitura + ``UNIT_SHA256.json``); retoma por ``unit_complete``. Nada no núcleo é alterado: o braço η₀ = 0,5 é o braço
``o_soft`` do núcleo com outro valor do parâmetro ``hybrid_gain_eta0`` (registado só neste executor).
"""
from __future__ import annotations

from validation.benchmark import run as R      # PRIMEIRO: fixa o ambiente numérico (igual às campanhas)

import argparse
import dataclasses
import hashlib
import itertools
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PREREG = Path(__file__).resolve().parents[2] / "docs" / "v3_nextgen" / "PREREGISTO_MULTISEED_OSOFT.md"
ORACLE = "optimized_acc"
SYNTH_SEEDS = (101, 102, 103, 104, 105)
REAL_DATASETS = ("iris", "wine", "breast_cancer", "digits")
ARMS = ("mlp_original", "c45", "trepan_original", "o_soft05", "o_soft05_ll", "o_soft", "o_soft_ll", "as_trepan")
SEEN = {("synthetic", 101), ("wine", 42), ("wine", 7), ("breast_cancer", 42), ("breast_cancer", 7), ("digits", 42), ("digits", 7)}


def tasks():
    from validation.benchmark import eval_oracles_o1o2 as E
    from validation.benchmark import manifest as mf
    real = [("real", d, s) for d in REAL_DATASETS for s in mf.MASTER_SEEDS]
    synth = [("synthetic", (n, r, k), s) for n, r, k in itertools.product(E.N_GRID, E.RATIO_GRID, E.K_GRID) for s in SYNTH_SEEDS]
    order = {"digits": 0}                     # as mais longas primeiro (só ordem de execução; não muda resultados)
    return sorted(real, key=lambda t: order.get(t[1], 1)) + sorted(synth, key=lambda t: -t[1][0])


def unit_name(kind, what) -> str:
    from validation.benchmark import eval_oracles_o1o2 as E
    return what if kind == "real" else f"ms_{E.config_id(*what)}"


class MultiSeedRunner:
    """``_CapturingRunner`` do núcleo + dois braços Original-equivalentes com η₀ = 0,5 (sem e com LL). Nada mais muda."""

    @staticmethod
    def make(cfg):
        import core.as_trepan as AT
        runner = AT._CapturingRunner(cfg)
        base = runner._specs["o_soft"]
        for aid, params in (("o_soft05", dict(AT.SOFT, hybrid_gain_eta0=0.5)), ("o_soft05_ll", dict(AT.SOFT, hybrid_gain_eta0=0.5, _ll=True))):
            spec = dataclasses.replace(base, arm_id=aid, description=f"multi-seed: Original + ganho híbrido η₀=0,5{' + LL' if params.get('_ll') else ''}")
            runner.arms.append(spec)
            runner._specs[aid] = spec
            runner.v34_extra[aid] = params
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
        from validation.benchmark import eval_oracles_o1o2 as E
        n, r, k = what
        X, y = E.make_unit(n, r, k, seed)
        names = [f"x{i:02d}" for i in range(E.N_FEATURES)]
        onto = GroupSemanticProvider({f"G{g}": names[5 * g:5 * g + 5] for g in range(E.N_FEATURES // 5)})
        ds, _ = AT.dataset_from_arrays(X, y, names, name)
        labels = list(range(k))
    t0 = time.perf_counter()
    runner = MultiSeedRunner.make(AT.as_trepan_config(seed))
    with AT.oracle_builder(ORACLE):
        result = runner.run(ds, onto)
    if result.skipped:
        raise RuntimeError(f"{name}/{seed}: braços não executados {result.skipped}")
    write_unit(result, Path(out), manifest_sha256=hashlib.sha256(PREREG.read_bytes()).hexdigest(), labels=labels)
    return name, seed, time.perf_counter() - t0, "ok"


def run_all(out: Path, jobs: int):
    out.mkdir(parents=True, exist_ok=True)
    todo = [(k, w, s, str(out)) for k, w, s in tasks()]
    print(f"{len(todo)} unidades; pré-registo sha256 {hashlib.sha256(PREREG.read_bytes()).hexdigest()}", flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(run_unit, t): t for t in todo}
        for f in as_completed(futs):
            name, seed, secs, status = f.result()
            print(f"{time.strftime('%H:%M:%S')} {name} seed{seed} {status} {'' if secs is None else round(secs)}", flush=True)


# ------------------------------------------------------------------------------------------------ relatório (só dos brutos)
def _load(out: Path):
    from validation.benchmark.raw_store import verify_raw_integrity
    v = verify_raw_integrity(out)
    if not v["ok"]:
        raise RuntimeError(f"brutos inválidos: {v['problems'][:5]}")
    units = {}
    for f in sorted((out / "raw").glob("*/seed*/*.json")):
        if f.name in ("split.json", "UNIT_SHA256.json"):
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        units.setdefault((rec["dataset"], rec["master_seed"]), {})[rec["arm"]] = rec["row"]
    return units


def _boot(vals, n_boot=10000, seed=0):
    vals = np.asarray(vals, float)
    if len(vals) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = vals[rng.integers(0, len(vals), size=(n_boot, len(vals)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def report(out: Path) -> str:
    from core.hierarchy_contract import evaluate_global
    units = _load(out)
    A, F = "accuracy_real_labels", "fidelity_to_oracle"

    def block(name):
        if not name.startswith("ms_"):
            return "real"
        return "r" + name.split("_r")[1].split("_")[0] + ":1"

    def seen(name, seed):
        return ("synthetic", seed) in SEEN if name.startswith("ms_") else (name, seed) in SEEN

    runs = []
    for (name, seed), arms in sorted(units.items()):
        if set(ARMS) - set(arms):
            continue
        g = lambda a, m: 100.0 * arms[a][m]
        d = {"unit": name, "seed": seed, "block": block(name), "seen": seen(name, seed),
             "TO>C45": arms["trepan_original"][A] > arms["c45"][A],
             "decision": arms["as_trepan"].get("v34_decision"),
             "ll_active_1": arms["o_soft_ll"].get("ll_linear_disabled_by_imbalance") is False,
             "ll_active_05": arms["o_soft05_ll"].get("ll_linear_disabled_by_imbalance") is False,
             "state_as": evaluate_global(*(arms[a][A] for a in ("as_trepan", "trepan_original", "c45")),
                                         *(arms[a][F] for a in ("as_trepan", "trepan_original", "c45")))["state"]}
        for m, key in ((A, "acc"), (F, "fid")):
            d[f"DS05_{key}"] = g("o_soft05", m) - g("trepan_original", m)
            d[f"DS1_{key}"] = g("o_soft", m) - g("trepan_original", m)
            d[f"DLL05_{key}"] = g("o_soft05_ll", m) - g("o_soft05", m)
            d[f"DLL1_{key}"] = g("o_soft_ll", m) - g("o_soft", m)
            d[f"DAS_{key}"] = g("as_trepan", m) - g("o_soft_ll", m)
            d[f"DASTO_{key}"] = g("as_trepan", m) - g("trepan_original", m)
            d[f"DSLL1TO_{key}"] = g("o_soft_ll", m) - g("trepan_original", m)
        runs.append(d)

    def per_unit(rows, q):
        by = {}
        for r in rows:
            by.setdefault(r["unit"], []).append(r[q])
        return [float(np.mean(v)) for v in by.values()]

    def line(label, rows, q):
        u = per_unit(rows, q)
        if not u:
            return f"| {label} | {q} | — | — | — | 0 |"
        lo, hi = _boot(u)
        return f"| {label} | {q} | {np.mean(u):+.2f} | [{lo:+.2f}; {hi:+.2f}] | {sum(x < 0 for x in u)}/{sum(x > 0 for x in u)}/{sum(x == 0 for x in u)} | {len(u)} |"

    blocks = ("r1:1", "r4:1", "r9:1", "real")
    L = [f"# Multi-seed η₀ × LL (Oracle O2) — relatório reconstruído só dos brutos (observed_only, DEV)", "",
         f"Execuções completas: {len(runs)} de 80. Integridade dos brutos (UNIT_SHA256): OK.", "",
         "Unidade de inferência = configuração/dataset (média sobre seeds); IC 95 % bootstrap percentil sobre unidades (10 000, semente 0); "
         "sinais = unidades com média < 0 / > 0 / = 0. Valores em pp.", ""]
    for subset, filt in (("todas as execuções", lambda r: True), ("sem as execuções já vistas", lambda r: not r["seen"])):
        L += [f"## {subset}", "", "| bloco | quantidade | média | IC 95 % | sinais −/+/0 | unidades |", "|---|---|---|---|---|---|"]
        for b in blocks + ("sintético (todos)",):
            rows = [r for r in runs if filt(r) and (r["block"] == b or (b == "sintético (todos)" and r["block"] != "real"))]
            for q in ("DS05_acc", "DS05_fid", "DS1_acc", "DS1_fid", "DSLL1TO_acc", "DSLL1TO_fid", "DASTO_acc", "DASTO_fid"):
                L.append(line(b, rows, q))
        L.append("")
        L += ["### D_LL (só execuções com LL ativas)", "", "| bloco | quantidade | média | IC 95 % | sinais −/+/0 | unidades |", "|---|---|---|---|---|---|"]
        for b in blocks + ("sintético (todos)",):
            sel = lambda r: filt(r) and (r["block"] == b or (b == "sintético (todos)" and r["block"] != "real"))
            for q, act in (("DLL05_acc", "ll_active_05"), ("DLL05_fid", "ll_active_05"), ("DLL1_acc", "ll_active_1"), ("DLL1_fid", "ll_active_1")):
                L.append(line(b, [r for r in runs if sel(r) and r[act]], q))
        off = [r for r in runs if filt(r) and not r["ll_active_1"]]
        L += ["", f"Controlo: execuções com LL desligadas por E5 (η₀ = 1): {len(off)}; |D_LL| máximo = "
                  f"{max([abs(r['DLL1_acc']) for r in off] + [abs(r['DLL1_fid']) for r in off] + [0.0]):.4f} pp (esperado 0).", ""]
        L += ["### Efeito de seleção (O_soft+LL − TO, por execução)", "", "| condição | n | Δacc | Δfid |", "|---|---|---|---|"]
        for lab, f2 in (("TO > C4.5", lambda r: r["TO>C45"]), ("TO ≤ C4.5", lambda r: not r["TO>C45"]), ("todas", lambda r: True)):
            rr = [r for r in runs if filt(r) and f2(r)]
            if rr:
                L.append(f"| {lab} | {len(rr)} | {np.mean([r['DSLL1TO_acc'] for r in rr]):+.2f} | {np.mean([r['DSLL1TO_fid'] for r in rr]):+.2f} |")
        L.append("")
        L += ["### Porta D1 e hierarquia (R = AS-TREPAN v3.4.3)", "", "| bloco | execuções | não elegível | rejeitada | aceite | estados da hierarquia |",
              "|---|---|---|---|---|---|"]
        for b in blocks:
            rr = [r for r in runs if filt(r) and r["block"] == b]
            st = {}
            for r in rr:
                st[r["state_as"]] = st.get(r["state_as"], 0) + 1
            cnt = lambda v: sum(r["decision"] == v for r in rr)
            L.append(f"| {b} | {len(rr)} | {cnt('fallback_ineligible')} | {cnt('fallback_gate')} | {cnt('reloaded')} | "
                     + ", ".join(f"{k} {v}" for k, v in sorted(st.items())) + " |")
        L.append("")
    text = "\n".join(L) + "\n"
    (out / "REPORT.md").write_text(text, encoding="utf-8")
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("run", "report"))
    ap.add_argument("--out", default="results/multiseed_osoft")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    if a.stage == "run":
        run_all(Path(a.out), a.jobs)
    else:
        print(report(Path(a.out)))


if __name__ == "__main__":
    sys.exit(main())
