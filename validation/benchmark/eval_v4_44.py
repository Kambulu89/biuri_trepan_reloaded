"""Confirmação 4.4 (docs/v4_nextgen/PREREGISTO_V4_44.md): a base v4 contra o Original e o C4.5 (família P); a ontologia sobre a base v4 (família S).

    python -m validation.benchmark.eval_v4_44 cost   --out <pasta>                       # dados sintéticos; só tempos e RAM
    python -m validation.benchmark.eval_v4_44 run    --family p --out results/v4_44 [--jobs 4] [--branch results/v4-44]
    python -m validation.benchmark.eval_v4_44 report --family p --out results/v4_44

``run`` e ``report`` recusam-se enquanto o congelamento da família não existir ou não coincidir com os ficheiros. O relatório de P só abre
depois de as ontologias (família S) estarem congeladas (D44-d). Reutiliza os commits por
unidade e o formato dos brutos da 4.2. O executor só regista previsões; as decisões calculam-se em ``report_v4_44``.
"""
from __future__ import annotations

from validation.benchmark import run as R      # noqa: F401 - PRIMEIRO: fixa o ambiente numérico (igual às campanhas)

import argparse
import dataclasses
import hashlib
import json
import platform
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from validation.benchmark import v41c_scenarios as S
from validation.benchmark.eval_porta_d1 import ORACLE
from validation.benchmark.eval_v4_41c import tree_record
from validation.benchmark.eval_v4_42 import BASELINES, Committer, encode, peak_rss_gb, write_unit
from validation.confirm.build_manifest_v2_draft import confirm_seeds

ROOT = Path(__file__).resolve().parents[2]
PREREG = ROOT / "docs" / "v4_nextgen" / "PREREGISTO_V4_44.md"
FREEZE_DIR = PREREG.parent
OWL_DIR = ROOT / "validation" / "benchmark" / "ontologies"
FAMILIES = ("p", "s")
# Lista da §2; só muda na inspeção, por EC, pela ordem fixa das reservas, e antes do congelamento.
DATASETS = ("car_evaluation", "banknote_authentication", "spambase", "statlog_vehicle_silhouettes", "online_shoppers_purchasing_intention", "dry_bean",
            "steel_plates_faults", "image_segmentation", "bank_marketing", "rice_cammeo_osmancik", "phishing_websites", "magic_gamma_telescope")
SEEDS = tuple(confirm_seeds())
MAX_ROWS, MIN_PER_CLASS = 5000, 30
N_PERM = 3
MAX_RSS_GB = 4.0                                  # acima disto não se lançam mais unidades
PERMS = tuple(f"v4_perm{m}" for m in range(N_PERM))
ARMS = {"p": ("base_v4",), "s": ("base_v4", "v4_owl") + PERMS + ("v4_mlp",)}
OBLIQUE = {"base_v4": "free", "v4_owl": "free+owl", "v4_mlp": "free+mlp", **{a: "free+owl" for a in PERMS}}
COST_SEED = 9001
# nome → (linhas, numéricas, nominais × níveis, classes, desequilíbrio): formas dos maiores datasets esperados, com dados sintéticos
COST_SHAPES = {"largo_binario": (5000, 0, (22, 5), 2, 1), "numerico_57": (4600, 57, (0, 0), 2, 1), "misto_desequilibrado": (5000, 10, (7, 4), 2, 5),
               "multiclasse_7": (5000, 16, (0, 0), 7, 1)}


def tasks(family):
    return [(family, d, s) for d in DATASETS for s in SEEDS]


def arm_options(arm):
    from core.reloaded_v4 import BASE_OPTIONS
    return dataclasses.replace(BASE_OPTIONS, oblique=OBLIQUE[arm])


# ---------------------------------------------------------------- dados
def subsample(y, dataset_id: str, cap: int = MAX_ROWS):
    """D-14 §2.2: índices (ordenados) da subamostra estratificada determinística; o índice é o da tabela já limpa pelo loader."""
    y = np.asarray(y)
    if len(y) <= cap:
        return np.arange(len(y))
    classes, counts = np.unique(y, return_counts=True)
    exact = cap * counts / len(y)
    quota = np.floor(exact).astype(int)
    for c in np.argsort(-(exact - quota), kind="stable")[: cap - quota.sum()]:
        quota[c] += 1
    floor = np.minimum(counts, MIN_PER_CLASS)
    while np.any(quota < floor):                      # o que falta às classes pequenas sai da maior quota
        quota[int(np.argmax(floor - quota))] += 1
        quota[int(np.argmax(quota))] -= 1
    key = lambda i: hashlib.sha256(f"BIURI-CONFIRM-v2/subsample/{dataset_id}/{i}".encode()).hexdigest()
    return np.sort(np.concatenate([sorted(np.flatnonzero(y == c), key=key)[:q] for c, q in zip(classes, quota)])).astype(int)


def load_unit(dataset_id: str):
    """(Dataset, origens das colunas, impressão digital). Igual para todos os braços e sementes."""
    import core.as_trepan as AT
    from validation.confirm.loader import load_confirm
    d = load_confirm(dataset_id)
    if not d["audit"]["EC6_ok"]:
        raise RuntimeError(f"{dataset_id}: falha EC6; não pode entrar na campanha")
    keep = subsample(d["y"], dataset_id)
    X, y = np.asarray(d["X"], dtype=float)[keep], np.asarray(d["y"])[keep]
    ds = AT.dataset_from_arrays(X, y, d["feature_names"], dataset_id)[0]
    if list(ds.feature_names) != list(d["feature_names"]):
        raise RuntimeError(f"{dataset_id}: as colunas mudaram depois da codificação")
    return ds, d["origins"], {"rows_clean": int(len(d["y"])), "rows_used": int(len(keep)), "kept_sha256": hashlib.sha256(keep.astype("<i8").tobytes()).hexdigest(),
                              "files": d["audit"]["files"], "dictionary_sha256": d["audit"]["dictionary_sha256"]}


def cost_unit(name: str):
    """Dados sintéticos com a FORMA de um dataset grande; nada aqui vem da UCI."""
    import core.as_trepan as AT
    n, p, (q, levels), k, ratio = COST_SHAPES[name]
    rng = np.random.default_rng([COST_SEED, sorted(COST_SHAPES).index(name)])
    N = rng.standard_normal((n, p))
    C = rng.integers(0, levels, (n, q)) if q else np.zeros((n, 0), int)
    X = np.hstack([N] + [(C[:, [j]] == np.arange(levels)).astype(float) for j in range(q)])
    Z = np.tanh((X - X.mean(0)) @ rng.normal(size=(X.shape[1], 8)) / np.sqrt(X.shape[1]))
    score = Z @ rng.normal(size=8) + 0.2 * rng.standard_normal(n)
    share = np.array([ratio] + [1] * (k - 1), dtype=float)
    y = np.searchsorted(np.quantile(score, np.cumsum(share / share.sum())[:-1]), score)
    return AT.dataset_from_arrays(X, y, [f"x{j}" for j in range(X.shape[1])], name)[0]


# ---------------------------------------------------------------- braços
def arm_semantics(arm, owl, d, seeds, audit):
    from core.v4.semantics import V4Semantics
    if arm not in PERMS:
        return owl if arm == "v4_owl" else None
    if not owl.groups:                                # S0–S2: sem estrutura não há nada para permutar; o braço é a base
        return V4Semantics(source=arm)
    g, audit[arm] = S.permuted_groups(owl.groups, d, seeds[PERMS.index(arm)])
    audit[arm]["groups"] = [list(t) for t in g]
    return V4Semantics(groups=g, source=arm)


def make_runner(cfg, family, owl, control_seeds):
    import core.as_trepan as AT
    from core.as_trepan_v4 import v4_patched_trees
    own = ARMS[family]

    class V44Runner(AT.V34Runner):
        def _fit_eval_as(self, spec, params_from, args, kwargs, ctx=None):
            if params_from not in own:
                return super()._fit_eval_as(spec, params_from, args, kwargs, ctx)
            sem = arm_semantics(params_from, owl, np.asarray(args[1]).shape[1], control_seeds, self.controls)
            t0 = time.perf_counter()
            with v4_patched_trees(arm_options(params_from), sem):
                row, pred = super()._fit_eval_as(spec, params_from, args, kwargs, ctx)
            tree = AT._LAST_TREE[0]
            self.records[spec.arm_id] = dict(tree_record(tree), seconds=time.perf_counter() - t0,
                                             leaf_audit={k: v for k, v in tree.sparse_leaf_.audit_.items() if k != "leaf_decisions"})
            return row, pred

    runner = V44Runner(cfg)
    runner.records, runner.controls = {}, {}
    base = runner._specs["trepan_original"]
    for aid in own:
        sp = dataclasses.replace(base, arm_id=aid, description=f"4.4 {family}: {aid}")
        runner.arms.append(sp)
        runner._specs[aid], runner.v34_extra[aid] = sp, {}
    runner.v34_extra.setdefault("trepan_original", {})
    want = BASELINES + own
    runner.arms = [a for a in runner.arms if a.arm_id in want]
    if len(runner.arms) != len(want):
        raise RuntimeError(f"braços em falta: {set(want) - {a.arm_id for a in runner.arms}}")
    return runner


def fit(ds, family, seed, owl=None):
    """Partição externa 75/25 estratificada do próprio executor; o teste externo avalia-se uma vez, no fim de cada braço."""
    import core.as_trepan as AT
    tag = int(hashlib.sha256(ds.name.encode()).hexdigest()[:8], 16)
    seeds = [int(x) for x in np.random.SeedSequence([int(seed), 0x4400, tag]).generate_state(N_PERM)]
    runner = make_runner(AT.as_trepan_config(seed), family, owl, seeds)
    with AT.oracle_builder(ORACLE):
        result = runner.run(ds, None)                 # a OWL só entra pelos mecanismos v4; os baselines nunca a veem
    if result.skipped:
        raise RuntimeError(f"braços não executados: {result.skipped}")
    return result, runner


# ---------------------------------------------------------------- congelamento
def frozen_files(family="s"):
    """Ficheiros cujo hash fica no congelamento: pré-registo, código, dicionários e (família S) ontologias."""
    code = [p for d in ("core", "validation") for p in (ROOT / d).rglob("*.py")]
    data = [ROOT / "data" / "confirm" / d / "dictionary.json" for d in DATASETS]
    owl = [OWL_DIR / f"{d}.owl" for d in DATASETS] if family == "s" else []
    return sorted([PREREG, *code, *data, *owl])


def file_hashes(paths):
    # fins de linha normalizados: o git no Windows pode escrever CRLF
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}


def environment() -> dict:
    from importlib.metadata import version
    return {"python": ".".join(platform.python_version_tuple()[:2]), **{k: version(k) for k in ("numpy", "scipy", "scikit-learn", "pandas")}}


def freeze_path(family) -> Path:
    # um ficheiro por família: congelar as ontologias (S) mais tarde não altera o congelamento de P
    return FREEZE_DIR / f"CONGELAMENTO_V4_44_{family.upper()}.json"


def frozen_state(family) -> dict:
    return {"family": family, "datasets": list(DATASETS), "seeds": list(SEEDS), "environment": environment(), "files": file_hashes(frozen_files(family))}


def write_freeze(family) -> dict:
    path = freeze_path(family)
    if path.exists():
        raise SystemExit(f"{path.name} já existe: um congelamento não se reescreve")
    if family == "s":
        check_freeze("p")                             # as ontologias juntam-se ao código e aos dados já congelados, sem os mudar
    out = frozen_state(family)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def check_freeze(family) -> str:
    """Hash do congelamento, ou erro: nada corre nem se reporta com um ficheiro, uma lista ou uma versão diferente da congelada."""
    path = freeze_path(family)
    if not path.exists():
        raise SystemExit(f"4.4 não congelada: falta {path.name} (§8.5)")
    body, now = json.loads(path.read_text(encoding="utf-8")), frozen_state(family)
    diff = sorted(k for k in set(now["files"]) | set(body["files"]) if now["files"].get(k) != body["files"].get(k))
    diff += [k for k in ("family", "datasets", "seeds", "environment") if now[k] != body[k]]
    if diff:
        raise SystemExit(f"diferente do congelado: {diff[:10]}")
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def load_owl(dataset_id, ds, origins):
    from core.v4.semantics import semantics_from_owl
    owl = semantics_from_owl(str(OWL_DIR / f"{dataset_id}.owl"), ds.feature_names, origins=origins)
    if owl.source != "owl":
        raise RuntimeError(f"{dataset_id}: OWL não utilizável: {owl.reason}")
    return owl


# ---------------------------------------------------------------- unidades
def unit_dir(out, family, dataset_id, seed) -> Path:
    return Path(out) / "raw" / family / dataset_id / f"seed{seed}"


def run_unit(args):
    """(segundos ou None se já existia, pico de RAM em GB)."""
    from core.benchmark.io import _clean
    family, dataset_id, seed, out, cost_only = args
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    if cost_only:                                     # nenhuma métrica é escrita
        result, runner = fit(cost_unit(dataset_id), family, seed)
        rows = {r["arm"]: r for r in result.rows}
        secs, rss = time.perf_counter() - t0, peak_rss_gb()
        path = Path(out) / "cost" / f"{dataset_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_clean({"shape": dataset_id, "seconds": secs, "max_rss_gb": rss, "mlp_seconds": rows["mlp_original"].get("mlp_training_time"),
                                           "arm_seconds": {a: r["seconds"] for a, r in runner.records.items()}}), indent=1), encoding="utf-8")
        return secs, rss
    frozen = check_freeze(family)
    udir = unit_dir(out, family, dataset_id, seed)
    if (udir / "UNIT_SHA256.json").exists():
        return None, 0.0
    ds, origins, data = load_unit(dataset_id)
    owl, owl_file = None, OWL_DIR / f"{dataset_id}.owl"
    if family == "s":
        owl = load_owl(dataset_id, ds, origins)
    result, runner = fit(ds, family, seed, owl)
    secs, rss = time.perf_counter() - t0, peak_rss_gb()
    rows, pred = {r["arm"]: r for r in result.rows}, result.predictions
    oracle_col = next(c for c in pred.columns if c.startswith("oraclepred__"))
    write_unit(udir, _clean({
        "study": family, "unit": dataset_id, "seed": int(seed), "seconds": secs, "max_rss_gb": rss, "evaluation": "external_test", "freeze_sha256": frozen,
        "data": data, "owl_sha256": hashlib.sha256(owl_file.read_bytes()).hexdigest() if owl else None, "owl_groups": [list(g) for g in owl.groups] if owl else None,
        "manifest": result.manifest, "oracle_id": rows["trepan_original"]["oracle_id"], "y_true": encode(pred["y_real"]), "oracle_pred": encode(pred[oracle_col]),
        "predictions": {a: encode(pred[f"pred__{a}"]) for a in BASELINES + ARMS[family]}, "trees": runner.records, "controls": runner.controls, "rows": rows}))
    return secs, rss


class Committer44(Committer):
    def _git(self, *a, **k):
        return super()._git(*(x.replace("4.2 DEV: unidade", "4.4: unidade", 1) for x in a), **k)


def run_queue(todo, out, jobs, cost_only=False, committer=None, worker=run_unit, log=print, max_hours=24.0):
    """Um processo novo por unidade. Uma falha fica à vista e não pára as outras; os limites só impedem novos lançamentos."""
    todo, running, failed, stop, t0 = list(todo), {}, [], None, time.time()
    with ProcessPoolExecutor(max_workers=jobs, max_tasks_per_child=1) as ex:
        while todo or running:
            while todo and len(running) < jobs:
                t = todo.pop(0)
                running[ex.submit(worker, (*t, str(out), cost_only))] = t
            for f in wait(running, return_when=FIRST_COMPLETED)[0]:
                t = running.pop(f)
                label = f"{time.strftime('%H:%M:%S')} {t[0]}/{t[1]} seed{t[2]}"
                try:
                    secs, rss = f.result()
                except Exception as e:                # noqa: BLE001
                    failed.append(t)
                    log(f"{label} FALHOU {e!r}"[:400], flush=True)
                    continue
                log(f"{label} " + ("já existia" if secs is None else f"ok {secs:.0f}s {rss:.2f}GB") + (f" | {committer.commit()}" if committer else ""), flush=True)
                if rss > MAX_RSS_GB:
                    stop = f"uma unidade usou {rss:.1f} GB (limite {MAX_RSS_GB:g})"
            if time.time() - t0 > max_hours * 3600:
                stop = stop or f"passaram {max_hours:g} h"
            if stop and todo:
                log(f"PARAGEM: {stop}; {len(todo)} unidades por lançar", flush=True)
                todo = []
    log(f"fim: {len(failed)} falhas" + (f"; paragem: {stop}" if stop else ""), flush=True)
    return failed, stop


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("cost", "freeze", "run", "report"))
    ap.add_argument("--family", choices=FAMILIES, default="p")
    ap.add_argument("--out", default="results/v4_44")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--branch", default=None, help="ramo results/* onde cada unidade concluída fica num commit")
    ap.add_argument("--trailer", default="", help="linhas finais das mensagens de commit")
    ap.add_argument("--max-hours", type=float, default=24.0, help="deixa de lançar unidades ao fim deste tempo; as já lançadas acabam")
    a = ap.parse_args(argv)
    if a.stage == "freeze":
        for d in DATASETS:                            # sem modelos: os dados (e, em S, as ontologias) têm de carregar antes de congelar
            ds, origins, _ = load_unit(d)
            if a.family == "s":
                load_owl(d, ds, origins)
        print(len(write_freeze(a.family)["files"]), "ficheiros congelados")
        return
    if a.stage == "report":
        from validation.benchmark.report_v4_44 import report
        print(report(Path(a.out), a.family))
        return
    if a.stage == "run":
        check_freeze(a.family)
    todo = [(a.family, n, COST_SEED) for n in COST_SHAPES] if a.stage == "cost" else tasks(a.family)
    committer = Committer44(Path(a.out), a.branch, a.trailer.replace("\\n", "\n")) if a.branch and a.stage == "run" else None
    failed, stop = run_queue(todo, a.out, a.jobs, a.stage == "cost", committer, max_hours=a.max_hours)
    raise SystemExit(1 if failed or stop else 0)


if __name__ == "__main__":
    main()
