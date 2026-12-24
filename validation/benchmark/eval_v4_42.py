"""Campanha DEV 4.2 (docs/v4_nextgen/PREREGISTO_V4_42.md): folhas v2, O_soft, 5a e ontologia sobre a base com 3a dos dois lados.

    python -m validation.benchmark.eval_v4_42 cost   --out <pasta>                              # só tempos e RAM; fora da contagem
    python -m validation.benchmark.eval_v4_42 run    --out results/v4_42 [--jobs 4] [--branch results/v4-42]
    python -m validation.benchmark.eval_v4_42 report --out results/v4_42

Um processo novo por unidade e no máximo uma unidade pesada de cada vez. Com ``--branch``, cada unidade concluída fica logo num commit desse
ramo. O executor só regista previsões e auditorias; as decisões calculam-se em ``report_v4_42``.
"""
from __future__ import annotations

from validation.benchmark import run as R      # noqa: F401 - PRIMEIRO: fixa o ambiente numérico (igual às campanhas)

import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from validation.benchmark import v41c_scenarios as S
from validation.benchmark.eval_porta_d1 import ORACLE, REAL_DATASETS, T1_FRACTION
from validation.benchmark.eval_v4_41c import tree_record

ROOT = Path(__file__).resolve().parents[2]
PREREG = ROOT / "docs" / "v4_nextgen" / "PREREGISTO_V4_42.md"
STUDIES = ("f1", "f2", "f3")
F1_SEEDS = tuple(range(8301, 8331))
F2_BALANCED = tuple((n, 1, k) for n in (400, 1200) for k in (2, 3, 6))
F2_SKEWED = tuple((n, r, k) for n in (400, 1200) for r in (4, 9) for k in (2, 3))
F2_SEEDS = {**{c: tuple(range(8401, 8421)) for c in F2_BALANCED}, **{c: tuple(range(8401, 8411)) for c in F2_SKEWED}}
COST_SEED = 9001
COST_TASKS = (("f3", "digits", COST_SEED), ("f1", (300, 3, 0), COST_SEED), ("f1", (900, 3, 1), COST_SEED), ("f2", (400, 1, 2), COST_SEED),
              ("f2", (1200, 1, 6), COST_SEED), ("f2", (1200, 9, 3), COST_SEED))
MAX_RSS_GB, MAX_HOURS = 4.0, 24.0                # §8.3: acima disto não se lançam mais unidades
N_PERM = {"f1": 3, "f2": 0, "f3": 1}

BASELINES = ("mlp_original", "c45", "trepan_original")
SOFT = {"hybrid_gain_eta0": 0.5, "hybrid_gain_n0": None}
PLAIN = ("g", "g3a", "g3a_s", "g3a_l", "base")
# braço → (origens dos cortes, folhas, O_soft)
RECIPE = {"g": ("off", "off", False), "g3a": ("free", "off", False), "g3a_s": ("free", "off", True), "g3a_l": ("free", "v2", False),
          "base": ("free", "v2", True), "base_v1": ("free", "v1", True), "R": ("free+owl", "v2", True), "R_mlp": ("free+mlp", "v2", True),
          "r3b": ("free+owl", "off", False)}
ARMS = {"f1": PLAIN + ("R", "R_perm0", "R_perm1", "R_perm2", "R_mlp", "r3b"), "f2": PLAIN + ("base_v1",),
        "f3": PLAIN + ("base_v1", "R", "R_perm0", "R_mlp", "r3b")}


def cfg_name(study, cfg) -> str:
    return {"f1": "f1_n{}_k{}_c{}", "f2": "f2_n{}_r{}_k{}"}[study].format(*cfg) if study != "f3" else str(cfg)


def tasks(study):
    if study == "f1":
        return [(study, c, s) for c in sorted(S.E1_GRID, key=lambda c: -c[0]) for s in F1_SEEDS]
    if study == "f2":
        return [(study, c, s) for c in sorted(F2_SEEDS, key=lambda c: -c[0]) for s in F2_SEEDS[c]]
    from validation.benchmark import manifest as mf
    return [(study, d, s) for d in sorted(REAL_DATASETS, key=lambda d: d != "digits") for s in mf.MASTER_SEEDS]


def is_heavy(task) -> bool:
    return task[1] == "digits"


# ---------------------------------------------------------------- braços
def recipe(arm):
    return RECIPE["R" if arm.startswith("R_perm") else arm]


def arm_options(arm):
    from core.as_trepan_v4 import AS4Options
    oblique, leaf, _ = recipe(arm)
    return AS4Options(sampler="gmm", oblique=oblique, sparse_leaf="v2" if leaf == "v2" else "off")


def arm_params(arm) -> dict:
    _, leaf, soft = recipe(arm)
    return {**(SOFT if soft else {}), **({"_ll": True} if leaf == "v1" else {})}


def arm_semantics(arm, owl, d, seeds, audit):
    from core.v4.semantics import V4Semantics
    if arm.startswith("R_perm"):
        g, audit[arm] = S.permuted_groups(owl.groups, d, seeds[int(arm[-1])])
        audit[arm]["groups"] = [list(t) for t in g]
        return V4Semantics(groups=g, source=arm)
    return owl if arm in ("R", "r3b") else None


def make_runner(cfg_bench, study, owl, control_seeds):
    import core.as_trepan as AT
    from core.as_trepan_v4 import v4_patched_trees
    from core.v32_options import alignment_eligibility
    own = ARMS[study]

    class V42Runner(AT.V34Runner):
        def _fit_eval_as(self, spec, params_from, args, kwargs, ctx=None):
            if params_from not in own:
                return super()._fit_eval_as(spec, params_from, args, kwargs, ctx)
            X = np.asarray(args[1], dtype=float)
            sem = arm_semantics(params_from, owl, X.shape[1], control_seeds, self.controls)
            if params_from == "R":                   # só se reporta; não decide nada
                self.controls["z"] = alignment_eligibility(X, S.labels_of(owl.groups, X.shape[1]), seed=int(control_seeds[0]))["z"]
            t0 = time.perf_counter()
            with v4_patched_trees(arm_options(params_from), sem):
                row, pred = super()._fit_eval_as(spec, params_from, args, kwargs, ctx)
            tree = AT._LAST_TREE[0]
            rec = dict(tree_record(tree), seconds=time.perf_counter() - t0)
            if hasattr(tree, "v4_concepts_audit_"):
                rec["v4_concepts_audit"] = tree.v4_concepts_audit_
            leaf = tree.__dict__.get("sparse_leaf_")
            if leaf is not None:
                rec["leaf_audit"] = {k: v for k, v in leaf.audit_.items() if k != "leaf_decisions"}
            self.records[spec.arm_id] = rec
            return row, pred

    runner = V42Runner(cfg_bench)
    runner.records, runner.controls = {}, {}
    base = runner._specs["trepan_original"]
    for aid in own:
        sp = dataclasses.replace(base, arm_id=aid, description=f"4.2 {study}: {aid}")
        runner.arms.append(sp)
        runner._specs[aid], runner.v34_extra[aid] = sp, arm_params(aid)
    runner.v34_extra.setdefault("trepan_original", {})
    want = BASELINES + own
    runner.arms = [a for a in runner.arms if a.arm_id in want]
    if len(runner.arms) != len(want):
        raise RuntimeError(f"braços em falta: {set(want) - {a.arm_id for a in runner.arms}}")
    return runner


# ---------------------------------------------------------------- unidades
def make_f2(cfg, seed: int):
    """(X, y, n_treino): uma só amostra do gerador da multi-seed, baralhada; as primeiras n linhas treinam e as outras 5000 avaliam."""
    from validation.benchmark.eval_oracles_o1o2 import make_unit
    n, r, k = cfg
    draw, order = np.random.SeedSequence([int(seed), 0x42F2, n, r, k]).generate_state(2)
    X, y = make_unit(n + S.EVAL_ROWS, r, k, int(draw))
    p = np.random.default_rng(int(order)).permutation(len(y))
    return X[p], y[p], n


def holdout_split(labels, seed: int):
    """T₁/H dentro do treino, iguais aos da porta-d1 e das 4.1-a/b/c."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(labels))
    rs = int(np.random.SeedSequence([int(seed) & 0xFFFFFFFF, 0xD1, 0x48]).generate_state(1)[0])
    try:
        a, b = train_test_split(idx, train_size=T1_FRACTION, stratify=labels, random_state=rs)
    except ValueError:
        a, b = train_test_split(idx, train_size=T1_FRACTION, random_state=rs)
    return np.sort(a), np.sort(b)


def load_unit(study, cfg, seed):
    """(dataset, caminho OWL ou None, n_treino ou None)."""
    import core.as_trepan as AT
    if study == "f3":
        from validation.benchmark import datasets as D
        spec = D.REGISTRY[cfg]
        return spec.load()[0], str(spec.ontology_path), None
    X, y, n = (S.make_e1 if study == "f1" else make_f2)(cfg, seed)
    names = S.study_names("e1", X.shape[1]) if study == "f1" else [f"x{j}" for j in range(X.shape[1])]
    return AT.dataset_from_arrays(X, y, names, cfg_name(study, cfg))[0], str(S.owl_path("e1")) if study == "f1" else None, n


def fit_unit(study, cfg, seed):
    import core.as_trepan as AT
    import core.benchmark.runner as RB
    from core.v4.semantics import semantics_from_owl
    ds, owl_file, n_train = load_unit(study, cfg, seed)
    owl = None
    if owl_file is not None:
        owl = semantics_from_owl(owl_file, ds.feature_names)
        if owl.source != "owl" or not owl.groups:
            raise RuntimeError(f"OWL sem estrutura utilizável: {owl.reason}")
    tag = int(hashlib.sha256(cfg_name(study, cfg).encode()).hexdigest()[:8], 16)
    seeds = [int(x) for x in np.random.SeedSequence([int(seed), 0x4200, tag]).generate_state(max(1, N_PERM[study]))]
    runner = make_runner(AT.as_trepan_config(seed), study, owl, seeds)
    original = RB.make_splits

    def fixed(labels, **kw):
        sp = original(labels, **kw)[0]
        if n_train is not None:
            tr, te = np.arange(n_train), np.arange(n_train, len(labels))
        else:                                        # dados reais: treina em T₁ e avalia em H; o teste externo nunca é avaliado
            a, b = holdout_split(np.asarray(labels)[sp.train_idx], seed)
            tr, te = np.asarray(sp.train_idx)[a], np.asarray(sp.train_idx)[b]
        return [dataclasses.replace(sp, train_idx=tr, test_idx=te, split_hash=hashlib.sha256(tr.tobytes() + b"|" + te.tobytes()).hexdigest())]

    RB.make_splits = fixed
    try:
        with AT.oracle_builder(ORACLE):
            result = runner.run(ds, None)            # a OWL só entra pelos mecanismos v4; os baselines nunca a veem
    finally:
        RB.make_splits = original
    if result.skipped:
        raise RuntimeError(f"braços não executados: {result.skipped}")
    return result, runner, owl, owl_file


def unit_dir(out, study, name, seed) -> Path:
    return Path(out) / "raw" / study / name / f"seed{seed}"


def peak_rss_gb() -> float:
    """Pico de RAM deste processo, em GB."""
    if sys.platform != "win32":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2)
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):                # PROCESS_MEMORY_COUNTERS
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (f, ctypes.c_size_t) for f in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                                           "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    c = Counters(cb=ctypes.sizeof(Counters))
    if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return c.PeakWorkingSetSize / 1024 ** 3


def run_unit(args):
    """(segundos ou None se já existia, pico de RAM em GB)."""
    study, cfg, seed, out, cost_only = args
    warnings.filterwarnings("ignore")
    from core.benchmark.io import _clean
    name = cfg_name(study, cfg)
    udir = unit_dir(out, study, name, seed)
    if (udir / "UNIT_SHA256.json").exists():
        return None, 0.0
    t0 = time.perf_counter()
    result, runner, owl, owl_file = fit_unit(study, cfg, seed)
    secs = time.perf_counter() - t0
    rss = peak_rss_gb()
    rows = {r["arm"]: r for r in result.rows}
    if cost_only:                                    # nenhuma métrica é escrita
        payload = {"study": study, "unit": name, "seed": seed, "seconds": secs, "max_rss_gb": rss, "mlp_seconds": rows["mlp_original"].get("mlp_training_time"),
                   "arm_seconds": {a: v["seconds"] for a, v in runner.records.items()}}
        path = Path(out) / "cost" / f"{name}_seed{seed}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_clean(payload), indent=1), encoding="utf-8")
        return secs, rss
    pred = result.predictions
    oracle_col = next(c for c in pred.columns if c.startswith("oraclepred__"))
    payload = {"study": study, "unit": name, "config": cfg if isinstance(cfg, str) else list(cfg), "seed": int(seed), "seconds": secs, "max_rss_gb": rss,
               "evaluation": "H" if study == "f3" else "independent", "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest(),
               "owl_sha256": hashlib.sha256(Path(owl_file).read_bytes()).hexdigest() if owl_file else None,
               "owl_groups": [list(g) for g in owl.groups] if owl else None, "manifest": result.manifest,
               "oracle_id": rows["trepan_original"]["oracle_id"], "y_true": encode(pred["y_real"]), "oracle_pred": encode(pred[oracle_col]),
               "predictions": {a: encode(pred[f"pred__{a}"]) for a in BASELINES + ARMS[study]},
               "trees": runner.records, "controls": runner.controls, "rows": rows}
    write_unit(udir, _clean(payload))
    return secs, rss


def encode(v) -> str:
    return ",".join(str(int(x)) for x in v)


def write_unit(udir: Path, payload) -> None:
    """``UNIT_SHA256.json`` escreve-se no fim e por renomeação: existir = unidade concluída."""
    udir.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    for name, data in (("result.json", body), ("UNIT_SHA256.json", json.dumps({"result.json": hashlib.sha256(body).hexdigest()}).encode())):
        tmp = udir / (name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(udir / name)
        (udir / name).chmod(0o444)


# ---------------------------------------------------------------- fila e commits
class Committer:
    """Um commit por unidade concluída e envio para o ramo de resultados. Uma falha do git regista-se e tenta-se outra vez; nunca pára a campanha."""

    def __init__(self, out: Path, branch: str, trailer: str = "", push: bool = True):
        self.out, self.branch, self.trailer, self.push = Path(out).resolve(), branch, trailer, push
        here = self._git("symbolic-ref", "--short", "HEAD").stdout.strip()
        if here != branch or not branch.startswith("results/"):
            raise SystemExit(f"--branch {branch}: a pasta de resultados está no ramo {here!r}; é preciso um ramo results/*")

    def _git(self, *a, timeout=60):
        cwd = self.out
        while not cwd.exists():
            cwd = cwd.parent
        return subprocess.run(["git", *a], cwd=cwd, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)

    def commit(self) -> str:
        done = 0
        try:
            for idx in sorted((self.out / "raw").glob("*/*/seed*/UNIT_SHA256.json")):
                d = str(idx.parent)
                if not self._git("status", "--porcelain", "--", d).stdout.strip():
                    continue
                unit = idx.parent.relative_to(self.out / "raw").as_posix()
                self._git("add", "--", d)
                msg = f"4.2 DEV: unidade {unit} (concluída)" + (f"\n\n{self.trailer}" if self.trailer else "")
                r = self._git("commit", "-q", "-m", msg, "--", d)
                if r.returncode:
                    return f"commit FALHOU {unit}: {r.stderr.strip()[:200]}"
                done += 1
            if self.push and done:
                r = self._git("push", "-q", "-u", "origin", self.branch, timeout=120)
                if r.returncode:
                    return f"{done} commit(s); push FALHOU (repete-se na próxima unidade): {r.stderr.strip()[-200:]}"
        except (subprocess.TimeoutExpired, OSError) as e:
            return f"git FALHOU: {e!r}"[:300]
        return f"{done} commit(s)"


def pick(todo, running, heavy_first: bool):
    """Próxima unidade: no máximo uma pesada em simultâneo; com ``heavy_first`` essa vaga preenche-se primeiro."""
    busy = any(is_heavy(t) for t in running)
    if heavy_first and not busy:
        for t in todo:
            if is_heavy(t):
                return t
    return next((t for t in todo if not (is_heavy(t) and busy)), None)


def run_queue(todo, out, jobs, cost_only=False, committer=None, heavy_first=False, worker=run_unit, log=print, max_hours=MAX_HOURS):
    todo, running, failed, stop, t0 = list(todo), {}, [], None, time.time()
    with ProcessPoolExecutor(max_workers=jobs, max_tasks_per_child=1) as ex:
        while todo or running:
            while todo and not stop and len(running) < jobs:
                t = pick(todo, running.values(), heavy_first)
                if t is None:
                    break
                todo.remove(t)
                running[ex.submit(worker, (*t, str(out), cost_only))] = t
            if not running:
                break
            for f in wait(running, return_when=FIRST_COMPLETED)[0]:
                t = running.pop(f)
                label = f"{time.strftime('%H:%M:%S')} {cfg_name(t[0], t[1])} seed{t[2]}"
                try:
                    secs, rss = f.result()
                except Exception as e:               # noqa: BLE001 - uma falha fica à vista e não derruba as outras unidades
                    failed.append(t)
                    log(f"{label} FALHOU {e!r}"[:400], flush=True)
                    continue
                log(f"{label} " + ("já existia" if secs is None else f"ok {secs:.0f}s {rss:.2f}GB") + (f" | {committer.commit()}" if committer else ""), flush=True)
                if rss > MAX_RSS_GB:
                    stop = f"uma unidade usou {rss:.1f} GB (limite {MAX_RSS_GB:g})"
            if not stop and time.time() - t0 > max_hours * 3600:
                stop = f"passaram {max_hours:g} h"
            if stop and todo:
                log(f"PARAGEM: {stop}; {len(todo)} unidades por lançar", flush=True)
                todo = []
    log(f"fim: {len(failed)} falhas" + (f"; paragem: {stop}" if stop else ""), flush=True)
    return failed, stop


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("run", "cost", "report"))
    ap.add_argument("--study", nargs="*", choices=STUDIES, default=list(STUDIES))
    ap.add_argument("--out", default="results/v4_42")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--branch", default=None, help="ramo results/* onde cada unidade concluída fica num commit")
    ap.add_argument("--trailer", default="", help="linhas finais das mensagens de commit")
    ap.add_argument("--heavy-first", action="store_true", help="ocupa desde o início uma vaga com as unidades pesadas")
    ap.add_argument("--max-hours", type=float, default=MAX_HOURS, help="deixa de lançar unidades ao fim deste tempo; as já lançadas acabam")
    a = ap.parse_args(argv)
    if a.stage == "report":
        from validation.benchmark.report_v4_42 import report
        print(report(Path(a.out)))
        return
    todo = list(COST_TASKS) if a.stage == "cost" else [t for s in STUDIES if s in a.study for t in tasks(s)]
    committer = Committer(Path(a.out), a.branch, a.trailer.replace("\\n", "\n")) if a.branch and a.stage == "run" else None
    failed, stop = run_queue(todo, a.out, a.jobs, a.stage == "cost", committer, a.heavy_first, max_hours=a.max_hours)
    raise SystemExit(1 if failed or stop else 0)


if __name__ == "__main__":
    main()
