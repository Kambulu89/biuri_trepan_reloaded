"""Retoma portátil (Windows/Linux) da campanha DEV 4.1-b: corre só as unidades em falta e faz commit + push de cada uma.

Correr a partir da raiz de um clone do ramo de resultados (ver docs/v4_nextgen/RETOMA_4_1B_WINDOWS.md):

    python CAMINHO/resume_v4_41b.py --check        # não escreve nada no repositório: integridade + repetição de iris:42 e comparação exata
    python CAMINHO/resume_v4_41b.py --status       # o que está feito e o que falta (consulta o remoto)
    python CAMINHO/resume_v4_41b.py --run          # corre o que falta

Cada unidade é exatamente ``eval_v4_41b.run_unit``; aqui só se decide a ordem e a concorrência. Recusa arrancar se o ramo remoto tiver
recebido uma unidade há menos de ``--quiet-minutes`` (outra máquina ainda está a correr a mesma campanha).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

ROOT = Path.cwd()                                   # clone dos resultados (não a pasta deste ficheiro)
sys.path.insert(0, str(ROOT))
OUT = "results/v4_41b"
BRANCH = "results/v4-41b"
HEAVY = "digits"
CHECK_UNIT = ("iris", 42)
SCIENCE = ("accuracy_real_labels", "balanced_accuracy_real_labels", "macro_f1_real_labels", "fidelity_to_oracle", "node_count", "oracle_id")


def git(*a, check=True):
    r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(a)}: {r.stderr.strip()[:400]}")
    return r.stdout.strip() if r.returncode == 0 else ""


def unit_task(t):
    sys.path.insert(0, str(ROOT))
    from validation.benchmark import eval_v4_41b as M
    return M.run_unit(t)


def all_units():
    from validation.benchmark import eval_v4_41b as M
    return [((k, w, s), M.unit_name(k, w), s) for k, w, s in M.tasks()]


def remote_done():
    git("fetch", "-q", "origin", BRANCH)
    files = git("ls-tree", "-r", "--name-only", f"origin/{BRANCH}", "--", f"{OUT}/raw").splitlines()
    return {(p.split("/")[-3], int(p.split("/")[-2][4:])) for p in files if p.endswith("/UNIT_SHA256.json")}


def local_done():
    return {(p.parts[-3], int(p.parts[-2][4:])) for p in (ROOT / OUT / "raw").glob("*/seed*/UNIT_SHA256.json")}


def environment_problems():
    probs = []
    if git("rev-parse", "--abbrev-ref", "HEAD") != BRANCH:
        probs.append(f"o clone tem de estar no ramo {BRANCH}")
    if git("config", "--get", "core.autocrlf", check=False).lower() not in ("", "false"):
        probs.append("core.autocrlf tem de ser false (senão os SHA-256 dos brutos deixam de bater certo)")
    if git("diff", "HEAD", "--name-only"):
        probs.append("há ficheiros versionados alterados")
    import numpy, scipy, pandas, sklearn
    want = {"numpy": "1.26.4", "scipy": "1.15.2", "pandas": "2.2.3", "sklearn": "1.6.1"}
    have = {"numpy": numpy.__version__, "scipy": scipy.__version__, "pandas": pandas.__version__, "sklearn": sklearn.__version__}
    probs += [f"{k} {have[k]} ≠ {v}" for k, v in want.items() if have[k] != v]
    return probs


def integrity():
    from validation.benchmark.raw_store import verify_raw_integrity
    return verify_raw_integrity(ROOT / OUT)


def check():
    """Repete uma unidade já concluída numa pasta temporária e compara previsões e métricas com as gravadas."""
    probs = environment_problems()
    v = integrity()
    print(f"integridade dos brutos existentes: {'OK' if v['ok'] else v['problems'][:3]} ({v['files']} ficheiros)")
    for p in probs:
        print("PROBLEMA:", p)
    if probs or not v["ok"]:
        return False
    name, seed = CHECK_UNIT
    task = next(t for t, n, s in all_units() if (n, s) == CHECK_UNIT)
    diffs = []
    with tempfile.TemporaryDirectory() as tmp:
        with ProcessPoolExecutor(max_workers=1) as ex:
            ex.submit(unit_task, (*task, tmp)).result()
        ref_dir, new_dir = ROOT / OUT / "raw" / name / f"seed{seed}", Path(tmp) / "raw" / name / f"seed{seed}"
        for ref in sorted(ref_dir.glob("*.json")):
            if ref.name in ("UNIT_SHA256.json", "split.json"):
                continue
            a, b = (json.loads((d / ref.name).read_text(encoding="utf-8")) for d in (ref_dir, new_dir))
            bad = [f for f in SCIENCE if a["row"].get(f) != b["row"].get(f)]
            bad += ["previsões"] if a["predictions"] != b["predictions"] else []
            bad += ["manifest_sha256"] if a["manifest_sha256"] != b["manifest_sha256"] else []
            diffs += [f"{ref.stem}: {bad}"] if bad else []
            for f in (new_dir / ref.name,):
                f.chmod(0o644)                      # os brutos são só de leitura; no Windows isso impediria apagar a pasta temporária
        for f in new_dir.glob("*.json"):
            f.chmod(0o644)
    print(f"repetição de {name}:{seed}: " + ("IDÊNTICA à gravada" if not diffs else "DIFERENTE → " + "; ".join(diffs)))
    return not diffs


def publish(name, seed):
    d = f"{OUT}/raw/{name}/seed{seed}"
    git("add", "--", d)
    if git("diff", "--cached", "--name-only", "--", d):
        git("commit", "-q", "-m", f"4.1-b DEV: unidade {name}/seed{seed} (concluída)", "--", d)
    for i in range(5):
        git("fetch", "-q", "origin", BRANCH, check=False)
        git("rebase", "-q", f"origin/{BRANCH}")
        if subprocess.run(["git", "push", "-q", "origin", f"HEAD:{BRANCH}"], cwd=ROOT).returncode == 0:
            return True
        time.sleep(2 ** (i + 1))
    print(f"AVISO: {name}/seed{seed} está em commit local mas o push falhou; volta a tentar na próxima unidade", flush=True)
    return False


def status():
    units, done = all_units(), remote_done() | local_done()
    todo = [(t, n, s) for t, n, s in units if (n, s) not in done]
    age = (time.time() - int(git("log", "-1", "--format=%ct", f"origin/{BRANCH}"))) / 60
    print(f"feitas {len(units) - len(todo)}/{len(units)}; em falta {len(todo)} ({sum(n == HEAVY for _, n, _ in todo)} {HEAVY}); "
          f"último commit no remoto há {age:.0f} min")
    return todo, age


def run(jobs, quiet, force):
    probs = environment_problems()
    if probs:
        sys.exit("\n".join(["Não arranca:"] + probs))
    todo, age = status()
    if age < quiet and not force:
        sys.exit(f"Não arranca: o ramo recebeu um commit há {age:.0f} min (< {quiet}). Outra máquina parece estar a correr esta campanha. "
                 "Espera, ou usa --force se tens a certeza de que parou.")
    git("merge", "-q", "--ff-only", f"origin/{BRANCH}", check=False)
    todo.sort(key=lambda u: u[1] != HEAVY)          # digits primeiro: é ela que fixa a duração total
    failed = []
    with ProcessPoolExecutor(max_workers=jobs, max_tasks_per_child=1) as ex:
        running = {}
        while todo or running:
            while len(running) < jobs:
                busy = any(n == HEAVY for _, n, _ in running.values())
                pick = next((u for u in todo if u[1] != HEAVY or not busy), None)
                if pick is None:
                    break
                todo.remove(pick)
                if pick[1:] in remote_done():
                    print(f"{pick[1]}/seed{pick[2]} já está no remoto; saltada", flush=True)
                    continue
                running[ex.submit(unit_task, (*pick[0], OUT))] = pick
                print(f"{time.strftime('%H:%M:%S')} início {pick[1]}/seed{pick[2]}", flush=True)
            if not running:
                continue
            for f in wait(running, return_when=FIRST_COMPLETED)[0]:
                _, name, seed = running.pop(f)
                try:
                    secs = f.result()[2]
                except Exception as e:              # a falha fica visível e as restantes continuam
                    failed.append(f"{name}/seed{seed}: {e!r}"[:300])
                    print("FALHOU", failed[-1], flush=True)
                    continue
                ok = publish(name, seed)
                print(f"{time.strftime('%H:%M:%S')} {name}/seed{seed} ok {round(secs or 0)}s {'push ok' if ok else 'push PENDENTE'}", flush=True)
    status()
    v = integrity()
    print("integridade final:", "OK" if v["ok"] else v["problems"][:5])
    if failed:
        sys.exit("unidades falhadas:\n" + "\n".join(failed))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("check", "status", "run"):
        g.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quiet-minutes", type=int, default=180)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("PYTHONUTF8", "1")
    from validation.benchmark import run as _env     # noqa: F401  fixa o ambiente numérico (herdado pelos processos-filho) antes do numpy
    if a.check:
        sys.exit(0 if check() else 1)
    if a.status:
        status()
    else:
        run(a.jobs, a.quiet_minutes, a.force)
