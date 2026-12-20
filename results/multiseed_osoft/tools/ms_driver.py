"""Retoma da campanha multi-seed com política de recursos global: 4 processos, no máximo 1 unidade de memória alta; um processo novo por unidade (digits) em simultâneo.
Só muda a ordem/concorrência de execução; cada unidade é exatamente eval_multiseed_osoft.run_unit (resultados não dependem da ordem)."""
import sys, time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
sys.path.insert(0, "/home/user/ms_results")
from validation.benchmark import eval_multiseed_osoft as M
OUT, JOBS, HEAVY_MAX = "results/multiseed_osoft", 4, 1
from validation.benchmark.raw_store import unit_complete
from pathlib import Path
def main():
    todo = [(k, w, s, OUT) for k, w, s in M.tasks() if not unit_complete(Path(OUT), M.unit_name(k, w), s)]
    heavy = lambda t: t[0] == "real" and t[1] == "digits"
    print(f"retoma: {len(todo)} unidades por fazer (jobs={JOBS}, digits simultâneos ≤ {HEAVY_MAX})", flush=True)
    with ProcessPoolExecutor(max_workers=JOBS, max_tasks_per_child=1) as ex:
        running = {}
        while todo or running:
            while len(running) < JOBS:
                nh = sum(heavy(t) for t in running.values())
                pick = next((t for t in todo if not heavy(t) or nh < HEAVY_MAX), None)
                if pick is None:
                    break
                todo.remove(pick)
                running[ex.submit(M.run_unit, pick)] = pick
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in done:
                running.pop(f)
                name, seed, secs, status = f.result()
                print(f"{time.strftime('%H:%M:%S')} {name} seed{seed} {status} {'' if secs is None else round(secs)}", flush=True)


if __name__ == "__main__":
    main()
