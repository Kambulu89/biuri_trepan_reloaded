"""Retoma da campanha 4.1-b com política de recursos global: 4 processos, no máximo 1 unidade de memória alta; um processo novo por unidade (digits) em simultâneo.
Só muda a ordem/concorrência de execução; cada unidade é exatamente eval_v4_41b.run_unit (resultados não dependem da ordem)."""
import sys, time, subprocess
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
sys.path.insert(0, "/home/user/v41b_results")
from validation.benchmark import eval_v4_41b as M
OUT, JOBS, HEAVY_MAX = "results/v4_41b", 4, 1
from validation.benchmark.raw_store import unit_complete
from pathlib import Path
def main():
    todo = [(k, w, s, OUT) for k, w, s in M.tasks() if not unit_complete(Path(OUT), M.unit_name(k, w), s)]
    heavy = lambda t: t[0] == "real" and t[1] == "digits"
    print(f"retoma: {len(todo)} unidades por fazer (jobs={JOBS}, digits simultâneos ≤ {HEAVY_MAX})", flush=True)
    with ProcessPoolExecutor(max_workers=JOBS, max_tasks_per_child=1) as ex:
        running = {}
        while todo or running:
            ext = subprocess.run(['pgrep','-f','eval_v4_41b run --out /tmp'], capture_output=True).returncode == 0   # digits de teste ainda a correr
            while len(running) < JOBS - (1 if ext else 0):
                nh = sum(heavy(t) for t in running.values()) + (1 if ext else 0)
                pick = next((t for t in todo if not heavy(t) or nh < HEAVY_MAX), None)
                if pick is None:
                    break
                todo.remove(pick)
                running[ex.submit(M.run_unit, pick)] = pick
            if not running:
                time.sleep(60); continue
            done, _ = wait(running, timeout=120, return_when=FIRST_COMPLETED)
            for f in done:
                running.pop(f)
                name, seed, secs, status = f.result()
                print(f"{time.strftime('%H:%M:%S')} {name} seed{seed} {status} {'' if secs is None else round(secs)}", flush=True)


if __name__ == "__main__":
    main()
