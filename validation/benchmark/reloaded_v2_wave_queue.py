"""Manifest v2, Fase 3f (EMENDA v2.1) — fila PRÉ-REGISTADA de unidades por vaga (ordem fixa; retomável; sem paragem condicionada a resultados).

Matriz v2.1 (exequibilidade computacional): synthetic_latent nas sementes 4001–4010; 6 reais (breast_cancer, german_credit, digits, adult v2, iris, wine) nas sementes 4001–4005.
Por (dataset, semente): Nível 1 (professor MLP congelado) com ontologia correta/permutada/aleatória/convencional; Nível 2 (T_H com as 4 variantes + T_E) e polaridade exploratória
só em {breast_cancer, german_credit, digits, adult} (4001–4005) e synthetic_latent (4001–4005). Os braços de um mesmo (dataset, semente) partilham o estágio estrutural da GUI
(cego à ontologia) por cache exata; as 4 primeiras unidades lançadas pertencem a (dataset, semente) DIFERENTES para não haver esperas pela cache.
Vaga 1: 4001–4005 × {synthetic_latent, breast_cancer, german_credit}; Vaga 2: 4001–4005 × {digits, adult, iris, wine}; Vaga 3: synthetic_latent 4006–4010 (só Nível 1).
Uso: python reloaded_v2_wave_queue.py WAVE OUT_DIR N_WORKERS [--list]
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reloaded_v2_confirmatory_runner as R

ARMS = [("correct", "MLP", 0), ("permuted", "MLP", 0), ("random", "MLP", 0), ("conventional", "MLP", 0),
        ("correct", "H", 0), ("permuted", "H", 0), ("random", "H", 0), ("conventional", "H", 0), ("correct", "E", 0),
        ("correct", "MLP", 1)]                              # último: ablação exploratória da polaridade (nunca primária)
WAVES = {1: {"datasets": ["synthetic_latent", "breast_cancer", "german_credit"], "seeds": list(range(4001, 4006))},
         2: {"datasets": ["digits", "adult", "iris", "wine"], "seeds": list(range(4001, 4006))},   # digits: formato reduzido (ver DIGITS_*)
         3: {"datasets": ["synthetic_latent"], "seeds": list(range(4006, 4011))}}
LEVEL2_REAL = {"breast_cancer", "digits", "german_credit", "adult"}          # reais pré-registados para o Nível 2; iris/wine só Nível 1
SYN_LEVEL2_MAX_SEED = 4005
DIGITS_MAX_SEED = 4003     # formato reduzido do digits (estágio Λ > 90 min no piloto): sementes 4001–4003, m=1, só Nível 1 (4 variantes)


def allowed(ds, seed, teacher, polarity):
    """Subconjunto pré-registado: Nível 2 e polaridade (exploratória) nos 4 reais indicados e no sintético só em 4001–4005."""
    if ds == "digits":
        if seed > DIGITS_MAX_SEED or teacher in ("H", "E") or polarity:
            return False
    level2_or_pol = teacher in ("H", "E") or polarity
    if not level2_or_pol:
        return True
    return ds in LEVEL2_REAL or (ds == "synthetic_latent" and seed <= SYN_LEVEL2_MAX_SEED)


def units(wave, concurrent_groups=4):
    w = WAVES[wave]
    groups = [(seed, ds) for seed in w["seeds"] for ds in w["datasets"]]
    out = []
    for i in range(0, len(groups), concurrent_groups):                 # lotes de (dataset, semente) distintos; dentro do lote, por braço (o 1.º braço é o «primer» da cache)
        chunk = groups[i:i + concurrent_groups]
        for (v, t, p) in ARMS:
            out += [(ds, seed, v, t, p) for (seed, ds) in chunk if allowed(ds, seed, t, p)]
    return out


def run_one(args, out_dir):
    ds, seed, v, t, p = args
    t0 = time.time()
    try:
        path, status = R.run_unit(ds, seed, v, t, p, out_dir)
        return {"unit": args, "status": status, "seconds": round(time.time() - t0, 1)}
    except Exception as e:                                         # uma unidade falhada fica registada e a fila continua (nenhuma é descartada em silêncio)
        return {"unit": args, "status": "FAILED", "error": repr(e)[:300], "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    wave, out_dir = int(sys.argv[1]), sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 1
    lst = units(wave)
    if "--list" in sys.argv:
        print(len(lst), "unidades"); print(lst[:12]); sys.exit(0)
    os.makedirs(out_dir, exist_ok=True)
    log = os.path.join(out_dir, f"queue_wave{wave}.jsonl")
    with ThreadPoolExecutor(n) as pool:
        for r in pool.map(lambda a: run_one(a, out_dir), lst):
            open(log, "a", encoding="utf-8").write(json.dumps(r) + "\n")
