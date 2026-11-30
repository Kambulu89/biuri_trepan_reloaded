"""Manifest v2, Fase 3f — fila PRÉ-REGISTADA de unidades por vaga (ordem fixa; retomável; sem paragem condicionada a resultados).

Vaga 1: sementes 4001–4010 × {synthetic_latent, breast_cancer, german_credit}. Por (dataset, semente), 10 execuções da pipeline:
  Nível 1 (professor MLP congelado): ontologia correta, permutada, aleatória, convencional (+ braço exploratório correta com polaridade ligada);
  Nível 2: T_H com ontologia correta/permutada/aleatória/convencional e T_E (ensemble sem ontologia).
Vaga 2 (depois da análise da Vaga 1): digits, adult, iris, wine nas sementes 4001–4010 e as sementes 4011–4030.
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
WAVES = {1: {"datasets": ["synthetic_latent", "breast_cancer", "german_credit"], "seeds": list(range(4001, 4011))},
         2: {"datasets": ["digits", "adult", "iris", "wine"], "seeds": list(range(4001, 4011))},
         3: {"datasets": ["synthetic_latent", "breast_cancer", "german_credit", "digits", "adult", "iris", "wine"], "seeds": list(range(4011, 4031))}}


LEVEL2_REAL = {"breast_cancer", "digits", "german_credit", "adult"}          # reais pré-registados para o Nível 2 (decisão B); iris/wine só Nível 1


def allowed(ds, seed, teacher, polarity):
    """Subconjunto pré-registado: Nível 2 nos 4 reais indicados (todas as sementes) e no sintético só em 4001–4010; polaridade (exploratória) só em 4001–4010."""
    if polarity and seed > 4010:
        return False
    if teacher in ("H", "E"):
        return ds in LEVEL2_REAL or (ds == "synthetic_latent" and seed <= 4010)
    if polarity:
        return ds in LEVEL2_REAL or ds == "synthetic_latent"
    return True


def units(wave):
    w = WAVES[wave]
    return [(ds, seed, v, t, p) for seed in w["seeds"] for ds in w["datasets"] for (v, t, p) in ARMS if allowed(ds, seed, t, p)]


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
