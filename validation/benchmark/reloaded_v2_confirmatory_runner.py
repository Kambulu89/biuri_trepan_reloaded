"""Manifest v2, Fase 3f — executor de UMA unidade (dataset × semente × variante de ontologia × braço de professor × polaridade) sobre a pipeline real da GUI.

Prepara o ARFF (linhas baralhadas pela semente; a GUI faz depois a sua partição estratificada 70/30, ``random_state=42``) e o OWL da variante
(``correct`` = v2; ``permuted``/``random`` = ficheiros pré-gerados; ``conventional`` = gerado só com X do desenvolvimento dessa partição), corre o driver
(``reloaded_v2_phase3a_driver.py``) como subprocesso e grava o JSON da unidade. Retomável: unidades já concluídas não se repetem.
Uso: python reloaded_v2_confirmatory_runner.py DATASET SEED VARIANTE TEACHER(MLP|H|E) POLARITY(0|1) OUT_DIR
"""
import json, os, subprocess, sys, time, warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, HERE]
warnings.filterwarnings("ignore")
import numpy as np
import ontology_controls as C

VARIANTS = ("correct", "permuted", "random", "conventional")


# Formato reduzido pré-registado (emenda v2.1): m de sementes de consulta por dataset (orquestração; parâmetro global do estágio Λ, não altera o algoritmo)
REDUCED_M = {"digits": 1}


def load_dataset(ds, seed=None):
    if ds == "synthetic_latent":                      # dados NOVOS por semente (bloco sintético)
        import validation.benchmark.datasets_synthetic_latent as syn
        X, y, names, target, classes = syn.generate(int(seed))
        return np.asarray(X, dtype=float), np.asarray(y), list(names), target, classes
    import validation.benchmark.datasets as dsm
    for mod in ("datasets_categorical", "datasets_adult"):
        __import__(f"validation.benchmark.{mod}")
    X, y, names, target, classes = dsm.REGISTRY[ds].loader()
    return np.asarray(X, dtype=float), np.asarray(y), list(names), str(target), [str(c) for c in classes]


def write_arff(path, X, y, names, target, classes, relation):
    q = lambda s: "'" + s.replace("'", "\\'") + "'" if any(ch in s for ch in " ,{}%'") else s
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"% biuri: target = {target}\n@relation {relation}\n\n")
        for n in names:
            f.write(f"@attribute {q(n)} numeric\n")
        f.write(f"@attribute {q(target)} {{{','.join(q(c) for c in classes)}}}\n\n@data\n")
        for row, lab in zip(X, y):
            f.write(",".join(repr(float(v)) if v != int(v) else str(int(v)) for v in row) + f",{q(classes[int(lab)])}\n")


def prepare(ds, seed, variant, workdir):
    os.makedirs(workdir, exist_ok=True)
    X, y, names, target, classes = load_dataset(ds, seed)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    arff = os.path.join(workdir, f"{ds}_{seed}.arff")
    write_arff(arff, X, y, names, target, classes, f"{ds}_{seed}")
    src = os.path.join(C.V2, f"{ds}.owl")
    C.assert_not_contaminated(src)
    if variant == "correct":
        owl = src
    elif variant in ("permuted", "random"):
        owl = os.path.join(HERE, "ontologies", "controls", f"{ds}_{variant}.owl")
    elif variant == "conventional":
        from sklearn.model_selection import train_test_split
        idx = np.arange(len(y))
        try:
            tr, _, _, _ = train_test_split(idx, y, test_size=0.3, random_state=42, stratify=y)       # a mesma partição que a GUI fará
        except ValueError:
            tr, _, _, _ = train_test_split(idx, y, test_size=0.3, random_state=42)
        owl = os.path.join(workdir, f"{ds}_{seed}_conventional.owl")
        open(owl, "w", encoding="utf-8").write(C.conventional_ontology(open(src, encoding="utf-8").read(), X[tr], names))      # SÓ X do desenvolvimento
    else:
        raise ValueError(variant)
    return arff, owl, {"n_rows": int(len(y)), "n_features": len(names), "dev_rows_expected": int(round(0.7 * len(y)))}


def run_unit(ds, seed, variant, teacher, polarity, out_dir, python=sys.executable):
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{ds}_{seed}_{variant}_{teacher}_p{polarity}"
    out = os.path.join(out_dir, f"unit_{tag}.json")
    if os.path.exists(out):
        return out, "cached"
    work = os.path.join(out_dir, "work", tag)
    arff, owl, meta = prepare(ds, seed, variant, work)
    env = dict(os.environ, BIURI_V2_TEACHER=teacher, BIURI_V2_POLARITY=str(polarity), BIURI_DATASET_CONFIG_DIR=os.path.join(work, "cfg"),
               PYTHONUTF8="1", LC_ALL="C.UTF-8", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               BIURI_V2_LEAN="1", **({"BIURI_V2_M_SEEDS": str(REDUCED_M[ds])} if ds in REDUCED_M else {}), BIURI_V2_SHARE_DIR=os.path.join(out_dir, "share", f"{ds}_{seed}"))
    t0 = time.time()
    res_json = os.path.join(work, "res.json")
    proc = subprocess.run([python, "-u", os.path.join(HERE, "reloaded_v2_phase3a_driver.py"), arff, owl, res_json], env=env, capture_output=True, text=True)
    open(os.path.join(work, "log.txt"), "w", encoding="utf-8").write(proc.stdout[-20000:] + "\n---STDERR---\n" + proc.stderr[-5000:])
    if not os.path.exists(res_json):
        raise RuntimeError(f"unidade {tag} falhou (ver {work}/log.txt)")
    r = json.load(open(res_json))
    json.dump({"tag": tag, "dataset": ds, "seed": int(seed), "variant": variant, "teacher": teacher, "polarity": int(polarity), "meta": meta, "owl": os.path.basename(owl),
               "wall_seconds": round(time.time() - t0, 1), "unit": r["selector"], "extractor_lambda_stage": r.get("extractor_lambda_stage"), "gui_models_test": r["models"]},
              open(out, "w"), ensure_ascii=False, indent=1, default=str)
    return out, "done"


if __name__ == "__main__":
    ds, seed, variant, teacher, pol, out_dir = sys.argv[1:7]
    print(run_unit(ds, int(seed), variant, teacher, int(pol), out_dir))
