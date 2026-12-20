"""Diagnóstico EXPLORATÓRIO arquivado (2026-12-19/20, observed_only): O_soft vs O_soft+LL vs TO vs C4.5 com o Oracle O2. Motivou PREREGISTO_MULTISEED_OSOFT.md."""
import json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))  # raiz do repositório
ARMS = ("mlp_original", "c45", "trepan_original", "o_soft", "o_soft_ll", "as_trepan")
COLS = ("accuracy_real_labels", "balanced_accuracy_real_labels", "fidelity_to_oracle", "node_count", "ll_node_count", "ll_linear_leaves",
        "ll_nodes_pruned", "ll_imbalance_ratio_oracle_train", "ll_linear_disabled_by_imbalance", "v34_decision", "v34_z", "v34_gate_lcb")

def frame_rows(out):
    import numpy as np
    res = {}
    for _, r in out.frame.iterrows():
        d = {}
        for c in COLS:
            v = r.get(c) if c in r.index else None
            if hasattr(v, "item"): v = v.item()
            if isinstance(v, float) and not np.isfinite(v): v = None
            d[c] = v
        res[str(r["arm"])] = d
    return res

def synth(args):
    n, r, k = args
    warnings.filterwarnings("ignore")
    from validation.benchmark import eval_oracles_o1o2 as E
    import core.as_trepan as AT
    from core.benchmark.semantic import GroupSemanticProvider
    X, y = E.make_unit(n, r, k, E.SECONDARY_SEED)
    names = [f"x{i:02d}" for i in range(E.N_FEATURES)]
    prov = GroupSemanticProvider({f"G{g}": names[5 * g:5 * g + 5] for g in range(E.N_FEATURES // 5)})
    ds, _ = AT.dataset_from_arrays(X, y, names, f"o1o2_{E.config_id(n, r, k)}")
    t0 = time.perf_counter()
    out = AT.run_as_trepan(ds, prov, seed=E.SECONDARY_SEED, oracle="optimized_acc", arms=ARMS)
    return {"unit": E.config_id(n, r, k), "arms": frame_rows(out), "s": time.perf_counter() - t0}

def real(args):
    did, seed = args
    warnings.filterwarnings("ignore")
    from validation.benchmark import run as R  # ambiente numérico
    from validation.benchmark import datasets as D
    import core.as_trepan as AT
    spec = D.REGISTRY[did]
    ds, _, _ = spec.load()
    t0 = time.perf_counter()
    out = AT.run_as_trepan(ds, str(spec.ontology_path), seed=seed, oracle="optimized_acc", arms=ARMS)
    return {"unit": f"{did}_s{seed}", "arms": frame_rows(out), "skipped": str(out.result.skipped), "s": time.perf_counter() - t0}

if __name__ == "__main__":
    which, outp = sys.argv[1], sys.argv[2]
    if which == "synth":
        tasks = [(400,1,2),(400,4,2),(400,9,2),(400,9,3),(1200,1,3),(1200,4,2),(1200,4,3),(1200,9,2),(1200,9,3)]; fn = synth
    else:
        tasks = [tuple([t.split(":")[0], int(t.split(":")[1])]) for t in sys.argv[4].split(",")]; fn = real
    with open(outp, "a") as fh, ProcessPoolExecutor(max_workers=int(sys.argv[3])) as ex:
        for row in ex.map(fn, tasks):
            fh.write(json.dumps(row) + "\n"); fh.flush(); print(time.strftime("%H:%M:%S"), row["unit"], round(row["s"]), flush=True)
