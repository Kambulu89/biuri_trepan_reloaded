"""Contrafactual só de leitura: mesma árvore O_soft (wine s42, Oracle factory_balanced) + SparseLeafMDL com variantes de regra."""
import sys, warnings, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raiz do repositório
warnings.filterwarnings("ignore")
import numpy as np
from validation.benchmark import run as R
from validation.benchmark import datasets as D
import core.as_trepan as AT
from core.sparse_leaf_mdl import SparseLeafMDL
from core.benchmark.splits import make_splits
spec = D.REGISTRY["wine"]; ds, _, _ = spec.load()
out = AT.run_as_trepan(ds, str(spec.ontology_path), seed=42, oracle="factory_balanced",
                       arms=("mlp_original", "c45", "trepan_original", "o_soft", "o_soft_ll", "as_trepan"))
cols = ["arm", "accuracy_real_labels", "fidelity_to_oracle", "node_count", "ll_linear_leaves", "ll_linear_blocked_by_support", "v34_decision", "v34_z", "v34_gate_lcb"]
print(out.frame[[c for c in cols if c in out.frame.columns]].to_string())
tree = out.models["o_soft_ll"]
sl0 = tree.sparse_leaf_
oracle = sl0.cached_oracle_.oracle if hasattr(sl0.cached_oracle_, "oracle") else None
if oracle is None:
    oracle = [v for k, v in vars(sl0.cached_oracle_).items() if hasattr(v, "predict_proba") and k != "self"][0]
sp = make_splits(ds.y, scheme="holdout", seeds=(42,), test_size=AT.EVALUATION_TEST_SIZE)[0]
Xte, yte = ds.X[sp.test_idx], ds.y[sp.test_idx]
o = np.asarray(oracle.predict(Xte))
base = np.asarray(type(tree).__mro__[1].predict(tree, Xte))
print("árvore base O_soft (sem LL): acc %.1f fid %.1f" % (100*np.mean(base == yte), 100*np.mean(base == o)))
variants = {"v3.4.3 (LL_KW atual)": dict(AT.LL_KW),
            "sem regra de suporte (floor=None)": dict(AT.LL_KW, min_real_rows_floor=None, min_real_rows_per_class=None),
            "v3.4 original (sem suporte, poda p/ constante, sem E5)": dict(min_real_rows_floor=None, min_real_rows_per_class=None, prune_to_constant=True, disable_linear_if_imbalance=None)}
for name, kw in variants.items():
    sl = SparseLeafMDL(**kw).fit(tree, oracle)
    p = np.asarray(sl.predict(Xte)); a = sl.audit_
    print(f"{name}: acc {100*np.mean(p == yte):.1f} fid {100*np.mean(p == o):.1f} | folhas lineares {a['ll_linear_leaves']} bloqueadas por suporte {a['linear_blocked_by_support']} podados {a['nodes_pruned']} nós {a['ll_node_count']} min_real {a['min_real_rows']}")
