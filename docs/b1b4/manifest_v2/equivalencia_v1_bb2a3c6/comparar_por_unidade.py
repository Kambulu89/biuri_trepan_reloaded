"""Comparação EXATA por (dataset, master_seed, braço) entre duas execuções do benchmark (BASE_DIR/out_eq_base vs BASE_DIR/out_main_wt). Complementa equivalence_report.py,
que agrupa só por dataset e braço e, com duas sementes do mesmo dataset, compara apenas uma."""
import sys
from pathlib import Path
from validation.benchmark.raw_store import load_raw
from validation.benchmark import equivalence as eq
from validation.benchmark.equivalence_report import METRICS, SEMANTIC_AUDIT
from validation.benchmark.invariants import GATE_FIELDS

E = Path(sys.argv[1])
_, ra, sa = load_raw(E / "out_eq_base"); _, rb, sb = load_raw(E / "out_main_wt")
key = lambda r: (r["dataset"], r["master_seed"], r["arm"])
A = {key(r): r for r in ra}; B = {key(r): r for r in rb}
print(f"registos v1={len(A)} main={len(B)}; chaves iguais: {set(A) == set(B)}")
fails = []
for k in sorted(A):
    a, b = A[k], B[k]
    checks = {"split_hash": (a["split_hash"], b["split_hash"]), "preprocessing_id": (a["preprocessing_id"], b["preprocessing_id"]),
              "oracle_id": ((a["oracle_id"], a["fidelity_oracle_id"]), (b["oracle_id"], b["fidelity_oracle_id"]))}
    for f in ("test_row_index", "y_true", "oracle_predictions", "surrogate_predictions"):
        checks[f"predictions.{f}"] = (a["predictions"][f], b["predictions"][f])
    for label, col in METRICS.items():
        checks[label] = (a["row"].get(col), b["row"].get(col))
    for c in ("features_used_names", "root_feature", "split_signatures", "rule_count", "ontology_effectively_used", "ontology_category"):
        checks[c] = (a["row"].get(c), b["row"].get(c))
    for f in tuple(GATE_FIELDS) + tuple(SEMANTIC_AUDIT):
        checks[f] = (a["row"].get(f), b["row"].get(f))
    bad = [n for n, (x, y) in checks.items() if not eq._equal(x, y, 0.0)]
    print(f"{k[0]:14s} seed {k[1]:>3}  {k[2]:24s} campos {len(checks):2d}  {'IGUAL' if not bad else 'DIFERE: ' + ', '.join(bad)}")
    fails += [(k, n) for n in bad]
S = lambda L: {(s["dataset"], s["master_seed"]): s["semantic_report"][0]["structural_protocol"] for s in L}
PA, PB = S(sa), S(sb)
for k in sorted(PA):
    same = eq._equal(PA[k].get("selected"), PB[k].get("selected"), 0.0)
    print(f"tuning {k}: configuração selecionada igual = {same}")
    if not same:
        fails.append((k, "tuning.selected"))
print(f"\nRESULTADO: {'IGUAL em todas as unidades e braços' if not fails else str(len(fails)) + ' diferenças'}")
