"""Tabela da Fase 3b (estágio Λ cross-fit + cache) a partir dos JSON brutos ``unit_seed*.json`` (só reconstrói; não corre nada)."""
import json, sys, statistics as st
D = sys.argv[1] if len(sys.argv) > 1 else "."
f = lambda x: f"{100 * x:.1f}"
L = ["| semente | estado | escolhido | K (motivo) | linhas físicas Λ | lógicas Λ | acertos cache | alvo 28·q_O | Λ/alvo | R total (Λ+final) | O_T,tuned total (variantes) | R≥O_T acc,fid (diff pp) | R≥O_T,tuned acc,fid (diff pp) |", "|" + "---|" * 13]
agg = {"acc_vs_O": [], "fid_vs_O": [], "acc_vs_T": [], "fid_vs_T": []}
for s in (42, 7, 123, 2024, 11):
    try:
        u = json.load(open(f"{D}/unit_seed{s}.json"))["unit"]
    except Exception:
        L.append(f"| {s} | sem resultado |"); continue
    if "error" in u:
        L.append(f"| {s} | ERRO {u['error'][:70]} |"); continue
    a, r, c, t = u["lambda_stage"], u["rows"], u["level1_R_vs_O_T"], u["level1_R_vs_O_T_tuned"]
    d = lambda k, cc: f"{100 * cc['conditions'][k]['diff']:+.1f}{'*' if cc['conditions'][k]['strict'] else ''}"
    L.append(f"| {s} | {u['selection']['status']} | {u['selection']['chosen']} | {a['k_used']} ({a['k_reason']}) | {a['physical_rows']:,} | {a['logical_rows']:,} | {100 * a['cache_hit_rate']:.0f} % | {a['target_28_qO']:,} | {a['physical_over_target']:.2f} | {r['R_total']:,} | {r['O_T_tuned_total']:,} ({r['O_T_tuned_variants']}; excesso {r['O_T_tuned_overshoot']}) | {d('accuracy_vs_original', c)}, {d('fidelity_vs_original', c)} | {d('accuracy_vs_original', t)}, {d('fidelity_vs_original', t)} |")
    agg["acc_vs_O"].append(c["conditions"]["accuracy_vs_original"]["diff"]); agg["fid_vs_O"].append(c["conditions"]["fidelity_vs_original"]["diff"])
    agg["acc_vs_T"].append(t["conditions"]["accuracy_vs_original"]["diff"]); agg["fid_vs_T"].append(t["conditions"]["fidelity_vs_original"]["diff"])
L.append("")
for k, v in agg.items():
    if v:
        L.append(f"{k}: média {100 * st.mean(v):+.2f} pp; min {100 * min(v):+.1f}; max {100 * max(v):+.1f}; n={len(v)}")
print("\n".join(L))
