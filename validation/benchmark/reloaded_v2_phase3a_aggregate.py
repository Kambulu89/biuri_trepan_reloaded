import json,sys
D=sys.argv[1] if len(sys.argv)>1 else '.'
seeds=(42,7,123,2024,11); L=[]
L.append("| semente | estado | escolhido | linhas R (seletor+final) | linhas O_T,tuned (variantes) | ratio final R/O | Acc O_T / O_T,tuned / R / C4.5 / Orig.hist | Fid(prof.) O_T / O_T,tuned / R / C4.5 | R≥O_T acc,fid (diff) | R≥O_T,tuned acc,fid (diff) | R≥C4.5 acc,fid (diff) |")
L.append("|"+"---|"*11)
agg={"accR_minus_OT":[], "fidR_minus_OT":[], "accR_minus_tuned":[], "fidR_minus_tuned":[]}
for s in seeds:
    try: r=json.load(open(f"{D}/unit_seed{s}.json")); r["selector"]=r["unit"]
    except Exception as e: L.append(f"| {s} | sem resultado |"); continue
    u=r["selector"]
    if "error" in u: L.append(f"| {s} | ERRO {u['error'][:80]} |"); continue
    c=u["level1_R_vs_O_T"]; m=c["models"]; t=u["O_T_tuned_vs_O_T"]["models"]; rt=u["level1_R_vs_O_T_tuned"]
    rw=u["rows"]; h=u.get("historical_original",{})
    f=lambda x:f"{100*x:.1f}"
    d=lambda k,cc:f"{100*cc[k]['diff']:+.1f}{'*' if cc[k]['strict'] else ''}" if cc.get(k) else "-"
    L.append(f"| {s} | {u['selection']['status']}{' (espelhado)' if u['mirrored'] else ''} | {u['selection']['chosen']} | {rw['R_total']:,} ({rw['selector']:,}+{rw['final_R']:,}) | {rw['O_T_tuned_total']:,} ({rw['O_T_tuned_variants']}; excesso {rw['O_T_tuned_overshoot']}) | {rw['ratio_final_R_over_final_O']:.2f} | {f(m['original']['accuracy'])} / {f(t['reloaded']['accuracy'])} / {f(m['reloaded']['accuracy'])} / {f(m['c45']['accuracy'])} / {f(h.get('accuracy',float('nan')))} | {f(m['original']['fidelity'])} / {f(t['reloaded']['fidelity'])} / {f(m['reloaded']['fidelity'])} / {f(m['c45']['fidelity'])} | {d('accuracy_vs_original',c['conditions'])}, {d('fidelity_vs_original',c['conditions'])} | {d('accuracy_vs_original',rt['conditions'])}, {d('fidelity_vs_original',rt['conditions'])} | {d('accuracy_vs_c45',c['conditions'])}, {d('fidelity_vs_c45',c['conditions'])} |")
    agg["accR_minus_OT"].append(c['conditions']['accuracy_vs_original']['diff']); agg["fidR_minus_OT"].append(c['conditions']['fidelity_vs_original']['diff'])
    agg["accR_minus_tuned"].append(rt['conditions']['accuracy_vs_original']['diff']); agg["fidR_minus_tuned"].append(rt['conditions']['fidelity_vs_original']['diff'])
import statistics as st
L.append("")
for k,v in agg.items():
    if v: L.append(f"{k}: média {100*st.mean(v):+.2f} pp; min {100*min(v):+.1f}; max {100*max(v):+.1f}; n={len(v)}")
print("\n".join(L))
