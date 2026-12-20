import numpy as np
from pathlib import Path
import validation.benchmark.eval_multiseed_osoft as M
from core.hierarchy_contract import evaluate_global
out=Path("results/multiseed_osoft"); units=M._load(out)
A,F="accuracy_real_labels","fidelity_to_oracle"
def block(n): return "real" if not n.startswith("ms_") else "r"+n.split("_r")[1].split("_")[0]+":1"
def seen(n,s): return (("synthetic",s) in M.SEEN) if n.startswith("ms_") else ((n,s) in M.SEEN)
rows=[]
for (n,s),a in sorted(units.items()):
    rows.append(dict(n=n,s=s,b=block(n),seen=seen(n,s),to_gt=a["trepan_original"][A]>a["c45"][A],
      dacc=100*(a["o_soft_ll"][A]-a["trepan_original"][A]),dfid=100*(a["o_soft_ll"][F]-a["trepan_original"][F]),
      ds05a=100*(a["o_soft05"][A]-a["trepan_original"][A]),arms=a))
print("## A4 por estrato: D_SLL por execução (Δacc/Δfid pp)")
for sub,f in (("todas",lambda r:True),("sem vistas",lambda r:not r["seen"])):
  print(f"### {sub}\n| estrato | TO>C4.5 n | Δacc | Δfid | TO≤C4.5 n | Δacc | Δfid | todas Δacc | Δfid |\n|---|---|---|---|---|---|---|---|---|")
  for b in ("r1:1","r4:1","r9:1","real"):
    R=[r for r in rows if r["b"]==b and f(r)]; c=[r for r in R if r["to_gt"]]; u=[r for r in R if not r["to_gt"]]
    m=lambda L,k: f"{np.mean([r[k] for r in L]):+.2f}" if L else "—"
    print(f"| {b} | {len(c)} | {m(c,'dacc')} | {m(c,'dfid')} | {len(u)} | {m(u,'dacc')} | {m(u,'dfid')} | {m(R,'dacc')} | {m(R,'dfid')} |")
by={}
for r in rows:
  if r["b"]=="r1:1": by.setdefault(r["n"],[]).append(r["ds05a"])
print("\nr1:1 DS05_acc média exata (todas):", np.mean([np.mean(v) for v in by.values()]))
print("\n## Real por dataset (média sobre 5 seeds, acc/fid em %) e decisões da porta")
arms=("c45","trepan_original","o_soft05","o_soft","o_soft_ll","as_trepan")
print("| dataset | "+" | ".join(arms)+" | porta (seed:decisão) |\n|"+"---|"*(len(arms)+2))
for ds in ("iris","wine","breast_cancer","digits"):
  R=[r for r in rows if r["n"]==ds]
  cells=[]
  for a in arms:
    acc=np.mean([r["arms"][a][A] for r in R])*100; fid=np.mean([r["arms"][a][F] for r in R])*100
    cells.append(f"{acc:.1f}/{fid:.1f}")
  dec=", ".join(f"{r['s']}:{r['arms']['as_trepan'].get('v34_decision','?').replace('fallback_','')}" for r in R)
  print(f"| {ds} | "+" | ".join(cells)+f" | {dec} |")
print("\n## Execuções com a porta aceite: AS − O_soft+LL e AS − TO (pp)")
for r in rows:
  a=r["arms"]
  if a["as_trepan"].get("v34_decision")=="reloaded":
    d=lambda x,y,m:100*(a[x][m]-a[y][m])
    st=evaluate_global(*(a[k][A] for k in ("as_trepan","trepan_original","c45")),*(a[k][F] for k in ("as_trepan","trepan_original","c45")))["state"]
    print(f"{r['n']} s{r['s']}: AS−SLL {d('as_trepan','o_soft_ll',A):+.1f}/{d('as_trepan','o_soft_ll',F):+.1f}  AS−TO {d('as_trepan','trepan_original',A):+.1f}/{d('as_trepan','trepan_original',F):+.1f}  {st}")
