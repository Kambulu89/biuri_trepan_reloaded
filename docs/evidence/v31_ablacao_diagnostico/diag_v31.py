import json,sys,statistics as st
from pathlib import Path
R=Path(sys.argv[1])
def row(ds,s,a): return json.loads((R/ds/f"seed{s}"/f"{a}.json").read_text())["row"]
out=[]
for ds in ["iris","wine","breast_cancer","digits"]:
  for s in [42,7,123,2024,11]:
    for tag in ["e05","e10"]:
      for kind,arm in [("real",f"r_soft_{tag}"),("perm",f"r_soft_perm_{tag}")]:
        r=row(ds,s,arm); o=row(ds,s,f"o_soft_{tag}")
        folds=json.loads(r["v31_gate_folds"]) if isinstance(r["v31_gate_folds"],str) else r["v31_gate_folds"]
        out.append(dict(ds=ds,s=s,tag=tag,kind=kind,lam0=r["v31_gate_use_lambda0"],
          dacc=r["accuracy_real_labels"]-o["accuracy_real_labels"],dfid=r["fidelity_to_oracle"]-o["fidelity_to_oracle"],
          used=r["semantic_features_used"],infl=r["ontology_influenced_splits"],feats=r["features_used_names"],
          gdiff=float(r["v31_gate_score_r_soft"])-float(r["v31_gate_score_lambda0"]),folds=folds,
          ntr=r["n_train"],nodes_r=r["node_count"],nodes_o=o["node_count"]))
json.dump(out,open(sys.argv[2],"w"),default=str)
import collections
print("== R_soft(real) − O_soft, separado pela decisão da porta (médias por dataset) ==")
for ds in ["iris","wine","breast_cancer","digits"]:
  for lam0 in [True,False]:
    xs=[x for x in out if x["ds"]==ds and x["kind"]=="real" and x["lam0"]==lam0]
    if xs: print(f"{ds:14s} lam0={str(lam0):5s} n={len(xs):2d} dacc={st.mean(x['dacc'] for x in xs):+.4f} dfid={st.mean(x['dfid'] for x in xs):+.4f} sem_used>0:{sum(1 for x in xs if (x['used'] or 0)>0)} infl_splits_mean={st.mean(float(x['infl'] or 0) for x in xs):.1f}")
print("\n== feature semânticas usadas pela árvore final quando λ=0 ==")
c=collections.Counter((x["ds"],(x["used"] or 0)>0) for x in out if x["lam0"]); print(sorted(c.items()))
print("\n== margem da porta |score_λ − score_0| (escala acc+fid ∈ [0,2]) ==")
for ds in ["iris","wine","breast_cancer","digits"]:
  g=[abs(x["gdiff"]) for x in out if x["ds"]==ds]; print(f"{ds:14s} mediana={st.median(g):.4f} max={max(g):.4f} n_train={out[[x['ds'] for x in out].index(ds)]['ntr']}")
print("\nexemplo de folds:",json.dumps([x for x in out if x["ds"]=="wine"][0]["folds"])[:600])
