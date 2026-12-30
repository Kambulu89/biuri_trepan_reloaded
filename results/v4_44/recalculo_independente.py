"""Recálculo independente da 4.4 a partir das previsões guardadas; não usa o código do relatório. Correr na raiz do ramo results/v4-44."""
import json,itertools
from pathlib import Path
import numpy as np
from scipy.stats import rankdata,t as T
def load(f):
    R={}
    for p in Path(f"results/v4_44/raw/{f}").glob("*/seed*/result.json"):
        r=json.loads(p.read_text()); R[r["unit"],r["seed"]]=r
    return R
def arr(s): return np.array(s.split(','))
P,S=load("p"),load("s"); print(len(P),len(S))
def m(r,a):
    y,o,q=arr(r["y_true"]),arr(r["oracle_pred"]),arr(r["predictions"][a]); assert len(y)==len(q)
    return np.array([(q==y).mean(),(q==o).mean()])*100
def pv(d):
    d=np.round(d,12); rk=rankdata(abs(d)); nz=d!=0; r=rk[nz]; w=r[d[nz]>0].sum()
    return np.mean([sum(x)>=w-1e-9 for x in itertools.product(*[(0,v) for v in r])]) if nz.any() else 1.0
def test(R,A,B,n):
    ds=sorted({k[0] for k in R}); D=np.array([np.mean([m(R[k],A)-np.mean([m(R[k],b) for b in B],0) for k in R if k[0]==u],0) for u in ds])
    for j,nm in enumerate(("acc","fid")):
        d=D[:,j]; print(n,nm,f"{d.mean():+.3f} p={pv(d):.4f} li={d.mean()-T.ppf(.95,11)*d.std(ddof=1)/12**.5:+.3f} ganhos={(d>1e-9).sum()} perdas={(d<-1e-9).sum()}")
    return D
test(P,"base_v4",["trepan_original"],"P1"); test(P,"base_v4",["c45"],"P2")
test(S,"v4_owl",["base_v4"],"S1/S3"); test(S,"v4_owl",["v4_perm0","v4_perm1","v4_perm2"],"S2")
print("P e S: mesmos baselines/base", sum(all(P[k]["predictions"][a]==S[k]["predictions"][a] for a in ("mlp_original","c45","trepan_original","base_v4")) for k in P))
bad=0
for R in (P,S):
    for r in R.values():
        for a in r["predictions"]:
            bad+=abs(m(r,a)[0]/100-r["rows"][a]["accuracy_real_labels"])>5e-4
print("accuracy guardada != recalculada",bad)
same={}
for (u,s),r in S.items():
    q=r["predictions"]; same.setdefault(u,[0,0])
    same[u][0]+=q["v4_owl"]==q["base_v4"]; same[u][1]+=all(q["v4_owl"]==q[f"v4_perm{i}"] for i in range(3))
print("previsoes owl==base / owl==3 perm, em 10:",same)
print("total",sum(v[0] for v in same.values()),sum(v[1] for v in same.values()))
print("Original>C4.5 acc", sum(m(r,"trepan_original")[0]>m(r,"c45")[0]+1e-9 for r in S.values()))
# origem dos cortes oblíquos finais (descritivo)
from collections import Counter
c=Counter();n=0
for p in Path("results/v4_44/raw/s").glob("*/seed*/result.json"):
    r=json.loads(p.read_text())
    for a in ("v4_owl","v4_perm0","v4_perm1","v4_perm2"):
        for o in r["trees"][a]["v4_oblique_audit"].get("final_origins",[]): c[a.rstrip("012"),o]+=1
print(c)
