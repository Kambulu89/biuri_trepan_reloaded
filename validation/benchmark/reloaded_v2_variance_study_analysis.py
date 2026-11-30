"""Análise (IC bootstrap por problema, heterogeneidade do efeito, média de m sementes) dos resultados de ``reloaded_v2_variance_study.py``.
Uso: python reloaded_v2_variance_study_analysis.py reloaded_v2_variance_study_results.json"""
import json, sys
import numpy as np

res = json.load(open(sys.argv[1]))
P = sorted(res, key=int)
cells = list(res[P[0]].keys())
D = lambda c: np.array([[x["acc_r"] - x["acc_o"] for x in res[p][c]] for p in P])
rng = np.random.default_rng(0)
base = D("marginal|2")
print("célula | SD total [IC90 bootstrap por problema] | SD dentro (aleatoriedade das consultas) [IC90]")
for c in cells:
    d = D(c)
    bt, bw = [], []
    for _ in range(2000):
        idx = rng.integers(0, len(P), len(P))
        bt.append(d[idx].std(ddof=1)); bw.append(d[idx].std(1, ddof=1).mean())
    print(f"{c:<26} {100*d.std(ddof=1):.2f} [{100*np.percentile(bt,5):.2f}, {100*np.percentile(bt,95):.2f}] | {100*d.std(1,ddof=1).mean():.2f} [{100*np.percentile(bw,5):.2f}, {100*np.percentile(bw,95):.2f}]")
for c in cells:
    if c == "marginal|2":
        continue
    d = D(c)
    diff = [d[i].std(ddof=1) - base[i].std(ddof=1) for i in (rng.integers(0, len(P), len(P)) for _ in range(2000))]
    print(f"ΔSD total ({c} − marginal|2): {100*(d.std(ddof=1)-base.std(ddof=1)):+.2f} pp IC90 [{100*np.percentile(diff,5):+.2f}, {100*np.percentile(diff,95):+.2f}]")
d = base
between, noise5 = d.mean(1).std(ddof=1), d.std(1, ddof=1).mean() / np.sqrt(d.shape[1])
print(f"heterogeneidade do efeito entre problemas (marginal|2): SD das médias = {100*between:.2f} pp; ruído esperado só de {d.shape[1]} sementes = {100*noise5:.2f} pp; "
      f"heterogeneidade real ≈ {100*np.sqrt(max(between**2-noise5**2,0)):.2f} pp")
for c in ("marginal|2", "marginal|2|B2C_only_R"):
    w = D(c).std(1, ddof=1).mean()
    print(c, "SD dentro com média de m sementes (≈ w/√m):", {m: round(100 * w / np.sqrt(m), 2) for m in (1, 3, 5)})
