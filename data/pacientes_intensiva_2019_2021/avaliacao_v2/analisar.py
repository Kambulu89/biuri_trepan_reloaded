"""Análise pré-registada (PROTOCOLO_ENRIQUECIMENTO.md, secção 3). Lê só res/<tag>_s<seed>/production_report.json."""
import json
import sys
from pathlib import Path

import numpy as np

base = Path(sys.argv[1])
SEEDS = range(10)
MODELS = {"MLP": "mlp_original", "Orig": "original", "Rel": "reloaded", "C45": "c45_native"}


def load(tag, s):
    p = base / f"{tag}_s{s}" / "production_report.json"
    gz = base / f"{tag}_s{s}_production_report.json.gz"          # evidência versionada (relatorios/)
    if p.exists():
        text = p.read_text(encoding="utf-8")
    elif gz.exists():
        import gzip
        text = gzip.decompress(gz.read_bytes()).decode("utf-8")
    else:
        return None
    ev = json.loads(text)["evaluation"]
    m = ev["models"]
    row = {}
    for short, key in MODELS.items():
        d = m.get(key, {})
        row[f"acc_{short}"] = d.get("accuracy")
        row[f"fid_{short}"] = d.get("oracle_fidelity")
        row[f"bal_{short}"] = d.get("balanced_accuracy")
        row[f"f1_{short}"] = d.get("macro_f1", d.get("f1_macro"))
        row[f"nos_{short}"] = d.get("nodes")
    row["atribuicao"] = (ev.get("semantic_attribution_guard") or {}).get("status")
    row["contribuicao"] = (ev.get("semantic_contribution_gate") or {}).get("status")
    row["oraculo"] = (ev.get("oracle_health") or {}).get("status")
    return row


rows = {tag: {s: load(tag, s) for s in SEEDS} for tag in ("v1", "v2")}
for tag in rows:
    miss = [s for s, r in rows[tag].items() if r is None]
    print(f"{tag}: {10 - len(miss)}/10 relatórios; em falta: {miss}")

hdr = ["acc_MLP", "acc_Orig", "acc_Rel", "acc_C45", "fid_Orig", "fid_Rel", "fid_C45", "bal_Orig", "bal_Rel", "bal_C45", "nos_Orig", "nos_Rel"]
for tag in rows:
    print(f"\n== {tag} (teste de cada semente)")
    print("seed | " + " | ".join(hdr) + " | atribuição | contribuição | oráculo")
    for s, r in rows[tag].items():
        if r:
            cells = [("N/D" if r[h] is None else f"{r[h]:.3f}" if isinstance(r[h], float) else str(r[h])) for h in hdr]
            print(f"{s} | " + " | ".join(cells) + f" | {r['atribuicao']} | {r['contribuicao']} | {r['oraculo']}")

rng = np.random.default_rng(0)


def summary(name, d):
    d = np.asarray([x for x in d if x is not None], dtype=float)
    if not len(d):
        print(f"{name:40s} sem dados"); return
    boots = rng.choice(d, size=(10000, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    state = "IC acima de 0" if lo > 0 else ("IC abaixo de 0" if hi < 0 else "IC inclui 0")
    print(f"{name:40s} n={len(d):2d} média {d.mean():+.4f} IC95 [{lo:+.4f}, {hi:+.4f}]  >0:{int((d > 0).sum())} =0:{int((d == 0).sum())} <0:{int((d < 0).sum())}  {state}")


paired = [s for s in SEEDS if rows["v1"][s] and rows["v2"][s]]
print(f"\n== Comparação principal: Reloaded v2 − Reloaded v1 (emparelhada, {len(paired)} sementes)")
for k, lab in (("acc_Rel", "accuracy"), ("fid_Rel", "fidelidade"), ("bal_Rel", "balanced accuracy"), ("f1_Rel", "macro-F1"), ("nos_Rel", "nº de nós")):
    summary(f"{lab}", [None if rows["v2"][s][k] is None or rows["v1"][s][k] is None else rows["v2"][s][k] - rows["v1"][s][k] for s in paired])

print("\n== Integridade: modelos que não usam a OWL devem ser iguais em v1 e v2")
for k in ("acc_MLP", "acc_Orig", "fid_Orig", "acc_C45", "nos_Orig"):
    same = sum(rows["v1"][s][k] == rows["v2"][s][k] for s in paired)
    print(f"  {k}: iguais em {same}/{len(paired)}")

print("\n== Hierarquia por semente (CLAUDE.md): accuracy R>O, R>C, O>C; fidelidade R>O, R>C")
for tag in rows:
    counts = {"R>O acc": 0, "R>C acc": 0, "O>C acc": 0, "R>O fid": 0, "R>C fid": 0, "todas": 0}
    n = 0
    for s, r in rows[tag].items():
        if not r:
            continue
        n += 1
        c = [r["acc_Rel"] > r["acc_Orig"], r["acc_Rel"] > r["acc_C45"], r["acc_Orig"] > r["acc_C45"],
             r["fid_Rel"] > r["fid_Orig"], r["fid_Rel"] > r["fid_C45"]]
        for key, ok in zip(list(counts)[:5], c):
            counts[key] += int(ok)
        counts["todas"] += int(all(c))
    print(f"  {tag}: " + ", ".join(f"{k} {v}/{n}" for k, v in counts.items()))
    summary(f"  {tag} accuracy Reloaded − Original", [r["acc_Rel"] - r["acc_Orig"] for r in rows[tag].values() if r])
    summary(f"  {tag} fidelidade Reloaded − Original", [r["fid_Rel"] - r["fid_Orig"] for r in rows[tag].values() if r])
    summary(f"  {tag} accuracy Reloaded − C4.5", [r["acc_Rel"] - r["acc_C45"] for r in rows[tag].values() if r])
    summary(f"  {tag} accuracy Original − C4.5", [r["acc_Orig"] - r["acc_C45"] for r in rows[tag].values() if r])
    summary(f"  {tag} bal.acc MLP − 0,5", [r["bal_MLP"] - 0.5 for r in rows[tag].values() if r and r["bal_MLP"] is not None])
    for key in ("atribuicao", "contribuicao", "oraculo"):
        vals = [r[key] for r in rows[tag].values() if r]
        print(f"    {key}: " + str({v: vals.count(v) for v in dict.fromkeys(vals)}))
