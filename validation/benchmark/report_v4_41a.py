"""Relatório da campanha DEV 4.1-a (PREREGISTO_V4_41A.md §3–§4), reconstruído SÓ dos brutos (observed_only, DEV).

C1 (O_sel41): bootstrap emparelhado das linhas de H (2000 réplicas, ``SeedSequence([seed, 0x41A, 0xB0])``), p_x = fração de réplicas com
Δfid_x ≤ 0, Holm m = 2 com α = 0,05, e média de Δacc_x em H ≥ 0; entre aceites ganha o maior Δfid médio (empate: cópula); senão TO.
Q1 (C2): razão de distância das consultas; Q2: H, braços fixos; Q3: teste, descritivo; Q4: tempo dos ajustes em T₁.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

A, F = "accuracy_real_labels", "fidelity_to_oracle"
CANDS = ("trepan_original", "o_cop", "o_gmm")
X_CANDS = ("o_cop", "o_gmm")
NAME = {"trepan_original": "TO", "o_cop": "O_cop", "o_gmm": "O_gmm"}
STRATA = ("real", "r1:1", "r4:1")
N_BOOT, ALPHA = 2000, 0.05


def _load(out: Path):
    from validation.benchmark.raw_store import verify_raw_integrity
    v = verify_raw_integrity(out)
    if not v["ok"]:
        raise RuntimeError(f"brutos inválidos: {v['problems'][:5]}")
    units: Dict[Tuple[str, int], Dict[str, dict]] = {}
    for f in sorted((out / "raw").glob("*/seed*/*.json")):
        if f.name in ("split.json", "UNIT_SHA256.json"):
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        units.setdefault((rec["dataset"], rec["master_seed"]), {})[rec["arm"]] = rec["row"]
    return units


def stratum(name: str) -> str:
    return "real" if not name.startswith("pd1_") else "r" + name.split("_r")[1].split("_")[0] + ":1"


def _hits(s: str) -> np.ndarray:
    return np.frombuffer(s.encode("ascii"), dtype=np.uint8) == ord("1")


def osel_choice(rec: dict, seed: int) -> Tuple[str, dict]:
    """Regra C1, determinística a partir dos acertos por linha de H."""
    arms = rec["arms"]
    acc = {a: _hits(arms[a]["acc_hits"]).astype(float) for a in CANDS}
    fid = {a: _hits(arms[a]["fid_hits"]).astype(float) for a in CANDS}
    n = len(acc["trepan_original"])
    rng = np.random.default_rng(np.random.SeedSequence([int(seed) & 0xFFFFFFFF, 0x41A, 0xB0]))
    B = rng.integers(0, n, size=(N_BOOT, n))
    info = {}
    for x in X_CANDS:
        dfid, dacc = fid[x] - fid["trepan_original"], acc[x] - acc["trepan_original"]
        boot = dfid[B].mean(axis=1)
        info[x] = {"p": float(np.mean(boot <= 0)), "dfid": float(100 * dfid.mean()), "dacc": float(100 * dacc.mean())}
    order = sorted(X_CANDS, key=lambda x: (info[x]["p"], X_CANDS.index(x)))
    passed = set()
    for i, x in enumerate(order):                                   # Holm (paragem no primeiro que falha)
        if info[x]["p"] <= ALPHA / (len(order) - i):
            passed.add(x)
        else:
            break
    ok = [x for x in X_CANDS if x in passed and info[x]["dacc"] >= 0]
    if not ok:
        return "trepan_original", info
    best = max(ok, key=lambda x: (info[x]["dfid"], -X_CANDS.index(x)))
    return best, info


def _boot_ci(vals, n_boot=10000, seed=0):
    vals = np.asarray(vals, float)
    if len(vals) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = vals[rng.integers(0, len(vals), size=(n_boot, len(vals)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def per_run(name, seed, arms):
    from core.hierarchy_contract import evaluate_global
    rec = json.loads(arms["v41a"]["v41a"])
    nH = rec["h_size"]
    H = {a: (100 * _hits(rec["arms"][a]["acc_hits"]).mean(), 100 * _hits(rec["arms"][a]["fid_hits"]).mean()) for a in CANDS}
    choice, info = osel_choice(rec, seed)
    o, c45 = arms["trepan_original"], arms["c45"]

    def test(a):
        r = arms[a]
        return (100 * r[A], 100 * r[F], r.get("node_count"),
                evaluate_global(r[A], o[A], c45[A], r[F], o[F], c45[F])["state"])
    return {"unit": name, "seed": seed, "stratum": stratum(name), "n_H": nH, "H": H, "choice": choice, "osel": info,
            "q1": {a: rec["arms"][a]["q1"]["ratio"] for a in CANDS},
            "secs": {a: rec["arms"][a]["fit_seconds"] for a in CANDS},
            "fallback": {a: (rec["arms"][a]["sampler_audit"] or {}).get("marginal_fallback_rows", 0) for a in CANDS},
            "test": {a: test(a) for a in CANDS}, "test_sel": test(choice)}


def report(out: Path) -> str:
    units = _load(out)
    runs = [per_run(n, s, a) for (n, s), a in sorted(units.items()) if "v41a" in a]
    L = ["# Campanha DEV 4.1-a — amostragem na variedade (1a): relatório reconstruído só dos brutos (observed_only, DEV)", "",
         f"Execuções: {len(runs)} de 60. Integridade dos brutos (UNIT_SHA256): OK.", "",
         "Unidade de inferência = dataset/configuração (média sobre seeds); IC 95 % bootstrap percentil sobre unidades (10 000, semente 0); "
         "sinais −/+/0 por unidade. Valores em pp (salvo razões). Trilha AS (não ontológica): nada se atribui à ontologia.", ""]

    def um(rows, f):
        by = {}
        for r in rows:
            v = f(r)
            if v is not None and np.isfinite(v):
                by.setdefault(r["unit"], []).append(v)
        return [float(np.mean(v)) for v in by.values()]

    def line(label, vals):
        if not vals:
            return f"| {label} | — | — | — | 0 |", (float("nan"),) * 3
        lo, hi = _boot_ci(vals)
        m = float(np.mean(vals))
        return (f"| {label} | {m:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {sum(v < 0 for v in vals)}/{sum(v > 0 for v in vals)}/"
                f"{sum(v == 0 for v in vals)} | {len(vals)} |"), (m, lo, hi)

    # Q1
    L += ["## Q1 — razão de distância das consultas (D_x − D_TO; < 0 = mais perto dos dados reais)", "",
          "| estrato | braço | média | IC 95 % | sinais −/+/0 | unidades |", "|---|---|---|---|---|---|"]
    q1 = {}
    for s in STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        for x in X_CANDS:
            t, st = line(f"{s} | {NAME[x]}", um(rr, lambda r, x=x: None if r["q1"][x] is None or r["q1"]["trepan_original"] is None
                                                 else r["q1"][x] - r["q1"]["trepan_original"]))
            q1[(s, x)] = st
            L.append(t)
    L += ["", "| estrato | " + " | ".join(f"D médio {NAME[a]}" for a in CANDS) + " |", "|---|---|---|---|"]
    for s in STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        L.append(f"| {s} | " + " | ".join(f"{np.mean(um(rr, lambda r, a=a: r['q1'][a])):.2f}" for a in CANDS) + " |")
    L += ["", "| estrato | braço | Q1 |", "|---|---|---|"] + [
        f"| {s} | {NAME[x]} | {'suportada' if q1[(s, x)][2] < 0 else 'não suportada'} |" for s in STRATA for x in X_CANDS] + [""]

    # Q2
    L += ["## Q2 — em H, braços fixos (O_x − TO)", "", "| estrato | braço | métrica | média | IC 95 % | sinais −/+/0 | unidades |",
          "|---|---|---|---|---|---|---|"]
    q2 = {}
    for s in STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        for x in X_CANDS:
            for i, met in enumerate(("acc", "fid")):
                t, st = line(f"{s} | {NAME[x]} | {met}", um(rr, lambda r, x=x, i=i: r["H"][x][i] - r["H"]["trepan_original"][i]))
                q2[(s, x, met)] = st
                L.append(t)
    L += ["", "| estrato | braço | Q2 (LCB fid > 0 e média Δacc ≥ 0) |", "|---|---|---|"] + [
        f"| {s} | {NAME[x]} | {'suportada' if q2[(s, x, 'fid')][1] > 0 and q2[(s, x, 'acc')][0] >= 0 else 'não suportada'} |"
        for s in STRATA for x in X_CANDS] + [""]

    # O_sel41 e Q3
    L += ["## O_sel41 (C1) — escolhas em H e Q3 no teste (descritivo: O_sel41 − TO)", "",
          "| estrato | escolhas (TO / O_cop / O_gmm) |", "|---|---|"]
    for s in STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        L.append(f"| {s} | " + " / ".join(str(sum(r["choice"] == a for r in rr)) for a in CANDS) + " |")
    L += ["", "| estrato | métrica | média | IC 95 % | sinais −/+/0 | unidades |", "|---|---|---|---|---|---|"]
    q3 = {}
    for s in STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        for i, met in enumerate(("acc", "fid")):
            t, st = line(f"{s} | {met}", um(rr, lambda r, i=i: r["test_sel"][i] - r["test"]["trepan_original"][i]))
            q3[(s, met)] = st
            L.append(t)
    ok3 = all(q3[(s, m)][0] >= 0 for s in STRATA for m in ("acc", "fid"))
    L += ["", f"**Q3:** médias de Δacc e Δfid ≥ 0 em todos os estratos: {'sim' if ok3 else 'não'}.", ""]

    # Q4
    L += ["## Q4 — custo (razão de tempo dos ajustes em T₁, O_x / TO) e recurso marginal", "",
          "| estrato | braço | razão de tempo (mediana) | linhas de recurso marginal (total) |", "|---|---|---|---|"]
    for s in STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        for x in X_CANDS:
            ratios = [r["secs"][x] / r["secs"]["trepan_original"] for r in rr if r["secs"]["trepan_original"] > 0]
            L.append(f"| {s} | {NAME[x]} | {np.median(ratios):.1f}× | {sum(r['fallback'][x] for r in rr)} |")
    L.append("")

    # teste descritivo por braço
    L += ["## Teste (descritivo; nunca usado em escolhas): accuracy, fidelidade, nós e estado da hierarquia (`evaluate_global`)", "",
          "| estrato | braço | acc | fid | nós | estados |", "|---|---|---|---|---|---|"]
    for s in STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        for a in CANDS + ("O_sel41",):
            get = (lambda r: r["test_sel"]) if a == "O_sel41" else (lambda r, a=a: r["test"][a])
            st = {}
            for r in rr:
                st[get(r)[3]] = st.get(get(r)[3], 0) + 1
            nodes = [get(r)[2] for r in rr if get(r)[2] is not None]
            L.append(f"| {s} | {NAME.get(a, a)} | {np.mean(um(rr, lambda r: get(r)[0])):.2f} | {np.mean(um(rr, lambda r: get(r)[1])):.2f} | "
                     f"{np.mean(nodes):.1f} | " + ", ".join(f"{k} {v}" for k, v in sorted(st.items())) + " |")
    text = "\n".join(L) + "\n"
    (out / "REPORT.md").write_text(text, encoding="utf-8")
    return text
