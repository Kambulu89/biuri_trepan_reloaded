"""Relatório da campanha DEV 4.1-b (PREREGISTO_V4_41B.md §4), reconstruído SÓ dos brutos (observed_only, DEV).

B1 (parcimónia), B2 (não-inferioridade da poda, margem δ = 1 pp), B3 (refinamento: ganho em fidelidade sem perda de accuracy), todos em
H contra a base O_gmm; teste só descritivo; custo ao lado.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from validation.benchmark.report_v4_41a import A, F, STRATA, _boot_ci, _hits, _load, stratum

CANDS = ("trepan_original", "o_gmm", "o_gmm_p", "o_gmm_pr")
NAME = {"trepan_original": "TO", "o_gmm": "O_gmm", "o_gmm_p": "O_gmm+P", "o_gmm_pr": "O_gmm+P+R"}
BASE = "o_gmm"
DELTA_NI = 1.0                                                   # margem de não-inferioridade (pp), D41b-b


def per_run(name, seed, arms):
    from core.hierarchy_contract import evaluate_global
    rec = json.loads(arms["v41b"]["v41b"])
    H = {a: (100 * _hits(rec["arms"][a]["acc_hits"]).mean(), 100 * _hits(rec["arms"][a]["fid_hits"]).mean(),
             rec["arms"][a]["node_count"], rec["arms"][a]["fit_seconds"]) for a in CANDS}
    o, c45 = arms["trepan_original"], arms["c45"]

    def test(a):
        r = arms[a]
        return (100 * r[A], 100 * r[F], r.get("node_count"), evaluate_global(r[A], o[A], c45[A], r[F], o[F], c45[F])["state"])
    return {"unit": name, "seed": seed, "stratum": stratum(name), "H": H, "test": {a: test(a) for a in CANDS}}


def report(out: Path) -> str:
    units = _load(out)
    runs = [per_run(n, s, a) for (n, s), a in sorted(units.items()) if "v41b" in a]
    L = ["# Campanha DEV 4.1-b — poda por validação + refinamento sobre O_gmm: relatório só dos brutos (observed_only, DEV)", "",
         f"Execuções: {len(runs)} de 60. Integridade dos brutos (UNIT_SHA256): OK.", "",
         "Unidade de inferência = dataset/configuração (média sobre seeds); IC 95 % bootstrap percentil sobre unidades (10 000, semente 0); "
         "sinais −/+/0. Valores em pp (salvo razões). Trilha AS (não ontológica): nada se atribui à ontologia.", ""]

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

    st = {}
    L += ["## Em H, contra a base O_gmm (braço − O_gmm)", "", "| estrato | braço | quantidade | média | IC 95 % | sinais −/+/0 | unidades |",
          "|---|---|---|---|---|---|---|"]
    for s in STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        for a in ("o_gmm_p", "o_gmm_pr", "trepan_original"):
            for i, q in enumerate(("acc", "fid")):
                t, v = line(f"{s} | {NAME[a]} | Δ{q}", um(rr, lambda r, a=a, i=i: r["H"][a][i] - r["H"][BASE][i]))
                st[(s, a, q)] = v
                L.append(t)
            t, v = line(f"{s} | {NAME[a]} | razão de nós", um(rr, lambda r, a=a: (r["H"][a][2] / r["H"][BASE][2]) if r["H"][BASE][2] else None))
            st[(s, a, "nodes")] = v
            L.append(t)
    L += ["", "| estrato | B1 (O_gmm+P: razão de nós, IC sup. < 1) | B2 (O_gmm+P: LCB Δacc e Δfid > −1 pp) | "
          "B3 (O_gmm+P+R: LCB Δfid > 0 e média Δacc ≥ 0) |", "|---|---|---|---|"]
    for s in STRATA:
        b1 = st[(s, "o_gmm_p", "nodes")][2] < 1
        b2 = st[(s, "o_gmm_p", "acc")][1] > -DELTA_NI and st[(s, "o_gmm_p", "fid")][1] > -DELTA_NI
        b3 = st[(s, "o_gmm_pr", "fid")][1] > 0 and st[(s, "o_gmm_pr", "acc")][0] >= 0
        L.append(f"| {s} | {'suportada' if b1 else 'não suportada'} | {'suportada' if b2 else 'não suportada'} | "
                 f"{'suportada' if b3 else 'não suportada'} |")
    L.append("")

    L += ["## Custo (razão de tempo dos ajustes em T₁, braço / O_gmm; mediana)", "", "| estrato | O_gmm+P | O_gmm+P+R |", "|---|---|---|"]
    for s in STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        med = [np.median([r["H"][a][3] / r["H"][BASE][3] for r in rr if r["H"][BASE][3] > 0]) for a in ("o_gmm_p", "o_gmm_pr")]
        L.append(f"| {s} | {med[0]:.1f}× | {med[1]:.1f}× |")
    L.append("")

    L += ["## Teste (descritivo; nunca usado em escolhas)", "", "| estrato | braço | acc | fid | nós | estados |", "|---|---|---|---|---|---|"]
    for s in STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        for a in CANDS:
            states = {}
            for r in rr:
                states[r["test"][a][3]] = states.get(r["test"][a][3], 0) + 1
            nodes = [r["test"][a][2] for r in rr if r["test"][a][2] is not None]
            L.append(f"| {s} | {NAME[a]} | {np.mean(um(rr, lambda r, a=a: r['test'][a][0])):.2f} | "
                     f"{np.mean(um(rr, lambda r, a=a: r['test'][a][1])):.2f} | {np.mean(nodes):.1f} | "
                     + ", ".join(f"{k} {v}" for k, v in sorted(states.items())) + " |")
    text = "\n".join(L) + "\n"
    (out / "REPORT.md").write_text(text, encoding="utf-8")
    return text
