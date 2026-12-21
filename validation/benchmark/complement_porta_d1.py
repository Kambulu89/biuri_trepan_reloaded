"""Complemento descritivo do relatório da porta D1 (só dos brutos; não altera REPORT.md nem as regras do §5).

Acrescenta: (a) veredicto P1–P5 por estrato com os critérios literais do §5; (b) sensibilidade da regra da medida à leitura de
«discriminação» (só diferença aceites−rejeitadas vs. diferença + Spearman, como em P2); (c) P5 descritivo para todas as medidas e α
(a regra fixada não escolheu medida, logo P5 não tem avaliação formal); (d) taxas de aceitação em H com os dois α (§5).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from validation.benchmark import report_porta_d1 as R


def main(out="results/porta_d1"):
    out = Path(out)
    units = R._load(out)
    runs = [R.per_run(n, s, a) for (n, s), a in sorted(units.items()) if "porta_d1" in a]

    def um(rows, f):
        by = {}
        for r in rows:
            v = f(r)
            if v is not None and np.isfinite(v):
                by.setdefault(r["unit"], []).append(v)
        return [float(np.mean(v)) for v in by.values()]

    def ci(vals):
        lo, hi = R._boot(vals)
        return float(np.mean(vals)), lo, hi

    L = ["# Porta D1 — complemento descritivo (observed_only, DEV)", "",
         "Gerado por `validation/benchmark/complement_porta_d1.py` a partir dos mesmos brutos que `REPORT.md`. Não altera nenhuma regra nem",
         "nenhuma decisão do §5; acrescenta veredictos literais, uma análise de sensibilidade e tabelas descritivas.", ""]

    # (a) P1
    L += ["## P1 — M0 sobrestima a fidelidade (LCB do viés M0 > 0 e |viés| de MV ou ML menor; pares «todos»)", "",
          "| estrato | viés fid M0 [IC] | \\|viés\\| MV | \\|viés\\| ML | P1 |", "|---|---|---|---|---|"]
    bias = {}
    for s in R.STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        for m in R.MEASURES:
            bias[(s, m)] = um(rr, lambda r, m=m: R._mean_or_none([p["est_fid"] - p["H_fid"] for p in r["pairs"] if p["m"] == m]))
        m0, lo, hi = ci(bias[(s, "S")])
        mv, ml = abs(np.mean(bias[(s, "V")])), abs(np.mean(bias[(s, "L")]))
        ok = lo > 0 and min(mv, ml) < abs(m0)
        L.append(f"| {s} | {m0:+.2f} [{lo:+.2f}; {hi:+.2f}] | {mv:.2f} | {ml:.2f} | {'suportada' if ok else 'não suportada'} |")
    L.append("")

    # (b) P2 + sensibilidade da regra da medida
    L += ["## P2 — discriminação por medida e sensibilidade da regra da medida", "",
          "| estrato | medida | Δ aceites − rejeitadas | Spearman | P2 (ambas > 0) |", "|---|---|---|---|---|"]
    disc = {}
    for s in R.STRATA:
        for m in R.MEASURES:
            pr = [p for r in runs if r["stratum"] == s for p in r["pairs"] if p["m"] == m]
            a = [p["H_acc"] + p["H_fid"] for p in pr if p["track"] == "R" and p["accept"] is True]
            j = [p["H_acc"] + p["H_fid"] for p in pr if p["track"] == "R" and p["accept"] is False]
            d = np.mean(a) - np.mean(j) if a and j else float("nan")
            rho = spearmanr([p["est_acc"] + p["est_fid"] for p in pr], [p["H_acc"] + p["H_fid"] for p in pr]).statistic
            disc[(s, m)] = (d, rho)
            L.append(f"| {s} | {R.MNAME[m]} | {d:+.2f} | {rho:+.2f} | {'sim' if d > 0 and rho > 0 else 'não'} |")
    both = [m for m in R.MEASURES if all(disc[(s, m)][0] > 0 and disc[(s, m)][1] > 0 for s in R.STRATA)]
    only_d = [m for m in R.MEASURES if all(disc[(s, m)][0] > 0 for s in R.STRATA)]
    L += ["", f"- Leitura implementada antes da campanha (diferença **e** Spearman > 0, como P2): candidatas = "
              f"{', '.join(R.MNAME[m] for m in both) or 'nenhuma'}.",
          f"- Leitura alternativa (só diferença > 0): candidatas = {', '.join(R.MNAME[m] for m in only_d) or 'nenhuma'}.", ""]

    # (c) P3/P4
    L += ["## P3/P4 — R − TO, R − perm, R − rand em H (LCB > 0 em acc **e** fid)", "",
          "| estrato | trilha | comparação | acc [IC] | fid [IC] | LCB > 0 em ambas |", "|---|---|---|---|---|---|"]
    for s in R.STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        for base, ctl in (("to", "r_to"), ("o05", "r_o05")):
            allok = True
            for ref in (base, f"{ctl}_perm", f"{ctl}_rand"):
                k = f"{ctl}-{ref}"
                a = ci(um(rr, lambda r, k=k: r["attr"][k][0]))
                f = ci(um(rr, lambda r, k=k: r["attr"][k][1]))
                ok = a[1] > 0 and f[1] > 0
                allok &= ok
                L.append(f"| {s} | {ctl} | {k} | {a[0]:+.2f} [{a[1]:+.2f}; {a[2]:+.2f}] | {f[0]:+.2f} [{f[1]:+.2f}; {f[2]:+.2f}] | "
                         f"{'sim' if ok else 'não'} |")
            L.append(f"| {s} | {ctl} | **conjunto** | | | **{'sim' if allok else 'não'}** |")
    L.append("")

    # (d) P5 descritivo e taxas de aceitação
    L += ["## P5 descritivo — AS − o_sel em H, por medida e α (sem medida escolhida não há avaliação formal)", "",
          "| estrato | medida | α | acc [IC] | fid [IC] | AS ≠ TO | o_sel ≠ TO |", "|---|---|---|---|---|---|---|"]
    for s in R.STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        for m in R.MEASURES:
            for al in R.ALPHAS:
                a = ci(um(rr, lambda r: r["as_H"][("AS", m, al)][1] - r["as_H"][("o_sel", m, al)][1]))
                f = ci(um(rr, lambda r: r["as_H"][("AS", m, al)][2] - r["as_H"][("o_sel", m, al)][2]))
                na = sum(r["as_H"][("AS", m, al)][0] != "to" for r in rr)
                no = sum(r["as_H"][("o_sel", m, al)][0] != "to" for r in rr)
                L.append(f"| {s} | {R.MNAME[m]} | {al} | {a[0]:+.2f} [{a[1]:+.2f}; {a[2]:+.2f}] | {f[0]:+.2f} [{f[1]:+.2f}; {f[2]:+.2f}] | "
                         f"{na}/{len(rr)} | {no}/{len(rr)} |")
    text = "\n".join(L) + "\n"
    (out / "COMPLEMENTO.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    print(main(*sys.argv[1:]))
