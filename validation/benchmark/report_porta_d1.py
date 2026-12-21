"""Relatório do diagnóstico da porta D1 (PREREGISTO_PORTA_D1.md §5 e §9), reconstruído SÓ dos brutos.

As decisões das portas calculam-se aqui a partir das contagens exatas registadas pelo executor (``porta_d1`` → JSON), com aritmética de
frações: trilha R com t(0,95; 4) = 2,132 (regra congelada); trilha AS (m = 4) e ``o_sel`` (m = 2) com Holm-Bonferroni, α ∈ {0,05; 0,10}.
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

A, F = "accuracy_real_labels", "fidelity_to_oracle"
MEASURES = ("S", "V", "L")                       # M0 (S_k), MV (validação real), ML (perturbações locais)
MNAME = {"S": "M0", "V": "MV", "L": "ML"}
ALPHAS = ("0.05", "0.10")
T_R = Fraction("2.132")
HOLM = {"0.05": {4: ("3.495", "3.186", "2.776", "2.132"), 2: ("2.776", "2.132")},
        "0.10": {4: ("2.776", "2.501", "2.132", "1.533"), 2: ("2.132", "1.533")}}
AS_MENU, OSEL_MENU, R_PAIRS = ("o05", "o05_ll", "r_to", "r_o05"), ("o05", "o05_ll"), (("r_to", "to"), ("r_o05", "o05"))
ARM = {"to": "trepan_original", "o05": "o05", "o05_ll": "o05_ll", "r_to": "r_to", "r_o05": "r_o05"}
STRATA = ("real", "r1:1", "r4:1")


# ------------------------------------------------------------------------------------------------ estatística exata das portas
def fold_deltas(gate, c, ref, m) -> Optional[List[Tuple[Fraction, Fraction]]]:
    out = []
    for f in gate["folds"]:
        cc, rr = f["cands"].get(c), f["cands"].get(ref)
        if cc is None or rr is None:
            return None
        nm = {"S": f["n_S"], "V": f["n_val"], "L": f["n_L"]}[m]
        out.append((Fraction(cc["acc_ok"] - rr["acc_ok"], f["n_val"]), Fraction(cc[f"fid{m}_ok"] - rr[f"fid{m}_ok"], nm)))
    return out


def _stats(d):
    s = [a + b for a, b in d]
    K = len(s)
    mean = sum(s, Fraction(0)) / K
    var = sum(((x - mean) ** 2 for x in s), Fraction(0)) / (K - 1)
    return mean, var, K, sum((a for a, _ in d), Fraction(0)) / K, sum((b for _, b in d), Fraction(0)) / K


def passes(d, crit: Fraction) -> bool:
    mean, var, K, _, _ = _stats(d)
    return bool(mean > 0 and mean * mean > crit * crit * var / K)


def tstat(d) -> float:
    mean, var, K, _, _ = _stats(d)
    if var == 0:
        return float("inf") if mean > 0 else (0.0 if mean == 0 else float("-inf"))
    return float(mean) / (float(var) / K) ** 0.5


def r_decision(gate, base, m) -> bool:
    c = {"to": "r_to", "o05": "r_o05"}[base]
    if not gate["eligible"]:
        return False
    d = fold_deltas(gate, c, base, m)
    return d is not None and passes(d, T_R)


def holm_choice(gate, menu, m, alpha) -> str:
    """Saída da AS / o_sel: o candidato aceite de maior t, ou ``to``. R não elegível ⇒ não aceite (m fica fixo, §9)."""
    crit = HOLM[alpha][len(menu)]
    rows = []
    for pos, c in enumerate(menu):
        d = fold_deltas(gate, c, "to", m)
        rows.append((c, pos, d, tstat(d) if d is not None else float("-inf")))
    rows.sort(key=lambda r: (-r[3], r[1]))
    accepted = []
    for i, (c, _, d, t) in enumerate(rows):
        if d is None or not passes(d, Fraction(crit[i])):
            break
        _, _, _, da, df = _stats(d)
        if da >= 0 and df >= 0:
            accepted.append((t, c))
    return accepted[0][1] if accepted else "to"


def gate_estimate(gate, c, ref, m):
    d = fold_deltas(gate, c, ref, m)
    if d is None:
        return None
    _, _, _, da, df = _stats(d)
    return float(da), float(df)


# ------------------------------------------------------------------------------------------------ carga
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


def _boot(vals, n_boot=10000, seed=0):
    vals = np.asarray(vals, float)
    if len(vals) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = vals[rng.integers(0, len(vals), size=(n_boot, len(vals)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ------------------------------------------------------------------------------------------------ por execução
def per_run(name, seed, arms):
    from core.hierarchy_contract import evaluate_global
    P = json.loads(arms["porta_d1"]["porta_d1"])
    nest, full, H = P["nested"], P["full"], P["nested"]["holdout"]
    nH = H["n_H"]
    hm = {a: (100.0 * v["acc_ok"] / nH, 100.0 * v["fid_ok"] / nH) for a, v in H["arms"].items()}
    run = {"unit": name, "seed": seed, "stratum": stratum(name), "z_full": full["z"], "elig_full": full["eligible"],
           "z_t1": nest["z"], "elig_t1": nest["eligible"], "pairs": [], "attr": {}, "as_H": {}, "test": {}}
    # pares (candidato, referência) avaliados na porta aninhada: viés e discriminação (§9)
    pairs = [(c, b, "R") for c, b in R_PAIRS] + [(c, "to", "AS") for c in AS_MENU]
    for c, b, track in pairs:
        dH = (hm[c][0] - hm[b][0], hm[c][1] - hm[b][1])
        for m in MEASURES:
            est = gate_estimate(nest, c, b, m)
            if est is None:
                continue
            dec = r_decision(nest, b, m) if track == "R" else None
            run["pairs"].append({"c": c, "b": b, "track": track, "m": m, "est_acc": 100 * est[0], "est_fid": 100 * est[1],
                                 "H_acc": dH[0], "H_fid": dH[1], "accept": dec})
    for base, ctl in (("to", "r_to"), ("o05", "r_o05")):
        for ref in (base, f"{ctl}_perm", f"{ctl}_rand"):
            run["attr"][f"{ctl}-{ref}"] = (hm[ctl][0] - hm[ref][0], hm[ctl][1] - hm[ref][1])
    # AS e o_sel em H (decisão da porta aninhada) contra o TO
    for m in MEASURES:
        for al in ALPHAS:
            for lab, menu in (("AS", AS_MENU), ("o_sel", OSEL_MENU)):
                ch = holm_choice(nest, menu, m, al)
                run["as_H"][(lab, m, al)] = (ch, hm[ch][0] - hm["to"][0], hm[ch][1] - hm["to"][1])
    # teste (descritivo): saídas com a porta do treino completo
    def tm(arm):
        r = arms[arm]
        return 100 * r[A], 100 * r[F], r.get("node_count")
    o, c45 = arms["trepan_original"], arms["c45"]

    def state(arm):
        r = arms[arm]
        return evaluate_global(r[A], o[A], c45[A], r[F], o[F], c45[F])["state"]
    run["test"][("G0", "-", "-")] = ("as_trepan",) + tm("as_trepan") + (state("as_trepan"),)
    for m in MEASURES:
        for base in ("to", "o05"):
            arm = ARM["r_to" if base == "to" else "r_o05"] if r_decision(full, base, m) else ARM[base]
            run["test"][(f"R({base})", m, "-")] = (arm,) + tm(arm) + (state(arm),)
        for al in ALPHAS:
            for lab, menu in (("AS", AS_MENU), ("o_sel", OSEL_MENU)):
                arm = ARM[holm_choice(full, menu, m, al)]
                run["test"][(lab, m, al)] = (arm,) + tm(arm) + (state(arm),)
    return run


# ------------------------------------------------------------------------------------------------ relatório
def report(out: Path) -> str:
    units = _load(out)
    runs = [per_run(n, s, a) for (n, s), a in sorted(units.items()) if "porta_d1" in a]
    L = ["# Diagnóstico da porta D1 — relatório reconstruído só dos brutos (observed_only, DEV)", "",
         f"Execuções: {len(runs)} de 60. Integridade dos brutos (UNIT_SHA256): OK.", "",
         "Unidade de inferência = dataset/configuração (média sobre seeds); IC 95 % bootstrap percentil sobre unidades (10 000, semente 0); "
         "sinais −/+/0 por unidade. Valores em pp. Escolhas de medida e de α: só com H (§5).", ""]

    def unit_means(rows, f):
        by = {}
        for r in rows:
            v = f(r)
            if v is not None and np.isfinite(v):
                by.setdefault(r["unit"], []).append(v)
        return [float(np.mean(v)) for v in by.values()]

    def line(label, vals):
        if not vals:
            return f"| {label} | — | — | — | 0 |"
        lo, hi = _boot(vals)
        return (f"| {label} | {np.mean(vals):+.2f} | [{lo:+.2f}; {hi:+.2f}] | "
                f"{sum(v < 0 for v in vals)}/{sum(v > 0 for v in vals)}/{sum(v == 0 for v in vals)} | {len(vals)} |")

    # elegibilidade / verificação de manipulação
    L += ["## Elegibilidade (z ≥ 2)", "", "| estrato | execuções | elegíveis (treino completo) | elegíveis (T₁) |", "|---|---|---|---|"]
    for s in STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        L.append(f"| {s} | {len(rr)} | {sum(r['elig_full'] for r in rr)} | {sum(r['elig_t1'] for r in rr)} |")
    syn = [r for r in runs if r["stratum"] != "real"]
    if syn:
        frac = sum(r["elig_full"] for r in syn) / len(syn)
        L += ["", f"Verificação de manipulação (sintético, ≥ 80 % elegíveis): {100 * frac:.0f} % → "
              f"{'VÁLIDO' if frac >= 0.8 else 'INVÁLIDO (reporta-se; não se afina o gerador)'}", ""]

    # P1: viés (estimativa aninhada − realizado em H), por medida
    L += ["## P1 — viés da estimativa da porta (Δ̂ em T₁ − Δ realizado em H)", "",
          "| estrato | pares | medida | métrica | média | IC 95 % | sinais −/+/0 | unidades |", "|---|---|---|---|---|---|---|---|"]
    bias = {}
    for s in STRATA:
        for track in ("R", "AS", "todos"):
            for m in MEASURES:
                rr = [r for r in runs if r["stratum"] == s]
                for met in ("fid", "acc"):
                    f = (lambda r, m=m, met=met, track=track: _mean_or_none(
                        [p[f"est_{met}"] - p[f"H_{met}"] for p in r["pairs"] if p["m"] == m and (track == "todos" or p["track"] == track)]))
                    vals = unit_means(rr, f)
                    if track == "todos" and met == "fid":
                        bias[(s, m)] = vals
                    L.append(line(f"{s} | {track} | {MNAME[m]} | {met}", vals))
    L.append("")

    # P2: discriminação (trilha R) e Spearman (todos os pares)
    from scipy.stats import spearmanr
    L += ["## P2 — discriminação (trilha R: Δ_H acc+fid das aceites − rejeitadas) e Spearman(Δ̂, Δ_H)", "",
          "| estrato | medida | aceites | rejeitadas | discriminação | Spearman (todos os pares) |", "|---|---|---|---|---|---|"]
    disc = {}
    for s in STRATA:
        for m in MEASURES:
            pr = [p for r in runs if r["stratum"] == s for p in r["pairs"] if p["m"] == m]
            acc = [p["H_acc"] + p["H_fid"] for p in pr if p["track"] == "R" and p["accept"] is True]
            rej = [p["H_acc"] + p["H_fid"] for p in pr if p["track"] == "R" and p["accept"] is False]
            dsc = (np.mean(acc) - np.mean(rej)) if acc and rej else float("nan")
            rho = spearmanr([p["est_acc"] + p["est_fid"] for p in pr], [p["H_acc"] + p["H_fid"] for p in pr]).statistic if len(pr) > 2 else float("nan")
            disc[(s, m)] = (dsc, rho)
            L.append(f"| {s} | {MNAME[m]} | {len(acc)} | {len(rej)} | {dsc:+.2f} | {rho:+.2f} |")
    L.append("")

    # regra da medida (§5)
    ok = [m for m in MEASURES if all(np.isfinite(disc[(s, m)][0]) and disc[(s, m)][0] > 0 and disc[(s, m)][1] > 0 for s in STRATA)]
    score = {m: np.mean([abs(np.mean(bias[(s, m)])) for s in STRATA if bias[(s, m)]]) for m in ok}
    chosen = None
    if ok:
        best = min(score.values())
        tied = [m for m in ok if abs(score[m] - best) < 1e-12]
        chosen = "V" if "V" in tied else tied[0]
    L += ["**Regra da medida (§5):** " + (f"escolhida {MNAME[chosen]} (|viés| fid médio {score[chosen]:.2f} pp; candidatas com "
                                          f"discriminação > 0 em todos os estratos: {', '.join(MNAME[m] for m in ok)})" if chosen else
                                          "nenhuma medida discrimina em todos os estratos ⇒ a porta não se altera"), ""]

    # P3/P4: atribuição em H
    L += ["## P3/P4 — atribuição ontológica em H (R − referência)", "", "| estrato | comparação | métrica | média | IC 95 % | sinais −/+/0 | unidades |",
          "|---|---|---|---|---|---|---|"]
    for s in STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        for key in rr[0]["attr"] if rr else []:
            for i, met in enumerate(("acc", "fid")):
                L.append(line(f"{s} | {key} | {met}", unit_means(rr, lambda r, key=key, i=i: r["attr"][key][i])))
    L.append("")

    # α da AS (§5) e P5
    L += ["## AS e o_sel em H (saída − TO), por medida e α", "", "| estrato | sistema | medida | α | métrica | média | IC 95 % | sinais | unidades |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        for m in MEASURES:
            for al in ALPHAS:
                for lab in ("AS", "o_sel"):
                    for i, met in enumerate(("acc", "fid")):
                        L.append(line(f"{s} | {lab} | {MNAME[m]} | {al} | {met}",
                                      unit_means(rr, lambda r, k=(lab, m, al), i=i: r["as_H"][k][i + 1])))
    L.append("")
    if chosen:
        def agg(al, i):
            return [np.mean(unit_means([r for r in runs if r["stratum"] == s], lambda r, i=i: r["as_H"][("AS", chosen, al)][i])) for s in STRATA]
        tot = {al: np.mean([a + b for a, b in zip(agg(al, 1), agg(al, 2))]) for al in ALPHAS}
        nonneg = all(v >= 0 for v in agg("0.10", 1) + agg("0.10", 2))
        al_ch = "0.10" if (tot["0.10"] > tot["0.05"] and nonneg) else "0.05"
        L += [f"**Regra do α (§5, medida {MNAME[chosen]}):** α = 0,05 → {tot['0.05']:+.2f}; α = 0,10 → {tot['0.10']:+.2f} "
              f"(médias ≥ 0 em todos os estratos com 0,10: {'sim' if nonneg else 'não'}) ⇒ **α = {al_ch.replace('.', ',')}**.", ""]
        L += ["P5 (AS − o_sel em H, medida e α escolhidos):", "", "| estrato | métrica | média | IC 95 % | sinais | unidades |", "|---|---|---|---|---|---|"]
        for s in STRATA:
            rr = [r for r in runs if r["stratum"] == s]
            for i, met in enumerate(("acc", "fid")):
                L.append(line(f"{s} | {met}", unit_means(rr, lambda r, i=i: r["as_H"][("AS", chosen, al_ch)][i + 1] - r["as_H"][("o_sel", chosen, al_ch)][i + 1])))
        L.append("")

    # teste: descritivo (estados e nós)
    L += ["## Teste (descritivo; nunca usado em escolhas): estados de `evaluate_global` e nós", "",
          "| estrato | sistema | medida | α | estados | nós (média) | saídas |", "|---|---|---|---|---|---|---|"]
    keys = sorted({k for r in runs for k in r["test"]})
    for s in STRATA:
        rr = [r for r in runs if r["stratum"] == s]
        for k in keys:
            st, nodes, outs = {}, [], {}
            for r in rr:
                arm, _, _, nc, state = r["test"][k]
                st[state] = st.get(state, 0) + 1
                outs[arm] = outs.get(arm, 0) + 1
                if nc is not None:
                    nodes.append(nc)
            L.append(f"| {s} | {k[0]} | {MNAME.get(k[1], '-')} | {k[2]} | " + ", ".join(f"{a} {b}" for a, b in sorted(st.items())) +
                     f" | {np.mean(nodes):.1f} | " + ", ".join(f"{a} {b}" for a, b in sorted(outs.items())) + " |")
    text = "\n".join(L) + "\n"
    (out / "REPORT.md").write_text(text, encoding="utf-8")
    return text


def _mean_or_none(v):
    return float(np.mean(v)) if v else None
