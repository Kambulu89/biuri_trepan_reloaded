"""Relatório 4.1-c, reconstruído só dos brutos; todas as regras são as das §§6–7 do pré-registo."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from validation.benchmark.eval_v4_41c import ARMS, BASELINES, HOLDOUT, N_PERM, cfg_name, tasks
from validation.benchmark.report_p3_v2 import stratified
from validation.benchmark.report_v4_41a import _boot_ci

NAME = {"o_gmm": "O_gmm", "g_3a": "+3a", "g_3b": "+3b", "g_1b": "+1b"}
PERM3B, PERM1B = tuple(f"g_3b_perm{m}" for m in range(N_PERM)), tuple(f"g_1b_perm{m}" for m in range(N_PERM))
# família → (estudo, braço, SESOI, [(hipótese, descrição, [referências; todas têm de passar])])
FAMILIES = {
    "3b": ("e1", "g_3b", 2.0, [("B1", "permutada (média de 3)", [PERM3B]), ("B2", "O_gmm", [("o_gmm",)]),
                              ("B3", "aleatória; Spearman", [("g_3b_rand",), ("g_3b_spearman",)]),
                              ("B4", "grupos pelas derivadas do MLP", [("g_3b_oracle",)]), ("B5", "procura livre (+3a)", [("g_3a",)])]),
    "3a": ("e1", "g_3a", 2.0, [("A1", "O_gmm", [("o_gmm",)])]),
    "1b": ("e2", "g_1b", 1.0, [("P1", "O_gmm", [("o_gmm",)]), ("P2", "permutada (média de 3)", [PERM1B]),
                              ("P3", "restrições aprendidas", [("g_1b_learned",)])]),
}
NI_MARGIN = 1.0


def load(root: Path, study: str):
    out = []
    for p in sorted((Path(root) / "raw" / study).glob("*/seed*.json")):
        body = p.read_bytes()
        if hashlib.sha256(body).hexdigest() != p.with_suffix(".sha256").read_text().strip():
            raise RuntimeError(f"bruto alterado: {p}")
        out.append(json.loads(body))
    return out


def scores(rec) -> dict:
    a = lambda s: np.array(s.split(","), dtype=int)
    y, o = a(rec["y_true"]), a(rec["oracle_pred"])
    return {k: np.array([100 * np.mean(a(p) == y), 100 * np.mean(a(p) == o)]) for k, p in rec["predictions"].items()}


def missing(recs, study):
    have = {(r["unit"], r["seed"]) for r in recs}
    return [f"{cfg_name(s, c)}:{seed}" for s, c, seed in tasks(study) if (cfg_name(s, c), seed) not in have]


def contrast(recs, arm, refs):
    out = {}
    for r in recs:
        s = r["_scores"]
        out.setdefault(r["unit"], []).append(s[arm] - np.mean([s[a] for a in refs], axis=0))
    return {c: np.array(v) for c, v in out.items()}


def family(recs, key):
    """[(hipótese, descrição, [estatísticas], testada, suportada)] pela ordem fixa."""
    _, arm, _, hyps = FAMILIES[key]
    out, gate = [], True
    for h, label, refs in hyps:
        st = [stratified(contrast(recs, arm, r)) for r in refs]
        ok = gate and all(p["supported"] for p in st)
        out.append((h, label, st, gate, ok))
        gate = ok
    return out


def _fmt(p, i):
    return f"{p['mean'][i]:+.2f} [{p['lcb'][i]:+.2f}; {p['ucb'][i]:+.2f}]"


def _family_section(recs, key):
    study, arm, sesoi, _ = FAMILIES[key]
    L = [f"### Família {key} ({study.upper()}): {NAME[arm]} menos…", "| hipótese | referência | Δacc pp [limites unilaterais 95 %] | Δfid pp | resultado |",
         "|---|---|---|---|---|"]
    fam = family(recs, key)
    for h, label, st, tested, ok in fam:
        for part, p in zip(label.split("; ") if len(st) > 1 else [label], st):
            L.append(f"| {h} | {part} | {_fmt(p, 0)} | {_fmt(p, 1)} | " + ("suportada" if ok else ("não suportada" if tested else "não testada (descritivo)")) + " |")
    first = fam[0][2][0] if key != "3b" else fam[1][2][0]
    big = bool(np.all(first["mean"] >= sesoi))
    note = f"médias ≥ {sesoi:g} pp nas duas métricas" if big else f"alguma média < {sesoi:g} pp"
    if np.any(first["ucb"] < sesoi):
        note += f"; efeito ≥ {sesoi:g} pp **excluído** em alguma métrica"
    L += ["", f"Contra O_gmm, face ao efeito mínimo de interesse ({sesoi:g} pp): {note}.", ""]
    return L, {h: ok for h, _, _, _, ok in fam}, first


def _by_config(recs, arm, ref, title):
    c = contrast(recs, arm, (ref,))
    L = [f"### {title} (descritivo, 10 execuções cada)", "| configuração | Δacc pp | Δfid pp | execuções > 0 (acc / fid) |", "|---|---|---|---|"]
    for u, v in c.items():
        p = stratified({u: v})
        L.append(f"| {u} | {_fmt(p, 0)} | {_fmt(p, 1)} | {(v[:, 0] > 0).sum()}/{len(v)} e {(v[:, 1] > 0).sum()}/{len(v)} |")
    return L + [""]


def _arms_table(recs, study):
    L = ["### Braços (médias, descritivo)", "| braço | acc | fid | nós | literais | cortes oblíquos |", "|---|---|---|---|---|---|"]
    for a in BASELINES + ARMS[study]:
        s = np.mean([r["_scores"][a] for r in recs], axis=0)
        t = [r["trees"].get(a, {}) for r in recs]
        m = lambda k: (lambda v: f"{np.mean(v):.1f}" if v else "–")([x[k] for x in t if x.get(k) is not None])
        nodes = m("nodes") if m("nodes") != "–" else (lambda v: f"{np.mean(v):.1f}" if v else "–")(
            [r["rows"][a]["node_count"] for r in recs if r["rows"][a].get("node_count") is not None])
        L.append(f"| {a} | {s[0]:.2f} | {s[1]:.2f} | {nodes} | {m('literals')} | {m('oblique_splits')} |")
    return L + [""]


def _hierarchy(recs, arm):
    from core.hierarchy_contract import evaluate_global
    st = Counter()
    mlp = 0
    for r in recs:
        s = {k: v / 100 for k, v in r["_scores"].items()}
        x, o, c = s[arm], s["trepan_original"], s["c45"]
        st[evaluate_global(x[0], o[0], c[0], x[1], o[1], c[1])["state"]] += 1
        mlp += bool(s["mlp_original"][0] >= x[0])
    return [f"Hierarquia global com {NAME[arm]} como Reloaded (todas as {len(recs)} unidades): " + ", ".join(f"{k} {v}" for k, v in sorted(st.items()))
            + f". MLP ≥ {NAME[arm]} em accuracy: {mlp}/{len(recs)}.", ""]


def noninferiority(recs, arm):
    """E3, em H: média por dataset, IC 95 % bootstrap sobre datasets."""
    by = {}
    for r in recs:
        s = r["_h"]
        by.setdefault(r["unit"], []).append(s[arm] - s["o_gmm"])
    v = np.array([np.mean(x, axis=0) for x in by.values()])
    ci = [_boot_ci(list(v[:, i])) for i in (0, 1)]
    return {"units": dict(zip(by, v)), "mean": v.mean(axis=0), "ci": ci, "ok": all(lo > -NI_MARGIN for lo, _ in ci)}


def report(root: Path) -> str:
    out = ["# Campanha DEV 4.1-c — relatório (reconstruído só dos brutos)", ""]
    data, ok, first = {}, {}, {}
    for st in ("e1", "e3", "e2"):
        recs = load(root, st)
        miss = missing(recs, st)
        if miss:                                     # sem análises intermédias (§9)
            out += [f"## {st.upper()}: INCOMPLETO, {len(recs)} de {len(tasks(st))}. Nenhum resultado calculado.", ""]
            continue
        for r in recs:
            r["_scores"] = scores(r)
            if st == "e3":
                r["_h"] = scores(r["trees"][HOLDOUT])
        data[st] = recs
    if "e1" in data:
        out += [f"## E1: conceitos invisíveis à correlação ({len(data['e1'])} execuções)", ""]
        for k in ("3b", "3a"):
            L, ok[k], first[k] = _family_section(data["e1"], k)
            out += L
        out += _by_config(data["e1"], "g_3b", "o_gmm", "+3b menos O_gmm por configuração")
        out += _by_config(data["e1"], "g_3b", "g_3b_oracle", "+3b menos grupos pelas derivadas do MLP, por configuração")
        out += _arms_table(data["e1"], "e1") + _hierarchy(data["e1"], "g_3b")
        rec = lambda a: np.mean([r["controls"][a][a]["owl_groups_recovered"] for r in data["e1"]])
        sup = lambda a: [frozenset(s) for r in data["e1"] for s in r["trees"][a]["v4_oblique_audit"]["final_supports"]]
        inside = lambda a: (lambda v: f"{100 * np.mean([len({j // 3 for j in s}) == 1 for s in v]):.0f} %" if v else "–")(sup(a))
        out += [f"Conceitos recuperados (de 8): Spearman {rec('g_3b_spearman'):.1f}; derivadas do MLP {rec('g_3b_oracle'):.1f}. "
                f"Cortes oblíquos dentro de um só conceito verdadeiro: +3a {inside('g_3a')}; derivadas {inside('g_3b_oracle')}; +3b {inside('g_3b')}.", ""]
    if "e3" in data:
        out += [f"## E3: dados reais DEV, em H ({len(data['e3'])} execuções; 4 datasets já observados, nunca confirmatório)", "",
                "| braço − O_gmm | Δacc pp [IC 95 %] | Δfid pp | não inferior (−1 pp) |", "|---|---|---|---|"]
        ni = {}
        for a in ("g_3a", "g_3b", "g_3b_perm0", "g_3b_oracle"):
            p = ni[a] = noninferiority(data["e3"], a)
            f = lambda i: f"{p['mean'][i]:+.2f} [{p['ci'][i][0]:+.2f}; {p['ci'][i][1]:+.2f}]"
            out.append(f"| {a} | {f(0)} | {f(1)} | {'sim' if p['ok'] else 'não'} |")
        out += ["", "| dataset | +3a Δacc / Δfid | +3b Δacc / Δfid |", "|---|---|---|"]
        for u in ni["g_3b"]["units"]:
            c = lambda a: "{:+.2f} / {:+.2f}".format(*ni[a]["units"][u])
            out.append(f"| {u} | {c('g_3a')} | {c('g_3b')} |")
        out += ["", "Teste externo (descritivo):", ""] + _arms_table(data["e3"], "e3") + _hierarchy(data["e3"], "g_3b")
        ok["e3"] = {a: ni[a]["ok"] for a in ("g_3a", "g_3b")}
    if "e2" in data:
        out += [f"## E2: restrições afirmadas na OWL ({len(data['e2'])} execuções)", ""]
        L, ok["1b"], first["1b"] = _family_section(data["e2"], "1b")
        out += L + _by_config(data["e2"], "g_1b", "o_gmm", "+1b menos O_gmm por configuração") + _arms_table(data["e2"], "e2") + _hierarchy(data["e2"], "g_1b")
        act = lambda a: np.mean([r["trees"][a]["v4_projection_audit"]["axioms_applied"] / r["trees"][a]["v4_projection_audit"]["axioms_asserted"]
                                 for r in data["e2"]])
        out += [f"Axiomas aplicados: +1b {100 * act('g_1b'):.0f} %; permutada {100 * np.mean([act(a) for a in PERM1B]):.0f} %.", ""]
    if {"e1", "e2", "e3"} <= set(data):
        out += ["## Consequências (§7)"] + [f"- **{k}:** {v}" for k, v in consequences(ok, first).items()] + [""]
    out += ["Três famílias a 5 %, sem correção entre famílias. E1 e E2 mostram o que acontece quando a ontologia é a estrutura real; não demonstram ganho em dados reais."]
    return "\n".join(out)


def consequences(ok, first) -> dict:
    b, e3 = ok["3b"], ok["e3"]
    if not (b["B1"] and b["B2"]):
        c3b = "B1 ou B2 não suportada → desligada; não segue para a 4.2"
    elif not b["B3"]:
        c3b = "B3 não suportada → disponível, desligada; não se afirma vantagem sobre grupos sem conhecimento"
    elif not b["B4"]:
        c3b = "B4 não suportada → disponível, desligada; usa a ontologia, mas não supera a engenharia convencional"
    elif not e3["g_3b"]:
        c3b = "ganha no sintético, mas a não-inferioridade em E3 falha → não entra no Reloaded"
    elif not np.all(first["3b"]["mean"] >= 2.0):
        c3b = "B1–B4 suportadas com efeito < 2 pp → disponível, desligada; decisão conjunta"
    else:
        c3b = "entra no Reloaded v4: ganho além da engenharia convencional, neste cenário sintético"
    if b["B4"] and not b["B5"]:
        c3b += ". B5 não suportada: não se mostra vantagem sobre a procura livre; o valor da OWL fica na interpretação"
    a1 = ok["3a"]["A1"]
    c3a = ("entra na base O_sel da 4.2, nos dois lados da comparação" if a1 and e3["g_3a"] else
           "A1 suportada, mas a não-inferioridade em E3 falha → não entra na base" if a1 else "A1 não suportada → desligada")
    p = ok["1b"]
    c1b = ("P1–P3 suportadas → entra no Reloaded v4 quando a OWL afirma restrições" if all(p.values()) else
           "P1 não suportada → desligada" + ("; efeito ≥ 1 pp excluído em alguma métrica" if np.any(first["1b"]["ucb"] < 1.0) else "") if not p["P1"] else
           "P1 suportada sem P2 ou P3 → disponível, desligada; não se afirma vantagem específica da ontologia")
    return {"3b": c3b, "3a": c3a, "1b": c1b}
