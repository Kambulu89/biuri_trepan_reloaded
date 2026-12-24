"""Relatório 4.2, reconstruído só dos brutos; hipóteses, ordem e consequências são as das §§5–6 do pré-registo."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from validation.benchmark.eval_v4_42 import ARMS, BASELINES, F2_BALANCED, F2_SKEWED, N_PERM, STUDIES, cfg_name, tasks, unit_dir
from validation.benchmark.report_p3_v2 import stratified
from validation.benchmark.report_v4_41a import _boot_ci

MARGIN = 1.0                                     # pp, em L2 (balanced accuracy) e em F3
ACC, FID, BA = 0, 1, 2
EQ, SK = (tuple(cfg_name("f2", c) for c in g) for g in (F2_BALANCED, F2_SKEWED))
PERMS = tuple(f"R_perm{m}" for m in range(N_PERM["f1"]))
# família → [(hipótese, estudo, configurações ou None, braço, referências, regra)], pela ordem fixa
FAMILIES = {
    "Folhas": [("L1", "f2", EQ, "base", ("g3a_s",), "gain"), ("L2", "f2", SK, "base", ("g3a_s",), "guard"), ("L3", "f2", None, "base", ("base_v1",), "gain")],
    "O_soft": [("S1", "f2", None, "base", ("g3a_l",), "gain")],
    "Ontologia": [("R1", "f1", None, "R", PERMS, "gain"), ("R2", "f1", None, "R", ("base",), "gain"), ("R3", "f1", None, "R", ("R_mlp",), "gain")],
    "5a": [("C1", "f1", None, "R_mlp", ("base",), "gain")],
}
NONINFERIORITY = {"leaf": ("base", "g3a_s"), "soft": ("base", "g3a_l"), "owl": ("R", "base"), "mlp": ("R_mlp", "base")}


def load(root: Path, study: str):
    out = []
    for idx in sorted((Path(root) / "raw" / study).glob("*/seed*/UNIT_SHA256.json")):
        body = (idx.parent / "result.json").read_bytes()
        if hashlib.sha256(body).hexdigest() != json.loads(idx.read_text(encoding="utf-8"))["result.json"]:
            raise RuntimeError(f"bruto alterado: {idx.parent}")
        out.append(json.loads(body))
    return out


def scores(rec) -> dict:
    """braço → (accuracy, fidelidade, balanced accuracy), em %; accuracy e BA contra os rótulos reais."""
    a = lambda s: np.array(s.split(","), dtype=int)
    y, o = a(rec["y_true"]), a(rec["oracle_pred"])
    masks = [y == c for c in np.unique(y)]
    out = {}
    for k, p in rec["predictions"].items():
        p = a(p)
        out[k] = 100 * np.array([np.mean(p == y), np.mean(p == o), np.mean([np.mean(p[m] == y[m]) for m in masks])])
    return out


def missing(root, study):
    return [f"{cfg_name(s, c)}:{seed}" for s, c, seed in tasks(study) if not (unit_dir(root, s, cfg_name(s, c), seed) / "UNIT_SHA256.json").exists()]


def contrast(recs, arm, refs, configs=None):
    out = {}
    for r in recs:
        if configs is None or r["unit"] in configs:
            s = r["_scores"]
            out.setdefault(r["unit"], []).append(s[arm] - np.mean([s[a] for a in refs], axis=0))
    return {c: np.array(v) for c, v in out.items()}


def passes(stat, rule) -> bool:
    if rule == "guard":
        return bool(stat["lcb"][BA] > -MARGIN and stat["lcb"][FID] > 0)
    return bool(stat["lcb"][ACC] > 0 and stat["lcb"][FID] > 0)


def family(data, name):
    """[(hipótese, contraste, estatística, testada, suportada)] pela ordem fixa: só se testa se a anterior passou."""
    out, gate = [], True
    for h, study, configs, arm, refs, rule in FAMILIES[name]:
        st = stratified(contrast(data[study], arm, refs, configs))
        ok = gate and passes(st, rule)
        out.append((h, f"{arm} − {'permutada (média de 3)' if refs == PERMS else refs[0]}", st, gate, ok))
        gate = ok
    return out


def noninferiority(recs, arm, ref):
    """F3, em H: média por dataset e IC 95 % bootstrap sobre os datasets."""
    by = contrast(recs, arm, (ref,))
    v = np.array([x.mean(axis=0) for x in by.values()])
    ci = [_boot_ci(list(v[:, i])) for i in (ACC, FID)]
    return {"units": dict(zip(by, v)), "mean": v.mean(axis=0), "ci": ci, "ok": all(lo > -MARGIN for lo, _ in ci)}


def consequences(ok, ni) -> dict:
    keep = "a não-inferioridade em F3 falha → não entra na base, mesmo que ganhe no sintético"
    if not ok["L1"]:
        leaf = "L1 não suportada → disponíveis, desligadas"
    elif not ni["leaf"]:
        leaf = keep
    else:
        leaf = "entram na base v4, nos dois lados" + ("" if ok["L2"] else ", só com desequilíbrio < 3:1; acima ficam desligadas, como na E5")
    if not ok["L3"]:
        leaf += ". L3 não suportada: não se afirma que a v2 supera a v1"
    soft = ("entra na base v4, nos dois lados" if ok["S1"] and ni["soft"] else keep if ok["S1"] else "S1 não suportada → fica desligado")
    if not (ok["R1"] and ok["R2"]):
        owl = "R1 ou R2 não suportada → 3b mantém o estado da 4.1-c; sobre a base completa o ganho não ficou demonstrado"
    elif not ok["R3"]:
        owl = "R3 não suportada → há ganho sobre a base, mas não além dos conceitos do MLP"
    elif not ni["owl"]:
        owl = keep
    else:
        owl = "o ganho ontológico mantém-se sobre a base completa, neste cenário sintético"
    mlp = ("disponível como opção sem ontologia, desligada por omissão e marcada não ontológica" if ok["C1"] and ni["mlp"] else
           keep if ok["C1"] else "C1 não suportada → fica só como controlo forte")
    return {"Folhas v2": leaf, "O_soft(0,5)": soft, "Ontologia (3b)": owl, "5a": mlp}


# ---------------------------------------------------------------- texto
def _fmt(p, i):
    return f"{p['mean'][i]:+.2f} [{p['lcb'][i]:+.2f}; {p['ucb'][i]:+.2f}]"


def _contrast_table(recs, pairs, title):
    L = [f"### {title} (descritivo)", "| contraste | Δacc pp | Δfid pp | Δbalanced acc pp |", "|---|---|---|---|"]
    for a, b in pairs:
        p = stratified(contrast(recs, a, (b,)))
        L.append(f"| {a} − {b} | {_fmt(p, ACC)} | {_fmt(p, FID)} | {_fmt(p, BA)} |")
    return L + [""]


def _by_config(recs, arm, ref):
    L = [f"### {arm} − {ref} por configuração (descritivo)", "| configuração | execuções | Δacc pp | Δfid pp | Δbalanced acc pp |", "|---|---|---|---|---|"]
    for u, v in contrast(recs, arm, (ref,)).items():
        p = stratified({u: v})
        L.append(f"| {u} | {len(v)} | {_fmt(p, ACC)} | {_fmt(p, FID)} | {_fmt(p, BA)} |")
    return L + [""]


def _arms_table(recs, study):
    L = ["### Braços (médias, descritivo)", "| braço | acc | fid | balanced acc | nós | literais | cortes oblíquos | folhas lineares | bloqueadas | rejeitadas pela guarda | prior corrigido |",
         "|" + "---|" * 11]
    for a in BASELINES + ARMS[study]:
        s = np.mean([r["_scores"][a] for r in recs], axis=0)
        t = [r["trees"].get(a, {}) for r in recs]
        mean = lambda v: f"{np.mean(v):.1f}" if v else "–"
        m = lambda k: mean([x[k] for x in t if x.get(k) is not None])
        leaf = lambda k: mean([x["leaf_audit"][k] for x in t if x.get("leaf_audit", {}).get(k) is not None])
        nodes = m("nodes") if a in ARMS[study] else mean([r["rows"][a]["node_count"] for r in recs if r["rows"][a].get("node_count") is not None])
        L.append(f"| {a} | {s[ACC]:.2f} | {s[FID]:.2f} | {s[BA]:.2f} | {nodes} | {m('literals')} | {m('oblique_splits')} | {leaf('leaves_linear')} | "
                 f"{leaf('linear_blocked_by_support')} | {leaf('guard_rejected')} | {leaf('prior_corrected')} |")
    return L + [""]


def _mechanisms(recs):
    def origins(arm):
        c = Counter(o for r in recs for o in (r["trees"][arm].get("v4_oblique_audit") or {}).get("final_origins", []))
        return ", ".join(f"{k} {v}" for k, v in sorted(c.items())) or "nenhum"
    con = [r["trees"]["R_mlp"]["v4_concepts_audit"] for r in recs]
    z = [r["controls"]["z"] for r in recs]
    return [f"Origem dos cortes oblíquos finais: R {origins('R')}; R_mlp {origins('R_mlp')}; permutada {origins('R_perm0')}.",
            f"5a: encontrou conceitos em {sum(bool(c['groups']) for c in con)}/{len(con)} execuções; consultas extra ao oráculo, em média {np.mean([c['oracle_rows'] for c in con]):.0f}.",
            f"z da ontologia correta: média {np.mean(z):+.2f}; z < 2 em {sum(v < 2 for v in z)}/{len(z)} (só se reporta).", ""]


def _hierarchy(recs):
    from core.hierarchy_contract import evaluate_global
    st, mlp = Counter(), 0
    for r in recs:
        s = {k: v / 100 for k, v in r["_scores"].items()}
        x, o, c = s["R"], s["trepan_original"], s["c45"]
        st[evaluate_global(x[ACC], o[ACC], c[ACC], x[FID], o[FID], c[FID])["state"]] += 1
        mlp += bool(s["mlp_original"][ACC] >= x[ACC])
    return [f"Hierarquia conjunta com R como Reloaded (todas as {len(recs)} unidades): " + ", ".join(f"{k} {v}" for k, v in sorted(st.items()))
            + f". MLP ≥ R em accuracy: {mlp}/{len(recs)}.", ""]


def report(root: Path) -> str:
    out = ["# Campanha DEV 4.2 — relatório (reconstruído só dos brutos)", ""]
    miss = {s: missing(root, s) for s in STUDIES}
    if any(miss.values()):                           # sem análises intermédias (§6)
        return "\n".join(out + [f"{s.upper()}: {len(tasks(s)) - len(m)} de {len(tasks(s))}." for s, m in miss.items()]
                         + ["", "INCOMPLETO: nenhum resultado calculado."])
    data = {s: load(root, s) for s in STUDIES}
    for recs in data.values():
        for r in recs:
            r["_scores"] = scores(r)
    ok = {}
    out += ["## Hipóteses", "| família | hipótese | contraste | Δacc pp [limites unilaterais 95 %] | Δfid pp | Δbalanced acc pp | resultado |", "|" + "---|" * 7]
    for name in FAMILIES:
        for h, label, st, tested, passed in family(data, name):
            ok[h] = passed
            out.append(f"| {name} | {h} | {label} | {_fmt(st, ACC)} | {_fmt(st, FID)} | {_fmt(st, BA)} | "
                       + ("suportada" if passed else "não suportada" if tested else "não testada (descritivo)") + " |")
    out += ["", "L2 decide-se por balanced accuracy (não inferior, −1 pp) e fidelidade; as outras por accuracy e fidelidade.", "",
            "## F3: não-inferioridade em H (4 datasets já observados; nunca confirmatório)", "| contraste | Δacc pp [IC 95 %] | Δfid pp | não inferior (−1 pp) |",
            "|---|---|---|---|"]
    ni = {}
    for k, (a, b) in NONINFERIORITY.items():
        p = noninferiority(data["f3"], a, b)
        ni[k] = p["ok"]
        f = lambda i: f"{p['mean'][i]:+.2f} [{p['ci'][i][0]:+.2f}; {p['ci'][i][1]:+.2f}]"
        out.append(f"| {a} − {b} | {f(ACC)} | {f(FID)} | {'sim' if p['ok'] else 'não'} |")
    out += ["", "## Consequências (§6)"] + [f"- **{k}:** {v}" for k, v in consequences(ok, ni).items()]
    steps = [("g3a", "g"), ("g3a_s", "g3a"), ("base", "g3a_s")]
    for s, title in (("f1", "F1: conceitos invisíveis à correlação"), ("f2", "F2: equilibrado, desequilibrado e multiclasse"), ("f3", "F3: dados reais DEV, em H")):
        recs = data[s]
        out += ["", f"## {title} ({len(recs)} execuções)", ""] + _arms_table(recs, s) + _contrast_table(recs, steps, "Efeito acumulado por passo")
        if s == "f2":
            out += _by_config(recs, "base", "g3a_s") + _by_config(recs, "base", "base_v1") + _by_config(recs, "base", "g3a_l")
        else:
            out += _contrast_table(recs, [("r3b", "g3a")], "Ontologia sem os outros mecanismos") + _by_config(recs, "R", "base") + _mechanisms(recs) + _hierarchy(recs)
    out += ["Quatro famílias a 5 %, sem correção entre famílias. F1 mostra o que acontece quando a ontologia é a estrutura real; não demonstra ganho em dados reais."]
    return "\n".join(out)
