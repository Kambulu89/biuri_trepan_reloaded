"""Relatório da confirmação da v4.5, reconstruído só dos brutos. Hipóteses e consequências: docs/v5/PREREGISTO_CONFIRMACAO.md, §§5 e 7.

Unidade de inferência = dataset. Recusa leituras parciais.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np

from validation.benchmark.report_v4_41a import _boot_ci
from validation.benchmark.report_v4_42 import scores
from validation.benchmark.report_v4_44 import ACC, ALPHA, BA, FID, wilcoxon_p
from validation.v5.eval_confirm import ARMS, BASELINES, DATASETS, SEEDS, check_freeze, tasks, unit_dir

NEW = "v45"
GATE = ("C1", "trepan_original")                      # testa-se a 5 %; as duas seguintes só se esta passar
HOLM = (("C2", "c45"), ("C3", "base_v4"))             # entre si, correção de Holm
DESCRIPTIVE = (("v4.5 − v4 com mais nós", NEW, "v4_nodes"), ("v4 − Original", "base_v4", "trepan_original"), ("v4 − C4.5", "base_v4", "c45"),
               ("Original − C4.5", "trepan_original", "c45"))


def load(root):
    """Todas as unidades, com hash, congelamento e desenho verificados; erro se faltar alguma."""
    frozen, recs, missing = check_freeze(), [], []
    for stage, name, _n, seed in tasks():
        d = unit_dir(root, stage, name, None, seed)
        if not (d / "UNIT_SHA256.json").exists():
            missing.append(f"{name}:{seed}")
            continue
        body = (d / "result.json").read_bytes()
        if hashlib.sha256(body).hexdigest() != json.loads((d / "UNIT_SHA256.json").read_text(encoding="utf-8"))["result.json"]:
            raise SystemExit(f"bruto alterado: {d}")
        rec = json.loads(body)
        if rec["freeze_sha256"] != frozen or (rec["study"], rec["unit"], rec["seed"]) != (stage, name, seed):
            raise SystemExit(f"unidade de outro congelamento ou no sítio errado: {d}")
        recs.append(rec)
    if missing:
        raise SystemExit(f"INCOMPLETO: faltam {len(missing)} de {len(tasks())} unidades; sem leituras parciais. Ex.: {missing[:5]}")
    for r in recs:
        r["_scores"] = scores(r)
    return recs


def by_dataset(recs, arm, ref):
    """dataset × (accuracy, fidelidade, BA): média das sementes da diferença emparelhada, em pp."""
    out = {}
    for r in recs:
        out.setdefault(r["unit"], []).append(r["_scores"][arm] - r["_scores"][ref])
    return np.array([np.mean(out[d], axis=0) for d in DATASETS])


def contrast(recs, arm, ref) -> dict:
    v = by_dataset(recs, arm, ref)
    p = [wilcoxon_p(v[:, i]) for i in (ACC, FID)]
    return {"ref": ref, "v": v, "p": p, "p_joint": max(p)}     # interseção-união: só passa se passar nas duas métricas


def decide(p_gate, p_holm):
    """(porta passa, [hipóteses de Holm que passam])."""
    if p_gate > ALPHA:
        return False, [False] * len(p_holm)
    ok, alive = [False] * len(p_holm), True
    for k, i in enumerate(np.argsort(p_holm, kind="stable")):
        alive = alive and p_holm[i] <= ALPHA / (len(p_holm) - k)
        ok[i] = bool(alive)
    return True, ok


def outcome(recs):
    tests = [dict(contrast(recs, NEW, ref), h=h) for h, ref in (GATE, *HOLM)]
    gate, rest = decide(tests[0]["p_joint"], [t["p_joint"] for t in tests[1:]])
    for t, ok, tested in zip(tests, [gate, *rest], [True] + [gate] * len(rest)):
        t.update(ok=ok, tested=tested)
    return tests


def consequence(tests) -> str:
    c1, c2, c3 = (t["ok"] for t in tests)
    if not c1:
        return "a superioridade da v4.5 sobre o TREPAN Original não ficou demonstrada; C2 e C3 passam a descritivas e a v4 continua por omissão"
    return ("a v4.5 supera o TREPAN Original nestes 16 datasets; a superioridade sobre o C4.5 " + ("ficou" if c2 else "não ficou") + " demonstrada; sobre a v4, "
            + ("ficou demonstrada e a v4.5 pode passar a versão por omissão" if c3 else "não ficou demonstrada e a v4 continua por omissão")
            + ". Nenhum destes ganhos é ontológico")


def _hierarchy(recs) -> str:
    from core.hierarchy_contract import evaluate_global
    n = Counter()
    for r in recs:
        x, o, c = (r["_scores"][a] / 100 for a in (NEW, "trepan_original", "c45"))
        n[evaluate_global(x[ACC], o[ACC], c[ACC], x[FID], o[FID], c[FID])["state"]] += 1
    return f"Cinco condições da hierarquia com a v4.5 **sem ontologia** (todas as {len(recs)} unidades; não avalia o requisito com OWL): " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())) + "."


def chain(recs, d):
    """(MLP ≥ v4.5, v4.5 > Original, Original > C4.5) em accuracy, com as médias das sementes do dataset."""
    m, v, o, c = (np.mean([r["_scores"][a][ACC] for r in recs if r["unit"] == d]) for a in ("mlp_original", NEW, "trepan_original", "c45"))
    return bool(m >= v), bool(v > o), bool(o > c)


def _per_dataset(recs):
    """Cadeia, balanced accuracy, macro-F1 e nós por dataset; descritivo."""
    arms, yes = ("c45", "trepan_original", "base_v4", NEW), lambda b: "sim" if b else "não"
    mean = lambda v, k, nd: f"{k * np.mean(v):.{nd}f}" if all(x is not None for x in v) else "–"
    links = {d: chain(recs, d) for d in DATASETS}
    L = ["", "## Cadeia MLP ≥ v4.5 > Original > C4.5 em accuracy, por dataset (descritivo)", "| dataset | MLP ≥ v4.5 | v4.5 > Original | Original > C4.5 | cadeia completa |",
         "|" + "---|" * 5]
    L += [f"| {d} | " + " | ".join(map(yes, (*x, all(x)))) + " |" for d, x in links.items()]
    L += [f"| **total de {len(links)}** | " + " | ".join(str(sum(x)) for x in zip(*((*x, all(x)) for x in links.values()))) + " |"]
    L += ["", "## Complexidade e métricas complementares por dataset: nós / balanced accuracy / macro-F1", "| dataset | " + " | ".join(arms) + " |", "|" + "---|" * 5]
    for d in DATASETS:
        q = [r for r in recs if r["unit"] == d]
        L.append(f"| {d} | " + " | ".join(" / ".join((mean([r["rows"][a].get("node_count") for r in q], 1, 1), mean([r["_scores"][a][BA] for r in q], 1, 2),
                                                     mean([r["rows"][a].get("macro_f1_real_labels") for r in q], 100, 2))) for a in arms) + " |")
    return L


def _cells(t):
    f = lambda i: "{:+.2f} [{:+.2f}; {:+.2f}]".format(t["v"][:, i].mean(), *_boot_ci(list(t["v"][:, i])))
    won = "{} / {}".format(*(int((t["v"][:, i] > 0).sum()) for i in (ACC, FID)))
    return f"{f(ACC)} | {t['p'][ACC]:.4f} | {f(FID)} | {t['p'][FID]:.4f} | {won}"


def report(root) -> str:
    recs = load(root)
    tests, arms = outcome(recs), BASELINES + ARMS
    head = "Δacc pp [IC 95 %] | p | Δfid pp [IC 95 %] | p | datasets ganhos acc / fid"
    L = ["# Confirmação da v4.5 (reconstruída só dos brutos)", "", f"{len(recs)} unidades: {len(DATASETS)} datasets × {len(SEEDS)} sementes, teste externo.", "",
         "## Hipóteses", f"| hipótese | contraste | {head} | resultado |", "|" + "---|" * 8]
    for t in tests:
        L.append(f"| {t['h']} | v4.5 − {t['ref']} | {_cells(t)} | " + ("suportada" if t["ok"] else "não suportada" if t["tested"] else "não testada (descritivo)") + " |")
    L += ["", f"**Consequência (§7):** {consequence(tests)}.", "", "## Contrastes descritivos (não decidem nada)", f"| contraste | {head} |", "|" + "---|" * 6]
    L += [f"| {label} | {_cells(contrast(recs, a, b))} |" for label, a, b in DESCRIPTIVE]
    L += ["", "## Por dataset (média das sementes): accuracy / fidelidade, %", "| dataset | " + " | ".join(arms) + " |", "|" + "---|" * (1 + len(arms))]
    for d in DATASETS:
        m = [np.mean([r["_scores"][a] for r in recs if r["unit"] == d], axis=0) for a in arms]
        L.append(f"| {d} | " + " | ".join(f"{v[ACC]:.2f} / {v[FID]:.2f}" for v in m) + " |")
    L += _per_dataset(recs)
    L += ["", "## Métricas complementares (médias sobre todas as unidades)", "| braço | balanced accuracy | precision macro | recall macro | macro-F1 | nós | segundos |", "|" + "---|" * 7]
    for a in arms:
        q = [[r["rows"][a].get(k) for r in recs] for k in ("precision_macro_real_labels", "recall_macro_real_labels", "macro_f1_real_labels", "node_count")]
        q = [f"{np.mean(v) * (100 if i < 3 else 1):.2f}" if all(x is not None for x in v) else "–" for i, v in enumerate(q)]
        sec = [r["trees"].get(a, {}).get("seconds") for r in recs]
        L.append(f"| {a} | {np.mean([r['_scores'][a][BA] for r in recs]):.2f} | " + " | ".join(q) + " | " + (f"{np.mean(sec):.0f}" if all(x is not None for x in sec) else "–") + " |")
    top = sum(bool(r["_scores"]["mlp_original"][ACC] >= r["_scores"][NEW][ACC]) for r in recs)
    return "\n".join(L + ["", f"MLP ≥ v4.5 em accuracy: {top}/{len(recs)}.", "", _hierarchy(recs)])
