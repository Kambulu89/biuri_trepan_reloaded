"""Relatório 4.4, reconstruído só dos brutos; hipóteses, ordem e consequências são as das §§5 e 7 do pré-registo. Unidade de inferência = dataset."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, t as student

from validation.benchmark.eval_v4_44 import ARMS, BASELINES, DATASETS, PERMS, SEEDS, check_freeze, tasks, unit_dir
from validation.benchmark.report_v4_41a import _boot_ci
from validation.benchmark.report_v4_42 import load, scores

ALPHA, MARGIN = 0.05, 1.0                        # margem em pp (S1)
ACC, FID, BA = 0, 1, 2
# família → [(hipótese, braço, referências, regra)], pela ordem fixa: só se testa se a anterior passou
HYPOTHESES = {"p": [("P1", "base_v4", ("trepan_original",), "gain"), ("P2", "base_v4", ("c45",), "gain")],
              "s": [("S1", "v4_owl", ("base_v4",), "noninferior"), ("S2", "v4_owl", PERMS, "gain"), ("S3", "v4_owl", ("base_v4",), "gain")]}


def wilcoxon_p(d) -> float:
    """Wilcoxon de sinais unilateral exato (H1: > 0) por enumeração das trocas de sinal. Os zeros entram na ordenação e não somam (Pratt)."""
    d = np.round(np.asarray(d, dtype=float), 9)
    rank = np.round(2 * rankdata(np.abs(d))).astype(int)         # postos médios × 2: inteiros
    dist = np.zeros(rank.sum() + 1)
    dist[0], total = 1.0, 0
    for r in rank[d != 0]:
        dist[r:total + r + 1] += dist[:total + 1].copy()
        total += r
    return float(dist[rank[d > 0].sum():].sum() / 2.0 ** np.count_nonzero(d))


def lower_limit(d) -> float:
    d = np.asarray(d, dtype=float)
    return float(d.mean() - student.ppf(1 - ALPHA, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))


def by_dataset(recs, arm, refs):
    """dataset × (accuracy, fidelidade, BA): média das sementes da diferença emparelhada, em pp."""
    out = {}
    for r in recs:
        s = r["_scores"]
        out.setdefault(r["unit"], []).append(s[arm] - np.mean([s[a] for a in refs], axis=0))
    return np.array([np.mean(out[d], axis=0) for d in DATASETS])


def family_tests(recs, family):
    out, gate = [], True
    for h, arm, refs, rule in HYPOTHESES[family]:
        v = by_dataset(recs, arm, refs)
        p, low = [wilcoxon_p(v[:, i]) for i in (ACC, FID)], [lower_limit(v[:, i]) for i in (ACC, FID)]
        ok = all(x > -MARGIN for x in low) if rule == "noninferior" else all(x <= ALPHA for x in p)
        out.append({"h": h, "label": f"{arm} − {'permutada (média de 3)' if refs == PERMS else refs[0]}", "rule": rule, "v": v, "p": p, "low": low,
                    "tested": gate, "ok": gate and ok})
        gate = gate and ok
    return out


def consequence(tests, family) -> str:
    ok = [t["ok"] for t in tests]
    if family == "s":
        return ("há ganho da ontologia em dados reais, além de melhorar a base v4" if all(ok)
                else "ganho da ontologia não demonstrado; a 3b continua opção desligada")
    if all(ok):
        return "a base v4 supera o TREPAN Original e o C4.5 nestes 12 datasets; o ganho não é ontológico e não confirma a hierarquia com OWL"
    return ("a base v4 supera o TREPAN Original; a superioridade sobre o C4.5 não ficou demonstrada" if ok[0]
            else "superioridade sobre o TREPAN Original não sustentada; P2 passa a descritiva")


def _hierarchy(recs):
    from core.hierarchy_contract import evaluate_global
    n = Counter()
    for r in recs:
        x, o, c = (r["_scores"][a] / 100 for a in ("v4_owl", "trepan_original", "c45"))
        n[evaluate_global(x[ACC], o[ACC], c[ACC], x[FID], o[FID], c[FID])["state"]] += 1
    return f"Hierarquia conjunta com `v4_owl` (todas as {len(recs)} unidades, descritivo): " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())) + "."


def report(root: Path, family: str) -> str:
    frozen = check_freeze(family)
    if family == "p":
        check_freeze("s")                            # D44-d: P fica fechada até as ontologias estarem congeladas
    head = [f"# Confirmação 4.4, família {family.upper()} (reconstruída só dos brutos)", ""]
    todo = tasks(family)
    miss = [t for t in todo if not (unit_dir(root, *t) / "UNIT_SHA256.json").exists()]
    if miss:                                         # sem análises intermédias (§7)
        return "\n".join(head + [f"{len(todo) - len(miss)} de {len(todo)} unidades.", "", "INCOMPLETO: nenhum resultado calculado."])
    recs = load(root, family)
    if {(r["unit"], r["seed"]) for r in recs} != {(d, s) for _, d, s in todo} or len(recs) != len(todo) or {r["freeze_sha256"] for r in recs} != {frozen}:
        raise RuntimeError("os brutos não correspondem ao desenho congelado")
    for r in recs:
        r["_scores"] = scores(r)
    tests = family_tests(recs, family)
    L = head + [f"{len(recs)} unidades: {len(DATASETS)} datasets × {len(SEEDS)} sementes, teste externo.", "", "## Hipóteses",
                "| hipótese | contraste | Δacc pp [IC 95 % bootstrap] | p | Δfid pp [IC 95 %] | p | limites inferiores acc / fid | datasets ganhos acc / fid | resultado |", "|" + "---|" * 9]
    for t in tests:
        f = lambda i: "{:+.2f} [{:+.2f}; {:+.2f}]".format(t["v"][:, i].mean(), *_boot_ci(list(t["v"][:, i])))
        L.append(f"| {t['h']} | {t['label']} | {f(ACC)} | {t['p'][ACC]:.4f} | {f(FID)} | {t['p'][FID]:.4f} | {t['low'][ACC]:+.2f} / {t['low'][FID]:+.2f} | "
                 f"{int((t['v'][:, ACC] > 0).sum())} / {int((t['v'][:, FID] > 0).sum())} | "
                 + ("suportada" if t["ok"] else "não suportada" if t["tested"] else "não testada (descritivo)") + " |")
    L += ["", f"**Consequência (§7):** {consequence(tests, family)}.", "", "S1 decide-se pelos limites inferiores (> −1 pp); as outras pelos p (≤ 0,05), nas duas métricas.", "",
          "## Por dataset (média das sementes, descritivo): accuracy / fidelidade, %", "| dataset | " + " | ".join(BASELINES + ARMS[family]) + " |",
          "|" + "---|" * (1 + len(BASELINES + ARMS[family]))]
    for d in DATASETS:
        m = {a: np.mean([r["_scores"][a] for r in recs if r["unit"] == d], axis=0) for a in BASELINES + ARMS[family]}
        L.append(f"| {d} | " + " | ".join(f"{v[ACC]:.2f} / {v[FID]:.2f}" for v in m.values()) + " |")
    row = lambda r, a, k: r["rows"][a].get(k)
    L += ["", "## Métricas complementares (médias sobre todas as unidades, descritivo)", "| braço | balanced accuracy | precision macro | recall macro | macro-F1 | nós | literais |", "|" + "---|" * 7]
    for a in BASELINES + ARMS[family]:
        q = [[row(r, a, k) for r in recs] for k in ("precision_macro_real_labels", "recall_macro_real_labels", "macro_f1_real_labels", "node_count")]
        q = [f"{np.mean(v) * (100 if i < 3 else 1):.2f}" if all(x is not None for x in v) else "–" for i, v in enumerate(q)]
        lit = [r["trees"].get(a, {}).get("literals") for r in recs]
        L.append(f"| {a} | {np.mean([r['_scores'][a][BA] for r in recs]):.2f} | " + " | ".join(q) + " | " + (f"{np.mean(lit):.1f}" if all(x is not None for x in lit) else "–") + " |")
    top = sum(bool(r["_scores"]["mlp_original"][ACC] >= r["_scores"][ARMS[family][min(1, len(ARMS[family]) - 1)]][ACC]) for r in recs)
    L += ["", f"MLP ≥ {ARMS[family][min(1, len(ARMS[family]) - 1)]} em accuracy: {top}/{len(recs)}."]
    if family == "s":
        L += ["", _hierarchy(recs), "", "A família S tem o seu próprio 5 %, separado da família P."]
    return "\n".join(L)
