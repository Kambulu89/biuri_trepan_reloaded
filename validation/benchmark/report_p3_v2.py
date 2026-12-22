"""Relatório P3-v2, reconstruído só dos brutos; todas as regras são as das §§5–6 do pré-registo."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from validation.benchmark.eval_p3_v2 import GRID, PERM_ARMS, SEEDS, unit_name

SESOI = 2.0                                     # pp
SECONDARY = (("trepan_original", "Original equivalente"), ("r_to_randc", "grupos aleatórios"), ("r_to_conv", "engenharia convencional"))


def load(root: Path):
    recs = []
    for p in sorted((Path(root) / "raw").glob("*/seed*.json")):
        body = p.read_bytes()
        if hashlib.sha256(body).hexdigest() != p.with_suffix(".sha256").read_text().strip():
            raise RuntimeError(f"bruto alterado: {p}")
        r = json.loads(body)
        if r["seed"] in SEEDS and tuple(r["config"]) in GRID:
            recs.append(r)
    return recs


def scores(rec):
    a = lambda s: np.frombuffer(s.encode(), dtype=np.uint8)
    y, o = a(rec["y_true"]), a(rec["oracle_pred"])
    return {k: (100 * float(np.mean(a(p) == y)), 100 * float(np.mean(a(p) == o))) for k, p in rec["predictions"].items()}


def contrast(recs, ref_arms):
    """configuração → matriz (execuções × [Δacc, Δfid]) de r_to − média dos braços de referência."""
    out = {c: [] for c in GRID}
    for r in recs:
        s = scores(r)
        out[tuple(r["config"])].append(np.array(s["r_to"]) - np.mean([s[a] for a in ref_arms], axis=0))
    return {c: np.array(v) for c, v in out.items() if v}


def stratified(groups):
    """Média com peso igual por estrato, erro-padrão estratificado e limites unilaterais a 95 %."""
    v = [g for g in groups.values() if len(g) >= 2]
    mean = np.mean([g.mean(axis=0) for g in v], axis=0)
    se = np.sqrt(sum(g.var(axis=0, ddof=1) / len(g) for g in v)) / len(v)
    df = sum(len(g) - 1 for g in v)
    q = float(student.ppf(0.95, df))
    return {"mean": mean, "se": se, "df": df, "lcb": mean - q * se, "ucb": mean + q * se, "supported": bool(np.all(mean - q * se > 0))}


def verdict(p):
    if p["supported"]:
        return ("SUPORTADA, médias ≥ 2 pp → a 4.1-c avança com 1b e 3b" if np.all(p["mean"] >= SESOI)
                else "SUPORTADA, efeito pequeno (alguma média < 2 pp) → 3b antes de 1b; decisão conjunta sobre 1b")
    if np.any(p["ucb"] < SESOI):
        return "NÃO SUPORTADA, efeito ≥ 2 pp excluído em alguma métrica → 1b e 3b suspensas; só 3a avança"
    return "INCONCLUSIVA → reporta-se assim; não se acrescentam seeds"


def _line(name, p):
    c = lambda i: f"{p['mean'][i]:+.2f} [{p['lcb'][i]:+.2f}; {p['ucb'][i]:+.2f}]"
    return f"| {name} | {c(0)} | {c(1)} | {'sim' if p['supported'] else 'não'} |"


def report(root: Path) -> str:
    recs = load(root)
    expected = len(GRID) * len(SEEDS)
    if len(recs) < expected:                    # sem análises intermédias (§7)
        missing = [f"{unit_name(c)}:{s}" for c in GRID for s in SEEDS if (c, s) not in {(tuple(r["config"]), r["seed"]) for r in recs}]
        return f"INCOMPLETO: {len(recs)}/{expected}. Nenhum resultado calculado (pré-registo §7). Em falta: {', '.join(missing)}"
    head = "| R(ontologia certa) − | Δacc pp [limites unilaterais 95 %] | Δfid pp | limite inferior > 0 nas duas |\n|---|---|---|---|"
    prim = contrast(recs, PERM_ARMS)
    p = stratified(prim)
    out = ["# P3-v2 — relatório (reconstruído só dos brutos)", "", f"Execuções: {len(recs)}/{expected}; graus de liberdade {p['df']}.", "",
           "## Contraste primário", head, _line("ontologia permutada (média de 3)", p), "", f"**Veredicto: {verdict(p)}**", "",
           "## Secundários (ordem fixa)", head]
    ok = p["supported"]
    for arm, label in SECONDARY:
        q = stratified(contrast(recs, (arm,)))
        out.append(_line(label + ("" if ok else " — só descritivo"), q))
        ok = ok and q["supported"]
    per = {c: stratified({c: g}) for c, g in prim.items()}
    pos = sum(bool(np.all(q["mean"] > 0)) for q in per.values())
    out += ["", "## Contraste primário por configuração (descritivo; 10 execuções cada, sem veredicto próprio)",
            "| configuração | Δacc pp [limites unilaterais 95 %] | Δfid pp | execuções com Δacc > 0 / Δfid > 0 |", "|---|---|---|---|"]
    for c, q in per.items():
        n_pos = (prim[c] > 0).sum(axis=0)
        out.append(_line(unit_name(c), q).rsplit("|", 2)[0] + f"| {n_pos[0]}/{len(prim[c])} e {n_pos[1]}/{len(prim[c])} |")
    out += ["", f"Configurações com média positiva nas duas métricas: **{pos}/{len(per)}**.",
            "", "## Por fator (descritivo)", head]
    for label, sel in [(f"n={n}", lambda c, n=n: c[0] == n) for n in (400, 1200)] + [(f"r={r}:1", lambda c, r=r: c[1] == r) for r in (1, 4)] + \
            [(f"K={k}", lambda c, k=k: c[2] == k) for k in (2, 3)]:
        out.append(_line(label, stratified({c: g for c, g in prim.items() if sel(c)})))
    arms = list(recs[0]["predictions"])
    S = {a: np.array([scores(r)[a] for r in recs]).mean(axis=0) for a in arms}
    out += ["", "## Braços (médias, descritivo)", "| braço | acc | fid | nós | features semânticas | z |", "|---|---|---|---|---|---|"]
    m = lambda a, k: (lambda v: f"{np.mean(v):.1f}" if v else "–")([r["rows"][a][k] for r in recs if r["rows"][a].get(k) is not None])
    for a in arms:
        z = [r["controls"][a]["z"] for r in recs if a in r["controls"]]
        out.append(f"| {a} | {S[a][0]:.2f} | {S[a][1]:.2f} | {m(a, 'node_count')} | {m(a, 'semantic_features_used')} | " + (f"{min(z):.1f} a {max(z):.1f} |" if z else "– |"))
    rg = [r["controls"]["r_to_conv"]["true_groups_recovered"] for r in recs]
    out += ["", f"Grupos verdadeiros recuperados pela engenharia convencional: média {np.mean(rg):.1f} de 8.",
            "", "Estudo sintético: mostra se o mecanismo distingue a ontologia certa; não mostra ganho em dados reais."]
    return "\n".join(out)
