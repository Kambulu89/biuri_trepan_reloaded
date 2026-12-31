"""Relatório da campanha DEV da v4.5, reconstruído só dos brutos. Regras: docs/v5/PREREGISTO_DEV.md §3. Recusa leituras parciais."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from validation.benchmark.eval_v4_42 import BASELINES
from validation.v5.eval_dev import ARMS, COMBOS, GROUPS, check_freeze, config_name, tasks, unit_dir

N_BOOT, MARGIN, MAX_TIME = 10000, 1.0, 2.0
OWN = {"f1_blocks": "A", "f2_refine": "B", "f2_soft": "B"}
METRICS = ("accuracy", "fidelidade")


def load(root, stage="main"):
    """Todas as unidades de ``stage``, com hash, congelamento e desenho verificados; erro se faltar alguma."""
    frozen, recs, missing = check_freeze(), [], []
    for name, n, seed in tasks():
        d = unit_dir(root, stage, name, n, seed)
        if not (d / "UNIT_SHA256.json").exists():
            missing.append(f"{config_name(name, n)}:{seed}")
            continue
        body = (d / "result.json").read_bytes()
        if hashlib.sha256(body).hexdigest() != json.loads((d / "UNIT_SHA256.json").read_text(encoding="utf-8"))["result.json"]:
            raise SystemExit(f"bruto alterado: {d}")
        rec = json.loads(body)
        if rec["freeze_sha256"] != frozen or (rec["study"], rec["unit"], rec["seed"]) != (stage, config_name(name, n), seed):
            raise SystemExit(f"unidade de outro congelamento ou no sítio errado: {d}")
        recs.append(rec)
    if missing:
        raise SystemExit(f"INCOMPLETO: faltam {len(missing)} de {len(tasks())} unidades; sem leituras parciais. Ex.: {missing[:5]}")
    for r in recs:
        r["_scores"] = scores(r)
    return recs


def scores(rec) -> dict:
    """braço → (accuracy contra os rótulos reais, fidelidade ao MLP), em %."""
    a = lambda s: np.array(s.split(","), dtype=int)
    y, o = a(rec["y_true"]), a(rec["oracle_pred"])
    return {k: 100 * np.array([np.mean(a(p) == y), np.mean(a(p) == o)]) for k, p in rec["predictions"].items()}


def differences(recs, arm, ref, group):
    """configuração → diferenças emparelhadas (sementes × métricas), em pp."""
    out = {}
    for r in recs:
        if r["problem"] in GROUPS[group]:
            out.setdefault(r["unit"], []).append(r["_scores"][arm] - r["_scores"][ref])
    return {c: np.array(v) for c, v in out.items()}


def bootstrap(groups):
    """(média, limite inferior unilateral a 95 %) por métrica: peso igual por configuração, reamostragem das sementes dentro de cada uma."""
    rng = np.random.default_rng(0)
    draws = np.mean([v[rng.integers(0, len(v), size=(N_BOOT, len(v)))].mean(axis=1) for _, v in sorted(groups.items())], axis=0)
    return np.mean([v.mean(axis=0) for v in groups.values()], axis=0), np.percentile(draws, 5, axis=0)


def time_ratio(recs, arm, groups):
    use = [r for r in recs if any(r["problem"] in GROUPS[g] for g in groups)]
    return sum(r["trees"][arm]["seconds"] for r in use) / sum(r["trees"]["base_v4"]["seconds"] for r in use)


def _guards(recs, arm, groups, time_groups):
    checks = []
    for g in groups:
        mean, low = bootstrap(differences(recs, arm, "base_v4", g))
        checks.append((f"não-inferior em {g}", mean, low, bool(np.all(low > -MARGIN))))
    ratio = time_ratio(recs, arm, time_groups)
    return checks + [(f"tempo em {'+'.join(time_groups)}", ratio, None, bool(ratio <= MAX_TIME))]


def front(recs, arm):
    """[(regra, média, limite, cumpre)] de uma frente (§3, regras 1 a 4)."""
    own, checks = OWN[arm], []
    for ref in ("base_v4",) + (("v4_nodes",) if arm == "f2_refine" else ()):
        mean, low = bootstrap(differences(recs, arm, ref, own))
        checks.append((f"ganho sobre {ref} em {own}", mean, low, bool(np.all(low > 0))))
    return checks + _guards(recs, arm, [g for g in GROUPS if g != own], (own,))


def combined(recs, arm):
    """Regras 2 e 3 da v4.5 completa ou de uma combinação: não-inferior nos quatro grupos; tempo nos grupos das suas frentes."""
    fronts = tuple(OWN) if arm == "v45" else COMBOS[arm]
    return _guards(recs, arm, tuple(GROUPS), tuple(sorted({OWN[f] for f in fronts})))


def decide(passed, v45_ok) -> tuple:
    """(braço escolhido ou None, combinação por correr ou None)."""
    if len(passed) == 3:
        return ("v45" if v45_ok else None), None
    if len(passed) == 2:
        return None, next(c for c, f in COMBOS.items() if set(f) == set(passed))
    return (passed[0] if passed else None), None


def outcome(recs):
    fronts = {a: front(recs, a) for a in OWN}
    v45 = combined(recs, "v45")
    ok = lambda c: all(x[3] for x in c)
    passed = [a for a in OWN if ok(fronts[a])]
    return fronts, v45, passed, decide(passed, ok(v45))


def required_combo(root):
    return outcome(load(root))[3][1]


def _checks_table(checks):
    lines = ["| Regra | Accuracy (pp) | Fidelidade (pp) | Cumpre |", "|---|---|---|---|"]
    for name, mean, low, ok in checks:
        cells = f"{mean:.2f}× | — " if low is None else " | ".join(f"{m:+.2f} (≥ {x:+.2f})" for m, x in zip(mean, low)) + " "
        lines.append(f"| {name} | {cells}| {'sim' if ok else 'NÃO'} |")
    return lines


def _arms_table(recs, arms):
    lines = ["| Braço | " + " | ".join(f"{g} acc / fid" for g in GROUPS) + " | nós (média) |", "|---" * (len(GROUPS) + 2) + "|"]
    for arm in arms:
        cells = ["{:.2f} / {:.2f}".format(*np.mean([r["_scores"][arm] for r in recs if r["problem"] in GROUPS[g]], axis=0)) for g in GROUPS]
        nodes = np.mean([r["trees"][arm]["nodes"] for r in recs]) if arm in recs[0]["trees"] else float("nan")
        lines.append(f"| {arm} | " + " | ".join(cells) + f" | {nodes:.1f} |")
    return lines


def report(root, combo=None) -> str:
    recs = load(root)
    fronts, v45, passed, (choice, todo) = outcome(recs)
    if combo:
        if combo != todo:
            raise SystemExit(f"o relatório principal não pede a combinação {combo}")
        extra = load(root, combo)
        same = all(a["oracle_id"] == b["oracle_id"] and a["predictions"]["base_v4"] == b["predictions"]["base_v4"] for a, b in zip(recs, extra))
        if not same:
            raise SystemExit("a v4 da combinação difere da campanha principal")
        checks = combined(extra, combo)
        ok = all(c[3] for c in checks)
        return "\n".join([f"# v4.5 DEV: combinação {combo}", ""] + _checks_table(checks) + ["", f"**{'APROVADA' if ok else 'NÃO APROVADA'}**"])
    out = ["# v4.5 DEV: resultado da campanha", "", f"{len(recs)} unidades. Média e, entre parênteses, limite inferior unilateral a 95 %.", ""]
    for a, c in list(fronts.items()) + [("v45", v45)]:
        out += [f"## {a}: {'CUMPRE' if all(x[3] for x in c) else 'NÃO CUMPRE'}", ""] + _checks_table(c) + [""]
    out += ["## Decisão", "", f"Frentes aprovadas: {', '.join(passed) or 'nenhuma'}. " + (
        f"Falta correr a combinação `{todo}`." if todo else f"v4.5 = `{choice}`." if choice else "A v4 fica como está."), "",
        "## Médias por braço e grupo", ""] + _arms_table(recs, BASELINES + ARMS)
    return "\n".join(out)
