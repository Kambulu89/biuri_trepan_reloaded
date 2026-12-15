"""Tabelas da ablação v3.2, reconstruídas EXCLUSIVAMENTE dos resultados brutos (pré-registo: docs/v3_nextgen/PREREGISTO_ABLACAO_V32.md).

Por braço e unidade: accuracy (principal), fidelidade, balanced accuracy, macro-F1, nós, profundidade; contrastes emparelhados por unidade resumidos
por dataset (unidade de inferência = dataset); elegibilidade z(O, D) e decisão da porta por unidade; hierarquia conjunta Nível 1 (Reloaded vs Original
equivalente) e Nível 2 (cadeia contra o Original canónico e o C4.5); leitura fixada antes de correr. Estado DEV: ``observed_only``.

Uso:  python -m validation.benchmark.report_v32 --raw PASTA_QUE_CONTÉM_raw/ [--out FICHEIRO.md]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import pandas as pd

from core.hierarchy_contract import evaluate_direct_gain, evaluate_global
from validation.benchmark.report_v31 import METRICS, SHORT, _md

ARMS = ("c45", "trepan_original", "o_soft", "o_soft_bnd", "reloaded_owl_full", "r", "r_bnd", "r_bnd_grp", "r_bnd_grp_perm", "r_bnd_grp_rand")
LABEL = {"c45": "C4.5", "trepan_original": "Original", "o_soft": "O_soft", "o_soft_bnd": "O_soft+bnd", "reloaded_owl_full": "R_v2",
         "r": "R", "r_bnd": "R+bnd", "r_bnd_grp": "R+bnd+grp", "r_bnd_grp_perm": "R+bnd+grp perm", "r_bnd_grp_rand": "R+bnd+grp rand"}
GATED = ("r", "r_bnd", "r_bnd_grp", "r_bnd_grp_perm", "r_bnd_grp_rand")
CONTRASTS = [("o_soft", "trepan_original", "O_soft − Original"),
             ("o_soft_bnd", "o_soft", "O_soft+bnd − O_soft"),
             ("r", "o_soft", "R − O_soft"),
             ("r_bnd", "o_soft_bnd", "R+bnd − O_soft+bnd"),
             ("r_bnd_grp", "o_soft_bnd", "R+bnd+grp − O_soft+bnd"),
             ("r_bnd_grp", "r_bnd", "R+bnd+grp − R+bnd"),
             ("r_bnd_grp", "r_bnd_grp_perm", "R+bnd+grp − perm"),
             ("r_bnd_grp", "r_bnd_grp_rand", "R+bnd+grp − rand"),
             ("trepan_original", "c45", "Original − C4.5")] + \
            [(a, "c45", f"{LABEL[a]} − C4.5") for a in ARMS if a not in ("c45", "trepan_original")]


def load_raw(root: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(root).glob("raw/*/seed*/*.json")):
        if f.name in ("split.json", "UNIT_SHA256.json"):
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        r = rec["row"]
        rows.append({"dataset": rec["dataset"], "seed": int(rec["master_seed"]), "arm": rec["arm"], **{m: r.get(m) for m in METRICS},
                     "oracle_queries": r.get("oracle_queries"), "z": r.get("v32_z"), "eligible": r.get("v32_eligible"),
                     "decision": r.get("v32_decision"), "gate_mean_delta_acc": r.get("v32_gate_mean_delta_acc"),
                     "gate_mean_delta_fid": r.get("v32_gate_mean_delta_fid"), "gate_lcb": r.get("v32_gate_lcb"),
                     "gate_queries": r.get("v32_gate_oracle_queries"), "arm_time_s": r.get("arm_time_s")})
    return pd.DataFrame(rows)


def unit_table(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["arm"].isin(ARMS)].pivot_table(index=["dataset", "seed"], columns="arm", values=list(METRICS), aggfunc="first")


def contrasts(df: pd.DataFrame) -> pd.DataFrame:
    u = unit_table(df)
    out = []
    for a, b, name in CONTRASTS:
        for m in METRICS:
            if (m, a) not in u.columns or (m, b) not in u.columns:
                continue
            d = (u[(m, a)] - u[(m, b)]).groupby(level="dataset").mean()
            out.append({"contraste": name, "métrica": SHORT[m], **{ds: float(v) for ds, v in d.items()}, "média_datasets": float(d.mean())})
    return pd.DataFrame(out)


def gate_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df[df["arm"].isin(GATED)][["dataset", "seed", "arm", "z", "eligible", "decision", "gate_mean_delta_acc", "gate_mean_delta_fid", "gate_lcb",
                                   "gate_queries"]]
    return g.sort_values(["dataset", "seed", "arm"])


def decision_counts(df: pd.DataFrame) -> pd.DataFrame:
    g = df[df["arm"].isin(GATED)]
    return g.groupby(["arm", "decision"]).size().unstack(fill_value=0)


def hierarchy(df: pd.DataFrame) -> pd.DataFrame:
    u = unit_table(df)
    acc, fid = "accuracy_real_labels", "fidelity_to_oracle"
    out = []
    for (ds, seed), r in u.iterrows():
        n1 = evaluate_direct_gain(r[(acc, "r_bnd_grp")], r[(acc, "o_soft_bnd")], r[(fid, "r_bnd_grp")], r[(fid, "o_soft_bnd")])
        n2 = evaluate_global(r[(acc, "r_bnd_grp")], r[(acc, "trepan_original")], r[(acc, "c45")],
                             r[(fid, "r_bnd_grp")], r[(fid, "trepan_original")], r[(fid, "c45")])
        out.append({"dataset": ds, "seed": seed, "nivel1_R+bnd+grp_vs_O_soft+bnd": n1["state"], "nivel2_vs_Original_canonico_e_C4.5": n2["state"]})
    return pd.DataFrame(out)


def reading(c: pd.DataFrame) -> List[str]:
    """Leitura fixada no pré-registo v3.2 (§5). Estado sempre observed_only (DEV)."""
    def pair(name):
        s = c[c["contraste"] == name].set_index("métrica")["média_datasets"]
        return float(s.get("acc", float("nan"))), float(s.get("fid", float("nan")))

    def both_pos(p):
        return p[0] > 0 and p[1] > 0

    def tradeoff(p):
        return (p[0] > 0) != (p[1] > 0) and min(p) < 0

    bnd = pair("O_soft+bnd − O_soft")
    safe = pair("R − O_soft")
    l1 = pair("R+bnd+grp − O_soft+bnd")
    perm, rand = pair("R+bnd+grp − perm"), pair("R+bnd+grp − rand")
    grp = pair("R+bnd+grp − R+bnd")
    onto = both_pos(l1) and both_pos(perm) and both_pos(rand)
    fmt = lambda p: f"Δacc={p[0]:+.4f}, Δfid={p[1]:+.4f}"            # noqa: E731
    return [
        f"Fronteira (não ontológica) útil = {'SIM' if both_pos(bnd) else ('TRADEOFF' if tradeoff(bnd) else 'NÃO')} ({fmt(bnd)})",
        f"P1–P3 sem dano (R ≥ O_soft em média) = {'SIM' if safe[0] >= 0 and safe[1] >= 0 else 'NÃO'} ({fmt(safe)})",
        f"Ganho ontológico observado (R+bnd+grp > O_soft+bnd, > perm e > rand em acc E fid) = "
        f"{'SIM' if onto else ('TRADEOFF' if tradeoff(l1) else 'NÃO')} (vs O_soft+bnd {fmt(l1)}; vs perm {fmt(perm)}; vs rand {fmt(rand)})",
        f"Efeito isolado dos grupos OWL na covariância (R+bnd+grp − R+bnd): {fmt(grp)}",
        "Estado: observed_only (DEV; unidade de inferência = dataset).",
    ]


def render(root: Path) -> str:
    df = load_raw(root)
    u = unit_table(df)
    means = df[df["arm"].isin(ARMS)].groupby(["dataset", "arm"])[list(METRICS)].mean()
    c = contrasts(df)
    h = hierarchy(df)
    parts = ["# Ablação v3.2 — tabelas reconstruídas dos brutos", "",
             f"Unidades: {len(u)} ({', '.join(sorted(df['dataset'].unique()))}); estado `observed_only` (DEV).", "",
             "## Médias por dataset e braço (accuracy principal; BA, macro-F1, nós e profundidade ao lado)", "",
             _md(means.rename(index=LABEL, level="arm")), "",
             "## Contrastes emparelhados (média por dataset; média entre datasets)", "", _md(c, index=False), "",
             "## Elegibilidade z(O, D) e decisões da porta", "", _md(decision_counts(df)), "", _md(gate_table(df), index=False), "",
             "## Hierarquia conjunta por unidade", "", _md(h, index=False), "",
             "Contagens Nível 1: " + json.dumps(h.iloc[:, 2].value_counts().to_dict(), ensure_ascii=False), "",
             "Contagens Nível 2: " + json.dumps(h.iloc[:, 3].value_counts().to_dict(), ensure_ascii=False), "",
             "## Leitura pré-registada", ""] + [f"- {x}" for x in reading(c)]
    return "\n".join(parts) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, help="pasta que CONTÉM raw/ (não a própria raw/)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    text = render(Path(a.raw))
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
