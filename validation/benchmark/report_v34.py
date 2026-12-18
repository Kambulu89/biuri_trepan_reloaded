"""Tabelas da ablação v3.4 / v3.4.1, reconstruídas EXCLUSIVAMENTE dos resultados brutos (pré-registo: docs/v3_nextgen/PREREGISTO_ABLACAO_V34.md).

Por braço: accuracy (principal), fidelidade, balanced accuracy, macro-F1, nós e profundidade (da árvore base e, nos braços com folhas
lineares, da árvore podada pelo MDL, com nº de folhas lineares e de parâmetros); a accuracy do MLP de referência; contrastes emparelhados por
unidade resumidos por dataset; porta D1 (Δacc nas linhas reais, Δfid na amostra do oráculo); auditoria dos m-of-n conceituais; hierarquia
conjunta Nível 1 e Nível 2 para a v3.4-a e para o AS-TREPAN; leitura fixada antes de correr. Estado DEV: ``observed_only``.

Uso:  python -m validation.benchmark.report_v34 --raw PASTA_QUE_CONTÉM_raw/ [--out FICHEIRO.md]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import pandas as pd

from core.hierarchy_contract import evaluate_direct_gain, evaluate_global
from validation.benchmark.report_v31 import METRICS, SHORT, _md

ARMS = ("mlp_original", "c45", "trepan_original", "reloaded_owl_full", "o_soft", "o_soft_ll", "r", "r_cm", "r_cm_perm", "r_cm_rand", "as_trepan")
LABEL = {"mlp_original": "MLP", "c45": "C4.5", "trepan_original": "Original", "reloaded_owl_full": "R_v2", "o_soft": "O_soft",
         "o_soft_ll": "O_soft+LL", "r": "R", "r_cm": "R+cm", "r_cm_perm": "R+cm perm", "r_cm_rand": "R+cm rand", "as_trepan": "AS-TREPAN"}
GATED = ("r", "r_cm", "r_cm_perm", "r_cm_rand", "as_trepan")
LL_COLS = ("ll_node_count", "ll_depth", "ll_linear_leaves", "ll_linear_params", "ll_linear_blocked_by_support", "ll_constant_prunes_blocked",
           "ll_imbalance_ratio_oracle_train", "ll_linear_disabled_by_imbalance")
TREES = tuple(a for a in ARMS if a != "mlp_original")
CONTRASTS = [("o_soft", "trepan_original", "O_soft − Original"),
             ("o_soft_ll", "o_soft", "O_soft+LL − O_soft"),
             ("r", "o_soft", "R − O_soft"),
             ("r_cm", "o_soft", "R+cm − O_soft"),
             ("r_cm", "r", "R+cm − R"),
             ("r_cm", "r_cm_perm", "R+cm − perm"),
             ("r_cm", "r_cm_rand", "R+cm − rand"),
             ("as_trepan", "o_soft_ll", "AS-TREPAN − O_soft+LL"),
             ("as_trepan", "trepan_original", "AS-TREPAN − Original"),
             ("trepan_original", "c45", "Original − C4.5")] + \
            [(a, "c45", f"{LABEL[a]} − C4.5") for a in TREES if a not in ("c45", "trepan_original")]


def load_raw(root: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(root).glob("raw/*/seed*/*.json")):
        if f.name in ("split.json", "UNIT_SHA256.json"):
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        r = rec["row"]
        rows.append({"dataset": rec["dataset"], "seed": int(rec["master_seed"]), "arm": rec["arm"], **{m: r.get(m) for m in METRICS},
                     **{c: r.get(c) for c in LL_COLS}, "oracle_queries": r.get("oracle_queries"),
                     "ll_oracle_physical_rows": r.get("ll_oracle_physical_rows"), "z": r.get("v34_z"), "eligible": r.get("v34_eligible"),
                     "decision": r.get("v34_decision"), "gate_mean_delta_acc": r.get("v34_gate_mean_delta_acc"),
                     "gate_mean_delta_fid": r.get("v34_gate_mean_delta_fid"), "gate_lcb": r.get("v34_gate_lcb"),
                     "gate_queries": r.get("v34_gate_oracle_queries"), "cm_audit": r.get("v34_conceptual_mofn_audit")})
    return pd.DataFrame(rows)


def unit_table(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["arm"].isin(ARMS)].pivot_table(index=["dataset", "seed"], columns="arm", values=list(METRICS), aggfunc="first")


def means_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(METRICS) + list(LL_COLS)
    return df[df["arm"].isin(ARMS)].groupby(["dataset", "arm"])[cols].mean().rename(index=LABEL, level="arm")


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
    return df[df["arm"].isin(GATED)].groupby(["arm", "decision"]).size().unstack(fill_value=0)


def conceptual_audit(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for _, r in df[df["cm_audit"].notna()].iterrows():
        a = json.loads(r["cm_audit"])
        out.append({"dataset": r["dataset"], "arm": r["arm"], "nodes": a.get("nodes", 0), "groups_tested": a.get("groups_tested", 0),
                    "groups_accepted": a.get("groups_accepted", 0), "candidates": a.get("candidates", 0), "winners": a.get("winners", 0),
                    "siblings_tested": a.get("siblings_tested", 0), "active_siblings": a.get("active_siblings", 0),
                    "literals_missing": a.get("literals_missing", 0), "families_lt2_literals": a.get("families_lt2_literals", 0)})
    if not out:
        return pd.DataFrame(columns=["dataset", "arm"])
    return pd.DataFrame(out).groupby(["dataset", "arm"]).sum().reset_index()


def hierarchy(df: pd.DataFrame) -> pd.DataFrame:
    u = unit_table(df)
    acc, fid = "accuracy_real_labels", "fidelity_to_oracle"
    out = []
    for (ds, seed), r in u.iterrows():
        rec = {"dataset": ds, "seed": seed}
        for arm, eq, tag in (("r_cm", "o_soft", "R+cm"), ("as_trepan", "o_soft_ll", "AS-TREPAN")):
            rec[f"nivel1_{tag}_vs_{LABEL[eq]}"] = evaluate_direct_gain(r[(acc, arm)], r[(acc, eq)], r[(fid, arm)], r[(fid, eq)])["state"]
            rec[f"nivel2_{tag}"] = evaluate_global(r[(acc, arm)], r[(acc, "trepan_original")], r[(acc, "c45")],
                                                   r[(fid, arm)], r[(fid, "trepan_original")], r[(fid, "c45")])["state"]
        out.append(rec)
    return pd.DataFrame(out)


def reading(c: pd.DataFrame) -> List[str]:
    """Leitura fixada no pré-registo v3.4 (§5). Estado sempre observed_only (DEV)."""
    def pair(name):
        s = c[c["contraste"] == name].set_index("métrica")["média_datasets"]
        return float(s.get("acc", float("nan"))), float(s.get("fid", float("nan")))

    def both_pos(p):
        return p[0] > 0 and p[1] > 0

    def tradeoff(p):
        return (p[0] > 0) != (p[1] > 0) and min(p) < 0

    def verdict(p):
        return "SIM" if both_pos(p) else ("TRADEOFF" if tradeoff(p) else "NÃO")

    fmt = lambda p: f"Δacc={p[0]:+.4f}, Δfid={p[1]:+.4f}"            # noqa: E731
    l1, perm, rand = pair("R+cm − O_soft"), pair("R+cm − perm"), pair("R+cm − rand")
    onto = both_pos(l1) and both_pos(perm) and both_pos(rand)
    ll = pair("O_soft+LL − O_soft")
    asl = pair("AS-TREPAN − O_soft+LL")
    return [
        f"v3.4-a ganho ontológico observado (R+cm > O_soft, > perm e > rand em acc E fid) = "
        f"{'SIM' if onto else ('TRADEOFF' if tradeoff(l1) else 'NÃO')} (vs O_soft {fmt(l1)}; vs perm {fmt(perm)}; vs rand {fmt(rand)})",
        f"Efeito isolado do m-of-n conceitual (R+cm − R): {fmt(pair('R+cm − R'))}",
        f"v3.4-b folhas lineares MDL úteis (O_soft+LL − O_soft) = {verdict(ll)} ({fmt(ll)})",
        f"AS-TREPAN vs O_soft+LL (parte ontológica) = {verdict(asl)} ({fmt(asl)}); vs Original canónico {fmt(pair('AS-TREPAN − Original'))}",
        f"Segurança da porta D1 (R ≥ O_soft) = {'SIM' if min(pair('R − O_soft')) >= 0 else 'NÃO'} ({fmt(pair('R − O_soft'))})",
        "Estado: observed_only (DEV; unidade de inferência = dataset).",
    ]


def render(root: Path) -> str:
    df = load_raw(root)
    u = unit_table(df)
    c = contrasts(df)
    h = hierarchy(df)
    counts = [f"Contagens {col}: " + json.dumps(h[col].value_counts().to_dict(), ensure_ascii=False) for col in h.columns[2:]]
    parts = ["# Ablação v3.4 — tabelas reconstruídas dos brutos", "",
             f"Unidades: {len(u)} ({', '.join(sorted(df['dataset'].unique()))}); estado `observed_only` (DEV).", "",
             "## Médias por dataset e braço (accuracy principal; `ll_*` = árvore podada pelo MDL nos braços com folhas lineares)", "",
             _md(means_table(df)), "",
             "## Contrastes emparelhados (média por dataset; média entre datasets)", "", _md(c, index=False), "",
             "## Elegibilidade z(O, D) e decisões da porta D1", "", _md(decision_counts(df)), "", _md(gate_table(df), index=False), "",
             "## Auditoria dos m-of-n conceituais (somas por dataset e braço; só o ajuste final, as dobras da porta não entram)", "",
             _md(conceptual_audit(df), index=False), "",
             "## Hierarquia conjunta por unidade", "", _md(h, index=False), ""] + [x + "\n" for x in counts] + \
            ["## Leitura pré-registada", ""] + [f"- {x}" for x in reading(c)]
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
