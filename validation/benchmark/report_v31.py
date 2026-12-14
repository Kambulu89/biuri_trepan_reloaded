"""Tabelas da ablação curta v3.1, reconstruídas EXCLUSIVAMENTE dos resultados brutos (pré-registo: docs/v3_nextgen/PREREGISTO_ABLACAO_V31.md).

Secção 4/5 do pré-registo: por braço e unidade — accuracy (principal), fidelidade, balanced accuracy, macro-F1, nós, profundidade, consultas e
decisão da porta; contrastes emparelhados por unidade resumidos por dataset (unidade de inferência = dataset); hierarquia conjunta por unidade
(R_soft vs O_soft vs C4.5); leitura fixada antes de correr. Estado DEV: ``observed_only`` (nunca confirmatório). BA e macro-F1 não decidem.

Uso:  python -m validation.benchmark.report_v31 --raw DIR [--out FICHEIRO.md]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from core.hierarchy_contract import evaluate_direct_gain, evaluate_global

METRICS = ("accuracy_real_labels", "fidelity_to_oracle", "balanced_accuracy_real_labels", "macro_f1_real_labels", "node_count", "depth")
SHORT = {"accuracy_real_labels": "acc", "fidelity_to_oracle": "fid", "balanced_accuracy_real_labels": "BA", "macro_f1_real_labels": "F1m",
         "node_count": "nós", "depth": "prof"}
ARMS = ("c45", "trepan_original", "o_soft_e05", "o_soft_e10", "reloaded_owl_full", "r_soft_e05", "r_soft_e10", "r_soft_perm_e05", "r_soft_perm_e10")
LABEL = {"c45": "C4.5", "trepan_original": "Original", "o_soft_e05": "O_soft(0,5)", "o_soft_e10": "O_soft(1,0)", "reloaded_owl_full": "R_v2",
         "r_soft_e05": "R_soft(0,5)", "r_soft_e10": "R_soft(1,0)", "r_soft_perm_e05": "R_soft perm(0,5)", "r_soft_perm_e10": "R_soft perm(1,0)"}
CONTRASTS = [(f"o_soft_{t}", "trepan_original", f"O_soft({e}) − Original") for t, e in (("e05", "0,5"), ("e10", "1,0"))] + \
            [(f"r_soft_{t}", f"o_soft_{t}", f"R_soft({e}) − O_soft({e})") for t, e in (("e05", "0,5"), ("e10", "1,0"))] + \
            [(f"r_soft_{t}", f"r_soft_perm_{t}", f"R_soft({e}) − perm({e})") for t, e in (("e05", "0,5"), ("e10", "1,0"))] + \
            [("reloaded_owl_full", "trepan_original", "R_v2 − Original")] + \
            [(a, "c45", f"{LABEL[a]} − C4.5") for a in ARMS if a != "c45"]


def _md(df: pd.DataFrame, index: bool = True) -> str:
    """Tabela Markdown sem dependências extra (tabulate não é dependência do projeto)."""
    d = df.reset_index() if index else df
    cols = [" / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in d.columns]
    fmt = lambda v: f"{v:.4f}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else ("" if v is None or (isinstance(v, float) and not np.isfinite(v)) else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False, name=None)]
    return "\n".join(lines)


def load_raw(root: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for f in sorted(Path(root).glob("raw/*/seed*/*.json")):
        if f.name in ("split.json", "UNIT_SHA256.json"):
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        r = rec["row"]
        rows.append({"dataset": rec["dataset"], "seed": int(rec["master_seed"]), "arm": rec["arm"],
                     **{m: r.get(m) for m in METRICS}, "oracle_queries": r.get("oracle_queries"),
                     "gate_use_lambda0": r.get("v31_gate_use_lambda0"), "gate_queries": r.get("v31_gate_oracle_queries"),
                     "arm_time_s": r.get("arm_time_s")})
    return pd.DataFrame(rows)


def unit_table(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["arm"].isin(ARMS)].pivot_table(index=["dataset", "seed"], columns="arm", values=list(METRICS), aggfunc="first")


def contrasts(df: pd.DataFrame) -> pd.DataFrame:
    """Diferenças emparelhadas por unidade, média por dataset, e média entre datasets (n = nº de datasets)."""
    u = unit_table(df)
    out = []
    for a, b, name in CONTRASTS:
        for m in METRICS:
            if (m, a) not in u.columns or (m, b) not in u.columns:
                continue
            d = (u[(m, a)] - u[(m, b)]).groupby(level="dataset").mean()
            out.append({"contraste": name, "métrica": SHORT[m], **{ds: float(v) for ds, v in d.items()}, "média_datasets": float(d.mean())})
    return pd.DataFrame(out)


def hierarchy(df: pd.DataFrame) -> pd.DataFrame:
    u = unit_table(df)
    out = []
    for (ds, seed), r in u.iterrows():
        for t in ("e05", "e10"):
            R, O = f"r_soft_{t}", f"o_soft_{t}"
            g = evaluate_global(r[("accuracy_real_labels", R)], r[("accuracy_real_labels", O)], r[("accuracy_real_labels", "c45")],
                                r[("fidelity_to_oracle", R)], r[("fidelity_to_oracle", O)], r[("fidelity_to_oracle", "c45")])
            d = evaluate_direct_gain(r[("accuracy_real_labels", R)], r[("accuracy_real_labels", O)],
                                     r[("fidelity_to_oracle", R)], r[("fidelity_to_oracle", O)])
            out.append({"dataset": ds, "seed": seed, "eta0": t, "nivel1_R_soft_vs_O_soft": d["state"], "nivel2_cadeia": g["state"]})
    return pd.DataFrame(out)


def reading(c: pd.DataFrame) -> List[str]:
    """Leitura fixada no pré-registo (secção 5). Estado sempre observed_only (DEV)."""
    def mean(name, met):
        s = c[(c["contraste"] == name) & (c["métrica"] == met)]["média_datasets"]
        return float(s.iloc[0]) if len(s) else float("nan")
    lines = []
    for e in ("0,5", "1,0"):
        so = (mean(f"O_soft({e}) − Original", "acc"), mean(f"O_soft({e}) − Original", "fid"))
        ro = (mean(f"R_soft({e}) − O_soft({e})", "acc"), mean(f"R_soft({e}) − O_soft({e})", "fid"))
        rp = (mean(f"R_soft({e}) − perm({e})", "acc"), mean(f"R_soft({e}) − perm({e})", "fid"))
        soft_ok = so[0] > 0 and so[1] > 0
        onto_ok = ro[0] > 0 and ro[1] > 0 and rp[0] > 0 and rp[1] > 0
        tradeoff = (ro[0] > 0) != (ro[1] > 0) and min(ro) < 0
        lines.append(f"η₀={e}: camada suave útil = {'SIM' if soft_ok else 'NÃO'} (Δacc={so[0]:+.4f}, Δfid={so[1]:+.4f}); "
                     f"ganho ontológico observado = {'SIM' if onto_ok else ('TRADEOFF' if tradeoff else 'NÃO')} "
                     f"(vs O_soft Δacc={ro[0]:+.4f}, Δfid={ro[1]:+.4f}; vs perm Δacc={rp[0]:+.4f}, Δfid={rp[1]:+.4f}) — observed_only (DEV)")
    return lines


def render(root: Path) -> str:
    df = load_raw(root)
    u = unit_table(df)
    means = df[df["arm"].isin(ARMS)].groupby(["dataset", "arm"])[list(METRICS)].mean()
    parts = ["# Ablação v3.1 — tabelas reconstruídas dos brutos", "",
             f"Unidades: {len(u)} ({', '.join(sorted(df['dataset'].unique()))}); estado `observed_only` (DEV).", "",
             "## Médias por dataset e braço (accuracy principal; BA, macro-F1, nós e profundidade ao lado)", "",
             _md(means.rename(index=LABEL, level="arm")), "",
             "## Contrastes emparelhados (média por dataset; média entre datasets)", "", _md(contrasts(df), index=False), "",
             "## Porta contra λ = 0 (decisão por unidade)", "",
             _md(df[df["arm"].str.startswith("r_soft")][["dataset", "seed", "arm", "gate_use_lambda0", "gate_queries"]], index=False), "",
             "## Hierarquia conjunta por unidade (R_soft vs O_soft vs C4.5)", "", _md(hierarchy(df), index=False), "",
             "## Leitura pré-registada", ""] + [f"- {x}" for x in reading(contrasts(df))]
    return "\n".join(parts) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True)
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
