"""Leitura descritiva adicional dos brutos (não pré-registada como tabela): tabela por dataset real com todos os braços e detalhe das execuções com a porta D1 aceite."""
import numpy as np
from pathlib import Path
import validation.benchmark.eval_multiseed_osoft as M
from core.hierarchy_contract import evaluate_global
A, F = "accuracy_real_labels", "fidelity_to_oracle"
u = M._load(Path("results/multiseed_osoft"))
arms = ("mlp_original", "c45", "trepan_original", "o_soft05", "o_soft05_ll", "o_soft", "o_soft_ll", "as_trepan")
lab = ("MLP", "C4.5", "TO", "O_soft(0,5)", "O_soft(0,5)+LL", "O_soft(1)", "O_soft(1)+LL", "AS-TREPAN")
L = ["## Real por dataset — média sobre 5 seeds (acc / fid, %); MLP só accuracy (fid do MLP ao próprio oráculo = 100)", "",
     "| dataset | " + " | ".join(lab) + " |", "|---|" + "---|" * len(arms)]
for ds in ("iris", "wine", "breast_cancer", "digits"):
    rs = [u[(ds, s)] for s in (7, 11, 42, 123, 2024)]
    c = []
    for a in arms:
        acc = 100 * np.mean([r[a][A] for r in rs])
        c.append(f"{acc:.1f}" if a == "mlp_original" else f"{acc:.1f} / {100 * np.mean([r[a][F] for r in rs]):.1f}")
    L.append(f"| {ds} | " + " | ".join(c) + " |")
L += ["", "## Execuções reais com a porta D1 aceite (acc / fid, %; nós)", "",
      "| unidade | MLP | C4.5 | TO | O_soft(1)+LL | AS-TREPAN | z | Δacc / Δfid da porta (pp) | LCB | estado (R = AS) |", "|---|---|---|---|---|---|---|---|---|---|"]
for (n, s), r in sorted(u.items()):
    a = r["as_trepan"]
    if a.get("v34_decision") != "reloaded":
        continue
    f = lambda k: f"{100*r[k][A]:.1f} / {100*r[k][F]:.1f} ({int(r[k]['node_count'])})"
    st = evaluate_global(*(r[k][A] for k in ("as_trepan", "trepan_original", "c45")), *(r[k][F] for k in ("as_trepan", "trepan_original", "c45")))["state"]
    L.append(f"| {n} s{s} | {100*r['mlp_original'][A]:.1f} | {f('c45')} | {f('trepan_original')} | {f('o_soft_ll')} | {f('as_trepan')} | {a['v34_z']:.2f} | "
             f"{100*a['v34_gate_mean_delta_acc']:+.2f} / {100*a['v34_gate_mean_delta_fid']:+.2f} | {a['v34_gate_lcb']:+.4f} | {st} |")
print("\n".join(L))
