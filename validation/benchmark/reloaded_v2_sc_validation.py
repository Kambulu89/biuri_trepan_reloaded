"""Manifest v2, Fase 3e — validação PRÉ-REGISTADA da métrica de coerência ``SC`` e do diagnóstico ``z`` em 30 unidades NOVAS (sementes 3001–3030).

As sementes 3001–3030 estão reservadas EXCLUSIVAMENTE para esta validação (bloco disjunto de 4001–4030 do estudo confirmatório e das sementes DEV já observadas).
Corre-se UMA vez; os critérios abaixo foram fixados (e commitados) antes da execução e não se ajustam depois de ver resultados:
  (a) limite inferior do IC90 bootstrap (por unidade) de ΔSC(correta − permutada) > 0;
  (b) z(ontologia correta) ≥ 3 em ≥ 90 % das unidades E |z| < 2 para a permutada e para a aleatória em ≥ 80 % das unidades cada.
Se algum critério falhar a métrica NÃO entra no Pareto e fica só como relato. Limite conhecido (do protótipo): SC discrimina ontologias; não prova que o Reloaded
melhora a coerência — reporta-se ΔSC(R − O_T) à parte. Unidade: 300 linhas, 9 features (4 escalas de uma latente «G1», 3 medidas de outra latente «G2», 2 sem grupo),
oráculo logístico nas 210 linhas de desenvolvimento, árvores pequenas do Reloaded (λ=1) sob cada ontologia.
Uso: python reloaded_v2_sc_validation.py OUT.json
"""
import json, os, sys, warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
warnings.filterwarnings("ignore")
import numpy as np

SEEDS = tuple(range(3001, 3031))
CRITERIA = {"a_lower_ic90_delta_sc_correct_minus_permuted_gt": 0.0, "b_z_correct_ge": 3.0, "b_z_correct_fraction_ge": 0.90,
            "b_abs_z_wrong_lt": 2.0, "b_wrong_fraction_ge": 0.80, "bootstrap_alpha": 0.10, "n_bootstrap": 4000}
NAMES = [f"x{i}" for i in range(9)]
CORRECT = [None, "G1", "G1", "G1", "G1", None, "G2", "G2", "G2"]


def make_unit(seed, N=300, noise=1.2):
    r = np.random.RandomState(seed)
    z, w = r.randn(N), r.randn(N)
    m = lambda lat: lat + noise * r.randn(N)
    X = np.column_stack([np.clip(np.round(r.normal(58, 18, N)), 16, 95), 10 + 4 * m(z), 6 + 2.5 * m(z), 3 + 1.5 * m(z), 70 - 12 * m(z),
                         (r.rand(N) < 1 / (1 + np.exp(-(0.8 * z - 0.3)))).astype(float), 1.0 + 0.4 * m(w), 40 + 15 * m(w), 1500 - 300 * m(w)])
    y = (r.rand(N) < 1 / (1 + np.exp(-2.2 * (z - 0.55)))).astype(int)
    return X, y


def permuted(rng):
    g = list(CORRECT); idx = [i for i, x in enumerate(g) if x is not None]; lab = [g[i] for i in idx]; rng.shuffle(lab)
    for i, l in zip(idx, lab):
        g[i] = l
    return g


def random_partition(rng):
    idx = list(range(len(CORRECT))); rng.shuffle(idx); g = [None] * len(CORRECT); pos = 0
    for name, size in (("G1", 4), ("G2", 3)):
        for i in idx[pos:pos + size]:
            g[i] = name
        pos += size
    return g


def rel_matrix(g):
    n = len(g); R = np.eye(n)
    for i in range(n):
        for j in range(n):
            if i != j and g[i] is not None and g[i] == g[j]:
                R[i, j] = 1.0
    return R


def run():
    from sklearn.linear_model import LogisticRegression
    from eq_support import BUDGET
    from core.semantic_coherence import alignment, spearman_matrix, tree_coherence
    from core.trepan_original import TrepanOriginalClassifier
    from core.trepan_reloaded_historical import TrepanReloadedClassifier
    rows = []
    for seed in SEEDS:
        X, y = make_unit(seed)
        Xd, yd = X[:210], y[:210]
        orac = LogisticRegression(max_iter=500).fit(Xd, yd)
        rho = spearman_matrix(Xd)
        gp, gr = permuted(np.random.default_rng(seed + 1000)), random_partition(np.random.default_rng(seed + 2000))
        out = {"seed": seed}
        for nm, g in (("correct", CORRECT), ("permuted", gp), ("random", gr)):
            m = TrepanReloadedClassifier(**BUDGET, random_state=seed, semantic_lambda=1.0).fit(
                Xd, oracle=orac, feature_names=NAMES, semantic_feature_groups=g, semantic_relatedness_matrix=rel_matrix(g))
            al = alignment(g, rho, seed=seed)
            out[nm] = {"SC": tree_coherence(m, g, rho), "A": al["A"], "z": al["z"], "status": al["status"], "internal_nodes": m.node_count_ // 2}
        o = TrepanOriginalClassifier(**BUDGET, random_state=seed).fit(Xd, oracle=orac, feature_names=NAMES)
        out["original_vs_correct"] = tree_coherence(o, CORRECT, rho)
        rows.append(out)
    return rows


def evaluate(rows):
    A = lambda k, f: np.array([r[k][f] for r in rows])
    d = A("correct", "SC") - A("permuted", "SC")
    rng = np.random.default_rng(0)
    bs = [rng.choice(d, len(d)).mean() for _ in range(CRITERIA["n_bootstrap"])]
    lo, hi = np.percentile(bs, [100 * CRITERIA["bootstrap_alpha"] / 2 * 1, 100 * (1 - CRITERIA["bootstrap_alpha"] / 2)])
    zc = float(np.mean(A("correct", "z") >= CRITERIA["b_z_correct_ge"]))
    zp = float(np.mean(np.abs(A("permuted", "z")) < CRITERIA["b_abs_z_wrong_lt"]))
    zr = float(np.mean(np.abs(A("random", "z")) < CRITERIA["b_abs_z_wrong_lt"]))
    dr = A("correct", "SC") - A("random", "SC")
    rs = [rng.choice(dr, len(dr)).mean() for _ in range(CRITERIA["n_bootstrap"])]
    dro = A("correct", "SC") - np.array([r["original_vs_correct"] for r in rows])
    ro = [rng.choice(dro, len(dro)).mean() for _ in range(CRITERIA["n_bootstrap"])]
    res = {
        "units": len(rows),
        "mean_SC": {k: float(A(k, "SC").mean()) for k in ("correct", "permuted", "random")}, "mean_z": {k: float(A(k, "z").mean()) for k in ("correct", "permuted", "random")},
        "delta_SC_correct_minus_permuted": {"mean": float(d.mean()), "ic90": [float(lo), float(hi)], "units_positive": int((d > 0).sum()), "units_zero": int((d == 0).sum())},
        "delta_SC_correct_minus_random": {"mean": float(dr.mean()), "ic90": [float(np.percentile(rs, 5)), float(np.percentile(rs, 95))], "units_positive": int((dr > 0).sum())},
        "delta_SC_R_minus_O_T_under_correct_ontology": {"mean": float(dro.mean()), "ic90": [float(np.percentile(ro, 5)), float(np.percentile(ro, 95))],
                                                       "mean_original_SC": float(np.mean([r["original_vs_correct"] for r in rows]))},
        "fraction_z_correct_ge_3": zc, "fraction_abs_z_permuted_lt_2": zp, "fraction_abs_z_random_lt_2": zr,
        "criteria": CRITERIA,
        "criterion_a": bool(lo > CRITERIA["a_lower_ic90_delta_sc_correct_minus_permuted_gt"]),
        "criterion_b": bool(zc >= CRITERIA["b_z_correct_fraction_ge"] and zp >= CRITERIA["b_wrong_fraction_ge"] and zr >= CRITERIA["b_wrong_fraction_ge"]),
    }
    res["VALID_FOR_PARETO"] = bool(res["criterion_a"] and res["criterion_b"])
    return res


if __name__ == "__main__":
    rows = run()
    res = evaluate(rows)
    json.dump({"rows": rows, "evaluation": res}, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
