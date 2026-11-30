"""Manifest v2, Fase 3d (verificação empírica): SD DENTRO do problema do Δ médio de m sementes da árvore, célula canónica (marginal, beam=2).

30 problemas × 15 sementes (0..14); para m ∈ {1, 3, 5} as sementes particionam-se em grupos DISJUNTOS (15/m grupos por problema); o SD dentro do problema é a raiz da
variância (agrupada entre problemas) das médias de grupo. Alvo aprovado: SD dentro (m=3) ≤ 1,0 pp. Célula exploratória: B2-C só no Reloaded.
Uso: python reloaded_v2_variance_m3.py OUT.json [n_proc]"""
import json, os, sys, time, warnings
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
warnings.filterwarnings("ignore")
import numpy as np

P_FEATURES, N_TEST, N_SEEDS, PROBLEMS = 6, 4000, 15, range(1, 31)


def run_problem(seed):
    from eq_support import BUDGET, make_problem, scenario_fit_kwargs
    from core.trepan_original import TrepanOriginalClassifier
    from core.trepan_reloaded_historical import TrepanReloadedClassifier
    X, names, oracle = make_problem(seed, n=200 + N_TEST, p=P_FEATURES, k=2)
    Xd, Xt = X[:200], X[200:]
    rng = np.random.default_rng(seed)
    yo = np.asarray(oracle.predict(Xt))
    yt = np.where(rng.random(len(Xt)) < 0.85, yo, 1 - yo)
    sem = scenario_fit_kwargs("combined", P_FEATURES)
    out = {"canonical": [], "b2c_only_R": []}
    for rs in range(N_SEEDS):
        b = dict(BUDGET, random_state=rs)
        po = TrepanOriginalClassifier(**b).fit(Xd, oracle=oracle, feature_names=names).predict(Xt)
        pr = TrepanReloadedClassifier(**b, semantic_lambda=1.0).fit(Xd, oracle=oracle, feature_names=names, **sem).predict(Xt)
        pb = TrepanReloadedClassifier(**b, semantic_lambda=1.0, statistical_fallback=True).fit(Xd, oracle=oracle, feature_names=names, **sem).predict(Xt)
        out["canonical"].append(float((pr == yt).mean() - (po == yt).mean()))
        out["b2c_only_R"].append(float((pb == yt).mean() - (po == yt).mean()))
    return seed, out


def summarize(res):
    L = ["| célula | m (sementes por média) | SD dentro do problema (pp) | IC90 bootstrap por problema | ≤ 1,0 pp |", "|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    out = {}
    for cell in ("canonical", "b2c_only_R"):
        D = np.array([res[p][cell] for p in sorted(res)])                  # [problema, semente]
        for m in (1, 3, 5):
            G = D.reshape(D.shape[0], -1, m).mean(axis=2)                  # grupos disjuntos de m sementes
            within = lambda g: np.sqrt(g.var(axis=1, ddof=1).mean())
            w = within(G)
            bs = [within(G[rng.integers(0, len(G), len(G))]) for _ in range(2000)]
            lo, hi = np.percentile(bs, [5, 95])
            L.append(f"| {cell} | {m} | {100*w:.2f} | [{100*lo:.2f}, {100*hi:.2f}] | {'sim' if hi <= 0.01 else ('não' if lo > 0.01 else 'indeciso (IC inclui 1,0)')} |")
            out[f"{cell}|m={m}"] = {"within_sd": float(w), "ci90": [float(lo), float(hi)]}
    return "\n".join(L), out


if __name__ == "__main__":
    t0 = time.time()
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool:
        res = dict(pool.imap_unordered(run_problem, list(PROBLEMS)))
    table, summary = summarize(res)
    json.dump({"raw": {str(k): v for k, v in res.items()}, "summary": summary}, open(sys.argv[1], "w"))
    print(table)
    print("segundos:", round(time.time() - t0))
