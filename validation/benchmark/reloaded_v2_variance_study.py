"""Manifest v2, Fase 3d — decomposição da variância estrutural de Δ(R − O_T) com o fatorial comum sampler × beam.

Mundo sintético de forma fechada (oráculo ClosedFormOracle; dataset-agnóstico), 30 problemas × 5 sementes da árvore, teste de 4000 linhas (nunca visto
pelo ajuste). Em cada célula (sampler, beam) O_T e R(λ=1, cenário ontológico «combined») partilham EXATAMENTE os mesmos factores. Célula extra exploratória:
B2-C (só no Reloaded) com o factor-base. Métrica: acurácia face aos rótulos ruidosos do teste; Δ = acc(R) − acc(O_T).
Uso: python reloaded_v2_variance_study.py OUT.json [n_proc]
"""
import json, os, sys, time, warnings
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
warnings.filterwarnings("ignore")
import numpy as np

CELLS = [(s, b) for s in ("marginal", "joint") for b in (1, 2, 4)]
P_FEATURES, N_TEST, SEEDS, PROBLEMS = 6, 4000, range(5), range(1, 31)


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
    out = {}
    for sampler, beam in CELLS:
        cell = f"{sampler}|{beam}"
        rows = []
        for rs in SEEDS:
            b = dict(BUDGET, random_state=rs)
            b["beam_width"] = beam
            b["sampler"] = sampler
            o = TrepanOriginalClassifier(**b).fit(Xd, oracle=oracle, feature_names=names)
            r = TrepanReloadedClassifier(**b, semantic_lambda=1.0).fit(Xd, oracle=oracle, feature_names=names, **sem)
            po, pr = o.predict(Xt), r.predict(Xt)
            rows.append({"acc_o": float((po == yt).mean()), "acc_r": float((pr == yt).mean()), "disagree": float((po != pr).mean()),
                         "fid_o": float((po == yo).mean()), "fid_r": float((pr == yo).mean()), "q_o": int(o.oracle_query_count_), "q_r": int(r.oracle_query_count_),
                         "fallback_rate_rows": (o.sampler_audit_["fallback_rows"] / o.sampler_audit_["rows"]) if o.sampler_audit_["rows"] else 0.0})
        out[cell] = rows
    # célula exploratória isolada: B2-C só no Reloaded (factor-base marginal, beam 2)
    rows = []
    for rs in SEEDS:
        b = dict(BUDGET, random_state=rs)
        o = TrepanOriginalClassifier(**b).fit(Xd, oracle=oracle, feature_names=names)
        r = TrepanReloadedClassifier(**b, semantic_lambda=1.0, statistical_fallback=True).fit(Xd, oracle=oracle, feature_names=names, **sem)
        po, pr = o.predict(Xt), r.predict(Xt)
        rows.append({"acc_o": float((po == yt).mean()), "acc_r": float((pr == yt).mean()), "disagree": float((po != pr).mean()),
                     "fid_o": float((po == yo).mean()), "fid_r": float((pr == yo).mean()), "q_o": int(o.oracle_query_count_), "q_r": int(r.oracle_query_count_)})
    out["marginal|2|B2C_only_R"] = rows
    return seed, out


def summarize(res):
    L = ["| célula (sampler\\|beam) | SD total Δ (pp) | SD entre problemas | SD dentro (sementes da árvore) | média Δ (pp) | SD O_T sozinho (dentro) | discordância q | recuo marginal (linhas) |", "|---|---|---|---|---|---|---|---|"]
    cells = list(next(iter(res.values())).keys())
    for c in cells:
        A = np.array([[[x["acc_o"], x["acc_r"], x["disagree"]] for x in res[p][c]] for p in sorted(res)])
        d = A[:, :, 1] - A[:, :, 0]
        fb = [x.get("fallback_rate_rows", 0.0) for p in sorted(res) for x in res[p][c]]
        L.append(f"| {c} | {100*d.std(ddof=1):.2f} | {100*d.mean(1).std(ddof=1):.2f} | {100*d.std(1, ddof=1).mean():.2f} | {100*d.mean():+.2f} | {100*A[:,:,0].std(1, ddof=1).mean():.2f} | {A[:,:,2].mean():.3f} | {100*np.mean(fb):.1f} % |")
    return "\n".join(L)


if __name__ == "__main__":
    out = sys.argv[1]
    n_proc = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    t0 = time.time()
    with Pool(n_proc) as pool:
        res = dict(pool.imap_unordered(run_problem, list(PROBLEMS)))
    json.dump({str(k): v for k, v in res.items()}, open(out, "w"))
    print(summarize(res))
    print("segundos:", round(time.time() - t0))
