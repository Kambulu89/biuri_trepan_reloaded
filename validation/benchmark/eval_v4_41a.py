"""Campanha DEV 4.1-a (docs/v4_nextgen/PREREGISTO_V4_41A.md): amostragem na variedade (1a) — TO vs O_cop vs O_gmm, escolha O_sel41 em H.

  python -m validation.benchmark.eval_v4_41a run    --out results/v4_41a [--jobs 4] [--only NOME:SEED ...]
  python -m validation.benchmark.eval_v4_41a report --out results/v4_41a

O executor só REGISTA: acertos por linha de H (accuracy e fidelidade ao oráculo aninhado em T₁) das três árvores ajustadas em T₁, razões de
distância das consultas (Q1, C2) e tempos; no teste, as linhas normais do runner para TO, O_cop e O_gmm ajustados no treino completo.
A regra do O_sel41 (C1: bootstrap emparelhado em H + Holm) é uma função determinística desses registos e calcula-se no relatório.
Nada no núcleo é alterado: 1a vem de ``core.as_trepan_v4`` (flag), o resto é o runner v3.4.3. As unidades UCI não são tocadas.
"""
from __future__ import annotations

from validation.benchmark import run as R      # PRIMEIRO: fixa o ambiente numérico (igual às campanhas)

import argparse
import contextlib
import dataclasses
import hashlib
import itertools
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PREREG = Path(__file__).resolve().parents[2] / "docs" / "v4_nextgen" / "PREREGISTO_V4_41A.md"
ORACLE = "optimized_acc"                                     # o mesmo oráculo da porta-d1
REAL_DATASETS = ("iris", "wine", "breast_cancer", "digits")
SYNTH_GRID = tuple(itertools.product((400, 1200), (1, 4), (2, 3)))
SYNTH_SEEDS = (201, 202, 203, 204, 205)
N_GROUPS, GROUP_SIZE, N_INFORMATIVE, SIGMA, FLIP = 8, 5, 4, 0.7, 0.03   # = porta-d1 (mesmas unidades sintéticas)
T1_FRACTION = 0.75
Q1_MAX_QUERIES = 2000

SAMPLER = {"trepan_original": "marginal", "o_cop": "copula", "o_gmm": "gmm"}
CANDS = ("trepan_original", "o_cop", "o_gmm")
ARMS = ("mlp_original", "c45") + CANDS + ("v41a",)


# ------------------------------------------------------------------------------------------------ dados (= porta-d1)
def make_structured(n: int, r: int, k: int, seed: int):
    """Controlo positivo da porta-d1 (§4): 8 grupos latentes × 5 features; classes ordinais por quantis; 3 % de rótulos trocados."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x5EED]))
    z = rng.normal(size=(n, N_GROUPS))
    X = np.repeat(z, GROUP_SIZE, axis=1) + SIGMA * rng.normal(size=(n, N_GROUPS * GROUP_SIZE))
    w = rng.normal(size=N_INFORMATIVE)
    s = z[:, :N_INFORMATIVE] @ w
    props = np.array([r] + [1] * (k - 1), dtype=float)
    bounds = np.round(np.cumsum(props) / props.sum() * n).astype(int)
    y = np.empty(n, dtype=int)
    order = np.argsort(s, kind="stable")
    start = 0
    for c, b in enumerate(bounds):
        y[order[start:b]] = c
        start = b
    flip = rng.random(n) < FLIP
    y[flip] = (y[flip] + rng.integers(1, k, size=int(flip.sum()))) % k
    perm = rng.permutation(n)
    return X[perm], y[perm]


def synth_name(n, r, k) -> str:
    return f"pd1_n{n}_r{r}_k{k}"


def tasks():
    from validation.benchmark import manifest as mf
    real = [("real", d, s) for d in REAL_DATASETS for s in mf.MASTER_SEEDS]
    synth = [("synthetic", c, s) for c in SYNTH_GRID for s in SYNTH_SEEDS]
    order = {"digits": 0}
    return sorted(real, key=lambda t: order.get(t[1], 1)) + sorted(synth, key=lambda t: -t[1][0])


def unit_name(kind, what) -> str:
    return what if kind == "real" else synth_name(*what)


# ------------------------------------------------------------------------------------------------ Q1 (C2): razão de distância
def distance_ratio(X_ref: np.ndarray, Q: np.ndarray, seed: int) -> dict:
    from sklearn.neighbors import NearestNeighbors
    X_ref = np.asarray(X_ref, dtype=float)
    mu, sd = np.nanmean(X_ref, axis=0), np.nanstd(X_ref, axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = np.nan_to_num((X_ref - mu) / sd)
    if len(Q) == 0:
        return {"n_queries": 0, "ratio": None}
    rng = np.random.default_rng(np.random.SeedSequence([int(seed) & 0xFFFFFFFF, 0x41A, 0xD1]))
    if len(Q) > Q1_MAX_QUERIES:
        Q = Q[np.sort(rng.choice(len(Q), Q1_MAX_QUERIES, replace=False))]
    ZQ = np.nan_to_num((np.asarray(Q, dtype=float) - mu) / sd)
    nn = NearestNeighbors(n_neighbors=2).fit(Z)
    d_ref = nn.kneighbors(Z, 2)[0][:, 1]
    d_q = nn.kneighbors(ZQ, 1)[0][:, 0]
    m_ref, m_q = float(np.median(d_ref)), float(np.median(d_q))
    return {"n_queries": int(len(ZQ)), "median_query": m_q, "median_real": m_ref, "ratio": (m_q / m_ref) if m_ref > 0 else None}


# ------------------------------------------------------------------------------------------------ ligação 1a + registo das consultas
_QUERIES: list = []


@contextlib.contextmanager
def _arm_context(sampler: str, record: bool):
    """Liga o amostrador do braço (``core.as_trepan_v4``) e, se pedido, regista as consultas geradas (sem alterar o sorteio)."""
    import core.benchmark.runner as RB
    from core.as_trepan_v4 import AS4Options, v4_patched_trees
    with v4_patched_trees(AS4Options(sampler=sampler)):
        if not record:
            yield
            return
        orig_o = RB.TrepanOriginalClassifier

        class Rec(orig_o):
            def _draw_membership_queries(self, model, n, constraints, node):
                out = super()._draw_membership_queries(model, n, constraints, node)
                _QUERIES.append(np.asarray(out, dtype=float))
                return out
        Rec.__name__, Rec.__qualname__ = orig_o.__name__, orig_o.__qualname__
        RB.TrepanOriginalClassifier = Rec
        try:
            yield
        finally:
            RB.TrepanOriginalClassifier = orig_o


def _make_runner(cfg):
    import core.as_trepan as AT

    class V41aRunner(AT.V34Runner):
        def _fit_eval_as(self, spec, params_from, args, kwargs, ctx=None):
            sampler = SAMPLER.get(params_from)
            if sampler is None or sampler == "marginal":
                return super()._fit_eval_as(spec, params_from, args, kwargs, ctx)
            with _arm_context(sampler, record=False):
                row, pred = super()._fit_eval_as(spec, params_from, args, kwargs, ctx)
            tree = AT._LAST_TREE[0]
            au = getattr(tree, "v4_sampler_audit_", None)
            if au is not None:
                row["v4_sampler_audit"] = json.dumps(au)
            row["v4_sampler"] = sampler
            return row, pred

        def _run_arm(self, spec, *args, **kw):
            if spec.arm_id != "v41a":
                return super()._run_arm(spec, *args, **kw)
            args, extra = list(args[:19]), list(args[19:])
            kw = dict(zip(("fo", "fe", "oracle_train_pred", "structural"), extra), **kw)
            return self._v41a(spec, args, kw)

        def _v41a(self, spec, args, kw):
            from sklearn.model_selection import train_test_split
            import core.benchmark.runner as RB
            from core.scientific_experiment_contract import freeze_oracle
            seed, Xtr, ytr = int(args[16]), np.asarray(args[1]), np.asarray(args[2])
            self._unit_seed = seed
            idx = np.arange(len(ytr))
            rs = int(np.random.SeedSequence([seed & 0xFFFFFFFF, 0xD1, 0x48]).generate_state(1)[0])   # = porta-d1 (mesmo T₁/H)
            try:
                t1, h = train_test_split(idx, train_size=T1_FRACTION, stratify=ytr, random_state=rs)
                strat = True
            except ValueError:
                t1, h = train_test_split(idx, train_size=T1_FRACTION, random_state=rs)
                strat = False
            t1, h = np.sort(t1), np.sort(h)
            assert not (set(t1.tolist()) & set(h.tolist())), "T₁ e H não são disjuntos"
            mlp_t1, info_t1 = RB.fit_mlp(Xtr[t1], ytr[t1], seed, self.cfg.mlp_trials, self.cfg.inner_cv_splits)
            fo_t1 = freeze_oracle(mlp_t1, Xtr[t1], builder="v41a_nested_t1")
            X1, y1, Xh, yh = Xtr[t1], ytr[t1], Xtr[h], ytr[h]
            with fo_t1.scope("v41a::holdout::oracle"):
                ref_1, ref_h = np.asarray(fo_t1.predict(X1)), np.asarray(fo_t1.predict(Xh))
            fa = list(args)
            fa[1:5] = [X1, y1, Xh, yh]
            fa[12] = {"mlp_original": ref_h}
            fkw = dict(kw, fo=fo_t1, oracle_train_pred=ref_1)
            arms = {}
            for a in CANDS:
                _QUERIES.clear()
                t0 = time.perf_counter()
                with _arm_context(SAMPLER[a], record=True):
                    sp = dataclasses.replace(self._specs[a], arm_id=f"v41a::holdout::{a}")
                    row, p = AT.V34Runner._fit_eval_as(self, sp, a, fa, fkw)
                secs = time.perf_counter() - t0
                tree = AT._LAST_TREE[0]
                p = np.asarray(p)
                Q = np.vstack(_QUERIES) if _QUERIES else np.empty((0, X1.shape[1]))
                arms[a] = {"acc_hits": "".join("1" if v else "0" for v in (p == yh)),
                           "fid_hits": "".join("1" if v else "0" for v in (p == ref_h)),
                           "node_count": row.get("node_count"), "fit_seconds": secs,
                           "q1": distance_ratio(X1, Q, seed),
                           "sampler_audit": getattr(tree, "v4_sampler_audit_", None)}
            _QUERIES.clear()
            with fo_t1.scope("v41a::nested_oracle_on_H"):
                h_oracle_acc = float(np.mean(np.asarray(fo_t1.predict(Xh)) == yh))
            rec = {"t1_stratified": strat, "t1_size": int(len(t1)), "h_size": int(len(h)), "arms": arms,
                   "nested_oracle": {"oracle_id": fo_t1.oracle_id, "frozen_oracle_id": kw["fo"].oracle_id, "acc_on_H": h_oracle_acc},
                   "leak_check": "ok: H ∩ T₁ = ∅; oráculo aninhado só em T₁; Q1 com média/desvio de T₁; teste nunca usado"}
            row, pred = self._fit_eval_as(spec, "trepan_original", args, kw)
            row["arm"] = "v41a"
            row["v41a"] = json.dumps(rec)
            return row, pred

    runner = V41aRunner(cfg)
    S = runner._specs
    for aid in ("o_cop", "o_gmm"):
        sp = dataclasses.replace(S["trepan_original"], arm_id=aid, description=f"4.1-a: TO + amostrador {SAMPLER[aid]} (1a, não ontológico)")
        runner.arms.append(sp)
        runner._specs[aid] = sp
        runner.v34_extra[aid] = {}
    sp = dataclasses.replace(S["trepan_original"], arm_id="v41a", description="4.1-a: registo T₁/H (linha = TO)")
    runner.arms.append(sp)
    runner._specs["v41a"] = sp
    runner.arms = [a for a in runner.arms if a.arm_id in ARMS]
    missing = set(ARMS) - {a.arm_id for a in runner.arms}
    if missing:
        raise RuntimeError(f"braços em falta: {missing}")
    return runner


def run_unit(args):
    kind, what, seed, out = args
    warnings.filterwarnings("ignore")
    import core.as_trepan as AT
    from validation.benchmark.raw_store import unit_complete, write_unit
    name = unit_name(kind, what)
    if unit_complete(Path(out), name, seed):
        return name, seed, None, "já existia"
    if kind == "real":
        from validation.benchmark import datasets as D
        spec = D.REGISTRY[what]
        ds, _, classes = spec.load()
        onto = str(spec.ontology_path)
        labels = list(range(len(classes)))
    else:
        from core.benchmark.semantic import GroupSemanticProvider
        n, r, k = what
        X, y = make_structured(n, r, k, seed)
        names = [f"x{i:02d}" for i in range(N_GROUPS * GROUP_SIZE)]
        onto = GroupSemanticProvider({f"G{g}": names[GROUP_SIZE * g:GROUP_SIZE * (g + 1)] for g in range(N_GROUPS)})
        ds, _ = AT.dataset_from_arrays(X, y, names, name)
        labels = list(range(k))
    t0 = time.perf_counter()
    runner = _make_runner(AT.as_trepan_config(seed))
    with AT.oracle_builder(ORACLE):
        result = runner.run(ds, onto)
    if result.skipped:
        raise RuntimeError(f"{name}/{seed}: braços não executados {result.skipped}")
    write_unit(result, Path(out), manifest_sha256=hashlib.sha256(PREREG.read_bytes()).hexdigest(), labels=labels)
    return name, seed, time.perf_counter() - t0, "ok"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("run", "report"))
    ap.add_argument("--out", default="results/v4_41a")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="NOME:SEED (p. ex. iris:42, pd1_n1200_r1_k2:201)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.stage == "run":
        todo = [(k, w, s, str(out)) for k, w, s in tasks()]
        if a.only:
            want = set(a.only)
            todo = [t for t in todo if f"{unit_name(t[0], t[1])}:{t[2]}" in want]
        out.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=a.jobs, max_tasks_per_child=1) as ex:
            futs = {ex.submit(run_unit, t): t for t in todo}
            for f in as_completed(futs):
                name, seed, secs, status = f.result()
                print(f"{time.strftime('%H:%M:%S')} {name} seed{seed} {status} {'' if secs is None else round(secs)}", flush=True)
    else:
        from validation.benchmark.report_v4_41a import report
        print(report(out))


if __name__ == "__main__":
    main()
