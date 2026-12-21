"""Diagnóstico pré-registado da porta D1 (docs/v3_nextgen/PREREGISTO_PORTA_D1.md): trilhas R e AS, medidas M0/MV/ML, calibração T₁/H.

  python -m validation.benchmark.eval_porta_d1 run    --out results/porta_d1 [--jobs 4] [--only NOME:SEED ...]
  python -m validation.benchmark.eval_porta_d1 report --out results/porta_d1

O executor só REGISTA contagens exatas (acertos por dobra, por candidato e por medida; acertos em H); as decisões das portas (trilha R com
t(0,95; 4), trilha AS e ``o_sel`` com Holm, α ∈ {0,05; 0,10}) são funções determinísticas dessas contagens e calculam-se no relatório, com
aritmética exata. Nada no núcleo é alterado: os braços novos são braços do núcleo com outros valores de parâmetros já existentes
(``hybrid_gain_eta0``), registados só neste executor. As unidades UCI não são tocadas.
"""
from __future__ import annotations

from validation.benchmark import run as R      # PRIMEIRO: fixa o ambiente numérico (igual às campanhas)

import argparse
import dataclasses
import hashlib
import itertools
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PREREG = Path(__file__).resolve().parents[2] / "docs" / "v3_nextgen" / "PREREGISTO_PORTA_D1.md"
ORACLE = "optimized_acc"
REAL_DATASETS = ("iris", "wine", "breast_cancer", "digits")
SYNTH_GRID = tuple(itertools.product((400, 1200), (1, 4), (2, 3)))
SYNTH_SEEDS = (201, 202, 203, 204, 205)
N_GROUPS, GROUP_SIZE, N_INFORMATIVE, SIGMA, FLIP = 8, 5, 4, 0.7, 0.03
ML_H, ML_REPS = 0.2, 5
T1_FRACTION = 0.75

CANDS = ("to", "o05", "o05_ll", "r_to", "r_o05")              # menu da porta (TO = referência / recuo)
R_CANDS = ("r_to", "r_o05")
CONTROLS = ("r_to_perm", "r_to_rand", "r_o05_perm", "r_o05_rand")
ARMS = ("mlp_original", "c45", "trepan_original", "o_soft_ll", "as_trepan", "o05", "o05_ll", "r_to", "r_o05") + CONTROLS + ("porta_d1",)
CAND_ARM = {"to": "trepan_original", "o05": "o05", "o05_ll": "o05_ll", "r_to": "r_to", "r_o05": "r_o05"}


# ------------------------------------------------------------------------------------------------ dados
def make_structured(n: int, r: int, k: int, seed: int):
    """Controlo positivo (§4): 8 grupos latentes × 5 features; classes ordinais por quantis de s = Σ_{g<4} w_g z_g; 3 % de rótulos trocados."""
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


# ------------------------------------------------------------------------------------------------ medida ML (§2, não-fuga)
def local_sample(X_fit: np.ndarray, X_val: np.ndarray, seed: int, k: int) -> np.ndarray:
    """ML: ``ML_REPS`` perturbações por linha de ``X_val`` (só a dobra de validação), escala h·sd_j com sd_j SÓ de ``X_fit``.
    Binárias intactas; discretas numéricas com ≥ 3 valores (critério do ``FeatureDistributionModel`` em ``X_fit``) arredondadas ao valor
    observado mais próximo em ``X_fit``."""
    from core.trepan_original import FeatureDistributionModel
    X_fit, X_val = np.asarray(X_fit, dtype=float), np.asarray(X_val, dtype=float)
    model = FeatureDistributionModel().fit(X_fit)
    sd = np.nanstd(X_fit, axis=0)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed) & 0xFFFFFFFF, 0xD1, int(k), 0x4D4C]))
    base = np.repeat(X_val, ML_REPS, axis=0)
    out = base + rng.normal(size=base.shape) * (ML_H * sd)
    for j, f in enumerate(model.features_):
        if not f.discrete:
            continue
        vals = np.unique(X_fit[:, j][np.isfinite(X_fit[:, j])])
        if len(vals) <= 2:
            out[:, j] = base[:, j]
        else:
            idx = np.clip(np.searchsorted(vals, out[:, j]), 1, len(vals) - 1)
            lo, hi = vals[idx - 1], vals[idx]
            out[:, j] = np.where(np.abs(out[:, j] - lo) <= np.abs(hi - out[:, j]), lo, hi)
    return out


# ------------------------------------------------------------------------------------------------ runner
def _make_runner(cfg):
    import core.as_trepan as AT

    class PortaD1Runner(AT.V34Runner):
        def _run_arm(self, spec, *args, **kw):
            if spec.arm_id != "porta_d1":
                return super()._run_arm(spec, *args, **kw)
            args, extra = list(args[:19]), list(args[19:])        # o runner pode passar fo/fe/... por posição
            kw = dict(zip(("fo", "fe", "oracle_train_pred", "structural"), extra), **kw)
            return self._porta(spec, args, kw)

        # ---- uma porta completa (todas as medidas) sobre as linhas ``idx`` do treino
        def _gates(self, args, kw, idx, tag):
            from core.v34_options import GATE_K, alignment_eligibility, fidelity_sample, gate_folds
            Xtr, ytr, seed, ctx, fo = np.asarray(args[1]), np.asarray(args[2]), int(args[16]), args[10], kw["fo"]
            Xs, ys = Xtr[idx], ytr[idx]
            elig = alignment_eligibility(np.asarray(Xs, dtype=float), [ctx.groups[i] for i in ctx.orig_idx], seed=seed)
            folds, stratified = gate_folds(ys, GATE_K, seed)
            cands = [c for c in CANDS if elig["eligible"] or c not in R_CANDS]
            recs = []
            for k, (tr, va) in enumerate(folds):
                Xf, yf, Xv, yv = Xs[tr], ys[tr], Xs[va], ys[va]
                S = fidelity_sample(Xf, len(va), seed, k)
                L = local_sample(Xf, Xv, seed, k)
                with fo.scope(f"porta_d1::{tag}::oracle::k{k}"):
                    ref_f, ref_v = np.asarray(fo.predict(Xf)), np.asarray(fo.predict(Xv))
                    o_s, o_l = np.asarray(fo.predict(S)), np.asarray(fo.predict(L))
                n, m_s = len(va), len(S)
                Xe = np.vstack([Xv, S, L])
                ye = np.concatenate([yv, o_s.astype(yv.dtype, copy=False), o_l.astype(yv.dtype, copy=False)])
                fa = list(args)
                fa[1:5] = [Xf, yf, Xe, ye]
                fa[12] = {"mlp_original": np.concatenate([ref_v, o_s, o_l])}
                fkw = dict(kw, oracle_train_pred=ref_f)
                rec = {"k": k, "n_fit": int(len(tr)), "n_val": int(n), "n_S": int(m_s), "n_L": int(len(L)), "cands": {}}
                for c in cands:
                    sp = dataclasses.replace(self._specs[CAND_ARM[c]], arm_id=f"porta_d1::{tag}::{c}::k{k}")
                    _, p = self._fit_eval_as(sp, CAND_ARM[c], fa, fkw)
                    p = np.asarray(p)
                    rec["cands"][c] = {"acc_ok": int(np.sum(p[:n] == yv)), "fidV_ok": int(np.sum(p[:n] == ref_v)),
                                       "fidS_ok": int(np.sum(p[n:n + m_s] == o_s)), "fidL_ok": int(np.sum(p[n + m_s:] == o_l))}
                recs.append(rec)
            return {"z": float(elig["z"]), "eligible": bool(elig["eligible"]), "stratified": bool(stratified), "folds": recs}

        # ---- ganho realizado em H (ajuste em T₁)
        def _holdout(self, args, kw, t1, h, eligible_t1):
            Xtr, ytr, fo = np.asarray(args[1]), np.asarray(args[2]), kw["fo"]
            X1, y1, Xh, yh = Xtr[t1], ytr[t1], Xtr[h], ytr[h]
            with fo.scope("porta_d1::holdout::oracle"):
                ref_1, ref_h = np.asarray(fo.predict(X1)), np.asarray(fo.predict(Xh))
            fa = list(args)
            fa[1:5] = [X1, y1, Xh, yh]
            fa[12] = {"mlp_original": ref_h}
            fkw = dict(kw, oracle_train_pred=ref_1)
            out = {"n_H": int(len(h)), "arms": {}}
            for a in tuple(CANDS) + CONTROLS:
                arm = CAND_ARM.get(a, a)
                sp = dataclasses.replace(self._specs[arm], arm_id=f"porta_d1::holdout::{a}")
                row, p = self._fit_eval_as(sp, arm, fa, fkw)
                p = np.asarray(p)
                out["arms"][a] = {"acc_ok": int(np.sum(p == yh)), "fid_ok": int(np.sum(p == ref_h)), "node_count": row.get("node_count")}
            out["eligible_t1"] = bool(eligible_t1)
            return out

        def _porta(self, spec, args, kw):
            from sklearn.model_selection import train_test_split
            seed, ytr = int(args[16]), np.asarray(args[2])
            self._unit_seed = seed
            idx = np.arange(len(ytr))
            rs = int(np.random.SeedSequence([seed & 0xFFFFFFFF, 0xD1, 0x48]).generate_state(1)[0])
            try:
                t1, h = train_test_split(idx, train_size=T1_FRACTION, stratify=ytr, random_state=rs)
                strat = True
            except ValueError:
                t1, h = train_test_split(idx, train_size=T1_FRACTION, random_state=rs)
                strat = False
            t1, h = np.sort(t1), np.sort(h)
            # não-fuga (§2/§3): T₁ e H disjuntos; as dobras da porta aninhada são posições DENTRO de T₁
            assert not (set(t1.tolist()) & set(h.tolist())), "T₁ e H não são disjuntos"
            # §10: oráculo ANINHADO — a mesma receita (``RB.fit_mlp`` já substituído pelo ``oracle_builder`` da campanha), a mesma seed,
            # treinado SÓ em T₁; serve apenas a porta aninhada e os ajustes T₁→H (árvores, rótulos de S_k/ML e fidelidade em H).
            import core.benchmark.runner as RB
            from core.scientific_experiment_contract import freeze_oracle
            Xtr = np.asarray(args[1])
            mlp_t1, info_t1 = RB.fit_mlp(Xtr[t1], ytr[t1], seed, self.cfg.mlp_trials, self.cfg.inner_cv_splits)
            fo_t1 = freeze_oracle(mlp_t1, Xtr[t1], builder="porta_d1_nested_t1")
            kw_t1 = dict(kw, fo=fo_t1)
            nested = self._gates(args, kw_t1, t1, "t1")
            nested["holdout"] = self._holdout(args, kw_t1, t1, h, nested["eligible"])
            with fo_t1.scope("porta_d1::nested_oracle_on_H"):
                h_oracle_acc = float(np.mean(np.asarray(fo_t1.predict(Xtr[h])) == ytr[h]))
            nested["nested_oracle"] = {"oracle_id": fo_t1.oracle_id, "frozen_oracle_id": kw["fo"].oracle_id,
                                       "acc_on_H": h_oracle_acc, "info": {k: v for k, v in info_t1.items() if isinstance(v, (int, float, str, bool))}}
            full = self._gates(args, kw, idx, "full")
            rec = {"t1_stratified": strat, "t1_size": int(len(t1)), "h_size": int(len(h)), "nested": nested, "full": full,
                   "leak_check": "ok: H ∩ T₁ = ∅; ML/S_k/sd só de dobras de T₁ (aninhada) ou do treino (completa); teste nunca usado"}
            row, pred = self._fit_eval_as(spec, "trepan_original", args, kw)
            row["arm"] = "porta_d1"
            row["porta_d1"] = json.dumps(rec)
            return row, pred

    runner = PortaD1Runner(cfg)
    S = runner._specs
    new = {
        "o05": (S["o_soft"], dict(AT.SOFT, hybrid_gain_eta0=0.5)),
        "o05_ll": (S["o_soft"], dict(AT.SOFT, hybrid_gain_eta0=0.5, _ll=True)),
        "r_to": (S["r_cm"], dict(AT.R_SOFT, **AT.CM, hybrid_gain_eta0=0.0)),
        "r_o05": (S["r_cm"], dict(AT.R_SOFT, **AT.CM, hybrid_gain_eta0=0.5)),
        "r_to_perm": (S["r_cm_perm"], dict(AT.R_SOFT, **AT.CM, hybrid_gain_eta0=0.0)),
        "r_to_rand": (S["r_cm_rand"], dict(AT.R_SOFT, **AT.CM, hybrid_gain_eta0=0.0, _random_groups=True)),
        "r_o05_perm": (S["r_cm_perm"], dict(AT.R_SOFT, **AT.CM, hybrid_gain_eta0=0.5)),
        "r_o05_rand": (S["r_cm_rand"], dict(AT.R_SOFT, **AT.CM, hybrid_gain_eta0=0.5, _random_groups=True)),
    }
    for aid, (base, params) in new.items():
        sp = dataclasses.replace(base, arm_id=aid, description=f"porta D1: {aid} {params}")
        runner.arms.append(sp)
        runner._specs[aid] = sp
        runner.v34_extra[aid] = params
    sp = dataclasses.replace(S["trepan_original"], arm_id="porta_d1", description="porta D1: registo das portas (linha = TO)")
    runner.arms.append(sp)
    runner._specs["porta_d1"] = sp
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
    ap.add_argument("--out", default="results/porta_d1")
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
        from validation.benchmark.report_porta_d1 import report
        print(report(out))


if __name__ == "__main__":
    main()
