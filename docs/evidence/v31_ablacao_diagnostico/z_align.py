"""Diagnóstico: z(O,D) da ontologia real e da permutada nas linhas de TREINO de cada unidade v3.1 (não corre TREPAN)."""
import json, sys
from pathlib import Path
from validation.benchmark import run as R
import numpy as np
from validation.benchmark import datasets as ds_mod
from core.benchmark.runner import BenchmarkRunner
from core.benchmark.splits import make_splits
from core.benchmark.semantic import ShuffledSemanticProvider
from core import semantic_coherence as SC
raw = Path(sys.argv[1]); out = []
for d in ["iris", "wine", "breast_cancer", "digits"]:
    spec = ds_mod.REGISTRY[d]; ds, _, _ = spec.load()
    for s in [42, 7, 123, 2024, 11]:
        cfg = R.benchmark_config(s); runner = BenchmarkRunner(cfg, [])
        prov = runner._provider(str(spec.ontology_path))
        (sp,) = make_splits(ds.y, scheme=cfg.scheme, seeds=cfg.seeds, test_size=cfg.test_size,
                            n_splits=cfg.n_splits, n_repeats=cfg.n_repeats, base_seed=cfg.base_seed)
        ref = json.loads((raw / d / f"seed{s}" / "split.json").read_text())
        ok = sp.split_hash in json.dumps(ref)
        seed = int(sp.seed) + 1000 * int(sp.repeat) + int(sp.fold)
        Xtr = ds.X[sp.train_idx]
        ctx = prov.build(Xtr, ds.feature_names, seed)
        shuf = ShuffledSemanticProvider(prov).from_context(ctx, seed)
        p = len(ds.feature_names); rho = SC.spearman_matrix(Xtr)
        a = SC.alignment(list(ctx.groups)[:p], rho, seed=seed)
        b = SC.alignment(list(shuf.groups)[:p], rho, seed=seed)
        n_grp = sum(g is not None for g in list(ctx.groups)[:p])
        out.append(dict(ds=d, seed=s, split_ok=ok, n_feat=p, n_grouped=n_grp, n_groups=len({g for g in list(ctx.groups)[:p] if g}),
                        z_real=a["z"], A_real=a["A"], status=a["status"], z_perm=b["z"]))
        print(out[-1], flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1, default=str)
