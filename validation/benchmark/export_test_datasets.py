"""Exporta para ``data/test_datasets/`` todos os datasets usados nos testes/validação DEV, prontos a carregar na GUI (CSV + ontologia OWL).

Só lê os carregadores registados e gera os sintéticos de diagnóstico com sementes fixas; não treina modelos nem toca nos brutos.
    python -m validation.benchmark.export_test_datasets            # (re)escreve data/test_datasets/ e o MANIFEST.json com sha256
Cada pasta ``<id>/`` tem ``<id>.csv`` (atributos + coluna ``class`` com o nome da classe) e, quando existe, ``<id>.owl`` (cópia byte a byte
da ontologia congelada usada na validação; o original continua em ``validation/benchmark/ontologies/``).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from validation.benchmark import datasets as ds_mod
from validation.benchmark import datasets_categorical as cat_mod

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "test_datasets"
REGISTERED = ("iris", "wine", "breast_cancer", "digits", "synthetic_binary", "synthetic_3class")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(dataset_id: str, frame: pd.DataFrame, owl: Path | None, info: Dict) -> Dict:
    d = OUT / dataset_id
    d.mkdir(parents=True, exist_ok=True)
    csv = d / f"{dataset_id}.csv"
    frame.to_csv(csv, index=False, lineterminator="\n")
    rec = {"csv": str(csv.relative_to(ROOT)), "csv_sha256": _sha(csv), "rows": int(len(frame)), "attributes": int(frame.shape[1] - 1),
           "class_counts": {str(k): int(v) for k, v in frame["class"].value_counts().sort_index().items()}, **info}
    if owl is not None and owl.exists():
        dst = d / f"{dataset_id}.owl"
        if owl.resolve() != dst.resolve():
            shutil.copyfile(owl, dst)
        rec.update(owl=str(dst.relative_to(ROOT)), owl_sha256=_sha(dst), owl_source=str(owl.relative_to(ROOT)))
        assert rec["owl_sha256"] == _sha(owl)
    return rec


def _registered(dataset_id: str) -> Dict:
    spec = ds_mod.REGISTRY[dataset_id]
    ds, _target, classes = spec.load()
    frame = pd.DataFrame(ds.X, columns=ds.feature_names)
    frame["class"] = [str(classes[int(v)]) for v in ds.y]
    return _write(dataset_id, frame, spec.ontology_path, {"kind": spec.kind, "origin": spec.origin, "role": "DEV (validação/regressão)"})


def _german() -> Dict:
    X, y = cat_mod.german_frame()                               # atributos ORIGINAIS (códigos UCI A11…), antes do one-hot
    frame = X.copy()
    frame["class"] = np.where(y == 1, "bad", "good")
    spec = ds_mod.REGISTRY["german_credit"]
    return _write("german_credit", frame, spec.ontology_path,
                  {"kind": spec.kind, "origin": spec.origin, "role": "DEV categórico (EC1: exposto ⇒ inelegível para o confirmatório)",
                   "note": "a ontologia descreve as colunas one-hot <atributo>__<nível> (a GUI gera-as pela codificação EC11)"})


def _imbalanced_mixed(seed: int = 42, n: int = 1200, ratio: float = 4.4, sep: float = 1.5) -> Dict:
    """O sintético desequilibrado do diagnóstico da v3.4.3 (40 numéricos + 8 nominais de 3 níveis; 4,4:1)."""
    from sklearn.datasets import make_classification
    w = 1 / (1 + ratio)
    X, y = make_classification(n, 40, n_informative=12, n_redundant=8, n_classes=2, weights=[1 - w, w], flip_y=0.03, class_sep=sep,
                               random_state=seed)
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(X, columns=[f"num{i}" for i in range(40)])
    for i in range(8):
        frame[f"cat{i}"] = np.array(["a", "b", "c"])[np.digitize(X[:, i] + 0.5 * rng.normal(size=n), [-0.5, 0.5])]
    frame["class"] = np.where(y == 1, "minoritaria", "maioritaria")
    groups = {f"Bloco{k}": [f"num{i}" for i in range(k * 8, k * 8 + 8)] for k in range(5)}
    groups["Categorias"] = [f"cat{i}" for i in range(8)]
    owl = _domain_owl("synthetic_imbalanced_mixed", frame, groups)
    return _write("synthetic_imbalanced_mixed", frame, owl,
                  {"kind": "synthetic_diagnostic", "origin": f"make_classification(seed={seed}, n={n}, 4,4:1, class_sep={sep}) + 8 nominais",
                   "role": "diagnóstico da poda MDL em desequilíbrio (PROPOSTA_V343_DESEQUILIBRIO.md)",
                   "note": "ontologia sintética gerada por atributo (expandida às colunas EC11 pelo nome)"})


def _mixed_missing(seed: int = 5, n: int = 160) -> Dict:
    """O ARFF misto com faltas dos testes da GUI (numérico + 2 nominais, '?' em idade e cor)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        rows.append({"idade": np.nan if i % 9 == 0 else float(20 + rng.integers(0, 50)),
                     "cor": None if i % 7 == 0 else ["azul", "verde", "vermelho"][i % 3],
                     "nivel": ["baixo", "medio", "alto"][(i // 3) % 3],
                     "class": "sim" if (i % 3 == 0) or (i % 5 == 0) else "nao"})
    frame = pd.DataFrame(rows)
    rec = _write("synthetic_mixed_missing", frame, None,
                 {"kind": "synthetic_test", "origin": f"tests/test_gui_as_trepan.py (seed={seed})", "role": "teste EC11 (faltas + nominais)"})
    arff = OUT / "synthetic_mixed_missing" / "synthetic_mixed_missing.arff"
    lines = ["@relation synthetic_mixed_missing", "@attribute idade numeric", "@attribute cor {azul,verde,vermelho}",
             "@attribute nivel {baixo,medio,alto}", "@attribute class {sim,nao}", "@data"]
    for r in rows:
        lines.append(",".join(["?" if (isinstance(r["idade"], float) and np.isnan(r["idade"])) else f"{int(r['idade'])}",
                               r["cor"] or "?", r["nivel"], r["class"]]))
    arff.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rec.update(arff=str(arff.relative_to(ROOT)), arff_sha256=_sha(arff))
    return rec


def _domain_owl(dataset_id: str, frame: pd.DataFrame, groups: Dict[str, List[str]]) -> Path:
    """TBox de domínio sintética (sem indivíduos) com grupos por atributo; nominais declarados pelas suas colunas EC11 inferidas."""
    from core.benchmark.domain_tbox import create_domain_tbox
    from core.ec11_encoding import dictionary_from_frame, encode, expand_groups_to_encoded
    d = dictionary_from_frame(frame, "class")
    origins = encode(frame.drop(columns=["class"]), d).origins
    path = OUT / dataset_id / f"{dataset_id}.owl"
    path.parent.mkdir(parents=True, exist_ok=True)
    create_domain_tbox(path, dataset_name=dataset_id, groups=expand_groups_to_encoded(groups, origins))
    return path


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"generator": "python -m validation.benchmark.export_test_datasets", "datasets": {}}
    for dataset_id in REGISTERED:
        manifest["datasets"][dataset_id] = _registered(dataset_id)
    manifest["datasets"]["german_credit"] = _german()
    manifest["datasets"]["synthetic_imbalanced_mixed"] = _imbalanced_mixed()
    manifest["datasets"]["synthetic_mixed_missing"] = _mixed_missing()
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for k, v in manifest["datasets"].items():
        print(f"{k}: {v['rows']} linhas × {v['attributes']} atributos, classes {v['class_counts']}, owl={'sim' if 'owl' in v else 'não'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
