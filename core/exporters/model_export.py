"""Documento exportável de um braço de um resultado (v3.4.3 ou v4) e gravação com verificação das previsões."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from core.exporters.python_code import json_source, python_source
from core.exporters.spec import model_spec
from core.exporters.sql_code import sql_source
from core.v4.natural_explanations import class_label

FORMATS = ("py", "json", "sql")
CHECK_ROWS = 400


class ExportMismatch(RuntimeError):
    """O ficheiro gerado não reproduz o modelo: nada é gravado."""


def exportable_arms(outcome) -> List[str]:
    return [arm for arm, m in (getattr(outcome, "models", None) or {}).items() if hasattr(m, "root_")]


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def _clean(v: Any) -> Any:
    """Só tipos do JSON; um número não finito passa a null."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    v = v.item() if hasattr(v, "item") else v
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v if v is None or isinstance(v, (bool, int, float, str)) else str(v)


def _conformal(outcome, names, class_names) -> Optional[Dict[str, Any]]:
    c = getattr(outcome, "conformal", None)
    if c is None:
        return None
    return {"alpha": float(c.alpha), "guarantee": c.audit_["guarantee"], "classes": [_clean(v) for v in c.classes_],
            "class_names": [class_label(v, class_names) for v in c.classes_], "leaf_groups": {str(k): int(g) for k, g in c.groups_.items()},
            "thresholds": {str(k): _clean(float(q)) for k, q in c.quantiles_.items()},           # null = conjunto com todas as classes
            "model": model_spec(c.unit_.tree, names, class_names)}


def build_document(outcome, arm: str, name: str) -> Dict[str, Any]:
    """Tudo o que se exporta de um braço. ``name`` é o nome mostrado ao utilizador."""
    tree = (outcome.models or {}).get(arm)
    if tree is None:
        raise ValueError("Este modelo não existe no resultado atual.")
    names, class_names = [str(n) for n in outcome.feature_names], [str(c) for c in outcome.class_names]
    model = model_spec(tree, names, class_names)
    conformal = _conformal(outcome, names, class_names) if arm == "base_v4" else None          # os conjuntos são os da base v4
    options = getattr(outcome, "options", None)
    context = getattr(outcome, "context", None)
    hashes = {"model_sha256": _sha(model)}
    if conformal is not None:
        hashes["conformal_sha256"] = _sha(conformal)
    if context is not None:
        hashes["training_matrix_sha256"] = hashlib.sha256(np.ascontiguousarray(context.X_train, dtype="<f8").tobytes()).hexdigest()
    params = tree.get_params() if hasattr(tree, "get_params") else {}
    return {"format": "biuri-model", "format_version": 1, "name": str(name),
            "metadata": _clean({"arm": arm, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "oracle": outcome.oracle,
                                "seed": outcome.seed, "options": dataclasses.asdict(options) if options is not None else None, "parameters": params,
                                "evidence": "observed_only"}),
            "metrics": _clean(outcome.metrics().get(arm) or {}), "hashes": hashes, "model": model, "conformal": conformal,
            "dictionary": _clean((outcome.encoding or {}).get("dictionary"))}


def _check_rows(outcome) -> np.ndarray:
    context = getattr(outcome, "context", None)
    if context is None or not len(context.X_train):
        raise ExportMismatch("O resultado não guardou dados de treino para confirmar o ficheiro exportado.")
    X = np.asarray(context.X_train, dtype=float)
    return X[np.unique(np.linspace(0, len(X) - 1, min(CHECK_ROWS, len(X))).astype(int))]


def _python_predictions(source: str, X: np.ndarray) -> List[str]:
    scope: Dict[str, Any] = {"__name__": "modelo_exportado"}
    exec(compile(source, "<modelo exportado>", "exec"), scope)        # código gerado agora mesmo por este módulo
    return [scope["predict"](row) for row in X.tolist()]


def _sql_predictions(document, X: np.ndarray) -> List[Optional[str]]:
    spec = document["model"]
    used = spec["used_features"] or [0]
    db = sqlite3.connect(":memory:")
    try:
        cols = ['"' + spec["features"][j].replace('"', '""') + '"' for j in used]
        db.execute(f"CREATE TABLE dados ({', '.join(c + ' REAL' for c in cols)})")
        db.executemany(f"INSERT INTO dados VALUES ({', '.join('?' for _ in cols)})", X[:, used].tolist())
        return [r[-1] for r in db.execute(sql_source(document))]
    finally:
        db.close()


def export_model(outcome, arm: str, path: str, *, name: str, fmt: Optional[str] = None) -> Dict[str, Any]:
    """Grava ``path`` (.py, .json ou .sql) depois de confirmar as previsões em linhas do treino. Devolve ``{path, format, checked_rows}``."""
    fmt = (fmt or os.path.splitext(path)[1].lstrip(".")).lower()
    if fmt not in FORMATS:
        raise ValueError(f"Formato desconhecido: {fmt or '(nenhum)'}. Use .py, .json ou .sql.")
    document = build_document(outcome, arm, name)
    X = _check_rows(outcome)
    tree = outcome.models[arm]
    names = dict(zip(document["model"]["classes"], document["model"]["class_names"]))
    expected = [names[_clean(v)] for v in tree.predict(X)]
    if fmt == "sql":
        text, got = sql_source(document), _sql_predictions(document, X)
    else:
        source = python_source(document)
        text, got = (source if fmt == "py" else json_source(document)), _python_predictions(source, X)
    wrong = sum(a != b for a, b in zip(expected, got))
    if wrong or len(got) != len(expected):
        raise ExportMismatch(f"O ficheiro gerado difere do modelo em {wrong} de {len(expected)} linhas; não foi gravado.")
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(tmp, path)
    return {"path": path, "format": fmt, "checked_rows": len(expected)}


__all__ = ["FORMATS", "ExportMismatch", "build_document", "export_model", "exportable_arms"]
