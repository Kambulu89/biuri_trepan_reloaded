"""Que resultados existem na sessão. Uma só definição, usada pelos cliques e pelo estado dos botões. Sem Qt.

Cada modo publica o seu resultado em atributos diferentes (MLP e árvores no modo interativo; ``benchmark_outcome`` no SCIENTIFIC / BENCHMARK;
``as_trepan_outcome`` no AS-TREPAN, no v4 e numa sessão aberta). Perguntar só pelo ``mlp_model`` dava «Treine o modelo» depois de treinar.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np

INTERACTIVE, BENCHMARK, AS_TREPAN = "interactive", "benchmark", "as_trepan"


def results_kind(app: Any) -> Optional[str]:
    """Tipo de resultado disponível e atual, ou ``None`` (nunca houve treino nem sessão, ou ficou desatualizado)."""
    if getattr(app, "_stale_models_reason", None):
        return None
    if getattr(app, "as_trepan_outcome", None) is not None:
        return AS_TREPAN
    if getattr(app, "benchmark_outcome", None) is not None and getattr(app, "benchmark_view", None) is not None:
        return BENCHMARK
    if getattr(app, "mlp_model", None) is not None:
        return INTERACTIVE
    return None


def benchmark_explanation(outcome: Any, *, owl_path: Optional[str] = None) -> Optional[SimpleNamespace]:
    """Vista do resultado SCIENTIFIC / BENCHMARK no formato que as explicações dos modos AS-TREPAN já leem.

    Usa as MESMAS árvores avaliadas, o MESMO Oracle congelado e a mesma matriz de treino: nada é treinado nem recalculado.
    O Reloaded em espaço aumentado (colunas ``onto_*``) não entra nos contrafactuais (as colunas derivadas não podem mudar sozinhas); fica
    disponível nas regras em linguagem natural, com a sua própria matriz.
    """
    art = dict(getattr(outcome, "artifacts", None) or {})
    if art.get("X_model_train") is None or art.get("oracle") is None:
        return None
    from core.reloaded_v4 import ExplanationContext
    from core.v4.semantics import V4Semantics, semantics_from_owl

    names = [str(n) for n in art["feature_names_original"]]
    X_train, X_all = np.asarray(art["X_model_train"], dtype=float), np.asarray(art["X_model_all"], dtype=float)
    categorical = set(art.get("categorical_columns") or ())
    origins = [{"source_column": str(o["source_column"]), "kind": "nominal" if o["source_column"] in categorical else "numeric",
                "role": "missing_indicator" if str(o["name"]).startswith("missingindicator_") else "value"} for o in art.get("feature_origins") or []]
    encoded = any(o["source_column"] != n or o["kind"] != "numeric" or o["role"] != "value" for o, n in zip(origins, names))
    encoding = {"encoded_feature_names": names, "origins": origins} if encoded else None
    semantics = V4Semantics(reason="sem ontologia")
    if owl_path:
        try:
            semantics = semantics_from_owl(str(owl_path), names, origins=origins if encoded else None)
        except Exception as exc:  # noqa: BLE001 - as explicações funcionam sem restrições OWL, e o motivo fica à vista
            logging.getLogger("biuri.gui").warning("Restrições OWL indisponíveis para as explicações: %s", exc)
            semantics = V4Semantics(reason=f"leitura da ontologia falhou: {type(exc).__name__}")
    oracle = art["oracle"]
    models, extra_views = {"trepan_original": art["trepan_original"]}, {}
    reloaded = art.get("trepan_reloaded")
    if reloaded is not None and art.get("X_reloaded_all") is None:
        models["trepan_reloaded"] = reloaded
    elif reloaded is not None:
        width = len(names)
        extra_views["Trepan-Reloaded"] = SimpleNamespace(
            tree=reloaded, X=np.asarray(art["X_reloaded_all"], dtype=float), feature_names=[str(n) for n in art["feature_names_reloaded"]],
            predict=lambda rows, _w=width: oracle.predict(np.asarray(rows)[:, :_w]))
    return SimpleNamespace(
        feature_names=names, class_names=[str(c) for c in art["class_names"]], dataset_X=X_all, encoding=encoding, models=models,
        extra_views=extra_views, context=ExplanationContext(X_train, oracle, semantics, art.get("y_train"), None), oracle="benchmark", seed=None,
        options=None, conformal=None)


__all__ = ["AS_TREPAN", "BENCHMARK", "INTERACTIVE", "benchmark_explanation", "results_kind"]
