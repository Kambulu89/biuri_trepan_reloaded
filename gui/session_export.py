"""«Exportar resultados (dados)» para os resultados que não vêm do pipeline interativo (benchmark, AS-TREPAN, v4, sessão aberta).

Grava só o que o resultado já contém; nada é recalculado nem retreinado.
"""
from __future__ import annotations

import json
import os
from typing import Any, List

from gui.session_results import BENCHMARK, results_kind


def _write(directory: str, name: str, text: str, written: List[str]) -> None:
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    written.append(path)


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)


def export_outcome(app: Any, directory: str, stamp: str) -> List[str]:
    """Devolve os caminhos escritos."""
    written: List[str] = []
    _write(directory, f"resultados_biuri_{stamp}.txt", app.results_text.toPlainText(), written)
    if results_kind(app) == BENCHMARK:
        from gui.export_results import export_results
        outcome = app.benchmark_outcome
        target = os.path.join(directory, f"experimento_{outcome.result.provenance.experiment_id}_{stamp}")
        export_results(outcome.result, target)
        written.append(target)
        _write(directory, f"relatorio_benchmark_{stamp}.json", _json(outcome.report), written)
        return written
    outcome = app.as_trepan_outcome
    result = outcome.result
    _write(directory, f"metricas_{stamp}.json", _json(outcome.metrics()), written)
    _write(directory, f"protocolo_{stamp}.json",
           _json({"oracle": outcome.oracle, "seed": outcome.seed, "class_names": list(outcome.class_names),
                  "feature_names": list(outcome.feature_names), "splits": getattr(result, "splits", None),
                  "class_counts": getattr(result, "class_counts", None), "skipped": getattr(result, "skipped", None)}), written)
    predictions = getattr(result, "predictions", None)
    if predictions is not None and hasattr(predictions, "to_csv"):
        path = os.path.join(directory, f"previsoes_teste_{stamp}.csv")
        predictions.to_csv(path, index=False)
        written.append(path)
    return written


__all__ = ["export_outcome"]
