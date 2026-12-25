"""Modos de execução: o exploratório (interativo) nunca é benchmark científico por omissão.

- ``SCIENTIFIC_BENCHMARK``: usa exatamente o pipeline científico (``core/scientific_benchmark_service.py`` ->
  ``train_production_dataframe``) com o contrato do oráculo congelado. Os seus resultados podem ser usados como benchmark.
- ``INTERACTIVE_EXPLORATORY``: o modo normal da GUI (MLP com Optuna, interação, cache). Resultados exploratórios:
  não são utilizados automaticamente como benchmark científico.
- ``AS_TREPAN_EXPERIMENTAL``: AS-TREPAN v3.4.2 (``core/as_trepan.py``, o MESMO código da campanha DEV v3.4.2) ao lado de MLP, C4.5,
  TREPAN Original e O_soft+LL, sobre o dataset e a ontologia carregados. Experimental: uma partição, uma seed (``observed_only``).
- ``TREPAN_RELOADED_V4``: a base v4 decidida na Fase 4.2 (``core/reloaded_v4.py``) ao lado de MLP, C4.5 e TREPAN Original. O nome é um rótulo
  visual: a base não usa ontologia. Também ``observed_only``.
"""
from __future__ import annotations

import enum


class ExecutionMode(str, enum.Enum):
    SCIENTIFIC_BENCHMARK = "SCIENTIFIC_BENCHMARK"
    INTERACTIVE_EXPLORATORY = "INTERACTIVE_EXPLORATORY"
    AS_TREPAN_EXPERIMENTAL = "AS_TREPAN_EXPERIMENTAL"
    TREPAN_RELOADED_V4 = "TREPAN_RELOADED_V4"

    @property
    def label(self) -> str:
        return {"SCIENTIFIC_BENCHMARK": "SCIENTIFIC / BENCHMARK",
                "INTERACTIVE_EXPLORATORY": "INTERACTIVE / EXPLORATORY",
                "AS_TREPAN_EXPERIMENTAL": "AS-TREPAN v3.4.2 (experimental)",
                "TREPAN_RELOADED_V4": "Trepan-Reloaded (v4)"}[self.value]

    @property
    def usable_as_benchmark(self) -> bool:
        return self is ExecutionMode.SCIENTIFIC_BENCHMARK


def parse_mode(value) -> ExecutionMode:
    if isinstance(value, ExecutionMode):
        return value
    try:
        return ExecutionMode(str(value))
    except ValueError as exc:
        raise ValueError(f"Modo de execução desconhecido: {value!r}") from exc


DEFAULT_MODE = ExecutionMode.INTERACTIVE_EXPLORATORY

__all__ = ["ExecutionMode", "parse_mode", "DEFAULT_MODE"]
