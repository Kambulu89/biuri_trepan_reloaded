"""Ambiente numérico reprodutível para os pontos de entrada do BIURI (plano de correção, item A6 / P13).

Com BLAS/OpenMP multithread, a ordem das somas em vírgula flutuante pode variar entre execuções e entre máquinas,
e o MLP treinado (logo o ``oracle_id``) deixa de ser reproduzível bit a bit. ``pin_numeric_threads`` fixa uma
thread por biblioteca numérica:

* antes de o numpy ser importado, através das variáveis de ambiente (também herdadas por subprocessos);
* se as bibliotecas já estiverem carregadas, também em tempo de execução, através do ``threadpoolctl``.

Política global e dataset-agnóstica. Não define ``OPENBLAS_CORETYPE``: forçar um núcleo de CPU (como faz o
benchmark, que corre num ambiente controlado) pode falhar em máquinas sem esse conjunto de instruções.

Um valor já definido pelo utilizador numa variável é respeitado (``os.environ.setdefault``); o estado efetivo
fica em ``numeric_environment_report()`` para ser registado nos relatórios.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

_RUNTIME_LIMITER: Any = None   # mantém a referência ao limitador do threadpoolctl (não é usado como contexto)


def pin_numeric_threads(n_threads: int = 1) -> Dict[str, Any]:
    """Fixa ``n_threads`` threads nas bibliotecas numéricas e devolve o relatório do estado efetivo.

    Idempotente. Chamar o mais cedo possível em cada ponto de entrada (antes de ``import numpy``); chamado depois,
    continua a funcionar porque limita também as bibliotecas já carregadas.
    """
    global _RUNTIME_LIMITER
    for name in THREAD_ENV_VARS:
        os.environ.setdefault(name, str(int(n_threads)))
    if "numpy" in sys.modules:
        try:
            from threadpoolctl import threadpool_limits
            _RUNTIME_LIMITER = threadpool_limits(limits=int(os.environ["OMP_NUM_THREADS"]))
        except Exception:                      # threadpoolctl ausente: as variáveis de ambiente continuam a valer
            _RUNTIME_LIMITER = None
    return numeric_environment_report()


def numeric_environment_report() -> Dict[str, Any]:
    """Variáveis de ambiente e, se o numpy estiver carregado, threads efetivas por biblioteca."""
    report: Dict[str, Any] = {"env": {name: os.environ.get(name) for name in THREAD_ENV_VARS}}
    if "numpy" in sys.modules:
        try:
            from threadpoolctl import threadpool_info
            report["threadpools"] = [
                {"user_api": i.get("user_api"), "internal_api": i.get("internal_api"), "num_threads": i.get("num_threads")}
                for i in threadpool_info()
            ]
        except Exception:
            report["threadpools"] = None
    return report
