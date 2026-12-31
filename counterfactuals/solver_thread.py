"""Executa o solver HiGHS (``scipy.optimize.milp``) sempre no mesmo fio, que nunca termina.

O HiGHS guarda estado por fio (``thread_local``) com um destrutor. Nos binários do SciPy para Windows (MinGW, TLS emulado) essa memória é
libertada antes de o destrutor correr, que depois escreve em memória já reutilizada: corrompe o *heap* e o programa cai mais tarde num sítio
sem relação aparente (HiGHS #3904; em Linux/glibc, HiGHS #3826 também rebenta à saída do fio). Acontece sempre que um fio de vida curta que
resolveu um problema termina, como o ``QThread`` de um cálculo da janela. Um fio permanente nunca chega a esse destrutor.

``threads=1`` não chega: o fio que chama continua a ter o estado ``thread_local``.
"""
from __future__ import annotations

import queue
import threading
from typing import Any, Callable

_lock = threading.Lock()
_jobs: "queue.SimpleQueue" = queue.SimpleQueue()
_thread: threading.Thread | None = None


def _serve(jobs: "queue.SimpleQueue") -> None:
    while True:
        fn, args, kwargs, box, done = jobs.get()
        try:
            box.append((True, fn(*args, **kwargs)))
        except BaseException as exc:  # noqa: BLE001 - o erro volta a quem pediu; o fio do solver não pode morrer
            box.append((False, exc))
        done.set()
        del fn, args, kwargs, box, done


def _solver_thread() -> threading.Thread:
    global _thread, _jobs
    with _lock:
        if _thread is None or not _thread.is_alive():                 # 1.ª chamada, ou processo filho depois de um fork
            _jobs = queue.SimpleQueue()
            # daemon e sem ``ThreadPoolExecutor``: este faz terminar os seus fios à saída do programa, que é o que se quer evitar
            _thread = threading.Thread(target=_serve, args=(_jobs,), name="highs-solver", daemon=True)
            _thread.start()
        return _thread


def run_on_solver_thread(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """``fn(*args, **kwargs)`` no fio permanente do solver; devolve o resultado ou relança a exceção no fio que chamou."""
    if threading.current_thread() is _solver_thread():
        return fn(*args, **kwargs)
    box: list = []
    done = threading.Event()
    _jobs.put((fn, args, kwargs, box, done))
    done.wait()
    ok, value = box[0]
    if ok:
        return value
    raise value


__all__ = ["run_on_solver_thread"]
