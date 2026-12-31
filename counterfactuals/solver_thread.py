"""O HiGHS (``scipy.optimize.milp``) corre sempre no mesmo fio, que não termina enquanto o programa corre.

Nas compilações MinGW do HiGHS, usadas pelas distribuições do SciPy para Windows, um fio do escalonador que termina liberta os dados
locais antes de o destrutor os usar (ERGO-Code/HiGHS#3904): a memória corrompe-se em silêncio e o programa cai mais tarde, noutro sítio.
Cada cálculo do painel corre num ``QThread`` novo, por isso chamar o HiGHS diretamente criava e terminava desses fios a cada clique.
"""
from __future__ import annotations

import queue
import threading
from concurrent.futures import Future
from typing import Any, Callable, Optional

_jobs: "queue.SimpleQueue" = queue.SimpleQueue()
_thread: Optional[threading.Thread] = None
_lock = threading.Lock()


def _serve() -> None:
    while True:
        future, call = _jobs.get()
        try:
            future.set_result(call())
        except BaseException as exc:  # noqa: BLE001 - a exceção volta ao fio que pediu o cálculo
            future.set_exception(exc)
        del future, call                                             # não reter o último problema nem o resultado


def on_solver_thread(call: Callable[[], Any]) -> Any:
    """Corre ``call()`` no fio do solver e devolve o resultado; os pedidos de vários fios fazem fila."""
    global _thread
    with _lock:
        if _thread is None or not _thread.is_alive():                # o fio não sobrevive a um fork
            _thread = threading.Thread(target=_serve, name="highs", daemon=True)   # daemon: nunca é terminado à saída
            _thread.start()
    if threading.current_thread() is _thread:
        return call()
    future: Future = Future()
    _jobs.put((future, call))
    return future.result()


__all__ = ["on_solver_thread"]
