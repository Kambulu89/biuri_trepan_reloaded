"""Etapas reais e cancelamento de uma execução v3.4.3 ou v4, observados por fora: nenhum cálculo muda.

``observe_run`` envolve, só durante a execução e só para a sua thread, funções por onde o executor passa sempre. Cada uma avisa a etapa ou
pergunta se foi pedido o cancelamento, e depois corre tal como antes. O cancelamento é visto entre cálculos: antes de cada ajuste de um MLP e
em cada consulta ao Oracle, ou seja, várias vezes durante a construção de cada árvore.
"""
from __future__ import annotations

import contextlib
import functools
import threading
from typing import Callable, Optional

ORACLE, TUNING, EXTRAS = "oracle", "tuning", "extras"


class RunCancelled(BaseException):
    """Deriva de ``BaseException`` para atravessar os ``except Exception`` que registam a falha de um braço e continuam."""


@contextlib.contextmanager
def observe_run(on_stage: Callable[[str], None], cancelled: Optional[Callable[[], bool]] = None):
    """``on_stage`` recebe ``oracle``, ``tuning``, o identificador de cada braço e ``extras`` (conformal e experimentos separados)."""
    from sklearn.neural_network import MLPClassifier

    import core.as_trepan as AT
    import core.benchmark.runner as RB
    import core.reloaded_v4 as R4
    import core.v4.calibration_unit as CU
    from core.scientific_experiment_contract import FrozenOracle
    me, last, undo = threading.get_ident(), [None], []

    def check() -> None:
        if cancelled is not None and cancelled():
            raise RunCancelled()

    def stage(key: str) -> None:
        check()
        if last[0] != key:
            last[0] = key
            on_stage(key)

    def before(owner, name: str, action) -> None:
        original = getattr(owner, name)
        own = name in vars(owner)

        @functools.wraps(original)
        def wrapped(*a, **k):
            if threading.get_ident() == me:
                action(*a)
            return original(*a, **k)

        setattr(owner, name, wrapped)
        undo.append((owner, name, original, own))

    try:
        before(MLPClassifier, "fit", lambda *a: check())
        before(FrozenOracle, "_count", lambda *a: check())
        before(RB.BenchmarkRunner, "_structural_protocol", lambda *a: stage(TUNING))
        before(AT.V34Runner, "_run_arm", lambda _self, spec, *a: stage(spec.arm_id))
        before(CU, "fit_calibration_unit", lambda *a: stage(EXTRAS))
        before(R4, "_hybrid", lambda *a: stage(EXTRAS))
        before(R4, "_enrichment", lambda *a: stage(EXTRAS))
        stage(ORACLE)
        yield
        check()
    finally:
        for owner, name, original, own in reversed(undo):
            if own:
                setattr(owner, name, original)
            else:
                delattr(owner, name)


__all__ = ["observe_run", "RunCancelled", "ORACLE", "TUNING", "EXTRAS"]
