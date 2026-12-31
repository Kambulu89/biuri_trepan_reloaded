"""Estabilidade em Windows: criar e largar janelas entre cálculos com o HiGHS feitos em fios de vida curta.

Guarda contra o «access violation» intermitente (a queda aparecia a percorrer os widgets de uma janela nova, mas a memória era corrompida
antes, quando terminava um fio do HiGHS). ``python tests/test_window_solver_stress.py --child`` corre o stress num processo à parte.
"""
import ast
import gc
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from counterfactuals import rule_paths as RP  # noqa: E402

ROUNDS = 20


def solve_one():
    """Um programa inteiro misto pequeno: máximo de x + y com x + y <= 3.5, x inteiro e 0 <= x, y <= 2."""
    program = RP._Program()
    x, y = program.variable(0, 2, cost=-1.0, integer=1), program.variable(0, 2, cost=-1.0)
    program.row({x: 1.0, y: 1.0}, high=3.5)
    solution = program.solve()
    assert solution is not None and np.isclose(solution.sum(), 3.5), solution


def test_solver_never_runs_on_the_thread_that_asks(monkeypatch):
    used, real = [], RP.milp

    def spy(*a, **k):
        used.append(threading.current_thread())
        return real(*a, **k)
    monkeypatch.setattr(RP, "milp", spy)
    callers = []
    for _ in range(4):                                                    # como o painel: um fio novo por cálculo
        callers.append(threading.Thread(target=solve_one))
        callers[-1].start()
        callers[-1].join(60)
    solve_one()
    assert len(used) == 5 and len(set(used)) == 1, used
    assert used[0].is_alive() and used[0] not in [*callers, threading.current_thread()]


def test_solver_errors_reach_the_caller(monkeypatch):
    def broken(*a, **k):
        raise ValueError("sem solver")
    monkeypatch.setattr(RP, "milp", broken)
    with pytest.raises(ValueError, match="sem solver"):
        solve_one()
    monkeypatch.undo()
    solve_one()                                                           # o fio continua a servir


def test_highs_is_only_called_through_the_solver_thread():
    """``milp``/``linprog`` chamados fora de um ``lambda`` entregue a ``on_solver_thread`` voltariam a criar fios que terminam."""
    loose = []
    for folder in ("core", "gui", "counterfactuals"):
        for path in (ROOT / folder).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            wrapped = {id(n) for c in ast.walk(tree) if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "on_solver_thread"
                       for a in c.args for n in ast.walk(a)}
            loose += [f"{path.relative_to(ROOT)}:{c.lineno}" for c in ast.walk(tree)
                      if isinstance(c, ast.Call) and getattr(c.func, "id", getattr(c.func, "attr", "")) in ("milp", "linprog") and id(c) not in wrapped]
    assert not loose, loose


def test_windows_survive_repeated_creation_between_solver_threads():
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONUTF8="1")
    run = subprocess.run([sys.executable, "-X", "faulthandler", __file__, "--child"], cwd=str(ROOT), env=env, capture_output=True,
                         text=True, encoding="utf-8", errors="replace", timeout=600)
    assert run.returncode == 0 and f"OK {ROUNDS}" in run.stdout, (run.returncode, run.stdout[-2000:], run.stderr[-6000:])


def child() -> None:
    from PyQt6.QtCore import QThread
    from PyQt6.QtWidgets import QApplication

    class Worker(QThread):
        error = None

        def run(self):
            try:
                solve_one()
            except BaseException as exc:  # noqa: BLE001
                self.error = exc

    app = QApplication.instance() or QApplication([])
    from gui.biuri_app_complete import BiuriApp
    gc.set_threshold(100, 5, 5)                                           # coletas frequentes: destrói janelas largadas a meio das seguintes
    for i in range(ROUNDS):
        worker = Worker()
        worker.start()
        assert worker.wait(60_000) and worker.error is None, worker.error
        window = BiuriApp()
        if i % 4 == 0:
            window.change_language("en")
            window.change_language("pt")
        window.close()
        del window, worker
        app.processEvents()
    print("OK", ROUNDS, flush=True)


if __name__ == "__main__" and "--child" in sys.argv:
    child()
