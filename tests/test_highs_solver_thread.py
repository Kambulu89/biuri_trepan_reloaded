"""O HiGHS só corre no fio permanente: um fio de vida curta que o use corrompe o *heap* quando termina (Windows; ver ``solver_thread``)."""
import ast
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from counterfactuals import rule_paths as RP
from counterfactuals.solver_thread import run_on_solver_thread

ROOT = Path(__file__).resolve().parents[1]


def _program():
    p = RP._Program()
    a, b = p.variable(0, 10, cost=-1.0, integer=1), p.variable(0, 10, cost=-2.0, integer=1)
    p.row({a: 1.0, b: 1.0}, high=5.0)
    return p


def _in_new_thread(fn):
    out = []
    t = threading.Thread(target=lambda: out.append(fn()))
    t.start()
    t.join()
    return t, out[0]


def test_every_solve_runs_on_the_same_surviving_thread(monkeypatch):
    real, used = RP.milp, []

    def spy(*a, **k):
        used.append(threading.current_thread())
        return real(*a, **k)

    monkeypatch.setattr(RP, "milp", spy)
    callers, solutions = [threading.current_thread()], [_program().solve()]
    for _ in range(2):
        caller, x = _in_new_thread(lambda: _program().solve())
        callers.append(caller)
        solutions.append(x)
    assert all(np.allclose(x, [0.0, 5.0]) for x in solutions)
    assert len(set(used)) == 1 and used[0] not in callers and used[0].is_alive()


def test_errors_reach_the_caller_and_the_thread_survives():
    def boom():
        raise InterruptedError("cancelado")

    before = run_on_solver_thread(threading.current_thread)
    with pytest.raises(InterruptedError, match="cancelado"):
        run_on_solver_thread(boom)
    assert run_on_solver_thread(threading.current_thread) is before and before.is_alive()
    assert run_on_solver_thread(lambda: run_on_solver_thread(threading.current_thread)) is before       # chamada encaixada não bloqueia


def test_no_module_calls_highs_outside_the_solver_thread():
    """``milp``/``linprog`` só se podem passar a ``run_on_solver_thread``, nunca chamar diretamente."""
    direct = []
    for folder in ("core", "gui", "counterfactuals", "validation"):
        for path in (ROOT / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call):
                    name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                    if name in ("milp", "linprog"):
                        direct.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not direct, direct


def test_solving_from_short_lived_threads_does_not_crash_the_process():
    """O caso real, num processo à parte: sem o fio permanente o processo termina com «access violation» em Windows."""
    code = (
        "import threading\n"
        "from counterfactuals import rule_paths as RP\n"
        "def solve():\n"
        "    p = RP._Program(); a = p.variable(0, 10, -1.0, 1); p.row({a: 1.0}, high=5.0); assert p.solve().round().tolist() == [5.0]\n"
        "for _ in range(1000):\n"
        "    t = threading.Thread(target=solve); t.start(); t.join()\n"
        "    junk = [bytearray(n) for n in (16, 32, 48, 64, 96, 128) for _ in range(50)]\n"
        "print('OK')\n"
    )
    done = subprocess.run([sys.executable, "-X", "faulthandler", "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600,
                          env=dict(os.environ, PYTHONPATH=str(ROOT)))
    assert done.returncode == 0 and done.stdout.strip().endswith("OK"), f"rc={done.returncode}\n{done.stderr[-3000:]}"
