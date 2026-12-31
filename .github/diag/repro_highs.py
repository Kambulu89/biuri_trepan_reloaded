"""TEMPORÁRIO: só SciPy, sem Qt nem código do projeto. Resolve um MILP pequeno em fios e procura o crash do HiGHS.

python repro_highs.py short N     cada resolução num fio novo que termina (o que um QThread de vida curta faz)
python repro_highs.py keep  N     todas as resoluções num único fio que nunca termina
"""
import faulthandler
import queue
import sys
import threading

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

faulthandler.enable()
mode, rounds = sys.argv[1], int(sys.argv[2])


def solve():
    r = milp(np.array([-1.0, -2.0]), integrality=np.ones(2), bounds=Bounds(0, 10), constraints=LinearConstraint([[1.0, 1.0]], -np.inf, 5))
    assert r.x.round().tolist() == [0.0, 5.0]


jobs, done = queue.Queue(), queue.Queue()
if mode == "keep":
    def serve():
        while True:
            jobs.get()()
            done.put(None)
    threading.Thread(target=serve, daemon=True).start()

for i in range(rounds):
    if mode == "keep":
        t = threading.Thread(target=lambda: (jobs.put(solve), done.get()))
    else:
        t = threading.Thread(target=solve)
    t.start()
    t.join()
    junk = [bytearray(n) for n in (16, 32, 48, 64, 96, 128) for _ in range(50)]     # reutiliza memória libertada
print(f"OK {mode} {rounds}")
