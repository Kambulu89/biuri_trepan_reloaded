"""A6 (P13): ambiente numérico fixo em todos os pontos de entrada e MLP reprodutível bit a bit.

* contrato estático: cada ponto de entrada (GUI, CLI, scripts ``run_*``) chama ``pin_numeric_threads``;
* ``pin_numeric_threads`` fixa as variáveis e as threads efetivas (threadpoolctl), respeitando um valor do utilizador;
* reprodução: dois processos Python novos treinam o mesmo MLP (construtor de produção e treinador da GUI) e
  obtêm o mesmo ``oracle_id`` (pesos + decisões).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from core.numeric_env import THREAD_ENV_VARS

ROOT = Path(__file__).resolve().parents[1]


def _entry_points():
    files = [ROOT / "run_biuri.py", ROOT / "scripts" / "biuri_cli.py", ROOT / "gui" / "biuri_app_complete.py"]
    files += sorted((ROOT / "scripts").glob("run_*.py"))
    files += sorted(ROOT.glob("run_*.py"))
    return sorted(set(files))


@pytest.mark.parametrize("path", _entry_points(), ids=lambda p: str(p.relative_to(ROOT)))
def test_every_entry_point_pins_numeric_threads(path):
    source = path.read_text(encoding="utf-8")
    assert "pin_numeric_threads()" in source, f"{path.relative_to(ROOT)} não fixa o ambiente numérico (A6)"


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in THREAD_ENV_VARS}
    env["PYTHONPATH"] = str(ROOT)
    env.update(extra)
    return env


def _run(code: str, **extra_env) -> dict:
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=_clean_env(**extra_env),
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


_PIN_REPORT = """
import json
from core.numeric_env import pin_numeric_threads
before_numpy = pin_numeric_threads()
import numpy, sklearn.neural_network
from core.numeric_env import numeric_environment_report
print(json.dumps({"before": before_numpy, "after": numeric_environment_report()}))
"""

_PIN_LATE = """
import json
import numpy, sklearn.neural_network
from core.numeric_env import pin_numeric_threads
print(json.dumps(pin_numeric_threads()))
"""


def test_pin_sets_environment_and_effective_threads():
    rep = _run(_PIN_REPORT)
    assert all(rep["before"]["env"][k] == "1" for k in THREAD_ENV_VARS)
    pools = rep["after"].get("threadpools") or []
    assert all(p["num_threads"] == 1 for p in pools), pools


def test_pin_after_numpy_import_still_limits_threads():
    rep = _run(_PIN_LATE)
    pools = rep.get("threadpools") or []
    assert pools, "threadpoolctl deveria ver as bibliotecas já carregadas"
    assert all(p["num_threads"] == 1 for p in pools), pools


def test_user_value_is_respected():
    rep = _run(_PIN_REPORT, OMP_NUM_THREADS="2")
    assert rep["before"]["env"]["OMP_NUM_THREADS"] == "2"
    assert rep["before"]["env"]["OPENBLAS_NUM_THREADS"] == "1"


_TRAIN = """
import json
from core.numeric_env import pin_numeric_threads
pin_numeric_threads()
import numpy as np
from sklearn.datasets import make_classification
from core.mlp_factory import build_mlp_for_data
from core.mlp_convergence import fit_with_convergence
from core.mlp_trainer import MLPTrainer
from core.scientific_experiment_contract import oracle_identity

X, y = make_classification(n_samples=300, n_features=12, n_informative=6, n_classes=3, random_state=3)
mlp = build_mlp_for_data(X, y, random_state=7)
fit_with_convergence(mlp, X, y)
factory = oracle_identity(mlp, X, builder="factory")

tr = MLPTrainer()
tr.train(X, y.astype(str), optimize=False)
model = tr.model
gui = oracle_identity(model, tr.get_encoded_training_matrix()[0], builder="gui")
print(json.dumps({"factory": factory.oracle_id, "factory_w": factory.weights_hash, "gui_w": gui.weights_hash,
                  "gui": gui.oracle_id}))
"""


@pytest.mark.slow
def test_mlp_oracle_id_reproduces_bit_for_bit_across_processes():
    first = _run(_TRAIN)
    second = _run(_TRAIN)
    assert first == second


_CHILD_WORKER = '''
import os


def child_report(_=None):
    import numpy  # carrega o BLAS no filho
    from threadpoolctl import threadpool_info
    return {"env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "threads": sorted({i.get("num_threads") for i in threadpool_info()})}
'''

_CHILDREN = """
import json, multiprocessing as mp, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from core.numeric_env import pin_numeric_threads
pin_numeric_threads()
import numpy
from a6_child_worker import child_report
out = {}
for method in mp.get_all_start_methods():
    with mp.get_context(method).Pool(1) as pool:
        out["mp_" + method] = pool.apply(child_report)
    with ProcessPoolExecutor(1, mp_context=mp.get_context(method)) as ex:
        out["pool_executor_" + method] = ex.submit(child_report).result()
code = "import json; from a6_child_worker import child_report; print(json.dumps(child_report()))"
out["subprocess"] = json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout)
try:
    from joblib import Parallel, delayed
    out["joblib_loky"] = Parallel(n_jobs=2, backend="loky")(delayed(child_report)(i) for i in range(2))[0]
except ImportError:
    pass
print(json.dumps(out))
"""


def test_child_processes_inherit_single_thread_environment(tmp_path):
    """Filhos (multiprocessing spawn/fork/forkserver, ProcessPoolExecutor, subprocess, joblib/loky) herdam as variáveis a 1."""
    (tmp_path / "a6_child_worker.py").write_text(_CHILD_WORKER, encoding="utf-8")
    rep = _run(_CHILDREN, PYTHONPATH=os.pathsep.join([str(ROOT), str(tmp_path)]))
    assert "mp_spawn" in rep and "subprocess" in rep
    for kind, child in rep.items():
        assert all(v == "1" for v in child["env"].values()), (kind, child)
        assert child["threads"] in ([1], []), (kind, child)
