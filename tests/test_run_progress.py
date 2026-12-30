"""Etapas reais e cancelamento: a observação não muda nenhum resultado, e um cancelamento para mesmo o cálculo."""
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).parent))

from sklearn.neural_network import MLPClassifier  # noqa: E402

import core.as_trepan as AT  # noqa: E402
import core.benchmark.runner as RB  # noqa: E402
import core.reloaded_v4 as R4  # noqa: E402
import core.v4.calibration_unit as CU  # noqa: E402
from core.run_progress import RunCancelled, observe_run  # noqa: E402
from core.scientific_experiment_contract import FrozenOracle  # noqa: E402
from gui.stage_progress import StageProgressDialog  # noqa: E402
from test_agnosticism_contract import fast_cfg  # noqa: E402
from test_gui_as_trepan import _set_mode, qapp, window  # noqa: E402,F401
from test_v4_43_product import NAMES, make  # noqa: E402

HOOKS = lambda: (MLPClassifier.fit, FrozenOracle._count, RB.BenchmarkRunner._structural_protocol, AT.V34Runner._run_arm, CU.fit_calibration_unit,
                 R4._hybrid, R4._enrichment)


@pytest.fixture(scope="module")
def dataset():
    X, y = make(200)
    return AT.dataset_from_arrays(X, y.astype(str), NAMES)[0]


def run(dataset, **kw):
    return R4.run_reloaded_v4(dataset, None, seed=7, config=fast_cfg(), options=R4.ReloadedV4Options(conformal=True), **kw)


def test_observing_changes_nothing_and_reports_every_stage_in_order(dataset):
    from validation.benchmark import equivalence as eq
    before, stages = HOOKS(), []
    plain = run(dataset)
    with observe_run(stages.append, lambda: False):
        seen = run(dataset)
    assert HOOKS() == before
    assert stages == ["oracle", "tuning", "mlp_original", "c45", "trepan_original", "base_v4", "extras"]
    assert not eq.compare_frames(plain.frame, seen.frame)
    assert plain.result.predictions.equals(seen.result.predictions)
    X = np.random.default_rng(0).normal(size=(100, 6))
    p = plain.models["base_v4"].predict(X)
    assert np.array_equal(p, seen.models["base_v4"].predict(X)) and plain.conformal.predict_sets(X, p) == seen.conformal.predict_sets(X, p)


@pytest.mark.parametrize("stage", ["oracle", "tuning", "base_v4", "extras"])
def test_cancelling_stops_in_every_stage_and_restores_everything(dataset, stage):
    before, stages, extra = HOOKS(), [], [0]

    def cancelled():
        extra[0] += stages[-1:] == [stage]
        return extra[0] > 2                      # já dentro da etapa, a meio dos cálculos dela

    with pytest.raises(RunCancelled):
        with observe_run(stages.append, cancelled):
            run(dataset)
    assert stages[-1] == stage and extra[0] == 3 and HOOKS() == before


def test_other_threads_are_not_observed():
    X, y = make(60, k=2)
    errors, flag = [], [False]

    def other():
        try:
            MLPClassifier((4,), max_iter=5).fit(X, y)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    with pytest.raises(RunCancelled):
        with observe_run(lambda s: None, lambda: flag[0]):
            flag[0] = True
            t = threading.Thread(target=other)
            t.start()
            t.join()
            MLPClassifier((4,), max_iter=5).fit(X, y)
    assert not errors


def test_dialog_only_closes_when_the_work_is_over(qapp):  # noqa: F811
    d = StageProgressDialog([("a", "Um"), ("b", "Dois"), ("c", "Três")])
    asked = []
    d.canceled.connect(lambda: asked.append(1))
    d.show()
    d.set_stage("b")
    d.set_stage("desconhecida")
    d.set_stage("a")                             # nunca anda para trás
    assert d.bar.value() == 1 and [x.text()[0] for x in d.labels] == ["✓", "▶", "○"] and "00:0" in d.note.text()
    d.close()
    d.reject()
    assert d.isVisible() and asked == [1] and not d.cancel_button.isEnabled() and "terminar" in d.note.text()
    d.finish()
    d.close()
    assert not d.isVisible()


@pytest.mark.parametrize("cancel", [False, True])
def test_training_from_the_window_shows_stages_and_can_be_cancelled(window, monkeypatch, tmp_path, cancel):  # noqa: F811
    X, y = make(200)
    head = ["@relation t"] + [f"@attribute {n} numeric" for n in NAMES] + ["@attribute class {p,q,r}", "@data"]
    (tmp_path / "d.arff").write_text("\n".join(head + [",".join(f"{v:.4f}" for v in r) + "," + "pqr"[c] for r, c in zip(X, y)]), encoding="utf-8")
    window.load_data_from_file(str(tmp_path / "d.arff"))
    _set_mode(window, "TREPAN_RELOADED_V4")
    real = R4.run_reloaded_v4
    monkeypatch.setattr(R4, "run_reloaded_v4", lambda ds, owl=None, **kw: real(ds, owl, config=fast_cfg(), **kw))
    window._launch_as_trepan_worker()
    dlg, worker, seen = window._training_progress_dialog, window._training_worker, []
    worker.stage.connect(seen.append)
    if cancel:
        worker.stage.connect(lambda s: dlg.cancel_button.click() if s == "tuning" else None)
    end = time.monotonic() + 120
    while window._training_worker is not None and time.monotonic() < end:
        qapp_process()
        time.sleep(0.01)
    assert worker.wait(5000) and not dlg.isVisible() and window._training_worker is None
    if cancel:
        assert window.as_trepan_outcome is None and "cancelado" in window.results_text.toPlainText() and seen[-1] == "tuning"
        assert window.btn_train_model.isEnabled()
    else:
        assert window.as_trepan_outcome is not None and dlg.current == len(dlg.stages) - 1 and [k for k, _ in dlg.stages][-1] == "base_v4"


def qapp_process():
    from PyQt6.QtWidgets import QApplication
    QApplication.processEvents()
