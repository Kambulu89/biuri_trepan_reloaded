"""Sessões ``.biuri``: repõem o resultado sem treinar, não executam código e recusam ficheiros alterados."""
import hashlib
import io
import json
import pickle
import zipfile

import numpy as np
import pytest

from core import as_trepan as AT, reloaded_v4 as R4, session_file as S
from core.exporters import build_document
from gui import reloaded_v4_mode as M
from tests.test_v4_43_product import NAMES, SEM, fast_cfg, make


@pytest.fixture(scope="module")
def outcome():
    X, y = make(220)
    table = X.astype(object)
    table[:, 5] = np.where(X[:, 5] > 0, "sim", "não")
    ds, names, encoding = AT.dataset_from_table(table, y.astype(str), NAMES)
    out = R4.run_reloaded_v4(ds, None, semantics=SEM, options=R4.ReloadedV4Options(owl_oblique=True, conformal=True, anchored=True),
                             config=fast_cfg(), encoding=encoding)
    out.class_names, out.dataset_X = names, ds.X
    return out


@pytest.fixture(scope="module")
def data(outcome):
    return S.dumps(outcome, {"X": outcome.dataset_X, "nested": {"a": (1, 2.5, None, float("nan")), 3: ["é", np.int64(4)]}})


def rebuild(data, change=lambda members: None, fix_hashes=True, manifest=None):
    """Um ficheiro alterado por alguém; com ``fix_hashes`` os sha256 voltam a bater certo."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        members = {n: z.read(n) for n in z.namelist()}
    head = json.loads(members.pop("manifest.json"))
    change(members)
    if fix_hashes:
        head["sha256"] = {n: hashlib.sha256(b).hexdigest() for n, b in members.items()}
    head.update(manifest or {})
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("manifest.json", json.dumps(head))
        for n, b in members.items():
            z.writestr(n, b)
    return out.getvalue()


def edit_json(edit):
    def change(members):
        body = json.loads(members["session.json"])
        edit(body)
        members["session.json"] = json.dumps(body).encode()
    return change


def test_reopened_result_is_the_same(outcome, data):
    back, state = S.loads(data)
    new = np.random.default_rng(1).normal(size=(300, outcome.dataset_X.shape[1]))
    assert back.metrics() == outcome.metrics() and back.class_names == outcome.class_names
    assert M.v4_summary_text(back) == M.v4_summary_text(outcome)
    assert set(back.models) == set(outcome.models) == {"c45", "trepan_original", "base_v4", "v4_owl"}
    for arm, model in outcome.models.items():
        assert np.array_equal(back.models[arm].predict(new), model.predict(new))
        assert np.array_equal(back.models[arm].predict_proba(new), model.predict_proba(new))
        assert build_document(back, arm, arm)["hashes"] == build_document(outcome, arm, arm)["hashes"]
    for name in M.explainable_trees(outcome):
        texts = [repr({k: v for k, v in M.counterfactual_payload(o, {"target_model": name, "instance_index": 2}).items()
                       if k != "_runtime_tree_model"}) for o in (outcome, back)]
        assert texts[0] == texts[1]
    assert np.array_equal(state["X"], outcome.dataset_X)
    assert state["nested"]["a"][:3] == (1, 2.5, None) and np.isnan(state["nested"]["a"][3]) and state["nested"][3] == ["é", 4]
    assert json.loads(zipfile.ZipFile(io.BytesIO(data)).read("manifest.json"))["omitted"] == []


def test_a_reopened_session_can_be_saved_again(data):
    back, state = S.loads(data)
    again, _ = S.loads(S.dumps(back, state))
    assert again.metrics() == back.metrics()


def test_three_classes_on_disk(tmp_path):
    X, _ = make(240)
    y = np.digitize(X[:, 0] + 0.3 * X[:, 1], [-0.5, 0.5]).astype(str)
    ds, names, encoding = AT.dataset_from_table(X.astype(object), y, NAMES)
    out = R4.run_reloaded_v4(ds, None, options=R4.ReloadedV4Options(), config=fast_cfg(), encoding=encoding)
    out.class_names, out.dataset_X = names, ds.X
    path = S.save_session(str(tmp_path / "s.biuri"), out, {})
    back, _ = S.load_session(path)
    assert all(np.array_equal(back.models[a].predict_proba(ds.X), m.predict_proba(ds.X)) for a, m in out.models.items())
    assert [p.name for p in tmp_path.iterdir()] == ["s.biuri"]


class _Evil:
    def __reduce__(self):
        return (pytest.fail, ("o ficheiro executou código",))


def test_nothing_in_the_file_can_run_code(data):
    evil = io.BytesIO()
    np.save(evil, np.array([_Evil()], dtype=object), allow_pickle=True)
    with pytest.raises(S.SessionError):
        S.loads(rebuild(data, lambda m: m.update({"arrays/0.npy": evil.getvalue()})))
    with pytest.raises(S.SessionError):
        S.loads(pickle.dumps(_Evil()))
    for name in ("os.system", "builtins.eval", "subprocess.Popen"):
        with pytest.raises(S.SessionError, match="tipo desconhecido"):
            S.loads(rebuild(data, edit_json(lambda b, n=name: b["objects"][0].update(c=n))))


@pytest.mark.parametrize("bad, message", [
    (lambda d: rebuild(d, lambda m: m.update({"arrays/1.npy": m["arrays/0.npy"] + b"x"}), fix_hashes=False), "estragada"),
    (lambda d: rebuild(d, lambda m: m.pop("arrays/1.npy"), fix_hashes=False), "incompleta"),
    (lambda d: rebuild(d, manifest={"version": 99}), "Versão"),
    (lambda d: rebuild(d, manifest={"format": "outro"}), "não é uma sessão"),
    (lambda d: rebuild(d, edit_json(lambda b: b["probe"]["oracle"].reverse())), "não repete"),
    (lambda d: d[: len(d) // 2], "Não foi possível"),
    (lambda d: b"PK nada", "Não foi possível"),
])
def test_damaged_files_are_refused(data, bad, message):
    with pytest.raises(S.SessionError, match=message):
        S.loads(bad(data))


def test_failed_save_keeps_the_previous_file(outcome, tmp_path):
    path = tmp_path / "s.biuri"
    path.write_bytes(b"anterior")
    with pytest.raises(S.SessionError):
        S.save_session(str(path), outcome, {"x": object()})
    assert path.read_bytes() == b"anterior" and len(list(tmp_path.iterdir())) == 1
