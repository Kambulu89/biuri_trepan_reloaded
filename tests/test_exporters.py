"""Exportação dos modelos (Python autónomo, JSON, SQL): as previsões têm de ser as do modelo treinado, em linhas que ele nunca viu."""
import collections
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import core.as_trepan as AT  # noqa: E402
import core.reloaded_v4 as R4  # noqa: E402
from core import exporters as EX  # noqa: E402
from core.as_trepan_v4 import v4_tree_class  # noqa: E402
from core.c45_j48_tree import C45Classifier  # noqa: E402
from core.exporters import model_export as ME  # noqa: E402
from core.trepan_original import Literal, MofNTest, TrepanOriginalClassifier  # noqa: E402
from core.v4.oblique_splits import ObliqueLiteral  # noqa: E402
from test_agnosticism_contract import fast_cfg  # noqa: E402
from test_v4_43_product import BUDGET, NAMES, make  # noqa: E402

HOSTILE = ["b'a\"ixo", "me\ndio'; DROP TABLE x; --", 'al"""to\\']       # nomes de classes vindos de dados do utilizador


class SmoothOracle:
    """Probabilidades logísticas suaves: a situação em que uma folha linear compensa."""

    def __init__(self, k, seed, d=6):
        self.classes_ = np.arange(k)
        self.W = np.random.default_rng(seed).normal(size=(d, k)) * np.array([2.0, 1.5] + [0.0] * (d - 2))[:, None]

    def predict_proba(self, X):
        z = np.asarray(X, dtype=float) @ self.W + 0.8 * (np.asarray(X)[:, [2]] > 0) * np.arange(len(self.classes_))
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


def doc(tree, names, class_names):
    spec = EX.model_spec(tree, names, class_names)
    return {"format": "biuri-model", "format_version": 1, "name": "m", "metadata": {}, "metrics": {}, "hashes": {"model_sha256": "x"},
            "model": spec, "conformal": None, "dictionary": None}


def load(source):
    scope = {"__name__": "m"}
    exec(compile(source, "m", "exec"), scope)
    return scope


def assert_same(tree, X, names, class_names, sql=True):
    d = json.loads(json.dumps(doc(tree, names, class_names), allow_nan=False))          # o JSON sozinho tem de bastar
    expected = [class_names[int(v)] for v in tree.predict(X)]
    m = load(EX.python_source(d))
    assert [m["predict"](r) for r in X.tolist()] == expected
    P = np.array([list(m["predict_proba"](r).values()) for r in X.tolist()])
    assert np.allclose(P[:, :len(tree.classes_)], tree.predict_proba(X), atol=1e-12)
    if sql:
        assert ME._sql_predictions(d, X) == expected
    return d


@pytest.mark.parametrize("k, seed", [(2, 3), (3, 0), (4, 3)])
def test_linear_leaves_are_exported_exactly(k, seed):
    X, _ = make(400, k=2)
    tree = v4_tree_class(TrepanOriginalClassifier, R4.BASE_OPTIONS)(**dict(BUDGET, max_nodes=5), random_state=0).fit(X, oracle=SmoothOracle(k, seed))
    d = assert_same(tree, np.random.default_rng(5).normal(size=(300, 6)), NAMES, HOSTILE + ["x"])
    assert "linear" in {n["type"] for n in d["model"]["nodes"]}


@pytest.fixture(scope="module")
def outcome():
    X, y = make(260)
    ds, names, enc = AT.dataset_from_table(X, np.array(HOSTILE)[y], NAMES)
    out = R4.run_reloaded_v4(ds, None, seed=7, config=fast_cfg(), options=R4.ReloadedV4Options(conformal=True), encoding=enc)
    out.class_names = names
    return out


def test_every_tree_of_a_real_run_is_reproduced_on_unseen_rows(outcome):
    X = np.random.default_rng(9).normal(size=(400, 6)) * 1.5
    assert EX.exportable_arms(outcome) and set(EX.exportable_arms(outcome)) >= {"c45", "trepan_original", "base_v4"}
    seen = collections.Counter()
    for arm in EX.exportable_arms(outcome):
        d = assert_same(outcome.models[arm], X, NAMES, outcome.class_names)
        seen.update(n["type"] for n in d["model"]["nodes"])
    assert seen["c45"] and seen["test"] and seen["leaf"], seen


@pytest.mark.parametrize("m", [1, 2, 3])
def test_m_of_n_and_oblique_nodes_are_exported_exactly(m):
    """As formas que o treino escolhe variam com a versão das bibliotecas: aqui o nó da raiz tem-nas sempre."""
    X, _ = make(400, k=2)
    tree = TrepanOriginalClassifier(**dict(BUDGET, max_nodes=5), random_state=0).fit(X, oracle=SmoothOracle(3, 0))
    assert not tree.root_.is_leaf
    oblique = ObliqueLiteral(features=(1, 3), weights=(0.6, -0.8), centers=(0.1, -0.2), scales=(1.5, 0.7), threshold=0.05, greater=False)
    tree.root_.test = MofNTest(m, (Literal(0, 0.2, True), Literal(2, -0.1, False), oblique))
    new = np.random.default_rng(6).normal(size=(400, 6))
    assert 0 < tree.root_.test.evaluate(new).sum() < len(new)
    root = assert_same(tree, new, NAMES, HOSTILE)["model"]["nodes"][0]
    assert root["m"] == m and len(root["literals"]) == 3 and "features" in root["literals"][2]


def test_document_carries_metrics_options_hashes_and_conformal_sets(outcome, tmp_path):
    info = EX.export_model(outcome, "base_v4", str(tmp_path / "m.json"), name="Trepan-Reloaded")
    d = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    assert info["checked_rows"] > 100 and d["name"] == "Trepan-Reloaded"
    assert d["metrics"]["accuracy"] == outcome.metrics()["base_v4"]["accuracy"] and d["metadata"]["seed"] == 7
    assert d["metadata"]["options"]["conformal"] is True and d["metadata"]["evidence"] == "observed_only"
    assert d["hashes"]["model_sha256"] == ME._sha(d["model"]) and len(d["hashes"]["training_matrix_sha256"]) == 64
    X = np.random.default_rng(1).normal(size=(200, 6))
    m, point = load(EX.python_source(d)), outcome.models["base_v4"].predict(X)
    sets = [[outcome.class_names[int(c)] for c in s] for s in outcome.conformal.predict_sets(X, point)]
    assert [m["predict_set"](r) for r in X.tolist()] == sets
    assert EX.build_document(outcome, "trepan_original", "o")["conformal"] is None


def test_python_file_runs_alone_and_the_command_line_reads_a_csv(outcome, tmp_path):
    EX.export_model(outcome, "base_v4", str(tmp_path / "m.py"), name="x\n'''\"\"\"")
    X = np.random.default_rng(2).normal(size=(20, 6))
    pd.DataFrame(X, columns=NAMES).to_csv(tmp_path / "d.csv", index=False)
    code = "import runpy,sys; m=runpy.run_path(sys.argv[1]); print(sorted(k for k in sys.modules if k.split('.')[0] in ('numpy','core','sklearn')))"
    alone = subprocess.run([sys.executable, "-I", "-c", code, str(tmp_path / "m.py")], capture_output=True, text=True, check=True)
    assert alone.stdout.strip() == "[]"
    run = subprocess.run([sys.executable, "-I", "-X", "utf8", str(tmp_path / "m.py"), str(tmp_path / "d.csv")], capture_output=True, text=True,
                         encoding="utf-8", check=True)
    assert run.stdout == "".join(outcome.class_names[int(v)] + "\n" for v in outcome.models["base_v4"].predict(X))


def test_c45_missing_and_unseen_values_follow_the_trained_tree():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.integers(0, 4, 300), rng.normal(size=300), rng.normal(size=300)]).astype(float)
    y = ((X[:, 0] == 2) | (X[:, 1] > 0.4)).astype(int) + (X[:, 2] > 1)
    tree = C45Classifier(feature_types=["nominal", "numeric", "numeric"]).fit(X, y)
    T = X[:120].copy()
    T[::3, 1], T[1::3, 0] = np.nan, 9.0
    d = assert_same(tree, T, ["a", "b", "c"], ["p", "q", "r"], sql=False)
    assert "nominal" in {n.get("kind") for n in d["model"]["nodes"]}
    ok = X[120:]
    assert ME._sql_predictions(d, ok) == [["p", "q", "r"][int(v)] for v in tree.predict(ok)]
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE dados (a REAL, b REAL, c REAL)")
    db.execute("INSERT INTO dados VALUES (NULL, 0, 0)")
    assert db.execute(EX.sql_source(d)).fetchone()[-1] is None


def test_original_columns_are_encoded_like_the_core(tmp_path):
    rng = np.random.default_rng(4)
    n = 260
    X = np.empty((n, 4), dtype=object)
    X[:, 0], X[:, 1] = rng.choice(["azul", "verde", "rosa"], n), rng.choice(["sim", "nao"], n)
    X[:, 2], X[:, 3] = rng.normal(size=n).round(3), rng.normal(size=n).round(3)
    X[::17, 2] = None
    y = np.where((X[:, 0] == "rosa") | (X[:, 3].astype(float) > 0.3), "p", "q")
    names = ["cor", "fuma", "num", "z"]
    ds, class_names, enc = AT.dataset_from_table(X, y, names)
    out = R4.run_reloaded_v4(ds, None, seed=7, config=fast_cfg(tuning=False), encoding=enc)
    out.class_names = class_names
    for arm in ("c45", "base_v4"):
        EX.export_model(out, arm, str(tmp_path / "m.py"), name=arm)
        m = load((tmp_path / "m.py").read_text(encoding="utf-8"))
        records = [dict(zip(names, r)) for r in X.tolist()]
        assert [[m["encode"](r)[c] for c in ds.feature_names] for r in records] == ds.X.tolist()
        assert [m["predict"](m["encode"](r)) for r in records] == [class_names[int(v)] for v in out.models[arm].predict(ds.X)]
    with pytest.raises(ValueError, match="desconhecido"):
        m["encode"](dict(records[0], cor="preto"))


def test_a_wrong_file_is_never_written(outcome, tmp_path, monkeypatch):
    monkeypatch.setattr(ME, "python_source", lambda d: "def predict(row):\n    return 'nada'\n")
    with pytest.raises(EX.ExportMismatch):
        EX.export_model(outcome, "base_v4", str(tmp_path / "m.py"), name="x")
    with pytest.raises(ValueError, match="Formato"):
        EX.export_model(outcome, "base_v4", str(tmp_path / "m.txt"), name="x")
    with pytest.raises(ValueError):
        EX.build_document(outcome, "mlp_original", "x")
    assert not list(tmp_path.iterdir())
