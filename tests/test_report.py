"""Relatório HTML/PDF: um só ficheiro, sem recursos externos, com os nomes do utilizador escapados e os valores do resultado."""
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).parent))

from PyQt6.QtGui import QImage  # noqa: E402

from gui import report as R  # noqa: E402
from gui.tree_viz.model import build_visualization_model  # noqa: E402
from gui.tree_viz.render import QtTextMeasure, export_tree  # noqa: E402
from test_gui_as_trepan import qapp  # noqa: E402,F401
from test_v4_43_product import grow, make  # noqa: E402

NAMES = ["<script>x</script>", "b&c", "v2", "v3", "v4", "v5"]


@pytest.fixture(scope="module")
def tree():
    return grow(*make(200, k=2))[0]


def outcome(tree, encoding=None):
    row = {"accuracy": 0.9, "precision_macro": 0.85, "balanced_accuracy": 0.8, "macro_f1": 0.75, "fidelity": 0.7, "node_count": 9, "ll_node_count": 5}
    return SimpleNamespace(metrics=lambda: {"mlp_original": dict(row, fidelity=1.0, node_count=None, ll_node_count=None), "base_v4": row}, encoding=encoding,
                           feature_names=NAMES, class_names=["<sim>", "não"], oracle="o", seed=1,
                           result=SimpleNamespace(splits=[{"n_train": 150, "n_test": 50}], class_counts={"0": 120, "1": 80}, n_samples=200))


def html(o, tree, **kw):
    return R.build_report_html(o, dataset_name="<a>.arff", labels={"base_v4": "Trepan-Reloaded"}, trees={"T": tree}, **kw)


def test_report_is_one_escaped_file_with_the_measured_values(qapp, tree, tmp_path):  # noqa: F811
    cf = {"target_model": "T", "narrative": "de <x>", "candidates": [{"prediction": "não", "changes": [{"feature": "b&c", "original": 1.0, "counterfactual": 2.5}]}]}
    page = html(outcome(tree), tree, counterfactual=cf, notes="<nota>")
    assert "<script" not in page and "&lt;script&gt;" in page and "&lt;a&gt;.arff" in page and "&lt;nota&gt;" in page
    assert "<td>Trepan-Reloaded</td><td>90.0%</td><td>85.0%</td><td>80.0%</td><td>75.0%</td><td>70.0%</td><td>5</td>" in page
    assert "<td>mlp_original</td><td>90.0%</td><td>85.0%</td><td>80.0%</td><td>75.0%</td><td>—</td><td>—</td>" in page      # o MLP é a referência
    assert "&lt;sim&gt;: 120; não: 80" in page and "150 / 50" in page and "b&amp;c: 1 → 2.5" in page and "observed_only" in page
    assert all(src.startswith("data:image/png;base64,") for src in re.findall(r'src="([^"]+)"', page)) and "http" not in page
    R.save_report(page, str(tmp_path / "r.pdf"))
    assert (tmp_path / "r.pdf").read_bytes().startswith(b"%PDF-")


def test_declared_columns_show_types_levels_and_missing_values(qapp, tree):  # noqa: F811
    enc = {"dictionary_source": "declared_arff", "missing_per_attribute": {"cor": 3},
           "dictionary": {"features": [{"name": "cor", "kind": "nominal", "levels": ["a", "b"]}, {"name": "z", "kind": "numeric", "levels": []}]}}
    page = html(outcome(tree, enc), tree)
    assert "<td>cor</td><td>nominal</td><td>a, b</td><td>3</td>" in page and "<td>z</td><td>numérica</td><td>—</td><td>0</td>" in page


def test_images_fit_a_page_and_a_failed_save_keeps_the_old_file(qapp, tree, tmp_path, monkeypatch):  # noqa: F811
    widths = [int(w) for w in re.findall(r'width="(\d+)"', html(outcome(tree), tree))]
    assert widths and max(widths) <= R.PAGE_WIDTH
    target = tmp_path / "r.html"
    target.write_text("antigo", encoding="utf-8")
    monkeypatch.setattr(R.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("ocupado")))
    with pytest.raises(OSError):
        R.save_report("novo", str(target))
    assert target.read_text(encoding="utf-8") == "antigo" and [p.name for p in tmp_path.iterdir()] == ["r.html"]


def test_title_and_size_line_are_not_cut_in_a_narrow_tree(qapp, tmp_path):  # noqa: F811
    X = np.random.default_rng(0).normal(size=(60, 6))
    stump = grow(X, (X[:, 0] > 0).astype(int), max_nodes=1)[0]
    title = "Um título bastante comprido para uma árvore com um só nó"
    info = export_tree(build_visualization_model(stump, NAMES, ["a", "b"]), str(tmp_path / "t.png"), title=title)
    measure = QtTextMeasure()
    assert info["width_world"] >= 56 + max(measure.width(title, 14, True), measure.width(info["stats_text"], 11))
    assert not QImage(info["path"]).isNull()
