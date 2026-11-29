"""Regressão: o nome da classe nas regras não pode degradar para o valor cru quando a árvore só viu um subconjunto das classes
(o Reloaded passa nomes alinhados por posição a ``classes_``; o Original passa-os indexados pelo valor)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.trepan_original import TrepanOriginalClassifier, _class_label


def test_class_label_by_value_and_by_position():
    assert _class_label(1, ["Si", "No"], [0, 1]) == "No"          # nomes completos, árvore com as duas classes
    assert _class_label(0, ["Si", "No"], [0, 1]) == "Si"
    assert _class_label(1, ["Si", "No"], [1]) == "No"              # nomes completos, árvore só com a classe 1 (por valor)
    assert _class_label(1, ["No"], [1]) == "No"                    # nomes alinhados a classes_=[1] (por posição): antes dava "1"
    assert _class_label(2, ["a", "b"], [2, 5]) == "a"
    assert _class_label(1, [], [1]) == "1"                         # sem nomes: valor cru
    assert _class_label("x", ["a"], None) == "x"


def test_single_class_tree_rule_uses_class_name_from_aligned_names():
    class ConstOracle:
        classes_ = np.array([0, 1])

        def predict(self, X):
            return np.ones(len(X), dtype=int)

        def predict_proba(self, X):
            p = np.zeros((len(X), 2)); p[:, 1] = 1.0
            return p

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4))
    m = TrepanOriginalClassifier(min_sample=100, max_queries=400, max_nodes=5).fit(X, oracle=ConstOracle(), feature_names=list("abcd"))
    assert list(m.classes_) == [1]
    assert "ENTÃO classe No" in m.export_text(["No"])               # nomes alinhados por posição
    assert "ENTÃO classe No" in m.export_text(["Si", "No"])         # nomes indexados por valor
