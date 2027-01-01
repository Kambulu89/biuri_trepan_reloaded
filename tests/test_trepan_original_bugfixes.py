"""Regressão de três defeitos do TREPAN Original: poda que mudava a previsão, teste de partições m-of-n invertido e limite de atributos
por nó que não chegava ao Original."""
import ast
from pathlib import Path

import numpy as np
import pytest

from core.trepan_original import (
    ConstraintSet, Literal, MofNTest, StopReason, TrepanOriginalClassifier, TrepanOriginalExtractor, _Node,
)
from core.trepan_reloaded_historical import TrepanReloadedClassifier

ROOT = Path(__file__).resolve().parents[1]
CLASSES = np.array([0, 1, 2])


class NonLinearOracle:
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        s = X[:, 0] + 0.8 * X[:, 1] * X[:, 2] + 0.5 * np.sin(3 * X[:, 3])
        return np.digitize(s, [-0.5, 0.6])


def _node(dist, test=None, children=(None, None), reach=1.0, node_id=0):
    dist = np.asarray(dist, dtype=float)
    return _Node(np.zeros((1, 2)), np.zeros(1, dtype=int), 0, ConstraintSet(), reach, dist, CLASSES[int(np.argmax(dist))],
                 test=test, false_child=children[0], true_child=children[1], fidelity=float(dist.max()), node_id=node_id)


def _model(root):
    m = TrepanOriginalClassifier()
    m.classes_, m.feature_names_in_, m.pruning_audit_, m.root_ = CLASSES, ["a", "b"], [], root
    return m


TEST = MofNTest(1, (Literal(0, 0.0, True),))


# ---- poda
def test_pruned_node_predicts_the_class_of_its_children():
    """A amostra do nó tem maioria 1, mas as duas folhas preveem 2: a folha resultante tem de prever 2."""
    root = _node([0.0, 0.562, 0.438], TEST, (_node([0.1, 0.3, 0.6], reach=0.25), _node([0.0, 0.2, 0.8], reach=0.75)))
    m = _model(root)
    X = np.array([[-1.0, 0.0], [1.0, 0.0]])
    before = m.predict(X).tolist()
    m._prune_identical_subtrees(root)
    assert root.is_leaf and root.stop_reason == StopReason.PRUNED
    assert before == m.predict(X).tolist() == [2, 2]
    assert m.export_rules()[0]["prediction"] == 2
    assert int(np.argmax(m.export_rules()[0]["probabilities"])) == 2
    assert root.distribution == pytest.approx([0.025, 0.225, 0.75])      # mistura das folhas pelo seu alcance
    assert root.fidelity == pytest.approx(0.75)
    assert m.pruning_audit_[0]["distribution_source"] == "children"


def test_pruned_node_keeps_its_own_distribution_when_it_agrees():
    root = _node([0.1, 0.2, 0.7], TEST, (_node([0.1, 0.3, 0.6]), _node([0.0, 0.2, 0.8])))
    m = _model(root)
    m._prune_identical_subtrees(root)
    assert root.distribution.tolist() == [0.1, 0.2, 0.7]
    assert m.pruning_audit_[0]["distribution_source"] == "node"


def test_nested_pruning_keeps_predictions():
    inner = _node([0.6, 0.0, 0.4], TEST, (_node([0.2, 0.2, 0.6], reach=0.1), _node([0.4, 0.0, 0.6], reach=0.4)))
    root = _node([0.9, 0.0, 0.1], MofNTest(1, (Literal(1, 0.0, True),)), (inner, _node([0.0, 0.4, 0.6], reach=0.5)))
    m = _model(root)
    m._prune_identical_subtrees(root)
    assert root.is_leaf and m.predict(np.zeros((1, 2))).tolist() == [2]


@pytest.mark.parametrize("cls", [TrepanOriginalClassifier, TrepanReloadedClassifier])
@pytest.mark.parametrize("seed", range(4))
def test_pruning_never_changes_predictions_and_rules_agree_with_predict(cls, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(120, 5))
    m = cls(max_nodes=31, max_depth=8, min_samples_leaf=2, min_sample=240, max_queries=8000, random_state=seed)
    m.fit(X, oracle=NonLinearOracle())
    Z = rng.normal(size=(1500, 5)) * 1.5
    assert np.array_equal(m.predict_raw(Z), m.predict(Z))
    assert m.pruning_summary_["fidelity_train_before"] == m.pruning_summary_["fidelity_train_after"]
    for node in m.iter_nodes():
        if node.is_leaf:
            assert node.prediction == m.classes_[int(np.argmax(node.distribution))]


# ---- partições m-of-n
def _partitions(a, b):
    X = np.column_stack([a, b]).astype(float)
    first, second = MofNTest(1, (Literal(0, 0.5, True),)), MofNTest(1, (Literal(1, 0.5, True),))
    return TrepanOriginalClassifier()._partition_differs(first, second, X)


def test_identical_partitions_are_rejected_and_different_ones_accepted():
    rng = np.random.default_rng(0)
    a = rng.random(1000) < 0.5
    assert not _partitions(a, a)
    assert _partitions(a, rng.random(1000) < 0.5)       # independentes: antes eram rejeitadas
    one = a.copy()
    one[0] = not one[0]
    assert _partitions(a, one)


def test_search_rejects_only_candidates_that_leave_the_partition_unchanged():
    """Um literal redundante (cópia de outra coluna) não cria um teste 1-of-2 com a mesma partição."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 3))
    X[:, 1] = X[:, 0]
    y = (X[:, 0] > 0).astype(int)
    m = TrepanOriginalClassifier(max_n=2)
    m.classes_, m._split_counters_ = np.unique(y), {}
    test, _ = m._best_mofn(X, y)
    assert len(test.literals) == 1
    assert m._split_counters_["mofn_rejected_not_distinct"] > 0


# ---- paridade do limite de atributos
def test_feature_limit_reaches_the_original():
    def build(**limits):
        return TrepanOriginalExtractor()._build_classifier(training_limits=limits, sample_size=2000, n_train=400)
    assert build(max_features_per_node=30).max_features_per_node == 30
    assert build().max_features_per_node == 12                            # omissão inalterada


def test_gui_sends_the_same_tuned_capacity_to_original_and_reloaded():
    """Cada valor da capacidade comum enviado ao Reloaded também vai para o Original."""
    tree = ast.parse((ROOT / "gui" / "biuri_app_complete.py").read_text(encoding="utf-8"))

    def sent_to(target):
        keys = set()
        for call in ast.walk(tree):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "update" \
                    and ast.unparse(call.func.value).endswith(target):
                keys |= {n.slice.value for n in ast.walk(call) if isinstance(n, ast.Subscript)
                         and ast.unparse(n.value) == "common" and isinstance(n.slice, ast.Constant)}
        return keys

    original, reloaded = sent_to("trepan_limits"), sent_to("extractor._training_limits")
    assert "max_features_per_node" in reloaded
    assert original == reloaded
