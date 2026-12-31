"""C4.5 canónico: limiar por ganho, categorias raras, subtree raising, valores em falta e casos limite da poda.

As árvores esperadas do exemplo de raising foram confirmadas com o J48 do Weka 3.8.6
(``-C 0.25 -M 2 -doNotMakeSplitPointActualValue``, com e sem ``-S``).
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn import datasets as sk_datasets

from core.c45_j48_tree import C45Classifier, C45Tree, _C45Node, _entropy

# (a, b, classe): o ramo dominante da raiz (b > 2) é elevado e absorve o ramo b <= 2.
RAISING = np.array([
    (1, 7, 1), (4, 1, 0), (3, 0, 0), (7, 6, 1), (6, 7, 1), (4, 0, 0), (0, 6, 1), (2, 0, 0),
    (3, 3, 0), (2, 3, 1), (2, 1, 0), (7, 1, 0), (1, 3, 0), (5, 6, 0), (5, 0, 0), (3, 5, 1),
], dtype=float)

# (a, c, classe): a categoria c = 4 só existe fora do ramo dominante da raiz (a <= 6.5).
NEW_CATEGORY = np.array([
    (6, 1, 0), (0, 2, 0), (7, 1, 0), (2, 1, 1), (3, 0, 1), (6, 2, 1), (3, 0, 0), (6, 2, 1), (3, 1, 1), (1, 2, 0), (3, 0, 0),
    (6, 3, 0), (3, 2, 0), (6, 1, 0), (1, 0, 0), (1, 0, 0), (1, 1, 1), (7, 0, 1), (5, 1, 0), (8, 0, 1), (3, 2, 0), (5, 1, 0),
    (6, 0, 1), (5, 2, 0), (6, 1, 0), (1, 0, 1), (3, 2, 0), (8, 0, 1), (8, 4, 1), (7, 2, 1), (8, 0, 1), (1, 0, 0), (2, 1, 1),
    (3, 0, 0), (0, 0, 0), (6, 0, 1), (5, 2, 1), (1, 0, 0), (1, 3, 1), (0, 2, 0), (8, 0, 1), (7, 1, 1), (5, 0, 1), (3, 3, 1),
    (5, 1, 0),
], dtype=float)


def _nodes(node):
    yield node
    for child in node.children.values():
        yield from _nodes(child)


def _rules(model):
    return [(r["conditions"], int(r["prediction"]), r["support"]) for r in model.iter_rules()]


def _mixed(seed, n=160):
    """Atributos numéricos e nominais (com categorias raras), ruído e 8% de valores em falta."""
    rng = np.random.default_rng(seed)
    num = rng.normal(size=(n, 3)).round(2)
    cat = np.stack([rng.choice(5, size=n, p=[.45, .3, .15, .07, .03]) for _ in range(2)], axis=1).astype(float)
    z = num[:, 0] + .8 * (cat[:, 0] % 2) + .6 * num[:, 1] * (cat[:, 1] > 1) + .7 * rng.normal(size=n)
    X = np.c_[num, cat]
    X[rng.random(X.shape) < .08] = np.nan
    return X, (z > np.median(z)).astype(int), ["numeric"] * 3 + ["categorical"] * 2


# ------------------------------------------------------------------ 1. limiar numérico
def test_threshold_within_attribute_maximises_gain_not_gain_ratio():
    # Duas linhas da classe 2 na ponta (razão de ganho 1) e um corte central ruidoso com mais ganho.
    x = np.arange(42, dtype=float)
    y = np.array([2, 2] + [int(i % 5 == 4) for i in range(20)] + [int(i % 5 != 4) for i in range(20)])

    def score(cut):
        left, right = y[x <= cut], y[x > cut]
        gain = _entropy(np.bincount(y)) - sum(len(p) / 42 * _entropy(np.bincount(p)) for p in (left, right))
        return gain, gain / _entropy(np.array([len(left), len(right)]))

    cuts = x[1:-2] + 0.5
    by_gain = max(cuts, key=lambda c: score(c)[0])
    by_ratio = max(cuts, key=lambda c: score(c)[1])
    assert by_ratio == 1.5 and score(by_ratio)[0] < score(by_gain)[0] and score(by_ratio)[1] > score(by_gain)[1]

    model = C45Classifier().fit(x.reshape(-1, 1), y)
    assert model.root_raw_.threshold == by_gain


def test_gain_ratio_still_decides_between_attributes():
    ids = np.arange(16, dtype=float)
    signal = np.repeat([0.0, 1.0], 8)
    model = C45Classifier(min_samples_leaf=1, feature_types=["categorical"] * 2).fit(np.c_[ids, signal], signal.astype(int))
    assert model.root_.feature == 1


def test_adjacent_floats_keep_both_branches():
    low = 1.0
    high = np.nextafter(low, 2.0)
    X = np.array([[low]] * 5 + [[high]] * 5)
    y = np.repeat([0, 1], 5)
    np.testing.assert_array_equal(C45Classifier().fit(X, y).predict(X), y)


# ------------------------------------------------------------------ 2. categorias raras
def test_rare_category_does_not_discard_the_attribute():
    colour = np.array(["a"] * 10 + ["b"] * 10 + ["rara"], dtype=object)
    noise = np.array(["x", "y"] * 10 + ["x"], dtype=object)
    y = np.array([0] * 10 + [1] * 10 + [1])
    model = C45Classifier(min_samples_leaf=2, feature_types=["categorical"] * 2).fit(np.c_[noise, colour], y)
    assert model.root_.feature == 1 and len(model.root_.children) == 3
    rare = min(model.root_.children.values(), key=lambda n: n.n_samples)
    assert rare.is_leaf and rare.n_samples == 1
    np.testing.assert_array_equal(model.predict(np.c_[noise, colour]), y)


def test_categorical_split_needs_two_branches_with_minimum_weight():
    colour = np.array(["a"] * 10 + ["r1", "r2"], dtype=object).reshape(-1, 1)
    model = C45Classifier(min_samples_leaf=2, feature_types=["categorical"]).fit(colour, np.array([0] * 10 + [1, 1]))
    assert model.root_raw_.is_leaf


# ------------------------------------------------------------------ 3. subtree raising
def test_subtree_raising_replaces_the_node_by_its_dominant_branch():
    X, y = RAISING[:, :2], RAISING[:, 2].astype(int)
    model = C45Classifier().fit(X, y)
    entry, = [e for e in model.pruning_audit_ if e["reason"] == "subtree_raising"]
    assert entry["uses_test_data"] is False and entry["node_id"] == 0
    assert entry["estimated_error_raised"] < entry["estimated_error_subtree"]
    assert entry["estimated_error_raised"] < entry["estimated_error_leaf"]
    # J48: b <= 4: 0 (10/1); b > 4: 1 (6/1)
    assert _rules(model) == [([(1, "<=", 4.0)], 0, 10.0), ([(1, ">", 4.0)], 1, 6.0)]
    assert model.root_.depth == 0 and model.root_.node_id == 0
    assert model.root_raw_.threshold == 2.0                                     # a árvore bruta não muda


def test_without_subtree_raising_only_replacement_is_used():
    X, y = RAISING[:, :2], RAISING[:, 2].astype(int)
    model = C45Classifier(subtree_raising=False).fit(X, y)
    # J48 -S: b <= 2: 0 (7); 2 < b <= 4: 0 (3/1); b > 4: 1 (6/1)
    assert _rules(model) == [([(1, "<=", 2.0)], 0, 7.0), ([(1, ">", 2.0), (1, "<=", 4.0)], 0, 3.0),
                             ([(1, ">", 2.0), (1, ">", 4.0)], 1, 6.0)]
    assert all(e["reason"] != "subtree_raising" and "estimated_error_raised" not in e for e in model.pruning_audit_)


def test_raising_gives_a_leaf_to_a_category_the_branch_had_never_received():
    X, y = NEW_CATEGORY[:, :2], NEW_CATEGORY[:, 2].astype(int)
    model = C45Classifier(feature_types=["numeric", "categorical"]).fit(X, y)
    assert [e["node_id"] for e in model.pruning_audit_ if e["reason"] == "subtree_raising"] == [0]
    # J48: as mesmas 8 folhas, com c = 4: 1 (1.0)
    leaves = [(int(r["prediction"]), r["support"], round(r["support"] * (1 - r["confidence"]))) for r in model.iter_rules()]
    assert leaves == [(0, 10, 2), (1, 8, 0), (1, 4, 0), (0, 8, 1), (0, 6, 0), (1, 5, 1), (1, 3, 1), (1, 1, 0)]
    new = model.root_.children[4.0]
    assert new.is_leaf and new.stop_reason == "STOP_PURE_NODE"
    assert new.node_id >= len(list(_nodes(model.root_raw_)))                    # id novo, sem colidir com os da árvore bruta


def test_tree_stays_consistent_after_raising():
    raised = 0
    for seed in range(30):
        X, y, types = _mixed(seed)
        model = C45Classifier(feature_types=types).fit(X, y)
        raised += sum(e["reason"] == "subtree_raising" for e in model.pruning_audit_)
        nodes = list(_nodes(model.root_))
        ids = [n.node_id for n in nodes]
        assert len(set(ids)) == len(ids) and min(ids) == 0
        for node in nodes:
            assert node.n_samples == pytest.approx(node.class_counts.sum())
            assert node.prediction_index == int(np.argmax(node.class_counts))
            if not node.is_leaf:
                kids = node.children.values()
                assert all(k.depth == node.depth + 1 and k.n_samples > 0 for k in kids)
                np.testing.assert_allclose(sum(k.class_counts for k in kids), node.class_counts, atol=1e-8)
                assert set(node.branch_priors) == set(node.children) and sum(node.branch_priors.values()) == pytest.approx(1)
                assert node.default_branch == max(node.branch_priors, key=node.branch_priors.get)
        rules = model.iter_rules()
        leaves = [n for n in nodes if n.is_leaf]
        assert len(rules) == model.get_n_leaves() == len(leaves) and model.get_n_nodes() == len(nodes)
        assert sum(r["support"] for r in rules) == pytest.approx(len(y))
        assert model.get_depth() == max(n.depth for n in nodes) == model.tree_.max_depth
        assert model.tree_.node_count == len(model.tree_.feature)
        assert model.feature_importances_.sum() == pytest.approx(0 if model.root_.is_leaf else 1)
        proba = model.predict_proba(X)
        np.testing.assert_allclose(proba.sum(axis=1), 1)
        np.testing.assert_array_equal(model.predict(X), model.classes_[proba.argmax(axis=1)])
        # sem valores em falta, apply() e predict() chegam à mesma folha
        full = X[np.isfinite(X).all(axis=1)]
        values = model.tree_.value[model.apply(full), 0]
        np.testing.assert_array_equal(model.predict(full), model.classes_[values.argmax(axis=1)])
    assert raised > 0


def test_redistribution_collapses_a_test_that_no_longer_separates():
    model = C45Classifier()
    model.n_classes_, model._X_fit_ = 2, np.array([[0.0], [1.0], [2.0], [9.0]])
    model._y_fit_indices_ = np.array([0, 1, 0, 1])
    leaf = lambda: _C45Node(np.array([1.0, 1.0]), 2.0, 0, 1)
    source = _C45Node(np.array([2.0, 2.0]), 4.0, 0, 0, feature=0, kind="numeric", threshold=5.0,
                      children={"left": leaf(), "right": leaf()})
    out = model._redistribute(source, np.arange(3), np.ones(3), depth=2)       # ramo direito vazio
    assert out.is_leaf and out.depth == 2 and out.class_counts.tolist() == [2.0, 1.0]
    assert not source.is_leaf                                                   # o original não é alterado


# ------------------------------------------------------------------ 4. valores em falta e casos limite
def test_missing_values_in_training_and_inference_use_fractional_weights():
    X = np.array([[0.0]] * 6 + [[1.0]] * 3 + [[np.nan]] * 3)
    y = np.array([0] * 6 + [1] * 3 + [0, 0, 1])
    model = C45Classifier().fit(X, y)
    left, right = model.root_.children["left"], model.root_.children["right"]
    assert (left.n_samples, right.n_samples) == (pytest.approx(8), pytest.approx(4))
    left_p = (left.class_counts + 1) / (left.n_samples + 2)
    right_p = (right.class_counts + 1) / (right.n_samples + 2)
    np.testing.assert_allclose(model.predict_proba([[np.nan]])[0], 2 / 3 * left_p + 1 / 3 * right_p)
    np.testing.assert_allclose(model.predict_proba([[0.0]])[0], left_p)


def test_unseen_category_is_treated_as_missing():
    X = np.array([["a"]] * 6 + [["b"]] * 6, dtype=object)
    model = C45Classifier(feature_types=["categorical"]).fit(X, np.repeat([0, 1], 6))
    np.testing.assert_allclose(model.predict_proba(np.array([["nunca"]], dtype=object)),
                               model.predict_proba(np.array([[None]], dtype=object)))


def test_extra_errors_edge_cases():
    model = C45Classifier(confidence_factor=0.25)
    base = 10 * (1 - 0.25 ** (1 / 10))
    assert model._extra_errors(10, 0) == pytest.approx(base)
    one = model._extra_errors(10, 1)
    assert model._extra_errors(10, 0.4) == pytest.approx(base + 0.4 * (one - base))   # errors < 1: interpolação
    assert model._extra_errors(10, 9.7) == pytest.approx(0.3)                         # errors + 0.5 >= n
    assert model._extra_errors(10, 10) == 0
    # folhas impuras com peso < 1 (ramo raro só com valores em falta) recorriam sem fim
    small = 0.5 * (1 - 0.25 ** 2)
    assert model._extra_errors(0.5, 0.2) == pytest.approx(small - 0.2 * small)


@pytest.mark.parametrize("raising", [True, False])
def test_no_training_data_is_kept_after_fit(raising):
    X, y, types = _mixed(3)
    model = C45Classifier(feature_types=types, subtree_raising=raising).fit(X, y)
    for root in (model.root_, model.root_raw_):
        for node in _nodes(root):
            arrays = {k for k, v in vars(node).items() if isinstance(v, (np.ndarray, list, tuple))}
            assert arrays == {"class_counts"} and node.class_counts.shape == (model.n_classes_,)
    assert not {"_X_fit_", "_y_fit_indices_"} & set(vars(model))
    assert not any(isinstance(v, np.ndarray) and len(v) == len(y) for v in vars(model).values())


# ------------------------------------------------------------------ 5. restantes regras do J48
@pytest.mark.parametrize("name", ["iris", "wine", "breast_cancer", "german_credit"])
def test_leaves_match_the_reference_j48(name):
    root = Path(__file__).resolve().parent
    if name == "german_credit":
        frame = pd.read_csv(root.parent / "data/test_datasets/german_credit/german_credit.csv")
        X, y = frame.iloc[:, :-1], pd.factorize(frame.iloc[:, -1])[0]
    else:
        X, y = getattr(sk_datasets, f"load_{name}")(return_X_y=True, as_frame=True)
    types = ["numeric" if pd.api.types.is_numeric_dtype(X[c]) else "categorical" for c in X]
    model = C45Classifier(feature_types=types).fit(X.to_numpy(object), np.asarray(y))
    leaves = [[int(r["prediction"]), round(r["support"], 2), round(r["support"] * (1 - r["confidence"]), 2)]
              for r in model.iter_rules()]
    expected = json.loads((root / "fixtures/c45_j48_golden.json").read_text(encoding="utf-8"))["folhas"][name]
    assert leaves == expected


def test_numeric_branches_need_ten_percent_of_the_weight_per_class():
    # 200 linhas e 2 classes: cada ramo precisa de 10. As 5 linhas puras da ponta não bastam.
    x = np.arange(200, dtype=float).reshape(-1, 1)
    y = np.array([1] * 5 + [0] * 195)
    assert C45Classifier().fit(x, y).root_raw_.threshold == 9.5
    assert C45Classifier().fit(x[:40], y[:40]).root_raw_.threshold == 4.5         # 40 linhas: o mínimo é 2


def test_mdl_penalty_counts_every_admissible_cut():
    x = np.arange(20, dtype=float).reshape(-1, 1)
    model = C45Classifier().fit(x, np.repeat([0, 1], 10))
    assert model.root_raw_.gain == pytest.approx(1 - np.log2(17) / 20)            # 19 cortes, 17 com 2 linhas de cada lado


def test_many_valued_nominals_do_not_raise_the_average_gain():
    # O identificador tem ganho máximo; se entrasse na média, o atributo útil ficaria abaixo dela.
    signal = np.repeat([0.0, 1.0], 20)
    y = signal.astype(int).copy()
    y[[0, 1, 2, 3, 20, 21, 22, 23]] ^= 1
    X = np.c_[np.repeat(np.arange(20.0), 2)[np.argsort(np.argsort(y, kind="stable"), kind="stable")], signal]
    model = C45Classifier(feature_types=["categorical"] * 2)
    model.fit(X, y)
    useful = 1 - _entropy(np.array([16, 4]))                                       # ganho e razão do atributo útil
    assert (1 + useful) / 2 - 1e-3 > useful > 1 / np.log2(20)
    assert model.root_raw_.feature == 1 and model.root_raw_.gain == pytest.approx(useful)
    many = C45Classifier(feature_types=["categorical"]).fit(X[:, :1], y)          # só há nominais assim: contam todos
    assert not many.root_raw_.is_leaf


def test_collapse_removes_subtrees_that_do_not_reduce_training_errors():
    # O corte separa uma metade pura de outra com um terço de erros, sem mudar nenhuma previsão.
    x = np.arange(60, dtype=float).reshape(-1, 1)
    y = np.array([0] * 30 + [0, 1, 0] * 10)
    collapsed, kept = C45Classifier().fit(x, y), C45Classifier(collapse_tree=False).fit(x, y)
    assert not collapsed.root_raw_.is_leaf and collapsed.root_.is_leaf
    entry = collapsed.pruning_audit_[0]
    assert entry["reason"] == "collapse" and entry["uses_test_data"] is False
    assert entry["training_errors_subtree"] == entry["training_errors_leaf"] == 10
    assert all(e["reason"] != "collapse" for e in kept.pruning_audit_)


def test_tree_does_not_depend_on_the_unit_of_measure():
    X, y = sk_datasets.load_breast_cancer(return_X_y=True)
    scale = 2.0 ** -20
    a, b = C45Classifier().fit(X, y), C45Classifier().fit(X * scale, y)
    assert [r["support"] for r in a.iter_rules()] == [r["support"] for r in b.iter_rules()]
    np.testing.assert_array_equal(a.predict(X), b.predict(X * scale))


# ------------------------------------------------------------------ 6. defaults e fachada
def test_canonical_defaults():
    defaults = {k: p.default for k, p in inspect.signature(C45Classifier.__init__).parameters.items()}
    assert (defaults["confidence_factor"], defaults["min_samples_split"], defaults["min_samples_leaf"],
            defaults["subtree_raising"], defaults["collapse_tree"], defaults["max_depth"]) == (0.25, 4, 2, True, True, None)
    assert C45Classifier().get_params()["subtree_raising"] is True


def test_models_saved_before_the_parameter_report_no_raising():
    old = C45Classifier()
    del old.__dict__["subtree_raising"], old.__dict__["collapse_tree"]
    assert old.get_params()["subtree_raising"] is False and old.get_params()["collapse_tree"] is False


def test_wrapper_tuning_is_optional_and_native_node_count_is_exposed():
    X, y, types = _mixed(1)
    tuned, plain = C45Tree(), C45Tree()
    tuned.train_c45_tree(X, y, feature_types=types)
    model = plain.train_c45_tree(X, y, feature_types=types, tune_hyperparameters=False)
    assert "selection_cv_score" in tuned.training_metrics and "selection_cv_score" not in plain.training_metrics
    assert (model.confidence_factor, model.min_samples_leaf, model.max_depth) == (0.25, 2, None)
    info = plain.get_tree_info()
    assert info["n_nodes_native"] == model.get_n_nodes() == len(list(_nodes(model.root_)))
    assert info["n_nodes"] == model.tree_.node_count and info["subtree_raising"] is True
