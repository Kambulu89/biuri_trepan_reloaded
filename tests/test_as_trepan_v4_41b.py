"""PR 4.1-b (AS-TREPAN v4): poda de custo-complexidade calibrada em validação + refinamento do erro residual (flag desligada)."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

import core.benchmark.runner as RB
from core.as_trepan_v4 import AS4Options, ManifoldSamplingMixin, ValidationPruningMixin, v4_patched_trees, v4_tree_class
from core.trepan_original import TrepanOriginalClassifier
from core.v4.validation_pruning import choose_alpha, predict_pruned, prune_at_alpha, pruning_sequence


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 5))
    y = ((X[:, 0] + 0.6 * X[:, 1] - 0.4 * X[:, 2] + 0.3 * rng.standard_normal(n)) > 0).astype(int)
    return X, y


KW = dict(min_sample=150, max_queries=4000, max_nodes=21, random_state=5)


@pytest.fixture(scope="module")
def fitted():
    X, y = _data()
    orc = LogisticRegression().fit(X, y)
    return X, orc, TrepanOriginalClassifier(**KW).fit(X, oracle=orc)


# ---------------------------------------------------------------- opções e equivalência
def test_defaults_off_and_validation():
    o = AS4Options()
    assert not o.validation_pruning and o.refine_extra_nodes == 0 and o.is_default
    with pytest.raises(ValueError):
        AS4Options(refine_extra_nodes=8)                       # refinamento sem poda por validação não é permitido
    for bad in (0.0, 0.5, 0.9):
        with pytest.raises(ValueError):
            AS4Options(validation_pruning=True, prune_val_fraction=bad)
    with pytest.raises(ValueError):
        AS4Options(validation_pruning=True, refine_extra_nodes=-1)


def test_defaults_byte_identical():
    X, y = _data()
    orc = LogisticRegression().fit(X, y)
    a = TrepanOriginalClassifier(**KW).fit(X, oracle=orc)
    with v4_patched_trees(AS4Options()):
        assert RB.TrepanOriginalClassifier is TrepanOriginalClassifier
        b = RB.TrepanOriginalClassifier(**KW).fit(X, oracle=orc)
    assert a.export_text() == b.export_text() and a.membership_queries_ == b.membership_queries_
    assert np.array_equal(a.predict(X), b.predict(X))


def test_class_composition():
    c = v4_tree_class(TrepanOriginalClassifier, AS4Options(sampler="gmm", validation_pruning=True))
    assert issubclass(c, ValidationPruningMixin) and issubclass(c, ManifoldSamplingMixin) and issubclass(c, TrepanOriginalClassifier)
    assert c.__mro__.index(ValidationPruningMixin) < c.__mro__.index(ManifoldSamplingMixin)
    c2 = v4_tree_class(TrepanOriginalClassifier, AS4Options(validation_pruning=True))
    assert issubclass(c2, ValidationPruningMixin) and not issubclass(c2, ManifoldSamplingMixin)


# ---------------------------------------------------------------- elo mais fraco
def test_sequence_is_monotone_and_ends_at_root(fitted):
    X, orc, t = fitted
    seq = pruning_sequence(t.root_)
    alphas = [a for a, _ in seq]
    assert alphas[0] == 0.0 and all(b >= a for a, b in zip(alphas, alphas[1:]))
    assert id(t.root_) in seq[-1][1]                            # o último passo poda a raiz (árvore de uma folha)
    assert len(set(predict_pruned(t, t.root_, X, seq[-1][1]))) == 1


def test_alpha_zero_equals_unpruned(fitted):
    X, orc, t = fitted
    assert np.array_equal(predict_pruned(t, t.root_, X, frozenset()), t.predict(X))


def test_choose_alpha_never_loses_validation_fidelity(fitted):
    X, orc, t = fitted
    Xv = _data(n=200, seed=9)[0]
    sel = choose_alpha(t, Xv, orc.predict(Xv))
    assert sel["val_fidelity_chosen"] >= sel["val_fidelity_unpruned"] - 1e-12
    assert sel["alpha"] in sel["sequence_alphas"]


def test_prune_at_alpha_reduces_nodes_consistently():
    X, y = _data()
    orc = LogisticRegression().fit(X, y)
    t = TrepanOriginalClassifier(**KW).fit(X, oracle=orc)
    seq = pruning_sequence(t.root_)
    alpha = seq[len(seq) // 2][0]
    expected = predict_pruned(t, t.root_, X, [p for a, p in seq if a <= alpha + 1e-12][-1])
    res = prune_at_alpha(t, alpha)
    assert res["nodes_after"] < res["nodes_before"] and res["nodes_before"] - res["nodes_after"] == res["removed"]
    assert np.array_equal(t.predict(X), expected)


# ---------------------------------------------------------------- integração
@pytest.mark.parametrize("opts", [AS4Options(validation_pruning=True),
                                  AS4Options(sampler="gmm", validation_pruning=True, refine_extra_nodes=8)])
def test_integration_audit_and_determinism(opts):
    X, y = _data()
    orc = LogisticRegression().fit(X, y)
    cls = v4_tree_class(TrepanOriginalClassifier, opts)
    a = cls(**KW).fit(X, oracle=orc)
    b = cls(**KW).fit(X, oracle=orc)
    au = a.v4_pruning_audit_
    assert au["uses_real_labels"] is False and au["uses_test_data"] is False
    assert au["nodes_after"] == a.node_count_ <= au["nodes_before"]
    assert au["val_fidelity_chosen"] >= au["val_fidelity_unpruned"] - 1e-12
    assert a.max_nodes == KW["max_nodes"] and a.max_queries == KW["max_queries"]     # orçamento extra repõe-se
    assert a.export_text() == b.export_text()


def test_requires_oracle():
    X, y = _data()
    cls = v4_tree_class(TrepanOriginalClassifier, AS4Options(validation_pruning=True))
    with pytest.raises(ValueError):
        cls(**KW).fit(X, y)
