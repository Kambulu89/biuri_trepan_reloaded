"""Frente 1b: o GMM da v4 com blocos one-hot válidos."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from core.trepan_original import ConstraintSet, Literal, MofNTest, TrepanOriginalClassifier
from core.v4.manifold_sampler import ManifoldDistributionModel
from core.v5.block_gmm_sampler import BlockGMMModel
from core.v5.discrete_manifold_sampler import infer_schema
from core.v5.options import AS5Options, v5_tree_class
from validation.v5.synthetics import BLOCK_SCENARIOS, chain_binary, mixed

ON = AS5Options(sampler="gmm_blocks")


def _pair(X, seed=1):
    return ManifoldDistributionModel("gmm", random_state=seed).fit(X), BlockGMMModel(infer_schema(X).blocks, random_state=seed).fit(X)


@pytest.mark.parametrize("name", sorted(BLOCK_SCENARIOS))
def test_blocks_are_valid_and_other_columns_are_those_of_v4(name):
    X, impossible = BLOCK_SCENARIOS[name](np.random.default_rng(2), 400)
    v4, blocks = _pair(X)
    a, b = v4.draw(1500), blocks.draw(1500)
    inside = [j for g in blocks.blocks for j in g]
    assert blocks.blocks and not impossible(b).any()
    outside = np.setdiff1d(np.arange(X.shape[1]), inside)
    assert a[:, outside].tobytes() == b[:, outside].tobytes()                      # mesmo ajuste e mesmo fluxo aleatório
    valid = ~impossible(a)
    assert valid.any() and (a[valid] == b[valid]).all()                            # uma linha já válida não muda


def test_path_holds_and_probe_agrees_with_the_full_row():
    X, impossible = BLOCK_SCENARIOS["onehot_continuous"](np.random.default_rng(3), 500)
    _, m = _pair(X)
    path = ConstraintSet([(MofNTest(1, (Literal(3, 0.5),)), False), (MofNTest(1, (Literal(0, 0.0),)), True)])
    Z = m.draw(1500, path)
    assert len(Z) == 1500 and path.accepts(Z).all() and getattr(m, "n_marginal_fallback_", 0) == 0 and not impossible(Z).any()


def test_category_absent_from_the_node_is_never_generated():
    X, _ = BLOCK_SCENARIOS["onehot"](np.random.default_rng(4), 600)
    blocks, node = infer_schema(X).blocks, X[X[:, 0] == 0]
    Z = BlockGMMModel(blocks, random_state=1).fit(node).draw(2000)
    assert (Z[:, 0] == 0).all() and all((Z[:, list(b)].sum(axis=1) == 1).all() for b in blocks)
    only = X[X[:, 1] == 1]                                                         # resta uma só categoria no bloco
    assert (BlockGMMModel(blocks, random_state=1).fit(only).draw(200)[:, 1] == 1).all()


def test_node_whose_rows_have_no_active_category_keeps_the_block_at_zero():
    """Dados com linhas sem categoria ativa num nó não podem rebentar nem inventar uma categoria."""
    X, _ = BLOCK_SCENARIOS["onehot"](np.random.default_rng(4), 600)
    blocks, rows = infer_schema(X).blocks, X[:80].copy()
    rows[:, list(blocks[0])] = 0
    Z = BlockGMMModel(blocks, random_state=1).fit(rows).draw(500)
    assert (Z[:, list(blocks[0])] == 0).all() and all((Z[:, list(b)].sum(axis=1) == 1).all() for b in blocks[1:])


def test_region_without_valid_rows_is_refused_quickly():
    """Duas categorias do mesmo bloco ao mesmo tempo: o recurso da v4 inventa linhas; aqui o nó tem de ficar folha."""
    X, _ = BLOCK_SCENARIOS["onehot"](np.random.default_rng(4), 600)
    v4, blocks = _pair(X)
    a, b = blocks.blocks[0][:2]
    path = ConstraintSet([(MofNTest(2, (Literal(a, 0.5), Literal(b, 0.5))), True)])
    assert len(v4.draw(200, path)) == 200
    with pytest.raises(RuntimeError):
        blocks.draw(200, path)
    assert blocks.n_drawn_ <= 20 * 200 * 6


def test_fallback_rows_keep_the_blocks():
    X, impossible = BLOCK_SCENARIOS["onehot_continuous"](np.random.default_rng(3), 500)
    _, m = _pair(X)
    m._draw_accepted = lambda size, constraints: np.empty((0, X.shape[1]))         # o GMM não chega à região
    path = ConstraintSet([(MofNTest(1, (Literal(int(m.blocks[0][0]), 0.5),)), True)])
    Z = m.draw(300, path)
    assert len(Z) == 300 == m.n_marginal_fallback_ and path.accepts(Z).all() and not impossible(Z).any()


def _fit(opts, X, y):
    model, log = LogisticRegression(max_iter=500).fit(X, y), []

    class Oracle:
        classes_ = model.classes_

        def predict(self, Z):
            log.append(np.asarray(Z, dtype=float).tobytes())
            return model.predict(Z)

        def predict_proba(self, Z):
            log.append(np.asarray(Z, dtype=float).tobytes())
            return model.predict_proba(Z)

    return v5_tree_class(TrepanOriginalClassifier, opts)(min_sample=150, max_queries=2000, max_nodes=9, random_state=3).fit(X, oracle=Oracle()), log


def test_tree_without_blocks_is_v4_byte_for_byte():
    X, _ = chain_binary(np.random.default_rng(5), 300)
    y = (X[:, 0] + X[:, 5] + X[:, 9] > 1).astype(int)
    a, qa = _fit(AS5Options(), X, y)
    b, qb = _fit(ON, X, y)
    assert qa == qb and a.v4_sampler_audit_ == b.v4_sampler_audit_ and a.predict_proba(X).tobytes() == b.predict_proba(X).tobytes()


def test_tree_with_blocks():
    X, _ = mixed(np.random.default_rng(6), 400)
    y = (X[:, 0] + X[:, 4] - X[:, 7] > 0).astype(int)
    a, qa = _fit(ON, X, y)
    _, qb = _fit(ON, X, y)
    assert qa == qb and a.v4_sampler_audit_["sampler"] == "gmm_blocks" and a.v4_sampler_audit_["onehot_blocks"] == 1
    assert a.membership_queries_ <= 2000 and 1 < a.node_count_ <= 9
