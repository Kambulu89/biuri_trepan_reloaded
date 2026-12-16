"""Robustez dataset-agnóstica da v3.4.2 (E3 ``per_sibling``, E4 ``prune_to_constant=False``, ``SparseLeafMDL``, ``conceptual_mofn``,
``semantic_coherence``) em fixtures SINTÉTICAS genéricas — nenhum dataset confirmatório/UCI é tocado.

1. dados categóricos/mistos (one-hot, ordinais, binários, constantes) e totalmente discretos (sem features contínuas clássicas);
2. multiclasse extremo (K = 7) com classes raras, folhas de 1 classe, poucos exemplos, oráculo «duro» (probabilidades 0/1);
3. sem ontologia / ontologia vazia / desalinhada: o Reloaded v3.4.2 degrada para O_soft / O_soft+LL; o verificador estático passa.

Todos os limiares usados aqui são os do pré-registo (``run_v34.LL_KW``/``CM``) ou derivados do próprio problema (K, n); nenhum vem dos 4 datasets DEV.
"""
from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from core import semantic_coherence as SC
from core.benchmark.runner import Dataset
from core.benchmark.semantic import GroupSemanticProvider
from core.scientific_experiment_contract import FrozenOracle
from core.sparse_leaf_mdl import SparseLeafMDL, _fit_linear
from core.trepan_original import TrepanOriginalClassifier
from core.trepan_reloaded_historical import TrepanReloadedClassifier
from validation.benchmark import run_v34 as V

ROOT = Path(__file__).resolve().parents[1]
CM = dict(V.CM)                                   # aligned + per_sibling (E3), exatamente como no executor
SOFT, R_SOFT = dict(V.SOFT), dict(V.R_SOFT)


def _ll():
    return V.make_sparse_leaf()                   # floor 30, 10/classe, prune_to_constant=False (E4)


def _check_ll(ll, tree, X, classes):
    pred = ll.predict(X)
    assert len(pred) == len(X) and set(np.unique(pred)) <= set(classes)
    for t in ll.terminal_.values():
        assert t["kind"] in ("base", "linear")                        # E4: nunca folha constante criada por poda
        ch = t["choice"]
        if t["kind"] == "linear":
            assert np.all(np.isfinite(ch.linear.W)) and np.all(np.isfinite(ch.linear.mu)) and np.all(ch.linear.sd > 0)
            assert np.all(np.isfinite(ch.linear.proba(X[:20])))
        if ch is not None:
            assert np.isfinite(ch.mdl_bits)
    a = ll.audit_
    assert a["nodes_pruned"] >= 0 and a["ll_linear_leaves"] == sum(1 for t in ll.terminal_.values() if t["kind"] == "linear")
    if not any(t["kind"] == "linear" for t in ll.terminal_.values()):
        assert np.array_equal(pred, tree.predict(X))                  # sem lineares ⇒ árvore base intacta (E4)


# ==================================================================================================== fixtures genéricas
def mixed_data(n=500, seed=0, continuous=True, n_classes=3):
    """Fatores latentes → colunas contínuas (opcionais), one-hot de uma variável categórica, ordinal inteira, flag binária e coluna constante."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 3))
    cols, groups = [], []
    if continuous:
        for j in range(3):
            cols.append(Z[:, 0] + 0.3 * rng.normal(size=n)); groups.append("cont")
    cat = np.digitize(Z[:, 1], [-0.7, 0.0, 0.7])                        # 4 níveis
    for lev in range(4):
        cols.append((cat == lev).astype(float)); groups.append("onehot")
    cols.append(np.clip(np.round(Z[:, 2] * 1.5 + 2), 0, 4)); groups.append("ord")
    cols.append((Z[:, 2] + 0.5 * rng.normal(size=n) > 0).astype(float)); groups.append("ord")
    cols.append(np.ones(n)); groups.append(None)                        # coluna constante sem grupo
    X = np.column_stack(cols)
    score = Z[:, 0] * continuous + 1.2 * Z[:, 1] - Z[:, 2]
    y = np.digitize(score, np.quantile(score, np.linspace(0, 1, n_classes + 1)[1:-1]))
    return X, y, groups


def _mlp(X, y, seed=0):
    return MLPClassifier((16,), max_iter=800, random_state=seed).fit(X, y)


def _reloaded(X, oracle, groups, **kw):
    return TrepanReloadedClassifier(random_state=1, max_queries=2500, **R_SOFT, **CM, **kw).fit(X, oracle=oracle, semantic_feature_groups=groups)


# ==================================================================================================== 1. categóricos / mistos
@pytest.mark.parametrize("continuous", [True, False], ids=["mixed", "all_discrete"])
def test_conceptual_mofn_per_sibling_on_mixed_and_all_discrete_data(continuous):
    X, y, groups = mixed_data(continuous=continuous)
    mlp = _mlp(X, y)
    a = _reloaded(X, mlp, groups)
    b = _reloaded(X, mlp, groups)
    pred = a.predict(X)
    assert set(np.unique(pred)) <= set(np.unique(y)) and a.node_count_ >= 1
    assert np.array_equal(pred, b.predict(X)) and a.conceptual_mofn_audit_ == b.conceptual_mofn_audit_   # determinismo
    au = a.conceptual_mofn_audit_
    assert au["thresholds"] == "per_sibling" and au["literals_missing"] == 0 and au["families_lt2_literals"] == 0
    assert au["groups_accepted"] > 0 and au["candidates"] > 0                      # não vácuo: o mecanismo atua em dados discretos
    for node in a.iter_nodes():                                                     # limiares finitos e entre valores observados
        if node.test is not None:
            for lit in node.test.literals:
                col = X[:, lit.feature]
                assert np.isfinite(lit.threshold) and col.min() <= lit.threshold < col.max()


def test_best_oriented_literal_on_binary_ordinal_and_constant_columns():
    X, y, groups = mixed_data(continuous=False)
    mlp = _mlp(X, y)
    t = _reloaded(X, mlp, groups)
    yo = mlp.predict(X)
    const_j = groups.index(None)
    for g in (True, False):
        assert t._best_oriented_literal(X, yo, const_j, g) is None                  # coluna constante ⇒ sem literal, sem erro
    for j in range(X.shape[1]):
        if j == const_j:
            continue
        for g in (True, False):
            lit = t._best_oriented_literal(X, yo, j, g)
            assert lit is not None and lit.feature == j and lit.greater is g
            vals = np.unique(X[:, j])
            assert np.any(np.isclose(lit.threshold, (vals[:-1] + vals[1:]) / 2))     # ponto médio entre níveis observados
    if np.unique(X[:, 0]).size == 2:                                                 # one-hot ⇒ único limiar possível 0,5
        assert t._best_oriented_literal(X, yo, 0, True).threshold == pytest.approx(0.5)


def test_boundary_thresholds_degenerate_inputs():
    bt = TrepanOriginalClassifier._boundary_thresholds
    assert bt(np.array([]), np.array([])) == [] and bt(np.array([1.0]), np.array([0])) == []
    assert bt(np.zeros(10), np.arange(10) % 2) == []                                # constante
    assert bt(np.array([0., 0., 1., 1.]), np.array([0, 0, 1, 1])) == [0.5]           # binária
    assert bt(np.array([0., 1., np.nan]), np.array([0, 1, 0])) == [0.5]              # não finitos ignorados


@pytest.mark.parametrize("continuous", [True, False], ids=["mixed", "all_discrete"])
def test_sparse_leaf_mdl_on_mixed_and_all_discrete_data(continuous):
    X, y, _ = mixed_data(continuous=continuous, seed=4)
    mlp = _mlp(X, y, seed=4)
    fo = FrozenOracle(mlp, X[:40])
    with fo.scope("tree"):
        tree = TrepanOriginalClassifier(random_state=4, max_queries=2500, **SOFT).fit(X, oracle=fo)
    with fo.scope("ll"):
        ll = _ll().fit(tree, fo)
    _check_ll(ll, tree, X, np.unique(y))
    # o mesmo com folhas lineares sem regra de suporte (exercita o ajuste linear em colunas 0/1 e constantes)
    with fo.scope("ll_free"):
        free = SparseLeafMDL(prune_to_constant=False).fit(tree, fo)
    _check_ll(free, tree, X, np.unique(y))


def test_linear_fit_on_constant_and_binary_features_is_finite():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(60), (rng.random(60) > 0.5).astype(float)])
    P = np.column_stack([X[:, 1] * 0.9 + 0.05, 1 - (X[:, 1] * 0.9 + 0.05)])
    for feats in [(0,), (1,), (0, 1)]:
        lin = _fit_linear(X, P, feats, 1e-4)
        assert np.all(np.isfinite(lin.W)) and np.all(np.isfinite(lin.proba(X)))


def test_semantic_coherence_with_one_hot_binary_and_constant_columns():
    X, _y, groups = mixed_data(continuous=False)
    rho = SC.spearman_matrix(X)
    assert np.all(np.isfinite(rho)) and np.allclose(np.diag(rho), 1.0)
    const_j = groups.index(None)
    assert np.all(rho[const_j, np.arange(X.shape[1]) != const_j] == 0.0)
    al = SC.alignment(groups, rho, n_permutations=50, seed=0)
    assert np.isfinite(al["A"]) and np.isfinite(al["z"]) and al["status"] in (SC.STATUS_ALIGNED, SC.STATUS_NOT_ALIGNED)
    al_none = SC.alignment([None] * X.shape[1], rho, n_permutations=50)
    assert al_none["status"] == SC.STATUS_NOT_ALIGNED and al_none["z"] == 0.0 and al_none["degenerate"]
    al_single = SC.alignment([f"g{i}" for i in range(X.shape[1])], rho, n_permutations=50)   # só grupos singulares
    assert al_single["status"] == SC.STATUS_NOT_ALIGNED and al_single["degenerate"]
    t = _reloaded(X, _mlp(X, _y), groups)
    rep = SC.assess(t, groups, X, seed=0)
    assert np.isfinite(rep["SC"]) and 0.0 <= rep["SC"] <= 1.0


# ==================================================================================================== 2. multiclasse extremo / desequilíbrio
def rare_k7(seed=0, n=700):
    X, y = make_classification(n, 8, n_informative=6, n_redundant=0, n_classes=7, n_clusters_per_class=1,
                               weights=[0.40, 0.25, 0.15, 0.10, 0.06, 0.03, 0.01], flip_y=0.0, random_state=seed)
    return X, y


@pytest.mark.parametrize("oracle_kind", ["mlp", "hard_tree"])
def test_sparse_leaf_mdl_k7_rare_classes_full_tree(oracle_kind):
    X, y = rare_k7()
    assert np.bincount(y).min() <= 10                                                # há classes raras de facto
    oracle = _mlp(X, y) if oracle_kind == "mlp" else DecisionTreeClassifier(random_state=0).fit(X, y)   # duro: probabilidades 0/1
    fo = FrozenOracle(oracle, X[:40])
    with fo.scope("tree"):
        tree = TrepanOriginalClassifier(random_state=0, max_queries=3000, **SOFT).fit(X, oracle=fo)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)                               # sem overflow/log(0)/divisão por zero
        with fo.scope("ll"):
            ll = _ll().fit(tree, fo)
        _check_ll(ll, tree, X, np.arange(7))
    assert ll.audit_["min_real_rows"] == max(30, 10 * 7)                             # regra só função de K (pré-registada)
    for d in ll.audit_["leaf_decisions"]:
        if d["kind"] == "linear":
            assert d["n_real"] >= 70


def _P(n, K, cls_probs, rng):
    P = np.tile(np.asarray(cls_probs, dtype=float), (n, 1)) + 1e-3 * rng.random((n, K))
    return P / P.sum(axis=1, keepdims=True)


def test_leaf_single_class_falls_back_to_constant_without_solver():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    P = np.zeros((200, 7)); P[:, 3] = 1.0                                           # nó com UMA classe (oráculo duro)
    ch = SparseLeafMDL(prune_to_constant=False)._leaf(X, P)
    assert ch.kind == "constant" and ch.k_eff == 1 and list(ch.classes_idx) == [3] and np.isfinite(ch.mdl_bits)


def test_leaf_with_rare_minority_drops_it_from_k_eff():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    P = _P(300, 7, [0.6, 0.394, 0.001, 0.001, 0.001, 0.002, 0.001], rng)            # 5 classes abaixo de min_class_prob
    sl = SparseLeafMDL(prune_to_constant=False)
    assert list(sl._k_eff(P)) == [0, 1]
    ch = sl._leaf(X, P)
    assert ch.k_eff == 2 and np.isfinite(ch.mdl_bits)


@pytest.mark.parametrize("n", [1, 2, 5, 9])
def test_leaf_with_very_few_rows_is_constant_and_finite(n):
    rng = np.random.default_rng(n)
    X = rng.normal(size=(n, 3))
    P = rng.dirichlet(np.ones(7), size=n)
    ch = SparseLeafMDL(prune_to_constant=False)._leaf(X, P)
    if n < 3 * 2:                                                                    # < n_folds·2 ⇒ nunca tenta o solver
        assert ch.kind == "constant"
    assert np.isfinite(ch.mdl_bits) and ch.n_rows == n


def test_leaf_with_constant_features_only_never_goes_linear():
    rng = np.random.default_rng(2)
    X = np.ones((200, 4))
    P = rng.dirichlet(np.ones(7), size=200)
    ch = SparseLeafMDL(prune_to_constant=False)._leaf(X, P)
    assert ch.kind == "constant" and not ch.mdl_linear                               # triagem exclui colunas sem variância


def test_support_rule_depends_only_on_k():
    sl = _ll()
    assert [sl.min_real_rows(k) for k in (2, 3, 7, 50)] == [0, 30, 70, 500]


# ==================================================================================================== 3. sem ontologia / vazia / desalinhada
def test_reloaded_v342_without_groups_equals_o_soft_and_ll():
    """S0 ao nível do classificador: R_soft + m-of-n conceituais (E3) sem grupos ≡ Original + ganho híbrido; mesmo invólucro LL ⇒ igual."""
    X, y, _ = mixed_data(seed=7)
    mlp = _mlp(X, y, seed=7)
    for groups in (None, [None] * X.shape[1]):
        fo_r, fo_o = FrozenOracle(mlp, X[:40]), FrozenOracle(mlp, X[:40])
        with fo_r.scope("t"):
            r = TrepanReloadedClassifier(random_state=3, max_queries=2500, **R_SOFT, **CM).fit(X, oracle=fo_r, semantic_feature_groups=groups)
        with fo_o.scope("t"):
            o = TrepanOriginalClassifier(random_state=3, max_queries=2500, **SOFT).fit(X, oracle=fo_o)
        assert np.array_equal(r.predict(X), o.predict(X))
        assert r.node_count_ == o.node_count_ and r.membership_queries_ == o.membership_queries_
        assert r.conceptual_mofn_audit_["groups_accepted"] == 0 and r.conceptual_mofn_audit_["candidates"] == 0
        with fo_r.scope("ll"):
            lr = _ll().fit(r, fo_r)
        with fo_o.scope("ll"):
            lo = _ll().fit(o, fo_o)
        assert np.array_equal(lr.predict(X), lo.predict(X)) and lr.complexity() == lo.complexity()


def _pipeline(provider, X, y, names):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_agnosticism_contract import fast_cfg
    return V.V34Runner(fast_cfg()).run(Dataset("zq_sintetico_desconhecido", X, y, names), provider)


R_ARMS = ("r", "r_cm", "r_cm_perm", "r_cm_rand")


def _pred(out, arm):
    return out.predictions[f"pred__{arm}"].to_numpy()


@pytest.mark.parametrize("which", ["empty", "misaligned"])
def test_pipeline_v342_degrades_to_o_soft_with_empty_or_misaligned_ontology(which):
    X, y, _ = mixed_data(n=220, seed=9)
    names = [f"col_{i}" for i in range(X.shape[1])]
    if which == "empty":
        prov = GroupSemanticProvider({})
    else:                                                                            # cada grupo junta colunas de fatores latentes diferentes
        prov = GroupSemanticProvider({"A": [names[0], names[3], names[7]], "B": [names[1], names[4], names[8]],
                                      "C": [names[2], names[5], names[9]]})
    out = _pipeline(prov, X, y, names)
    assert not out.skipped
    f = out.frame().set_index("arm")
    for arm in R_ARMS + ("as_trepan",):
        assert f.loc[arm, "v34_decision"] == "fallback_ineligible" and not f.loc[arm, "v34_output_is_reloaded"]
        assert f.loc[arm, "v34_z"] < V.Z_MIN and f.loc[arm, "v34_gate_oracle_queries"] == 0
    for arm in R_ARMS:
        assert np.array_equal(_pred(out, arm), _pred(out, "o_soft"))
        assert f.loc[arm, "accuracy_real_labels"] == f.loc["o_soft", "accuracy_real_labels"]
        assert f.loc[arm, "fidelity_to_oracle"] == f.loc["o_soft", "fidelity_to_oracle"]
    assert np.array_equal(_pred(out, "as_trepan"), _pred(out, "o_soft_ll"))
    assert f.loc["as_trepan", "fidelity_to_oracle"] == f.loc["o_soft_ll", "fidelity_to_oracle"]


def test_pipeline_v342_aligned_ontology_on_mixed_data_runs_the_gate_and_stays_safe():
    """Ontologia alinhada com os fatores latentes (z ≥ 2): a porta D1 corre em dados mistos; se rejeitar, a saída é exatamente o fallback."""
    X, y, groups = mixed_data(n=220, seed=9)
    names = [f"col_{i}" for i in range(X.shape[1])]
    by = {}
    for nm, g in zip(names, groups):
        if g is not None:
            by.setdefault(g, []).append(nm)
    out = _pipeline(GroupSemanticProvider(by), X, y, names)
    assert not out.skipped
    f = out.frame().set_index("arm")
    for arm, fb in [(a, "o_soft") for a in ("r", "r_cm", "r_cm_rand")] + [("as_trepan", "o_soft_ll")]:
        assert f.loc[arm, "v34_eligible"] and f.loc[arm, "v34_z"] >= V.Z_MIN
        assert f.loc[arm, "v34_decision"] in ("reloaded", "fallback_gate") and f.loc[arm, "v34_gate_oracle_queries"] > 0
        assert np.isfinite(f.loc[arm, "v34_gate_lcb"])
        if f.loc[arm, "v34_decision"] == "fallback_gate":
            assert np.array_equal(_pred(out, arm), _pred(out, fb))


def test_pipeline_v342_without_any_ontology_skips_semantic_arms_explicitly():
    """Sem ontologia o harness não inventa grupos: os braços semânticos (r*, as_trepan) são SALTADOS com razão explícita (e ``run_unit``
    recusa gravar a unidade); os braços do lado Original correm normalmente."""
    X, y, _ = mixed_data(n=220, seed=9)
    out = _pipeline(None, X, y, [f"col_{i}" for i in range(X.shape[1])])
    skipped = {s["arm"]: s["reason"] for s in out.skipped}
    assert set(R_ARMS + ("as_trepan",)) <= set(skipped)
    assert all("semantic_available=false" in skipped[a] for a in R_ARMS + ("as_trepan",))
    assert {"o_soft", "o_soft_ll", "trepan_original", "c45"} <= set(out.frame()["arm"])


def test_static_agnosticism_checker_passes():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_dataset_agnosticism.py")], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
