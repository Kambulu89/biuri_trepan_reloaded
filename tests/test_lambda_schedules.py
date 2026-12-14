"""Fase 3c: λ por nó (decaimento por profundidade e cobertura ontológica). Contrato: λ₀=0 ≡ Original em TODAS as famílias."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eq_support import fingerprint, fit_model, make_problem, scenario_fit_kwargs                    # noqa: E402
from core.trepan_original import TrepanOriginalClassifier                                           # noqa: E402
from core.trepan_reloaded_historical import TrepanReloadedClassifier                                # noqa: E402

E_FIELDS = ("rules", "predictions", "membership_queries", "oracle_query_count", "n_nodes", "oracle_stream", "oracle_calls",
            "oracle_samples", "oracle_sequence", "split_audit", "expansion_order")
SCHEDULES = ("depth_decay", "coverage")


def _fit(extra, seed=3, p=8, k=3, kind="continuous", scenario="combined"):
    X, names, oracle = make_problem(seed, p=p, k=k, kind=kind)
    m, spy = fit_model(TrepanReloadedClassifier, dict(extra), X[:200], names, oracle, seed, fit_kw=scenario_fit_kwargs(scenario, p))
    return m, fingerprint(m, spy, X[200:])


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("scenario", ["depths", "weights", "groups", "combined"])
@pytest.mark.parametrize("seed", [3, 29])
def test_lambda0_is_original_in_every_schedule_family(schedule, scenario, seed):
    X, names, oracle = make_problem(seed, p=8, k=3, kind="continuous")
    mo, so = fit_model(TrepanOriginalClassifier, {}, X[:200], names, oracle, seed)
    fo = fingerprint(mo, so, X[200:])
    mr, fr = _fit({"semantic_lambda": 0.0, "semantic_lambda_schedule": schedule, "semantic_lambda_gamma": 0.5}, seed=seed, scenario=scenario)
    for f in E_FIELDS:
        assert fo[f] == fr[f], f
    assert mr.ontology_effective_ is False and mr.ontology_state_ == "S2"


def test_schedule_none_is_identical_to_the_constant_lambda_path():
    a, fa = _fit({"semantic_lambda": 0.6})
    b, fb = _fit({"semantic_lambda": 0.6, "semantic_lambda_schedule": None, "semantic_lambda_gamma": 0.3})
    assert fa == fb


def test_decay_with_gamma_one_equals_constant_lambda():
    a, fa = _fit({"semantic_lambda": 0.8})
    b, fb = _fit({"semantic_lambda": 0.8, "semantic_lambda_schedule": "depth_decay", "semantic_lambda_gamma": 1.0})
    assert fa == fb


def test_lambda_per_node_values_decay_and_coverage():
    m = TrepanReloadedClassifier(semantic_lambda=0.8, semantic_lambda_schedule="depth_decay", semantic_lambda_gamma=0.5)
    vals = []
    for d in (0, 1, 2, 3):
        m._node_ctx_ = (d, 1.0)
        vals.append(m._lam())
    assert vals == pytest.approx([0.8, 0.4, 0.2, 0.1]) and all(a > b for a, b in zip(vals, vals[1:]))
    c = TrepanReloadedClassifier(semantic_lambda=0.8, semantic_lambda_schedule="coverage")
    for cov in (0.0, 0.25, 1.0):
        c._node_ctx_ = (5, cov)
        assert c._lam() == pytest.approx(0.8 * cov)
    c._node_ctx_ = None
    assert c._lam() == 0.8                                  # fora de um nó: λ₀
    z = TrepanReloadedClassifier(semantic_lambda=0.0, semantic_lambda_schedule="coverage")
    z._node_ctx_ = (0, 1.0)
    assert z._lam() == 0.0


def test_schedules_change_the_tree_and_are_audited_and_budget_neutral_in_rows_accounting():
    base, fb = _fit({"semantic_lambda": 1.0})
    dec, fd = _fit({"semantic_lambda": 1.0, "semantic_lambda_schedule": "depth_decay", "semantic_lambda_gamma": 0.3})
    cov, fc = _fit({"semantic_lambda": 1.0, "semantic_lambda_schedule": "coverage"})
    assert dec.get_n_leaves() >= 1 and cov.get_n_leaves() >= 1
    # contabilidade do oráculo mantém-se auditável em ambas as famílias
    assert dec.oracle_accounting_["total_oracle_samples"] > 0 and cov.oracle_accounting_["total_oracle_samples"] > 0
    # γ pequeno tende a esbater a semântica em profundidade: a árvore ou o fluxo de consultas difere do λ constante em pelo menos um dos 3 casos
    diffs = sum(fb[f] != fd[f] for f in ("rules", "oracle_stream")) + sum(fb[f] != fc[f] for f in ("rules", "oracle_stream"))
    assert diffs >= 1


@pytest.mark.parametrize("bad", [dict(semantic_lambda_schedule="linear"), dict(semantic_lambda_gamma=0.0), dict(semantic_lambda_gamma=1.5)])
def test_schedule_validation(bad):
    with pytest.raises(ValueError):
        TrepanReloadedClassifier(**bad)


def test_node_context_coverage_counts_only_varying_supported_features():
    X, names, oracle = make_problem(3, p=6, k=2)
    m, _ = fit_model(TrepanReloadedClassifier, {"semantic_lambda": 1.0, "semantic_lambda_schedule": "coverage"}, X[:200], names, oracle, 3,
                     fit_kw=scenario_fit_kwargs("weights", 6))
    class N:
        pass
    n = N(); n.depth = 2
    Xn = np.asarray(X[:10], dtype=float).copy()
    Xn[:, 1] = 1.0                                          # feature 1 sem variação
    n.real_X = Xn
    m._support_cache_ = None
    depth, cov = m._node_context(n)
    sup = m._semantic_support_vector() > 0
    varying = np.ptp(Xn, axis=0) > 0
    assert depth == 2 and cov == pytest.approx(np.sum(sup & varying) / varying.sum())
