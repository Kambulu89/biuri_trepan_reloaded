"""Fase 1 do Reloaded evoluído: parâmetro mestre ``semantic_lambda`` (λ∈[0,1]).

* λ=0  ⇒ Reloaded ≡ Original, mesmo com ontologia efetiva (E1–E9 exatos: regras, previsões, consultas, fluxo ao oráculo);
* λ=1  ⇒ comportamento anterior (garantido pelos testes golden de ``test_eq_reloaded_original.py``);
* 0<λ<1 ⇒ corre, com o mesmo contrato de contabilidade de consultas.
Tudo sintético e dataset-agnóstico (oráculo de forma fechada).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eq_support import BUDGET, fingerprint, fit_model, make_problem, scenario_fit_kwargs
from core.trepan_original import TrepanOriginalClassifier
from core.trepan_reloaded_historical import TrepanReloadedClassifier

E_FIELDS = ("rules", "predictions", "membership_queries", "oracle_query_count", "n_nodes", "oracle_stream", "oracle_calls",
            "oracle_samples", "oracle_sequence", "split_audit", "expansion_order")
EFFECTIVE = ("depths", "weights", "groups", "relatedness", "projector", "combined")


def _fit(lam, seed, p, k, kind, scenario, extra=None):
    X, names, oracle = make_problem(seed, p=p, k=k, kind=kind)
    Xtr, Xte = X[:200], X[200:]
    kw = dict(extra or {})
    if lam is not None:
        kw["semantic_lambda"] = lam
    m, spy = fit_model(TrepanReloadedClassifier, kw, Xtr, names, oracle, seed, fit_kw=scenario_fit_kwargs(scenario, p))
    return m, fingerprint(m, spy, Xte)


@pytest.mark.parametrize("scenario", EFFECTIVE)
@pytest.mark.parametrize("seed", [3, 29, 97])
@pytest.mark.parametrize("problem", [("continuous", 8, 3), ("mixed", 6, 2)])
def test_lambda_zero_is_equivalent_to_original_even_with_effective_ontology(problem, seed, scenario):
    kind, p, k = problem
    X, names, oracle = make_problem(seed, p=p, k=k, kind=kind)
    mo, so = fit_model(TrepanOriginalClassifier, {}, X[:200], names, oracle, seed)
    fo = fingerprint(mo, so, X[200:])
    mr, fr = _fit(0.0, seed, p, k, kind, scenario)
    for f in E_FIELDS:
        assert fo[f] == fr[f], f
    assert mr.ontology_effective_ is False
    assert mr.ontology_state_ == "S2"
    assert mr.error_region_audit_ == [] and mr.error_focused_interventions_attempted_ == 0
    assert mr.semantic_projected_query_count_ == 0
    assert not any(r.get("ontology_influenced") for r in mr.semantic_split_audit_)


def test_lambda_zero_without_any_semantic_input_is_s0():
    X, names, oracle = make_problem(5, p=6, k=3)
    m, spy = fit_model(TrepanReloadedClassifier, {"semantic_lambda": 0.0}, X[:200], names, oracle, 5)
    assert m.ontology_state_ == "S0" and m.ontology_effective_ is False


@pytest.mark.parametrize("bad", [-0.01, 1.01, 2.0])
def test_lambda_out_of_range_rejected(bad):
    with pytest.raises(ValueError):
        TrepanReloadedClassifier(semantic_lambda=bad)


def test_lambda_default_is_one_and_is_a_param():
    m = TrepanReloadedClassifier()
    assert m.semantic_lambda == 1.0
    assert m.get_params()["semantic_lambda"] == 1.0


def test_lambda_one_equals_default_exactly():
    a, fa = _fit(None, 11, 8, 3, "continuous", "combined")
    b, fb = _fit(1.0, 11, 8, 3, "continuous", "combined")
    for f in E_FIELDS:
        assert fa[f] == fb[f], f


@pytest.mark.parametrize("lam", [0.25, 0.5, 0.75])
def test_intermediate_lambda_runs_and_keeps_query_accounting(lam):
    m, fr = _fit(lam, 7, 8, 3, "continuous", "combined")
    assert m.ontology_effective_ is True and m.ontology_state_ == "S3"
    assert fr["membership_queries"] >= 0 and fr["n_nodes"] >= 1
    assert m.semantic_lambda == lam


def test_semantic_terms_scale_with_lambda():
    m = TrepanReloadedClassifier(alpha=0.35, beta=0.20, semantic_gain_strength=2.0, semantic_lambda=0.5)
    assert m._alpha_eff() == pytest.approx(0.175) and m._beta_eff() == pytest.approx(0.10) and m._gain_k_eff() == pytest.approx(1.0)
    m.semantic_lambda = 0.0
    assert m._alpha_eff() == 0.0 and m._beta_eff() == 0.0 and m._gain_k_eff() == 0.0
