"""Fase 3d: amostrador conjunto (`sampler='joint'`) e beam como fatores COMUNS a O_T e R; o Original canónico (marginal, beam por omissão) fica inalterado por hash."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eq_support import BUDGET, SpyOracle, fingerprint, fit_model, make_problem, scenario_fit_kwargs     # noqa: E402
from core.trepan_original import (                                                                      # noqa: E402
    ConstraintSet, JointDistributionModel, FeatureDistributionModel, Literal, MofNTest, TrepanOriginalClassifier,
)
from core.trepan_reloaded_historical import TrepanReloadedClassifier                                    # noqa: E402

# Âncora congelada ANTES da Fase 3d: sha256 (16 hex) de [regras, previsões no teste, fluxo ao oráculo (8 alg. sig.), nº de consultas]
CANONICAL_ORIGINAL_HASHES = {
    "3:2": "2854fb1bd016d0e9", "3:1": "2854fb1bd016d0e9", "3:4": "2854fb1bd016d0e9",
    "29:2": "2f029d6420ad78af", "29:1": "6f6c74bf1386726c", "29:4": "9e94be316f80124c",
    "97:2": "4858a529f223ee50", "97:1": "4858a529f223ee50", "97:4": "4858a529f223ee50",
}
PROBLEMS = {3: (6, 2, "continuous"), 29: (8, 3, "continuous"), 97: (6, 2, "mixed")}


def _fit_with_factors(cls, factors, X, names, oracle, seed, fit_kw=None):
    """Como ``fit_model`` mas permite sobrepor ``beam_width`` (que faz parte do BUDGET partilhado)."""
    spy = SpyOracle(oracle)
    m = cls(**dict(BUDGET, random_state=seed, **factors))
    m.fit(X, oracle=spy, feature_names=names, **(fit_kw or {}))
    return m, spy


def _hash(seed, beam, extra=None):
    p, k, kind = PROBLEMS[seed]
    X, names, o = make_problem(seed, p=p, k=k, kind=kind)
    X = np.asarray(X)
    spy = SpyOracle(o)
    m = TrepanOriginalClassifier(**dict(BUDGET, random_state=seed, beam_width=beam, **(extra or {}))).fit(X[:200], oracle=spy, feature_names=names)
    h = hashlib.sha256()
    h.update(m.export_text().encode()); h.update(np.asarray(m.predict(X[200:])).tobytes()); h.update(spy.stream_digest(8).encode()); h.update(str(m.oracle_query_count_).encode())
    return h.hexdigest()[:16]


@pytest.mark.parametrize("key", sorted(CANONICAL_ORIGINAL_HASHES))
def test_canonical_original_is_unchanged_by_hash(key):
    seed, beam = map(int, key.split(":"))
    assert _hash(seed, beam) == CANONICAL_ORIGINAL_HASHES[key]
    assert _hash(seed, beam, {"sampler": "marginal"}) == CANONICAL_ORIGINAL_HASHES[key]       # nível explícito do factor == omissão


def test_default_beam_is_two_and_sampler_is_marginal():
    m = TrepanOriginalClassifier()
    assert m.beam_width == 2 and m.sampler == "marginal"


def _dep_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = x1 + 0.15 * rng.normal(size=n)                    # forte dependência
    x3 = rng.normal(size=n)
    return np.column_stack([x1, x2, x3])


def test_joint_draws_respect_path_constraints_and_value_bounds():
    X = _dep_data()
    C = ConstraintSet([(MofNTest(1, (Literal(0, 0.2, True),)), True), (MofNTest(1, (Literal(2, 0.5, False),)), True)])
    m = JointDistributionModel(random_state=1, min_rows=8, audit={"calls": 0, "rows": 0, "fallback_calls": 0, "fallback_rows": 0, "unjittered_rows": 0}).fit(X)
    D = m.draw(500, C)
    assert D.shape == (500, 3) and C.accepts(D).all()                              # nunca viola o caminho
    assert (D >= X.min(axis=0) - 1e-12).all() and (D <= X.max(axis=0) + 1e-12).all()   # VALUE_BOUND derivado dos dados
    assert m.audit["fallback_calls"] == 0 and m.audit["rows"] == 500


def test_joint_preserves_dependence_that_marginal_destroys():
    X = _dep_data(800)
    true_corr = np.corrcoef(X[:, 0], X[:, 1])[0, 1]
    j = JointDistributionModel(random_state=2).fit(X).draw(3000)
    mg = FeatureDistributionModel(random_state=2).fit(X).draw(3000)
    cj, cm = np.corrcoef(j[:, 0], j[:, 1])[0, 1], np.corrcoef(mg[:, 0], mg[:, 1])[0, 1]
    # o jitter de Silverman (independente por feature) atenua um pouco a correlação (≈ 1/(1+h²/σ²)); as marginais independentes anulam-na
    assert true_corr > 0.9 and cj > 0.85 and cj <= true_corr + 0.02 and abs(cm) < 0.1


def test_joint_falls_back_to_marginal_below_n_min_and_records_the_rate():
    X = _dep_data()
    audit = {"calls": 0, "rows": 0, "fallback_calls": 0, "fallback_rows": 0, "unjittered_rows": 0}
    m = JointDistributionModel(random_state=3, min_rows=8, audit=audit).fit(X)
    rare = ConstraintSet([(MofNTest(1, (Literal(0, float(np.sort(X[:, 0])[-4]), True),)), True)])      # só 3 linhas reais satisfazem C
    D = m.draw(50, rare)
    assert rare.accepts(D).all() and len(D) == 50
    ok = ConstraintSet()
    m.draw(30, ok)
    assert audit["calls"] == 2 and audit["fallback_calls"] == 1 and audit["fallback_rows"] == 50 and audit["rows"] == 80


def test_joint_is_deterministic_and_unaffected_by_other_seeds():
    X = _dep_data()
    a = JointDistributionModel(random_state=5).fit(X).draw(100)
    b = JointDistributionModel(random_state=5).fit(X).draw(100)
    c = JointDistributionModel(random_state=6).fit(X).draw(100)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_joint_fit_changes_queries_and_reports_audit_without_changing_the_accounting_contract():
    X, names, o = make_problem(3, p=6, k=2)
    X = np.asarray(X)
    spy = SpyOracle(o)
    m = TrepanOriginalClassifier(**dict(BUDGET, random_state=3, sampler="joint")).fit(X[:200], oracle=spy, feature_names=names)
    a = m.sampler_audit_
    assert a["sampler"] == "joint" and a["calls"] > 0 and a["rows"] > 0 and 0 <= a["fallback_rows"] <= a["rows"]
    assert m.oracle_query_count_ == spy.samples["predict"] + spy.samples["proba"]
    assert _hash(3, 2, {"sampler": "joint"}) != CANONICAL_ORIGINAL_HASHES["3:2"]                  # o factor muda mesmo o fluxo de consultas


@pytest.mark.parametrize("sampler", ["marginal", "joint"])
@pytest.mark.parametrize("beam", [1, 2, 4])
def test_lambda0_reloaded_equals_original_at_every_factor_level(sampler, beam):
    """EQ por nível do factorial: O_T e R(λ=0) partilham sampler e beam ⇒ idênticos (regras, previsões, fluxo ao oráculo)."""
    X, names, o = make_problem(29, p=8, k=3, kind="continuous")
    X = np.asarray(X)
    fac = {"sampler": sampler, "beam_width": beam}
    mo, so = _fit_with_factors(TrepanOriginalClassifier, fac, X[:200], names, o, 29)
    mr, sr = _fit_with_factors(TrepanReloadedClassifier, dict(fac, semantic_lambda=0.0), X[:200], names, o, 29, fit_kw=scenario_fit_kwargs("combined", 8))
    fo, fr = fingerprint(mo, so, X[200:]), fingerprint(mr, sr, X[200:])
    for f in ("rules", "predictions", "oracle_stream", "oracle_calls", "oracle_samples", "membership_queries", "n_nodes"):
        assert fo[f] == fr[f], f


def test_mirror_path_carries_the_common_factors():
    """Sem efeito semântico mensurável o Reloaded espelha o Original: a reexecução tem de usar o MESMO sampler/beam (senão deixaria de ser o Original equivalente)."""
    X, names, o = make_problem(3, p=6, k=2)
    X = np.asarray(X)
    mr, sr = _fit_with_factors(TrepanReloadedClassifier, {"sampler": "joint", "beam_width": 1, "semantic_lambda": 1.0}, X[:200], names, o, 3,
                               fit_kw=scenario_fit_kwargs("projector", 6))
    mo, so = _fit_with_factors(TrepanOriginalClassifier, {"sampler": "joint", "beam_width": 1}, X[:200], names, o, 3)
    assert mr.semantic_effect_mirror_applied_ is True                  # cenário em que o espelho SE aplica (S3 sem efeito mensurável)
    assert mr.export_text() == mo.export_text() and np.array_equal(mr.predict(X[200:]), mo.predict(X[200:]))
    assert mr.sampler == "joint" and mr.beam_width == 1


def test_validation_and_incompatibilities():
    with pytest.raises(ValueError):
        TrepanOriginalClassifier(sampler="gaussian")
    with pytest.raises(ValueError):
        TrepanReloadedClassifier(sampler="joint", coherent_sampling=True)
    assert TrepanReloadedClassifier(sampler="joint").sampler == "joint"
