"""v3.1-d: ganho híbrido G = (1−η)·IG_hard + η·IG_soft (O_soft / R_soft).

* η₀ = 0 (omissão): Original e Reloaded iguais ao histórico, e o oráculo nunca é consultado com predict_proba (contrato EQ);
* contrato λ₀ = 0 ⇒ R_soft ≡ O_soft (mesmas regras, previsões e fluxo ao oráculo) em vários cenários semânticos;
* com η₀ > 0 a cache exata serve predict a partir de predict_proba: nenhuma linha física repetida.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eq_support import fingerprint, fit_model, make_problem, scenario_fit_kwargs          # noqa: E402
from core.trepan_original import TrepanOriginalClassifier, _soft_information_gain         # noqa: E402
from core.trepan_reloaded_historical import TrepanReloadedClassifier                      # noqa: E402

E_FIELDS = ("rules", "predictions", "membership_queries", "n_nodes", "oracle_stream", "oracle_calls", "oracle_samples", "expansion_order")
SOFT = {"hybrid_gain_eta0": 0.5, "hybrid_gain_n0": 100.0}


@pytest.mark.parametrize("seed", [3, 29])
def test_eta0_zero_is_the_historical_original_and_never_asks_probabilities(seed):
    X, names, oracle = make_problem(seed, p=8, k=3, kind="continuous")
    m0, s0 = fit_model(TrepanOriginalClassifier, {}, X[:200], names, oracle, seed, forbid_proba=True)
    m1, s1 = fit_model(TrepanOriginalClassifier, {"hybrid_gain_eta0": 0.0}, X[:200], names, oracle, seed, forbid_proba=True)
    f0, f1 = fingerprint(m0, s0, X[200:]), fingerprint(m1, s1, X[200:])
    for f in E_FIELDS:
        assert f0[f] == f1[f], f
    assert "_soft_ctx_" not in m1.__dict__


@pytest.mark.parametrize("scenario", ["depths", "weights", "groups", "combined"])
@pytest.mark.parametrize("seed", [3, 29])
def test_lambda0_r_soft_is_o_soft(scenario, seed):
    X, names, oracle = make_problem(seed, p=8, k=3, kind="continuous")
    mo, so = fit_model(TrepanOriginalClassifier, dict(SOFT), X[:200], names, oracle, seed)
    mr, sr = fit_model(TrepanReloadedClassifier, dict(SOFT, semantic_lambda=0.0), X[:200], names, oracle, seed,
                       fit_kw=scenario_fit_kwargs(scenario, 8))
    fo, fr = fingerprint(mo, so, X[200:]), fingerprint(mr, sr, X[200:])
    for f in E_FIELDS:
        assert fo[f] == fr[f], (scenario, f)


def test_soft_gain_changes_the_tree_and_does_not_duplicate_oracle_rows():
    # η = η₀·n₀/(n₀+n): com nós de ~1 000 amostras e n₀ = 100, η ≈ 0,05 (efeito pequeno por desenho); aqui n₀ grande ⇒ η ≈ η₀.
    strong = {"hybrid_gain_eta0": 0.9, "hybrid_gain_n0": 1e9}
    changed = 0
    for seed in (3, 11, 29, 41):
        X, names, oracle = make_problem(seed, p=8, k=3, kind="continuous")
        mh, sh = fit_model(TrepanOriginalClassifier, {}, X[:200], names, oracle, seed)
        ms, ss = fit_model(TrepanOriginalClassifier, strong, X[:200], names, oracle, seed)
        changed += fingerprint(mh, sh, X[200:])["rules"] != fingerprint(ms, ss, X[200:])["rules"]
    assert changed >= 1                                                                        # a camada tem efeito
    # Sem duplicação: as linhas pedidas com predict_proba são exatamente as que o Original pediria com predict; o único predict
    # que chega ao oráculo é a sonda do contrato argmax da CachedOracle (contabilizada por ela); as probabilidades por nó vêm da cache.
    X, names, oracle = make_problem(3, p=8, k=3, kind="continuous")
    mh, sh = fit_model(TrepanOriginalClassifier, {}, X[:200], names, oracle, 3)
    ms, ss = fit_model(TrepanOriginalClassifier, dict(SOFT), X[:200], names, oracle, 3)
    assert ss.samples["proba"] == sh.samples["predict"] and sh.samples["proba"] == 0
    assert ss.calls["predict"] == 1 and ss.samples["predict"] <= 200


def test_soft_information_gain_basic_properties():
    p = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    assert _soft_information_gain(p, np.array([True, True, False, False])) > _soft_information_gain(p, np.array([True, False, True, False]))
    assert _soft_information_gain(p, np.ones(4, bool)) == 0.0 and _soft_information_gain(p, np.zeros(4, bool)) == 0.0


def test_n0_none_is_s_min():
    # Decisão aprovada: n₀ = S_min (effective_min_sample_) quando hybrid_gain_n0 é None (omissão).
    X, names, oracle = make_problem(3, p=8, k=3, kind="continuous")
    m_none, s_none = fit_model(TrepanOriginalClassifier, {"hybrid_gain_eta0": 0.5}, X[:200], names, oracle, 3)
    s_min = float(m_none.effective_min_sample_)
    m_expl, s_expl = fit_model(TrepanOriginalClassifier, {"hybrid_gain_eta0": 0.5, "hybrid_gain_n0": s_min}, X[:200], names, oracle, 3)
    f0, f1 = fingerprint(m_none, s_none, X[200:]), fingerprint(m_expl, s_expl, X[200:])
    for f in E_FIELDS:
        assert f0[f] == f1[f], f
    assert TrepanOriginalClassifier().hybrid_gain_n0 is None and TrepanReloadedClassifier().hybrid_gain_n0 is None


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan")])
def test_n0_invalid_rejected(bad):
    X, names, oracle = make_problem(3, p=8, k=3, kind="continuous")
    with pytest.raises(ValueError):
        fit_model(TrepanOriginalClassifier, {"hybrid_gain_eta0": 0.5, "hybrid_gain_n0": bad}, X[:200], names, oracle, 3)
