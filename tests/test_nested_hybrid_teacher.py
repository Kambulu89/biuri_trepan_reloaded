"""Nível 2: professores aninhados T_H (reconstrução de produção só com as linhas de ajuste) e T_E (ensemble sem ontologia)."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.hybrid_oracle import FeatureProjectedOracle, WeightedHybridOracle           # noqa: E402
from core.nested_hybrid_teacher import NestedHybridBuilder, build_ensemble_teacher, reseed_estimator   # noqa: E402

BASE = ["f0", "f1", "f2"]
SEL = BASE + ["onto_a", "onto_b"]


def _data(n=240, seed=0, informative_onto=True):
    r = np.random.RandomState(seed)
    y = (r.rand(n) < 0.5).astype(int)
    base = r.randn(n, 3) + 0.8 * y[:, None]                       # features originais com sinal moderado
    onto = np.column_stack([2.0 * y + 0.5 * r.randn(n), (1 - y) * 1.5 + 0.5 * r.randn(n)]) if informative_onto else r.randn(n, 2)
    return np.hstack([base, onto]), y


def _mlp():
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(8,), max_iter=400, random_state=3))


def test_reseed_estimator_keeps_architecture_and_sets_every_random_state():
    base = _mlp()
    e = reseed_estimator(base, 123)
    rs = {k: v for k, v in e.get_params(deep=True).items() if k.endswith("random_state")}
    assert rs and set(rs.values()) == {123}
    bp, ep = base.get_params(deep=True), e.get_params(deep=True)
    assert {k: v for k, v in bp.items() if k != "steps" and not k.endswith("random_state") and not callable(v) and not hasattr(v, "get_params")} == \
           {k: v for k, v in ep.items() if k != "steps" and not k.endswith("random_state") and not callable(v) and not hasattr(v, "get_params")}


def test_ensemble_teacher_uses_no_ontology_columns_and_has_three_members_or_falls_back():
    X, y = _data()
    oracle, audit = build_ensemble_teacher(_mlp().fit(X[:, :3], y), X, y, BASE, SEL, acceptance_tolerance=0.01)
    assert audit["arm"] == "T_E" and audit["uses_ontology_columns"] is False and audit["training_rows"] == len(y) and len(audit["members"]) == 3
    P = oracle.predict_proba(X)
    X2 = X.copy(); X2[:, 3:] = np.random.RandomState(9).randn(len(X), 2) * 50       # as colunas onto_* não podem influenciar nada
    assert np.allclose(P, oracle.predict_proba(X2))
    assert audit["selected"] in ("ensemble", "projected_original_fallback")
    if audit["selected"] == "ensemble":
        assert isinstance(oracle, WeightedHybridOracle) and abs(sum(oracle.weights.values()) - 1.0) < 1e-9 and all(isinstance(m, FeatureProjectedOracle) for m in oracle.components.values())
    else:
        assert isinstance(oracle, FeatureProjectedOracle)


def test_ensemble_teacher_is_deterministic_and_trained_only_on_the_given_rows():
    X, y = _data()
    base = _mlp().fit(X[:, :3], y)
    a, _ = build_ensemble_teacher(base, X[:150], y[:150], BASE, SEL)
    b, _ = build_ensemble_teacher(base, X[:150], y[:150], BASE, SEL)
    assert np.array_equal(a.predict_proba(X), b.predict_proba(X))
    c, audit = build_ensemble_teacher(base, X[:150], y[:150], BASE, SEL)
    assert audit["training_rows"] == 150


def test_nested_factory_dispatch_prefers_level2_builder_and_refuses_when_absent():
    from core.trepan_reloaded_extractor import _AlignedOracleView, nested_oracle_factory
    X, y = _data()

    class Fake:
        calls = []

        def __call__(self, Xf, yf):
            self.calls.append(("T_H", len(yf)))
            return FeatureProjectedOracle(_mlp().fit(Xf[:, :3], yf), [0, 1, 2], Xf.shape[1])

        def ensemble(self, Xf, yf):
            self.calls.append(("T_E", len(yf)))
            return FeatureProjectedOracle(_mlp().fit(Xf[:, :3], yf), [0, 1, 2], Xf.shape[1])

    class Ext:
        nested_teacher_builder = Fake()

    hybrid_like = type("WeightedHybridOracle", (), {"classes_": np.array([0, 1])})()
    view = _AlignedOracleView(Ext(), hybrid_like, SEL)
    fac = nested_oracle_factory(view)
    assert fac is not None
    nested = fac(X[:100], y[:100])
    assert isinstance(nested, _AlignedOracleView) and Ext.nested_teacher_builder.calls == [("T_H", 100)]
    fac_e = nested_oracle_factory(view, teacher_arm="T_E")
    fac_e(X[:90], y[:90])
    assert Ext.nested_teacher_builder.calls[-1] == ("T_E", 90)
    assert nested_oracle_factory(_AlignedOracleView(type("E", (), {})(), hybrid_like, SEL)) is None          # sem construtor registado ⇒ sem fábrica (recusa)


def test_builder_is_not_picklable_into_a_working_state_and_requires_its_system():
    class _Sys:
        pass
    b = NestedHybridBuilder(_Sys(), mlp_original=_mlp(), original_feature_names=BASE, selected_feature_names=SEL)
    # sistema ausente (referência fraca morta) ⇒ erro explícito, nunca resultado silencioso
    b2 = pickle.loads(pickle.dumps(b))
    with pytest.raises(RuntimeError):
        b2(np.zeros((10, 5)), np.zeros(10, dtype=int))
