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


# ---------------------------------------------------------------- 3f-E: equivalência EXATA com a produção num caso sem empate (BA < 1)
def test_nested_builder_is_exactly_equivalent_to_production_when_gate_does_not_tie(monkeypatch):
    """Dados com ruído (BA < 1, pesos híbridos não degenerados): ``NestedHybridBuilder`` ≡ ``train_mlp_residual_onto`` de produção (mesmo MLP original, mesmas linhas).
    Preset reduzido (só CV mais curta) aplicado IGUALMENTE aos dois lados para o teste ser rápido."""
    import copy
    from dataclasses import replace

    import core.trepan as T
    from core.nested_hybrid_teacher import _original_indices
    from core.training_config import PRODUCTION_TRAINING_PRESET, TRAINING_PRESETS
    from sklearn.base import clone

    light = replace(TRAINING_PRESETS[PRODUCTION_TRAINING_PRESET], mlp_cv_folds=2, calibration_cv_folds=2, optuna_trials=10, run_grid=False)
    monkeypatch.setattr(T, "enforce_scientific_preset", lambda preset=None, **k: light)
    trepan = T.TrepanReloaded(use_default_ontology=False)
    rng = np.random.default_rng(11)
    n = 160
    X_raw = [[str(v) for v in row] for row in rng.integers(0, 4, size=(n, 3))]
    y_lab = ["A" if rng.random() < 0.5 else "B" for _ in range(n)]
    trepan.train_mlp(X_raw, y_lab, optimize=False)
    ye = trepan.label_encoder.transform(y_lab)
    Xb = trepan.mlp_trainer._encode_features(X_raw)
    onto = np.column_stack([1.0 * ye + 1.2 * rng.standard_normal(n), (1 - ye) * 0.8 + 1.2 * rng.standard_normal(n)])       # ruído alto
    X = np.hstack([Xb, onto])
    names = BASE + ["onto_a", "onto_b"]
    orig_idx = _original_indices(names, BASE)
    m0 = clone(trepan.mlp_model).fit(X[:, orig_idx], ye)                  # exatamente a receita do construtor (fatiar por índices ⇒ cópia contígua)
    prod_sys = copy.deepcopy(trepan)
    _, _, acc, prod_oracle = prod_sys.train_mlp_residual_onto(
        X, ye, m0, BASE, names, optimize=False, run_grid=False, run_optuna=False, X_train_aug=X, X_test_aug=X[:2], y_train=ye, y_test=ye[:2])
    assert acc["selected_feature_indices"] == list(range(X.shape[1]))          # o gate semântico manteve todas as colunas (espaço igual ao herdado)
    assert isinstance(prod_oracle, WeightedHybridOracle)
    w = prod_oracle.weights
    assert max(w.values()) < 1.0 - 1e-9                                        # pesos não degenerados (sem empate trivial)
    assert prod_oracle.hybrid_audit_["selected"]["balanced_accuracy"] < 1.0    # BA de validação < 1 (caso sem empate)
    builder = NestedHybridBuilder(trepan, mlp_original=trepan.mlp_model, original_feature_names=BASE, selected_feature_names=names)
    nested = builder(X, ye)
    assert isinstance(nested, WeightedHybridOracle) and nested.weights == w
    assert np.array_equal(prod_oracle.predict_proba(X), nested.predict_proba(X))      # igualdade EXATA das probabilidades
    assert np.array_equal(prod_oracle.predict(X), nested.predict(X))
    assert builder.last_audit_["training_rows"] == n


def test_isolated_copy_works_with_a_real_owlready_ontology_attached_where_deepcopy_fails():
    """Regressão do piloto 9001 (adult): ``copy.deepcopy`` do sistema com uma ontologia Owlready2 real entra em recursão infinita; a cópia isolada não."""
    import copy

    from core.nested_hybrid_teacher import _isolated_system_copy
    from core.owl_runtime import load_ontology_isolated
    import core.trepan as T

    onto = load_ontology_isolated(str(ROOT / "validation" / "benchmark" / "ontologies" / "v2" / "iris.owl"))
    trepan = T.TrepanReloaded(use_default_ontology=False)
    trepan.extractor.ontology = onto
    try:
        copy.deepcopy(trepan)
        deepcopy_ok = True
    except RecursionError:
        deepcopy_ok = False
    assert deepcopy_ok is False                                  # o problema reproduz-se aqui
    c = _isolated_system_copy(trepan)
    assert c is not trepan and c.extractor is trepan.extractor    # ontologia partilhada, nunca copiada
    sentinel = object()
    trepan.extractor.nested_teacher_builder = sentinel
    c._register_nested_teacher_builder(mlp_original=None)         # no-op: não sobrepõe o construtor registado
    assert trepan.extractor.nested_teacher_builder is sentinel
    c.ontology_acceptance = {"x": 1}
    assert getattr(trepan, "ontology_acceptance", None) != {"x": 1}   # atribuições na cópia não vazam para o original
