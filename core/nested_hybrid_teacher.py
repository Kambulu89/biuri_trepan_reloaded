"""Manifest v2, Nível 2 — professores ANINHADOS: híbrido ontológico (``T_H``) e controlo de ensemble sem ontologia (``T_E``).

O estágio Λ precisa, por dobra, de um professor treinado SÓ nas linhas de ajuste (``oracle_factory(X_fit, y_fit)``). Para o professor híbrido isso exige reconstruir
a pipeline de produção (``TrepanReloaded.train_mlp_residual_onto``: MLP ontológico direto, MLP residual OOF, pesos pela grelha na validação interna e gate estrito)
com as linhas de ajuste da dobra — ``NestedHybridBuilder`` chama o PRÓPRIO método de produção numa cópia profunda do sistema (sem refatorar nem duplicar a lógica),
com o espaço de features já selecionado herdado do desenvolvimento completo (``preselected_feature_space=True``; limitação: a seleção semântica supervisionada usou
as linhas de desenvolvimento completas, incluindo as retidas). O controlo ``T_E`` usa 3 MLPs SEM ontologia (mesma arquitetura/hiperparâmetros do MLP original, 3 sementes), mesma
grelha de pesos e mesmo gate (``fit_validation_weighted_hybrid``), cada componente projetado para o espaço enriquecido: o ganho do ``T_H`` não pode ser efeito de ensemble.
Dataset-agnóstico.
"""
from __future__ import annotations

import copy
import weakref
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from core.hybrid_oracle import FeatureProjectedOracle, HybridOracleConfig, WeightedHybridOracle, fit_validation_weighted_hybrid


def reseed_estimator(estimator, seed: int):
    """Clone com TODOS os parâmetros ``*random_state`` (incl. aninhados) fixados a ``seed``; mesma arquitetura e hiperparâmetros."""
    est = clone(estimator)
    params = {k: int(seed) for k in est.get_params(deep=True) if k.endswith("random_state")}
    return est.set_params(**params) if params else est


def _original_indices(selected_names: Sequence[str], original_names: Sequence[str]) -> list:
    from core.residual_ontological_oracle import original_column_indices
    return list(original_column_indices(list(selected_names), list(original_names)))


def build_ensemble_teacher(
    mlp_original, X_fit, y_fit, original_feature_names: Sequence[str], selected_feature_names: Sequence[str], *,
    n_members: int = 3, seed_base: int = 7000, acceptance_tolerance: float = 0.01, validation_fraction: float = 0.25, split_seed: int = 1042,
) -> Tuple[Any, Dict[str, Any]]:
    """``T_E``: ensemble de ``n_members`` MLPs sem ontologia (componentes projetados), pesos pela grelha/gate do professor híbrido; devolve ``(oráculo, auditoria)``.
    Se o gate rejeitar (sem ganho de utilidade) o professor é o MLP original projetado, tal como na produção."""
    X = np.asarray(X_fit, dtype=float)
    y = np.asarray(y_fit)
    orig_idx = _original_indices(selected_feature_names, original_feature_names)
    if not orig_idx:
        raise ValueError("T_E: o espaço selecionado não contém as features originais.")
    try:
        fit_i, val_i = train_test_split(np.arange(len(y)), test_size=validation_fraction, random_state=split_seed, stratify=y)
    except ValueError:
        fit_i, val_i = train_test_split(np.arange(len(y)), test_size=validation_fraction, random_state=split_seed)
    names = ["original"] + [f"member_{j}" for j in range(1, int(n_members))]

    def member(name, seed):
        return clone(mlp_original) if name == "original" else reseed_estimator(mlp_original, seed)

    gate_components = {}
    for j, name in enumerate(names):
        m = member(name, seed_base + j).fit(X[fit_i][:, orig_idx], y[fit_i])
        gate_components[name] = FeatureProjectedOracle(m, orig_idx, X.shape[1])
    weights, gate = fit_validation_weighted_hybrid(
        gate_components, X[val_i], y[val_i], original_component="original",
        config=HybridOracleConfig(minimum_gain_over_original=max(0.0, acceptance_tolerance / 2.0)))
    final = {}
    for j, name in enumerate(names):
        m = member(name, seed_base + j).fit(X[:, orig_idx], y)
        final[name] = FeatureProjectedOracle(m, orig_idx, X.shape[1])
    classes = np.asarray(final["original"].classes_)
    audit = {**gate, "arm": "T_E", "members": names, "uses_ontology_columns": False, "training_rows": int(len(y)), "final_weights": dict(weights)}
    if not gate.get("accepted_hybrid"):
        return final["original"], {**audit, "selected": "projected_original_fallback"}
    return WeightedHybridOracle(final, weights, classes, X.shape[1], audit=audit), {**audit, "selected": "ensemble"}


def _isolated_system_copy(system):
    """Cópia do sistema para UMA reconstrução aninhada, SEM ``deepcopy`` do objeto inteiro (as ontologias Owlready2 não são copiáveis: recursão infinita em ``__getattr__``).
    ``train_mlp_residual_onto`` só muda atributos do próprio sistema (cópia rasa ⇒ dicionário próprio) e treina in-place o ``mlp_trainer_residual`` (copiado em profundidade);
    o extrator/ontologia/``mlp_trainer`` são só lidos e ficam partilhados; o registo do construtor aninhado é desligado para não sobrepor o original."""
    sys_c = copy.copy(system)
    if getattr(system, "mlp_trainer_residual", None) is not None:
        sys_c.mlp_trainer_residual = copy.deepcopy(system.mlp_trainer_residual)
    sys_c._register_nested_teacher_builder = lambda **kw: None
    return sys_c


class NestedHybridBuilder:
    """Reconstrói o professor de produção com UMA partição de ajuste (``__call__``) ou o controlo ``T_E`` (``ensemble``). Não é picklável de propósito (guarda só uma
    referência fraca ao sistema; ao serializar/copiar para disco perde-a e passa a recusar construir)."""

    def __init__(self, system, *, mlp_original, original_feature_names, selected_feature_names, preset=None, acceptance_tolerance=0.01,
                 top_k_onto_features=None, ontology_quality_report=None, search: bool = False, dataset_name: str = "unknown"):
        self._ref = weakref.ref(system)
        self.mlp_original = mlp_original
        self.original_feature_names = list(original_feature_names)
        self.selected_feature_names = list(selected_feature_names)
        self.preset = preset
        self.acceptance_tolerance = acceptance_tolerance
        self.top_k_onto_features = top_k_onto_features
        self.ontology_quality_report = ontology_quality_report
        self.dataset_name = dataset_name                       # tem de coincidir com o da produção (o nome entra em caches/sementes do treino)
        self.search = bool(search)          # True = mesmos defaults de produção (otimização/grelha/Optuna) em cada dobra: muito mais lento
        self.last_audit_: Optional[Dict[str, Any]] = None

    def __getstate__(self):
        return {"_dead": True}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._ref = lambda: None

    def _system(self):
        system = getattr(self, "_ref", lambda: None)()
        if system is None:
            raise RuntimeError("O sistema que treinou o professor já não existe: impossível reconstruí-lo por dobra.")
        return system

    def __call__(self, X_fit, y_fit):
        system = self._system()                                    # falha cedo e de forma explícita se o sistema já não existir
        X = np.asarray(X_fit, dtype=float)
        y = np.asarray(y_fit)
        orig_idx = _original_indices(self.selected_feature_names, self.original_feature_names)
        m0 = clone(self.mlp_original).fit(X[:, orig_idx], y)
        sys_c = _isolated_system_copy(system)               # estado mutável isolado: nada do produto é alterado (sem copiar a ontologia OWL)
        kw = {} if self.search else dict(optimize=False, run_grid=False, run_optuna=False)
        msg, _residual, acceptance, selected = sys_c.train_mlp_residual_onto(
            X, y, m0, self.original_feature_names, self.selected_feature_names, dataset_name=self.dataset_name, preset=self.preset,
            acceptance_tolerance=self.acceptance_tolerance, top_k_onto_features=self.top_k_onto_features,
            X_train_aug=X, X_test_aug=X[:2], y_train=y, y_test=y[:2],                      # o «teste bloqueado» é um placeholder de 2 linhas de AJUSTE
            ontology_quality_report=self.ontology_quality_report, preselected_feature_space=True, **kw)
        if selected is None:
            raise RuntimeError(f"reconstrução aninhada do professor falhou: {msg}")
        self.last_audit_ = {"arm": "T_H", "message": msg, "oracle_gate_accepted": bool((acceptance or {}).get("oracle_gate_accepted")),
                            "oracle_type": type(selected).__name__, "training_rows": int(len(y)), "search": self.search}
        return selected

    def ensemble(self, X_fit, y_fit):
        self._system()
        oracle, audit = build_ensemble_teacher(self.mlp_original, X_fit, y_fit, self.original_feature_names, self.selected_feature_names,
                                               acceptance_tolerance=self.acceptance_tolerance)
        self.last_audit_ = audit
        return oracle


__all__ = ["NestedHybridBuilder", "build_ensemble_teacher", "reseed_estimator"]
