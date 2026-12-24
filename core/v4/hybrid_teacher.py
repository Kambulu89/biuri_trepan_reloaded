"""5b (v4): ligação opcional do ``WeightedHybridOracle`` como professor ``T_H`` (docs/v4_nextgen/PREREGISTO_V4_42.md §2.3).

EXPERIMENTO SEPARADO. ``T_H`` é outro oráculo: a fidelidade mede-se contra ele próprio e nunca entra na hierarquia nem se compara com a
fidelidade ao FrozenOracle de referência. Não é uma flag de ``AS4Options`` de propósito, para não se ligar por engano a um braço da campanha.

``T_H`` combina o MLP de referência com um MLP que também vê um resumo por conceito OWL (média das variáveis padronizadas). Os pesos aprendem-se
numa validação interna do treino; sem ganho, ``T_H`` fica igual à referência. Os rótulos reais do treino servem só para treinar o professor.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from core.hybrid_oracle import WeightedHybridOracle, fit_validation_weighted_hybrid

BUILDER = "v4_hybrid_teacher"
STATE = "SEPARATE_EXPERIMENT_NOT_IN_HIERARCHY"
VALIDATION_FRACTION = 0.25


class ConceptSummaryModel:
    """Modelo treinado em ``[X | média padronizada de cada conceito]``; recebe e prevê no espaço original."""

    def __init__(self, fit: Callable, X, y, groups: Sequence[Sequence[int]]):
        X = np.asarray(X, dtype=float)
        sd = X.std(axis=0)
        self.groups = tuple(tuple(int(j) for j in g) for g in groups)
        self.center_, self.scale_ = X.mean(axis=0), np.where(sd > 0, sd, 1.0)
        self.model_ = fit(self._augment(X), y)
        self.classes_ = np.asarray(self.model_.classes_)

    def _augment(self, X):
        X = np.asarray(X, dtype=float)
        Z = (X - self.center_) / self.scale_
        return np.column_stack([X] + [Z[:, list(g)].mean(axis=1) for g in self.groups])

    def predict_proba(self, X):
        return self.model_.predict_proba(self._augment(X))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def build_hybrid_teacher(X, y, reference_model, semantics, *, fit: Callable, seed: int) -> Tuple[Optional[WeightedHybridOracle], Dict[str, Any]]:
    """(T_H congelado, auditoria). Sem grupos OWL não há professor híbrido: devolve ``None``. ``reference_model`` já está ajustado ao treino;
    ``fit(X, y)`` é a rotina que o treinou, usada tal e qual para os dois componentes."""
    from sklearn.model_selection import train_test_split
    from core.scientific_experiment_contract import freeze_oracle
    audit: Dict[str, Any] = {"state": STATE, "test_used": False}
    if semantics is None or semantics.source != "owl" or not semantics.groups:
        return None, dict(audit, reason="sem grupos OWL")
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    fit_i, val_i = train_test_split(np.arange(len(y)), test_size=VALIDATION_FRACTION, stratify=y, random_state=int(seed))
    weights, gate = fit_validation_weighted_hybrid(
        {"original": fit(X[fit_i], y[fit_i]), "ontological": ConceptSummaryModel(fit, X[fit_i], y[fit_i], semantics.groups)}, X[val_i], y[val_i])
    teacher = WeightedHybridOracle({"original": reference_model, "ontological": ConceptSummaryModel(fit, X, y, semantics.groups)}, weights,
                                   reference_model.classes_, X.shape[1], audit=gate)
    return freeze_oracle(teacher, X, builder=BUILDER), dict(audit, weights=weights, accepted_hybrid=gate["accepted_hybrid"],
                                                            utility_gain=gate["utility_gain"])


def separate_record(tree, teacher, X, y) -> Dict[str, Any]:
    """Métricas de uma árvore extraída de ``T_H``: accuracy (rótulos reais) e fidelidade ao SEU professor, sempre fora da hierarquia."""
    if getattr(getattr(teacher, "identity", None), "builder", None) != BUILDER:
        raise ValueError("separate_record só aceita o professor híbrido 5b; os braços do FrozenOracle usam o executor da campanha.")
    p, t = np.asarray(tree.predict(X)), np.asarray(teacher.predict(X))
    return {"state": STATE, "oracle_id": teacher.oracle_id, "accuracy_real_labels": float(np.mean(p == np.asarray(y))),
            "fidelity_to_own_teacher": float(np.mean(p == t)), "teacher_accuracy_real_labels": float(np.mean(t == np.asarray(y)))}
