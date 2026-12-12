"""Construtor de oráculo ``factory_balanced``: o MLP de produção treinado com reamostragem equilibrada do treino.

Braço/versão separado; o oráculo de referência (``factory``) não muda. Regra genérica e agnóstica:
  * desequilíbrio = (nº de exemplos da classe mais frequente) / (nº da menos frequente), medido no TREINO;
  * se desequilíbrio < ``threshold`` (3 por omissão): treino igual ao ``factory`` (mesmo modelo, mesmo ``oracle_id``);
  * se ≥ ``threshold``: cada classe é sobre-amostrada com reposição até ao tamanho da maioritária (semente da execução) e o MLP
    é construído e treinado como no ``factory`` sobre essa amostra. O teste nunca entra.

Limitação conhecida: com ``early_stopping`` o MLP separa uma validação interna da amostra já reamostrada, por isso cópias da mesma
linha podem cair no treino e na validação interna (paragem antecipada otimista). Fica registado em ``_resampling_audit`` (fora da impressão digital do ``oracle_id``).
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

DEFAULT_THRESHOLD = 3.0


def imbalance_ratio(y) -> float:
    _, counts = np.unique(np.asarray(y), return_counts=True)
    return float(counts.max() / counts.min()) if len(counts) > 1 else 1.0


def balanced_resample(Z, y, *, seed: int, threshold: float = DEFAULT_THRESHOLD):
    """Devolve (Z, y, auditoria). Sem reamostragem abaixo do limiar."""
    Z = np.asarray(Z, dtype=float)
    y = np.asarray(y)
    ratio = imbalance_ratio(y)
    classes, counts = np.unique(y, return_counts=True)
    audit: Dict[str, Any] = {"imbalance_ratio_train": ratio, "threshold": float(threshold),
                             "class_counts_before": {str(c): int(n) for c, n in zip(classes, counts)}}
    if ratio < threshold:
        audit.update(applied=False)
        return Z, y, audit
    rng = np.random.RandomState(int(seed))
    target = int(counts.max())
    idx = []
    for c in classes:
        members = np.flatnonzero(y == c)
        extra = rng.choice(members, size=target - len(members), replace=True) if len(members) < target else np.empty(0, dtype=int)
        idx.append(np.concatenate([members, extra]))
    order = np.concatenate(idx)
    order = order[rng.permutation(len(order))]
    audit.update(applied=True, method="random_oversampling_to_majority", n_after=int(len(order)),
                 class_counts_after={str(c): target for c in classes},
                 known_limitation="early_stopping_internal_validation_may_contain_copies_of_training_rows")
    return Z[order], y[order], audit


def build_factory_balanced(Z, y, seed: int, threshold: float = DEFAULT_THRESHOLD):
    """Construtor registável em ``ORACLE_BUILDERS`` (assinatura (Z, y, seed))."""
    from core.mlp_convergence import fit_with_convergence
    from core.mlp_factory import build_mlp_for_data
    from core.scientific_experiment_contract import _LabelDecoded, _build_factory
    Zb, yb, audit = balanced_resample(Z, y, seed=seed, threshold=threshold)
    if not audit["applied"]:
        mlp = _build_factory(Zb, yb, seed)         # abaixo do limiar: exatamente o construtor de referência
        mlp._resampling_audit = audit              # prefixo "_": fora da impressão digital do oracle_id
        return mlp
    # Com reamostragem o treino cresce e o MLP pode passar a adam + early_stopping, que no scikit-learn falha com rótulos de texto:
    # treina-se com códigos 0..k−1 e expõem-se os rótulos originais (o mesmo invólucro do construtor 'robust').
    classes, y_int = np.unique(yb, return_inverse=True)
    model = build_mlp_for_data(Zb, y_int, random_state=seed)
    fit_with_convergence(model, Zb, y_int)
    wrapper = _LabelDecoded(estimator=model)
    wrapper.classes_ = classes
    wrapper.estimator_ = model
    wrapper._resampling_audit = audit
    return wrapper
