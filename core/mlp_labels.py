"""Treino do MLP/oráculo com rótulos de texto (CSV sem ordem de classes declarada).

Com o scikit-learn fixado (1.6.1), ``MLPClassifier`` com ``early_stopping=True`` falha com rótulos de texto
(``_score_with_function`` chama ``np.isnan`` sobre as previsões). O perfil adaptativo usa ``adam`` + ``early_stopping`` acima do
limiar de amostra pequena, por isso CSV com alvo de texto e algumas centenas de linhas de treino falhavam em produção.

Regra (genérica, determinística):
  * rótulos numéricos (inclui os códigos 0..k−1 que o caminho ARFF com ordem declarada já produz): o construtor é chamado
    exatamente como antes — mesmo modelo, mesmo ``oracle_id``;
  * rótulos não numéricos: treino com códigos 0..k−1 na ordem lexicográfica dos rótulos (a mesma que o scikit-learn usa
    internamente) e o modelo é exposto pelo invólucro ``_LabelDecoded`` (``classes_`` = rótulos originais), pelo que
    ``predict`` continua a devolver os rótulos de texto.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np


def labels_are_numeric(y) -> bool:
    arr = np.asarray(y)
    if arr.dtype.kind in "biuf":
        return True
    try:
        np.asarray(arr, dtype=float)
    except (TypeError, ValueError):
        return False
    return all(not isinstance(v, (str, bytes)) for v in arr.ravel()[:1000])


def fit_text_label_safe(builder: Callable[[Any, Any, int], Any], Z, y, seed: int):
    """``builder(Z, y, seed)`` com rótulos numéricos; com texto, treina com códigos e devolve-o envolvido em ``_LabelDecoded``."""
    if labels_are_numeric(y):
        return builder(Z, y, seed)
    from core.scientific_experiment_contract import _LabelDecoded
    classes, y_int = np.unique(np.asarray(y).astype(str), return_inverse=True)
    model = builder(Z, y_int, seed)
    wrapper = _LabelDecoded(estimator=model)
    wrapper.classes_ = classes
    wrapper.estimator_ = model
    wrapper.text_label_encoding_ = "lexicographic_codes"
    return wrapper


def factory_builder(Z, y, seed: int):
    """O construtor de produção (``factory``), com a mesma sequência de chamadas de antes."""
    from core.mlp_convergence import fit_with_convergence
    from core.mlp_factory import build_mlp_for_data
    mlp = build_mlp_for_data(Z, y, random_state=seed)
    fit_with_convergence(mlp, Z, y)
    return mlp
