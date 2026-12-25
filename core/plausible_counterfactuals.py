"""Contrafactuais de fronteira plausíveis gerados apenas com dados de treino."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class PlausibleCFConfig:
    max_counterfactuals: int = 128
    binary_search_steps: int = 12
    max_scaled_distance: float = 6.0
    random_state: int = 42


def generate_plausible_boundary_counterfactuals(
    oracle,
    X_train,
    *,
    config: PlausibleCFConfig = PlausibleCFConfig(),
    logical_validator: Optional[Callable[[np.ndarray], bool]] = None,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Interpola vizinhos de classes do oráculo diferentes e localiza a fronteira.

    Não usa linhas do teste. A plausibilidade combina proximidade ao manifold,
    distância factual e validação lógica opcional.
    """
    X = np.asarray(X_train, dtype=float)
    if X.ndim != 2 or len(X) < 4:
        raise ValueError("Contrafactuais plausíveis exigem matriz de treino 2D.")
    if int(config.max_counterfactuals) <= 0:
        return np.empty((0, X.shape[1])), np.empty(0), {
            "scope": "training_only",
            "test_used": False,
            "generated": 0,
            "reason": "disabled_for_matched_control",
        }
    labels = np.asarray(oracle.predict(X))
    if len(np.unique(labels)) < 2:
        return np.empty((0, X.shape[1])), np.empty(0), {
            "scope": "training_only", "generated": 0, "reason": "single_oracle_class",
        }
    scale = np.std(X, axis=0) + 1e-9
    normalized = X / scale
    rng = np.random.default_rng(config.random_state)
    order = rng.permutation(len(X))
    candidates, weights, distances = [], [], []
    reference = normalized
    if len(reference) > 600:
        reference = reference[rng.choice(len(reference), 600, replace=False)]
    for anchor_idx in order:
        opposite = np.flatnonzero(labels != labels[anchor_idx])
        if not len(opposite):
            continue
        distance = np.linalg.norm(normalized[opposite] - normalized[anchor_idx], axis=1)
        neighbor_idx = int(opposite[int(np.argmin(distance))])
        if float(distance.min()) > config.max_scaled_distance:
            continue
        low, high = X[anchor_idx].copy(), X[neighbor_idx].copy()
        source_label = labels[anchor_idx]
        for _ in range(config.binary_search_steps):
            middle = (low + high) / 2.0
            if oracle.predict(middle.reshape(1, -1))[0] == source_label:
                low = middle
            else:
                high = middle
        cf = high
        if oracle.predict(cf.reshape(1, -1))[0] == source_label:
            continue
        if logical_validator is not None and not bool(logical_validator(cf)):
            continue
        scaled_cf = cf / scale
        manifold_distance = float(np.min(np.linalg.norm(reference - scaled_cf, axis=1)))
        factual_distance = float(np.linalg.norm((cf - X[anchor_idx]) / scale))
        plausibility = float(np.exp(-manifold_distance) * np.exp(-0.15 * factual_distance))
        if plausibility <= 1e-6:
            continue
        candidates.append(cf)
        weights.append(plausibility)
        distances.append(factual_distance)
        if len(candidates) >= config.max_counterfactuals:
            break
    if not candidates:
        return np.empty((0, X.shape[1])), np.empty(0), {
            "scope": "training_only", "generated": 0,
        }
    array = np.asarray(candidates, dtype=float)
    weight_array = np.asarray(weights, dtype=float)
    # Deduplica sem inventar perturbações adicionais.
    _, unique_idx = np.unique(np.round(array, 10), axis=0, return_index=True)
    unique_idx = np.sort(unique_idx)
    array, weight_array = array[unique_idx], weight_array[unique_idx]
    return array, weight_array, {
        "scope": "training_only", "test_used": False,
        "method": "opposite_oracle_neighbor_boundary_search",
        "generated": int(len(array)),
        "mean_plausibility": float(weight_array.mean()),
        "mean_scaled_distance": float(np.mean(np.asarray(distances)[unique_idx])),
        "logical_validator_used": logical_validator is not None,
    }


def _discrete_columns(X: np.ndarray) -> np.ndarray:
    """A mesma regra do modelo de distribuição do TREPAN: poucos valores distintos, inteiros ou no máximo 8."""
    out = np.zeros(X.shape[1], dtype=bool)
    limit = min(20, max(2, int(np.sqrt(len(X)))))
    for j in range(X.shape[1]):
        u = np.unique(X[:, j])
        out[j] = len(u) <= limit and (len(u) <= 8 or np.allclose(u, np.round(u), atol=1e-9))
    return out


def generate_instance_boundary_counterfactuals(
    model,
    X_train,
    x,
    *,
    desired=None,
    immutable: Sequence[int] = (),
    blocks: Optional[Sequence[Sequence[int]]] = None,
    state_columns: Sequence[int] = (),
    row_validator: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    max_results: int = 5,
    max_neighbors: int = 64,
    config: PlausibleCFConfig = PlausibleCFConfig(),
) -> Tuple[List[dict], dict]:
    """O mesmo método (vizinho de outra classe + procura da fronteira) para UMA instância, com restrições.

    ``blocks``: colunas do mesmo atributo (p. ex. codificação binária), que mudam sempre juntas. ``state_columns``: colunas de
    estado (p. ex. indicador de valor ausente); onde o vizinho tem outro estado, o atributo inteiro fica como na instância, porque «passar a ausente»
    não é uma alteração do caso. ``row_validator(linhas)`` devolve uma máscara.
    Parte de linhas de treino com a classe pretendida, repõe os imutáveis, desfaz as alterações desnecessárias e aproxima-se da fronteira nas
    variáveis contínuas; as discretas e as inteiras ficam em valores observados ou inteiros. Só usa dados de treino.
    """
    X, x = np.asarray(X_train, dtype=float), np.asarray(x, dtype=float).ravel()
    if X.ndim != 2 or len(X) < 4 or X.shape[1] != len(x):
        raise ValueError("A instância e a matriz de treino têm de ter as mesmas colunas (≥ 4 linhas).")
    d = len(x)
    units = [sorted({int(j) for j in b}) for b in blocks] if blocks is not None else []
    used = {j for b in units for j in b}
    units += [[j] for j in range(d) if j not in used]
    locked = {int(j) for j in immutable}
    frozen = sorted({j for b in units if locked & set(b) for j in b})
    scale = np.std(X, axis=0) + 1e-9
    source = np.asarray(model.predict(x.reshape(1, -1)))[0]
    labels = np.asarray(model.predict(X))
    audit = {"scope": "training_only", "test_used": False, "method": "instance_opposite_neighbor_boundary_search", "source_class": getattr(source, "item", lambda: source)(),
             "immutable": frozen, "neighbors": 0, "rejected_same_class": 0, "rejected_by_constraints": 0, "generated": 0}
    wanted = (lambda p: np.asarray(p) != source) if desired is None else (lambda p: np.asarray(p) == desired)
    if desired is not None and desired == source:
        raise ValueError("A classe pretendida já é a prevista.")
    idx = np.flatnonzero(wanted(labels))
    if not len(idx) or int(max_results) <= 0:
        return [], audit
    idx = idx[np.argsort(np.linalg.norm((X[idx] - x) / scale, axis=1), kind="stable")][: int(max_neighbors)]
    C = X[idx].copy()
    C[:, frozen] = x[frozen]
    for s in map(int, state_columns):
        b = next(b for b in units if s in b)
        C[np.ix_(C[:, s] != x[s], b)] = x[b]
    audit["neighbors"] = int(len(C))
    changes = lambda R: wanted(model.predict(R))
    valid = (lambda R: np.ones(len(R), dtype=bool)) if row_validator is None else (lambda R: np.asarray(row_validator(R), dtype=bool))
    ok = lambda R: changes(R) & valid(R)
    flips = changes(C)
    audit["rejected_same_class"] = int((~flips).sum())
    C, idx = C[flips], idx[flips]
    good = valid(C) if len(C) else np.zeros(0, dtype=bool)
    audit["rejected_by_constraints"] = int((~good).sum())
    C, idx = C[good], idx[good]
    if not len(C):
        return [], audit
    # 1) desfazer as alterações desnecessárias, da menor para a maior
    size = np.column_stack([np.linalg.norm((C[:, b] - x[b]) / scale[b], axis=1) for b in units])
    order = np.argsort(size, axis=1, kind="stable")
    for step in range(len(units)):
        T = C.copy()
        for r in range(len(C)):
            b = units[order[r, step]]
            T[r, b] = x[b]
        moved = np.flatnonzero((T != C).any(axis=1))
        if len(moved):
            keep = moved[ok(T[moved])]
            C[keep] = T[keep]
    # 2) fronteira, só nas variáveis contínuas (um bloco com uma parte discreta alterada não se interpola)
    discrete = _discrete_columns(X)
    move = np.tile(~discrete, (len(C), 1))
    for b in units:
        if len(b) > 1:
            stuck = (C[:, b] != x[b])[:, discrete[b]].any(axis=1)
            move[np.ix_(stuck, b)] = False
    low, high = np.zeros(len(C)), np.ones(len(C))
    at = lambda t: np.where(move, x + t[:, None] * (C - x), C)
    for _ in range(config.binary_search_steps):
        mid = (low + high) / 2.0
        hit = ok(at(mid))
        high, low = np.where(hit, mid, high), np.where(hit, low, mid)
    R = at(high)
    R[high == 1.0] = C[high == 1.0]
    whole = np.all(np.abs(X - np.round(X)) < 1e-9, axis=0) & (np.abs(x - np.round(x)) < 1e-9)
    if whole.any():
        T = R.copy()
        T[:, whole] = np.where(C > x, np.ceil(R - 1e-9), np.floor(R + 1e-9))[:, whole]
        R = np.where(ok(T)[:, None], T, C)
    reference = X / scale
    out = []
    for r in range(len(R)):
        dist = float(np.linalg.norm((R[r] - x) / scale))
        near = float(np.min(np.linalg.norm(reference - R[r] / scale, axis=1)))
        out.append({"x": R[r], "changed": [b for b in units if np.any(R[r][b] != x[b])], "distance": dist, "manifold_distance": near,
                    "plausibility": float(np.exp(-near) * np.exp(-0.15 * dist)), "neighbor_row": int(idx[r])})
    out.sort(key=lambda c: (len(c["changed"]), c["distance"]))
    seen, diverse = set(), []                                 # um por combinação de atributos alterados e classe obtida: o mais próximo
    for c, label in zip(out, np.asarray(model.predict(np.vstack([c["x"] for c in out]))).tolist()):
        key = (tuple(map(tuple, c["changed"])), label)
        if key not in seen:
            seen.add(key)
            diverse.append(c)
    out = diverse
    audit["generated"] = min(len(out), int(max_results))
    return out[: int(max_results)], audit


__all__ = ["PlausibleCFConfig", "generate_plausible_boundary_counterfactuals", "generate_instance_boundary_counterfactuals"]
