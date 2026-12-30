"""Descrição neutra (só tipos do JSON) de uma árvore treinada: TREPAN, Trepan-Reloaded (cortes oblíquos e folhas lineares) ou C4.5.

Nós em lista, ligados pela posição; ``id`` é o número do nó na árvore treinada. Tipos de nó:
  * ``test``   — m-de-n literais; vai para ``true`` se pelo menos ``m`` se verificarem. Literal axial: ``feature op threshold``; oblíquo:
                 ``Σ weights·(x − centers)/scales op threshold``;
  * ``c45``    — um atributo, numérico (``left`` se ≤ limiar) ou nominal (um ramo por valor); em falta ou nunca visto: mistura dos ramos;
  * ``leaf``   — distribuição de classes; prevê-se a primeira de maior valor;
  * ``linear`` — regressão logística com classe de referência (a última de ``classes``, logit 0).
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from core.v4.natural_explanations import class_label


def _plain(v: Any) -> Any:
    return v.item() if hasattr(v, "item") else v


def _floats(values) -> List[float]:
    return [float(v) for v in values]


def _literal(lit) -> Dict[str, Any]:
    op = ">" if lit.greater else "<="
    if hasattr(lit, "features"):
        return {"features": [int(j) for j in lit.features], "weights": _floats(lit.weights), "centers": _floats(lit.centers),
                "scales": _floats(lit.scales), "op": op, "threshold": float(lit.threshold)}
    return {"feature": int(lit.feature), "op": op, "threshold": float(lit.threshold)}


def _trepan_nodes(tree) -> Dict[str, Any]:
    leaf = tree.__dict__.get("sparse_leaf_")
    values = [_plain(c) for c in np.asarray(tree.classes_)]
    if leaf is not None:                                       # o Oracle pode conhecer classes que a árvore não viu
        values += [c for c in (_plain(v) for v in np.asarray(leaf.classes_)) if c not in values]
    nodes: List[Dict[str, Any]] = []

    def add(node) -> int:
        at = len(nodes)
        rec: Dict[str, Any] = {"id": int(node.node_id)}
        nodes.append(rec)
        terminal = leaf.terminal_.get(node.node_id) if leaf is not None else ({"kind": "base"} if node.is_leaf else None)
        if terminal is None:
            rec.update(type="test", m=int(node.test.m), literals=[_literal(l) for l in node.test.literals])
            rec["true"] = add(node.true_child)
            rec["false"] = add(node.false_child)
            return at
        rec["training_rows"] = int(len(node.real_y))
        if terminal["kind"] == "base":
            rec.update(type="leaf", distribution=_floats(node.distribution) + [0.0] * (len(values) - len(node.distribution)))
            return at
        choice = terminal["choice"]
        known = [values.index(_plain(leaf.classes_[i])) for i in choice.classes_idx]
        if terminal["kind"] == "linear":
            lin = choice.linear
            rec.update(type="linear", classes=known, features=[int(j) for j in lin.feats], centers=_floats(lin.mu), scales=_floats(lin.sd),
                       weights=[_floats(row) for row in lin.W])
        else:
            dist = [0.0] * len(values)
            for i, q in zip(known, choice.const_q):
                dist[i] = float(q)
            # em caso de empate a árvore escolhe pela ordem das classes da folha: fica escrita a escolhida
            rec.update(type="leaf", distribution=dist, winner=known[int(np.argmax(choice.const_q))])
        return at

    add(tree.root_)
    return {"nodes": nodes, "values": values}


def _c45_nodes(tree) -> Dict[str, Any]:
    nodes: List[Dict[str, Any]] = []
    k = int(tree.n_classes_)

    def add(node) -> int:
        at = len(nodes)
        counts = node.class_counts.astype(float)
        rec: Dict[str, Any] = {"id": int(node.node_id), "distribution": _floats((counts + 1.0) / (counts.sum() + k))}
        nodes.append(rec)
        if node.is_leaf:
            rec["type"] = "leaf"
            return at
        rec.update(type="c45", feature=int(node.feature), kind="numeric" if node.kind == "numeric" else "nominal",
                   threshold=None if node.threshold is None else float(node.threshold))
        rec["branches"] = [{"key": key if isinstance(key, str) else float(key), "prior": float(node.branch_priors.get(key, 0.0)), "node": add(child)}
                           for key, child in node.children.items()]
        return at

    add(tree.root_)
    maps = {str(int(j)): {str(a): float(b) for a, b in m.items()} for j, m in (getattr(tree, "category_maps_", None) or {}).items() if m}
    return {"nodes": nodes, "values": [_plain(c) for c in np.asarray(tree.classes_)], "category_codes": maps}


def model_spec(tree, feature_names: Sequence[str], class_names: Sequence[str] = ()) -> Dict[str, Any]:
    """Descrição completa da árvore tal como é avaliada (com folhas lineares e poda, se existirem)."""
    if not hasattr(tree, "root_"):
        raise ValueError("Este modelo não é uma árvore treinada que se possa exportar.")
    c45 = hasattr(tree.root_, "class_counts")
    if not c45 and not hasattr(tree.root_, "constraints"):
        raise ValueError(f"Tipo de árvore sem exportação: {type(tree).__name__}.")
    body = _c45_nodes(tree) if c45 else _trepan_nodes(tree)
    values = body.pop("values")
    names = [str(n) for n in feature_names]
    used = [j for n in body["nodes"] for j in _node_features(n)]
    if used and max(used) >= len(names):
        raise ValueError("Os nomes das colunas não correspondem ao modelo.")
    return {"algorithm": "C4.5" if c45 else "TREPAN", "features": names, "used_features": sorted(set(used)), "classes": values,
            "class_names": [class_label(v, list(class_names)) for v in values], **body}


def _node_features(node) -> List[int]:
    if node["type"] == "test":
        return [j for l in node["literals"] for j in (l["features"] if "features" in l else [l["feature"]])]
    if node["type"] == "c45":
        return [node["feature"]]
    return list(node["features"]) if node["type"] == "linear" else []


__all__ = ["model_spec"]
