"""Texto de um nó para os comentários dos ficheiros exportados."""
from __future__ import annotations

from typing import Any, Dict


def one_line(text: Any) -> str:
    """Um comentário nunca pode passar para a linha seguinte: os nomes vêm dos dados do utilizador."""
    return "".join(c if c.isprintable() else " " for c in str(text))


def _literal(spec, lit) -> str:
    names = spec["features"]
    if "features" in lit:
        left = " + ".join(f"{w:g}*({names[j]} - {c:.6g})/{s:.6g}" for j, w, c, s in zip(lit["features"], lit["weights"], lit["centers"], lit["scales"]))
    else:
        left = names[lit["feature"]]
    return f"{left} {lit['op']} {lit['threshold']:.6g}"


def node_text(spec: Dict[str, Any], node: Dict[str, Any]) -> str:
    names, classes = spec["features"], spec["class_names"]
    if node["type"] == "test":
        lits = [_literal(spec, l) for l in node["literals"]]
        cond = lits[0] if len(lits) == 1 and node["m"] == 1 else f"pelo menos {node['m']} de [{'; '.join(lits)}]"
        return f"se {cond} vai para {node['true']}, senão para {node['false']}"
    if node["type"] == "c45":
        to = ", ".join(f"{b['key'] if isinstance(b['key'], str) else format(b['key'], 'g')} -> {b['node']}" for b in node["branches"])
        limit = f" (limiar {node['threshold']:.6g}; left se <=)" if node["kind"] == "numeric" else ""
        return f"por {names[node['feature']]}{limit}: {to}"
    if node["type"] == "linear":
        return f"folha linear em {', '.join(names[j] for j in node['features'])}; classes {', '.join(classes[c] for c in node['classes'])}"
    p = node["distribution"]
    return f"folha: {classes[node.get('winner', p.index(max(p)))]}"


__all__ = ["one_line", "node_text"]
