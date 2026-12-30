"""Ficheiro Python autónomo (só biblioteca padrão) com o modelo e as funções de previsão."""
from __future__ import annotations

import json
from typing import Any, Dict, List

from core.exporters.text import one_line, node_text

# Texto e não um módulo: tem de existir também na aplicação empacotada, onde o código-fonte não está disponível.
RUNTIME = '''
import csv
import math
import sys


def _values(model, row):
    """Valores pela ordem das colunas do modelo. ``row``: dicionário coluna -> valor, ou sequência já nessa ordem."""
    names = model["features"]
    if hasattr(row, "keys"):
        missing = [names[j] for j in model["used_features"] if names[j] not in row]
        if missing:
            raise KeyError("colunas em falta: " + ", ".join(missing))
        row = [row.get(n) for n in names]
    elif len(row) != len(names):
        raise ValueError("o modelo espera %d colunas e recebeu %d" % (len(names), len(row)))
    out = [math.nan] * len(names)
    codes = model.get("category_codes") or {}
    for j in model["used_features"]:
        v = row[j]
        if v is None or v == "":
            continue
        table = codes.get(str(j))
        out[j] = float(v) if table is None else table.get(str(v), math.nan)
    return out


def _literal(lit, x):
    if "features" in lit:
        v = 0.0
        for j, w, c, s in zip(lit["features"], lit["weights"], lit["centers"], lit["scales"]):
            v = v + w * ((x[j] - c) / s)
    else:
        v = x[lit["feature"]]
    return v > lit["threshold"] if lit["op"] == ">" else v <= lit["threshold"]


def _linear(node, x, size):
    z = [1.0] + [(x[j] - c) / s for j, c, s in zip(node["features"], node["centers"], node["scales"])]
    logits = [sum(a * row[c] for a, row in zip(z, node["weights"])) for c in range(len(node["classes"]) - 1)] + [0.0]
    top = max(logits)
    e = [math.exp(v - top) for v in logits]
    total, out = sum(e), [0.0] * size
    for c, v in zip(node["classes"], e):
        out[c] = v / total
    return out


def _run(model, x, at=0):
    """(nó final, probabilidades, índice da classe prevista)."""
    nodes, size = model["nodes"], len(model["classes"])
    while True:
        node = nodes[at]
        if node["type"] == "test":
            at = node["true"] if sum(_literal(l, x) for l in node["literals"]) >= node["m"] else node["false"]
        elif node["type"] == "c45":
            v, target = x[node["feature"]], None
            if math.isfinite(v):
                key = ("left" if v <= node["threshold"] else "right") if node["kind"] == "numeric" else v
                target = next((b["node"] for b in node["branches"] if b["key"] == key), None)
            if target is None:                      # valor em falta ou nunca visto: mistura dos ramos, como no C4.5
                used = [b for b in node["branches"] if b["prior"] > 0.0]
                total = sum(b["prior"] for b in used)
                p = node["distribution"]
                if total > 1e-12:
                    parts = [(b["prior"], _run(model, x, b["node"])[1]) for b in used]
                    p = [sum(w * q[c] for w, q in parts) / total for c in range(size)]
                return node, p, p.index(max(p))
            at = target
        elif node["type"] == "linear":
            p = _linear(node, x, size)
            return node, p, max(node["classes"], key=lambda c: p[c])
        else:
            p = node["distribution"]
            return node, p, node.get("winner", p.index(max(p)))


def predict_code(row):
    """Código da classe prevista (o valor usado no treino)."""
    return MODEL["classes"][_run(MODEL, _values(MODEL, row))[2]]


def predict(row):
    """Nome da classe prevista. ``row``: dicionário coluna -> valor, ou sequência pela ordem de MODEL["features"]."""
    return MODEL["class_names"][_run(MODEL, _values(MODEL, row))[2]]


def predict_proba(row):
    """Probabilidade de cada classe."""
    return dict(zip(MODEL["class_names"], _run(MODEL, _values(MODEL, row))[1]))


def predict_set(row):
    """Conjunto conformal de classes (só se o modelo foi treinado com essa opção)."""
    if CONFORMAL is None:
        raise ValueError("este modelo foi exportado sem conjuntos conformais")
    inner = CONFORMAL["model"]
    leaf, p, _ = _run(inner, _values(inner, row))
    limit = CONFORMAL["thresholds"][str(CONFORMAL["leaf_groups"].get(str(leaf["id"]), -1))]
    known, point, out = dict(zip(inner["classes"], p)), predict_code(row), []
    for value, name in zip(CONFORMAL["classes"], CONFORMAL["class_names"]):
        if value == point or limit is None or 1.0 - known.get(value, 0.0) <= limit + 1e-12:
            out.append(name)
    return out


def _token(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else repr(v)
    return str(v).strip()


def encode(record):
    """Converte um registo com as colunas ORIGINAIS nas colunas codificadas que o modelo usa."""
    if DICTIONARY is None:
        return dict(record)
    out = {}
    for f in DICTIONARY["features"]:
        name, kind, levels, t = f["name"], f["kind"], f["levels"], _token(record[f["name"]])
        missing = t is None or t in DICTIONARY["na_tokens"]
        if missing and not f["missing"]:
            raise ValueError("valor em falta na coluna " + name)
        if not missing and kind != "numeric" and t not in levels:
            raise ValueError("valor desconhecido na coluna %s: %s" % (name, t))
        fill = f["fill"] if f["fill"] is not None else (-1.0 if kind == "ordinal" else 0.0)
        if kind == "nominal":
            for level in levels:
                out[name + "__" + level] = 1.0 if not missing and t == level else 0.0
        elif missing:
            out[name] = float(fill)
        else:
            out[name] = float(t) if kind == "numeric" else float(levels.index(t))
        if f["missing"]:
            out[name + "__missing"] = 1.0 if missing else 0.0
    return out


def main(argv):
    if len(argv) != 2:
        print("Uso: python %s dados.csv   (escreve uma previsão por linha)" % argv[0])
        return 2
    with open(argv[1], newline="", encoding="utf-8-sig") as handle:
        for record in csv.DictReader(handle):
            raw = DICTIONARY is not None and all(f["name"] in record for f in DICTIONARY["features"])
            print(predict(encode(record) if raw else record))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


def _literal_model(spec: Dict[str, Any]) -> List[str]:
    lines = ["{"]
    lines += [f"    {k!r}: {v!r}," for k, v in spec.items() if k != "nodes"]
    lines.append("    'nodes': [")
    for i, node in enumerate(spec["nodes"]):
        lines += [f"        # {i}: {one_line(node_text(spec, node))}", f"        {node!r},"]
    return lines + ["    ],", "}"]


def python_source(document: Dict[str, Any]) -> str:
    """``document`` de ``build_document``. Os nomes vindos dos dados só entram como literais ou em comentários de uma linha."""
    info = {k: document[k] for k in ("format", "format_version", "name", "metadata", "metrics", "hashes")}
    head = ['"""Modelo exportado pelo BIURI. Só precisa do Python 3.8 ou superior.',
            "",
            "predict(linha) devolve o nome da classe; predict_proba(linha), as probabilidades.",
            "Com colunas originais de texto, use predict(encode(registo)).",
            "Na linha de comandos: python este_ficheiro.py dados.csv",
            '"""']
    conformal = document.get("conformal")
    lines = head + [f"INFO = {info!r}", "", "MODEL = " + "\n".join(_literal_model(document["model"])), "",
                    f"CONFORMAL = {conformal!r}", "", f"DICTIONARY = {document.get('dictionary')!r}", ""]
    source = "\n".join(lines) + RUNTIME
    compile(source, "<modelo exportado>", "exec")
    return source


def json_source(document: Dict[str, Any]) -> str:
    return json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


__all__ = ["RUNTIME", "python_source", "json_source"]
