"""Consulta SQL (``CASE WHEN``) com as mesmas decisões da árvore, incluindo cortes oblíquos, m-de-n e folhas lineares.

Uma folha linear escolhe a classe de maior logit, e cada logit é uma soma de colunas: basta comparar somas, sem exponenciais.
"""
from __future__ import annotations

from typing import Any, Dict, List

from core.exporters.text import one_line


def _num(v: float) -> str:
    """Literal de vírgula flutuante com todos os algarismos (sem expoente, muitas bases de dados leem um decimal exato)."""
    s = repr(float(v))
    return s if "e" in s else s + "e0"


def _ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _text(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _scaled(col: str, center: float, scale: float) -> str:
    return f"(({col} - ({_num(center)})) / {_num(scale)})"


def _literal(cols: List[str], lit, negate: bool = False) -> str:
    if "features" in lit:
        left = " + ".join(f"({_num(w)}) * {_scaled(cols[j], c, s)}"
                          for j, w, c, s in zip(lit["features"], lit["weights"], lit["centers"], lit["scales"]))
    else:
        left = cols[lit["feature"]]
    op = lit["op"] if not negate else {">": "<=", "<=": ">"}[lit["op"]]
    return f"{left} {op} {_num(lit['threshold'])}"


def _test(cols, node, outcome: bool) -> str:
    lits = node["literals"]
    if len(lits) == 1 and node["m"] == 1:
        return _literal(cols, lits[0], negate=not outcome)
    votes = " + ".join(f"(CASE WHEN {_literal(cols, l)} THEN 1 ELSE 0 END)" for l in lits)
    return f"({votes}) {'>=' if outcome else '<'} {node['m']}"


def _linear(cols, node, names) -> List[tuple]:
    """[(condição, classe)] pela ordem das classes da folha; empates ficam na primeira, como na árvore."""
    W, terms = node["weights"], [_scaled(cols[j], c, s) for j, c, s in zip(node["features"], node["centers"], node["scales"])]
    logits = [" + ".join([f"({_num(W[0][c])})"] + [f"{t} * ({_num(W[1 + k][c])})" for k, t in enumerate(terms)])
              for c in range(len(node["classes"]) - 1)] + [_num(0.0)]
    out = []
    for i, c in enumerate(node["classes"]):
        out.append(([f"({logits[i]}) >= ({other})" for other in logits[i + 1:]], names[c]))
    return out


def sql_source(document: Dict[str, Any], table: str = "dados") -> str:
    spec = document["model"]
    if spec.get("category_codes"):
        raise ValueError("Este C4.5 foi treinado com texto por codificar: a exportação para SQL não está disponível.")
    cols, names = [_ident(n) for n in spec["features"]], spec["class_names"]
    whens: List[str] = []

    def emit(conditions: List[str], label: str) -> None:
        whens.append(f"    WHEN {' AND '.join(conditions) if conditions else '1 = 1'} THEN {_text(label)}")

    def walk(at: int, path: List[str]) -> None:
        node = spec["nodes"][at]
        if node["type"] == "test":
            walk(node["true"], path + [_test(cols, node, True)])
            walk(node["false"], path + [_test(cols, node, False)])
        elif node["type"] == "c45":
            col = cols[node["feature"]]
            for b in node["branches"]:
                if node["kind"] == "numeric":
                    walk(b["node"], path + [f"{col} {'<=' if b['key'] == 'left' else '>'} {_num(node['threshold'])}"])
                else:
                    walk(b["node"], path + [f"{col} = {_num(b['key'])}"])
        elif node["type"] == "linear":
            for extra, label in _linear(cols, node, names):
                emit(path + extra, label)
        else:
            p = node["distribution"]
            emit(path, names[node.get("winner", p.index(max(p)))])

    walk(0, [])
    used = [cols[j] for j in spec["used_features"]]
    guard = [f"    WHEN {' OR '.join(f'{c} IS NULL' for c in used)} THEN NULL"] if used else []
    notes = [f"Modelo exportado pelo BIURI: {document['name']}", f"sha256 do modelo: {document['hashes']['model_sha256']}",
             "Troque o nome da tabela no FROM. As colunas têm de ser numéricas de dupla precisão (DOUBLE PRECISION, FLOAT, REAL no SQLite).",
             "Se alguma coluna usada for NULL, a previsão é NULL.",
             "Em MySQL, ative primeiro: SET sql_mode = 'ANSI_QUOTES';"]
    if any(n["type"] == "linear" for n in spec["nodes"]):
        notes.append("As folhas lineares (regressão logística) estão escritas como comparação de somas: dão a classe, não a probabilidade.")
    if any(n["type"] == "c45" and n["kind"] == "nominal" for n in spec["nodes"]):
        notes.append("Um valor nominal que não existia no treino dá NULL.")
    if document.get("dictionary"):
        notes.append("Os dados originais foram codificados: a tabela tem de ter as colunas codificadas (ver \"dictionary\" no JSON exportado).")
    return "\n".join([f"-- {one_line(n)}" for n in notes] + ["SELECT", "  t.*,", "  CASE"] + guard + whens
                     + ["    ELSE NULL", "  END AS previsao", f"FROM {_ident(table)} AS t;", ""])


__all__ = ["sql_source"]
