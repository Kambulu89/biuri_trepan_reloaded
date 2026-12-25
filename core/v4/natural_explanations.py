"""7c (v4.3): explicações naturais Se–Então–Exceção de uma árvore TREPAN (cortes axiais, m-of-n, oblíquos e folhas lineares).

As regras são EQUIVALENTES à árvore: cada linha cumpre as condições de exatamente uma regra e ``rules_predict`` devolve a previsão da árvore.
Uma exceção é o lado de um teste que termina logo numa folha com outra conclusão. Só leitura: nada é ajustado nem arredondado na decisão
(só os números mostrados são arredondados). Nenhum texto afirma causalidade.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

Clause = Tuple[Any, bool]                    # (teste, resultado exigido)


def _name(names, j: int) -> str:
    return str(names[j]) if j < len(names) else f"x{j}"


def _num(v: float) -> str:
    return f"{float(v):.4g}"


def linear_form(literal) -> Tuple[List[Tuple[int, float]], float]:
    """Literal oblíquo nas unidades originais: ``Σ a_j·x_j`` comparado com o limiar devolvido."""
    pairs = list(zip(literal.features, literal.weights, literal.centers, literal.scales))
    return [(int(j), w / s) for j, w, _, s in pairs], float(literal.threshold + sum(w * c / s for _, w, c, s in pairs))


def _expression(coefs, names) -> str:
    out = ""
    for i, (j, a) in enumerate(coefs):
        out += ("-" if a < 0 else "") if i == 0 else (" - " if a < 0 else " + ")
        out += f"{_num(abs(a))}·{_name(names, j)}"
    return out


def literal_text(literal, names: Sequence[str] = ()) -> str:
    op = ">" if literal.greater else "≤"
    if hasattr(literal, "weights"):
        coefs, t = linear_form(literal)
        return f"{_expression(coefs, names)} {op} {_num(t)}"
    return f"{_name(names, int(literal.feature))} {op} {_num(literal.threshold)}"


def _is_simple(test) -> bool:
    return len(test.literals) == 1 and int(test.m) == 1


def clause_text(test, outcome: bool, names: Sequence[str] = ()) -> str:
    if _is_simple(test):
        return literal_text(test.literals[0] if outcome else test.literals[0].negate(), names)
    n, m = len(test.literals), int(test.m)
    body = "; ".join(literal_text(l, names) for l in test.literals)
    if outcome:
        head = "todas as condições" if m == n else f"pelo menos {m} de {n} condições"
    else:
        head = "nenhuma das condições" if m == 1 else f"menos de {m} de {n} condições"
    return f"{head} [{body}]"


def conditions_text(clauses: Sequence[Clause], names: Sequence[str] = ()) -> List[str]:
    """Textos das condições; os limites axiais da mesma variável juntam-se num só intervalo."""
    out: List[str] = []
    bounds, slot = {}, {}
    for test, outcome in clauses:
        lit = test.literals[0]
        if not _is_simple(test) or hasattr(lit, "weights"):
            out.append(clause_text(test, outcome, names))
            continue
        lit = lit if outcome else lit.negate()
        j = int(lit.feature)
        if j not in bounds:
            bounds[j], slot[j] = [None, None], len(out)
            out.append("")
        lo, hi = bounds[j]
        bounds[j] = [lit.threshold if lo is None else max(lo, lit.threshold), hi] if lit.greater else \
            [lo, lit.threshold if hi is None else min(hi, lit.threshold)]
    for j, (lo, hi) in bounds.items():
        nm = _name(names, j)
        out[slot[j]] = f"{_num(lo)} < {nm} ≤ {_num(hi)}" if lo is not None and hi is not None else (f"{nm} > {_num(lo)}" if hi is None else f"{nm} ≤ {_num(hi)}")
    return out


# ------------------------------------------------------------------------------------------------ conclusões
@dataclass
class Conclusion:
    """O que um nó terminal prevê: uma classe, ou a classe de maior probabilidade de uma equação linear."""

    node: Any
    value: Any = None                         # classe (folha constante)
    choice: Any = None                        # folha linear
    classes: Any = None                       # classes do invólucro das folhas lineares
    support: int = 0
    confidence: Optional[float] = None

    @property
    def is_linear(self) -> bool:
        return self.choice is not None

    def predict(self, X) -> np.ndarray:
        if not self.is_linear:
            return np.asarray([self.value] * len(X))
        return self.classes[self.choice.classes_idx[self.choice.linear.proba(np.asarray(X, dtype=float)).argmax(axis=1)]]

    def text(self, names, class_names) -> str:
        names = [str(n) for n in names]
        if not self.is_linear:
            return f"classe {class_label(self.value, class_names)}"
        from core.sparse_leaf_mdl import linear_leaf_equations
        eq = linear_leaf_equations(self.choice, names, [class_label(c, class_names) for c in self.classes])
        if len(eq["logits"]) == 1:                                # duas classes: a fronteira é uma só desigualdade
            coefs = [(names.index(f) if f in names else int(f[1:]), a) for f, a in eq["logits"][0]["coefficients"].items()]
            first, second, b = eq["classes"][0], eq["classes"][1], eq["logits"][0]["intercept"]
            if len(coefs) == 1 and coefs[0][1] != 0.0:
                (j, a), = coefs
                return f"classe {first} se {_name(names, j)} {'>' if a > 0 else '<'} {_num(-b / a)}, senão classe {second}"
            return f"classe {first} se {_expression(coefs, names)} > {_num(-b)}, senão classe {second}"
        return f"a classe de maior probabilidade entre {', '.join(eq['classes'])}, com " + "; ".join(lg["text"] for lg in eq["logits"])


def class_label(value, class_names: Sequence[str] = ()) -> str:
    try:
        i = int(value)
    except (TypeError, ValueError):
        return str(value)
    return str(class_names[i]) if 0 <= i < len(class_names) else str(value)


def _conclusion(tree, node) -> Optional[Conclusion]:
    """``None`` se o nó não for terminal na árvore efetivamente avaliada (com as folhas lineares e a poda delas)."""
    sup = int(len(node.real_y))
    leaf = tree.__dict__.get("sparse_leaf_")
    if leaf is not None:
        t = leaf.terminal_.get(node.node_id)
        if t is None:
            return None
        if t["kind"] == "linear":
            return Conclusion(node, choice=t["choice"], classes=np.asarray(leaf.classes_), support=sup)
        if t["kind"] == "constant":
            ch = t["choice"]
            i = int(np.argmax(ch.const_q))
            return Conclusion(node, value=leaf.classes_[ch.classes_idx[i]], support=sup, confidence=float(ch.const_q[i]))
    elif not node.is_leaf:
        return None
    i = int(np.argmax(node.distribution))
    return Conclusion(node, value=tree.classes_[i], support=sup, confidence=float(node.distribution[i]))


# ------------------------------------------------------------------------------------------------ regras
@dataclass
class Rule:
    """SE todas as ``conditions`` ENTÃO ``conclusion``, EXCETO se (por ordem) se cumprir uma das ``exceptions``."""

    conditions: List[Clause]
    conclusion: Conclusion
    exceptions: List[Tuple[Clause, Conclusion]]

    def covers(self, X) -> np.ndarray:
        out = np.ones(len(X), dtype=bool)
        for test, outcome in self.conditions:
            out &= test.evaluate(X) == outcome
        return out

    def predict(self, X) -> np.ndarray:
        out = np.asarray(self.conclusion.predict(X)).copy()
        pending = np.ones(len(X), dtype=bool)
        for (test, outcome), concl in self.exceptions:
            hit = pending & (test.evaluate(X) == outcome)
            if hit.any():
                out[hit] = concl.predict(X[hit])
            pending &= ~hit
        return out

    @property
    def support(self) -> int:
        return self.conclusion.support + sum(c.support for _, c in self.exceptions)


def _same(a: Conclusion, b: Conclusion) -> bool:
    return not a.is_linear and not b.is_linear and a.value == b.value


def tree_rules(tree) -> List[Rule]:
    """Regras da árvore, por ordem de suporte decrescente (linhas reais de treino)."""
    rules: List[Rule] = []

    def chain(node):
        """Se cada nó interno abaixo tiver pelo menos um filho terminal: (conclusão por omissão, exceções). Senão, ``None``."""
        exceptions = []
        while True:
            c = _conclusion(tree, node)
            if c is not None:
                while exceptions and _same(exceptions[-1][1], c):        # a última exceção com a mesma classe é redundante
                    c.support += exceptions.pop()[1].support
                return c, exceptions
            t, f = _conclusion(tree, node.true_child), _conclusion(tree, node.false_child)
            if t is None and f is None:
                return None
            true_is_exception = t is not None and (f is None or t.support < f.support)
            exceptions.append(((node.test, true_is_exception), t if true_is_exception else f))
            node = node.false_child if true_is_exception else node.true_child

    def walk(node, path):
        found = chain(node)
        if found is not None:
            rules.append(Rule(list(path), found[0], found[1]))
            return
        walk(node.true_child, path + [(node.test, True)])
        walk(node.false_child, path + [(node.test, False)])

    walk(tree.root_, [])
    return sorted(rules, key=lambda r: -r.support)


def rules_predict(rules: Sequence[Rule], X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    out, seen = np.empty(len(X), dtype=object), np.zeros(len(X), dtype=int)
    for r in rules:
        m = r.covers(X)
        seen += m
        if m.any():
            out[m] = r.predict(X[m])
    if (seen != 1).any():
        raise RuntimeError("regras inconsistentes: cada linha deve cumprir exatamente uma regra.")
    return np.asarray(out.tolist())


def _confidence(c: Conclusion) -> str:
    return "" if c.confidence is None else f", confiança {100 * c.confidence:.0f}%"


def rule_text(rule: Rule, index: int, names: Sequence[str] = (), class_names: Sequence[str] = ()) -> str:
    cond = conditions_text(rule.conditions, names)
    lines = [f"Regra {index} ({rule.support} casos de treino)", f"  SE {' E '.join(cond) if cond else 'qualquer caso'}",
             f"  ENTÃO {rule.conclusion.text(names, class_names)} ({rule.conclusion.support} casos{_confidence(rule.conclusion)})"]
    for i, ((test, outcome), c) in enumerate(rule.exceptions):
        lines.append(f"  {'EXCETO SE' if i == 0 else 'OU, SENÃO, SE'} {clause_text(test, outcome, names)}: {c.text(names, class_names)} "
                     f"({c.support} casos{_confidence(c)})")
    return "\n".join(lines)


def rules_text(tree, names: Sequence[str] = (), class_names: Sequence[str] = ()) -> str:
    return "\n\n".join(rule_text(r, i, names, class_names) for i, r in enumerate(tree_rules(tree), start=1))


# ------------------------------------------------------------------------------------------------ uma instância
def _observed(test, x, names) -> str:
    if _is_simple(test):
        lit = test.literals[0]
        if hasattr(lit, "weights"):
            coefs, _ = linear_form(lit)
            return f"valor da soma: {_num(sum(a * x[j] for j, a in coefs))}"
        return f"{_name(names, int(lit.feature))} = {_num(x[int(lit.feature)])}"
    k = sum(bool(l.evaluate(x.reshape(1, -1))[0]) for l in test.literals)
    text = f"cumprem-se {k} de {len(test.literals)}, mínimo {int(test.m)}"
    slack = k - int(test.m)
    return text + (f"; ainda se cumpria com menos {slack}" if slack > 0 else "")


def explain_instance(tree, x, names: Sequence[str] = (), class_names: Sequence[str] = ()) -> str:
    """Porque a árvore prevê a classe de ``x``: caminho com os valores observados e o que aconteceria no lado contrário de cada teste."""
    x = np.asarray(x, dtype=float).ravel()
    row = x.reshape(1, -1)

    def descend(node, path=None):
        while (c := _conclusion(tree, node)) is None:
            outcome = bool(node.test.evaluate(row)[0])
            if path is not None:
                path.append((node, outcome))
            node = node.true_child if outcome else node.false_child
        return c

    path: list = []
    concl = descend(tree.root_, path)
    pred = concl.predict(row)[0]
    lines = [f"A árvore prevê a classe {class_label(pred, class_names)}" + (" porque:" if path else ", em qualquer caso.")]
    lines += [f"  • {clause_text(n.test, o, names)}  ({_observed(n.test, x, names)})" for n, o in path]
    if concl.is_linear:
        p = concl.choice.linear.proba(row)[0]
        labels = [class_label(concl.classes[i], class_names) for i in concl.choice.classes_idx]
        lines += [f"Nesta folha decide uma equação: {concl.text(names, class_names)}.",
                  "  Probabilidades: " + ", ".join(f"{l} {100 * v:.0f}%" for l, v in sorted(zip(labels, p), key=lambda t: -t[1]))]
    else:
        lines.append(f"Folha com {concl.support} casos de treino{_confidence(concl)}.")
    other = []
    for n, o in reversed(path):
        alt = descend(n.false_child if o else n.true_child).predict(row)[0]
        if alt != pred:
            other.append(f"  • se fosse «{clause_text(n.test, not o, names)}», a árvore seguiria para a classe {class_label(alt, class_names)}")
    lines += ["Exceções (lado contrário de cada teste, com os outros valores iguais):"] + other if other else \
        ["Exceções: nenhum teste do caminho, trocado sozinho, leva a outra classe."]
    return "\n".join(lines)


__all__ = ["Rule", "Conclusion", "tree_rules", "rules_predict", "rules_text", "rule_text", "explain_instance", "literal_text", "clause_text",
           "conditions_text", "class_label", "linear_form"]
