"""Regras e explicações de instâncias do núcleo, mostradas no idioma da interface.

O núcleo escreve-as em português. Aqui pede-se o texto com marcas no lugar dos nomes das variáveis e das classes, traduzem-se as expressões
conhecidas e só depois se põem os nomes: um nome de coluna ou de classe nunca é traduzido.
"""
from __future__ import annotations

import re
from typing import Any, Callable, List, Sequence

from gui.i18n import T, made

# Expressões do núcleo (core/v4/natural_explanations.py); ``{0}``, ``{1}`` são números.
PHRASES = (
    "Regra {0} ({1} casos de treino)", "EXCETO SE", "OU, SENÃO, SE", "qualquer caso", "SE", "ENTÃO", "E", "casos", "confiança", "todas as condições",
    "pelo menos {0} de {1} condições", "nenhuma das condições", "menos de {0} de {1} condições", "senão classe", "a classe de maior probabilidade entre", "com",
    "se", "classe", "A árvore prevê a classe", "porque:", "em qualquer caso.", "valor da soma:", "cumprem-se {0} de {1}, mínimo {2}", "ainda se cumpria com menos {0}",
    "Nesta folha decide uma equação:", "Probabilidades:", "Folha com {0} casos de treino", "se fosse", "a árvore seguiria para a classe",
    "Exceções (lado contrário de cada teste, com os outros valores iguais):", "Exceções: nenhum teste do caminho, trocado sozinho, leva a outra classe.",
)


def _regex(phrase: str) -> str:
    body = re.sub(r"\\\{\d\\\}", r"(\\d+)", re.escape(phrase))
    return (r"(?<!\w)" if phrase[0].isalnum() else "") + body + (r"(?!\w)" if phrase[-1].isalnum() else "")


_BY_LENGTH = sorted(PHRASES, key=len, reverse=True)
_KNOWN = [(re.compile(_regex(p)), p) for p in _BY_LENGTH]
_ANY = re.compile("|".join(f"(?:{r.pattern})" for r, _ in _KNOWN))


def _one(match: "re.Match") -> str:
    for regex, phrase in _KNOWN:
        m = regex.fullmatch(match.string, match.start(), match.end())
        if m:
            return T(phrase, *m.groups())
    return match.group()


def _shown(write: Callable[[List[str], List[str]], str], names: Sequence[Any], classes: Sequence[Any]) -> str:
    marks = [f"\x01{i}\x02" for i in range(len(names))], [f"\x03{i}\x02" for i in range(len(classes))]
    text = _ANY.sub(_one, write(*marks))
    text = re.sub("\x01(\\d+)\x02", lambda m: str(names[int(m.group(1))]), text)
    text = re.sub("\x03(\\d+)\x02", lambda m: str(classes[int(m.group(1))]), text)
    return made(text, text, lambda: _shown(write, names, classes))


def rules_shown(tree, names: Sequence[Any] = (), class_names: Sequence[Any] = ()) -> str:
    from core.v4.natural_explanations import rules_text
    return _shown(lambda n, c: rules_text(tree, n, c), names, class_names)


def instance_shown(tree, x, names: Sequence[Any] = (), class_names: Sequence[Any] = ()) -> str:
    from core.v4.natural_explanations import explain_instance
    return _shown(lambda n, c: explain_instance(tree, x, n, c), names, class_names)


__all__ = ["PHRASES", "instance_shown", "rules_shown"]
