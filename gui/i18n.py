"""Idiomas da interface: português (texto de origem), espanhol, francês e inglês.

O texto escrito no código é o português e serve de chave: ``T("Folhas: {0}", n)`` devolve-o no idioma ativo, com ``n`` no lugar certo. As traduções
estão em ``gui/locale/<idioma>.json``; o que lá faltar aparece em português. ``translate_text`` faz o mesmo a mensagens já prontas que vêm do núcleo
(``gui/locale/core_<idioma>.json``), que não conhece idiomas. Nomes de modelos, de métricas e de colunas não se traduzem.
"""
from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict
from pathlib import Path
from string import Formatter
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

DEFAULT_LANGUAGE = "pt"
LANGUAGES = (("pt", "Português"), ("es", "Español"), ("fr", "Français"), ("en", "English"))
SUPPORTED_LANGUAGES = tuple(code for code, _ in LANGUAGES)
_FOLDER = Path(__file__).resolve().parent / "locale"
_REMEMBER = 6000                                                     # textos de que se guarda a origem, para mudar de idioma sem reiniciar
_MIN_PIECE = 10                                                      # um pedaço mais curto do que isto pode ser um dado do utilizador

_language = DEFAULT_LANGUAGE
_catalogs: Dict[str, Dict[str, str]] = {}
_patterns: Dict[str, List[Tuple[re.Pattern, str]]] = {}
_shown: "OrderedDict[str, Text]" = OrderedDict()
_lock = threading.Lock()


class Text(str):
    """Texto já traduzido que sabe de onde veio."""
    source: str
    args: tuple
    kwargs: dict
    make: Optional[Callable[[], str]] = None                         # como se volta a escrever, se não for só um modelo com argumentos

    def __reduce__(self):                                            # guardado num ficheiro ou copiado, é texto simples
        return str, (str(self),)

    def again(self) -> "Text":
        if self.make is not None:
            return self.make()
        return T(self.source, *[again(a) for a in self.args], **{k: again(v) for k, v in self.kwargs.items()})


def again(value: Any) -> Any:
    if isinstance(value, Text):
        return value.again()
    if type(value) is not str or len(value) < _MIN_PIECE:
        return value
    return _known_again(value) or value


def _known_again(text: str) -> Optional[str]:
    """``text`` no idioma ativo se já tiver sido mostrado inteiro; os espaços à volta podem ser outros (o Qt e as mensagens cortam-nos)."""
    known = _shown.get(text.strip())
    if known is None:
        return None
    return known.again() if str(known) == text else text.replace(text.strip(), known.again().strip(), 1)


def made(text: str, source: str, make: Callable[[], str]) -> Text:
    out = Text(text)
    out.source, out.args, out.kwargs, out.make = source, (), {}, make
    _remember(out)
    return out


def composed(make: Callable[[], str]) -> Text:
    """Texto montado com vários ``T`` curtos (uma linha de cabeçalho alinhada, por exemplo), que também muda com o idioma."""
    return made(make(), "", lambda: composed(make))


class Texts(dict):
    """Tabela de textos definida no arranque do módulo: cada leitura devolve o valor no idioma ativo."""

    def __getitem__(self, key):
        return T(super().__getitem__(key))

    def get(self, key, default=None):
        return self[key] if key in self else default

    def values(self):
        return [self[k] for k in self]

    def items(self):
        return [(k, self[k]) for k in self]


def _load(name: str) -> Dict[str, str]:
    path = _FOLDER / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def catalog(lang: str) -> Dict[str, str]:
    if lang not in _catalogs:
        _catalogs[lang] = _load(lang)                                # em português só há textos do núcleo que não estavam em português
    return _catalogs[lang]


def fields(template: str) -> List[str]:
    """Campos ``{...}`` de um texto, com o formato."""
    return [f"{name}!{conv or ''}:{spec}" for _t, name, spec, conv in Formatter().parse(template) if name is not None]


def set_language(lang: str) -> None:
    global _language
    _language = lang if lang in SUPPORTED_LANGUAGES else DEFAULT_LANGUAGE


def get_language() -> str:
    return _language


def T(source: str, /, *args: Any, **kwargs: Any) -> str:
    """``source`` no idioma ativo, preenchido com os argumentos. Nunca lança uma exceção por causa da tradução."""
    text = catalog(_language).get(source, source)
    if args or kwargs:
        try:
            text = text.format(*args, **kwargs)
        except (KeyError, IndexError, ValueError, TypeError):
            try:
                text = source.format(*args, **kwargs)
            except (KeyError, IndexError, ValueError, TypeError):
                text = source
    out = Text(text)
    out.source, out.args, out.kwargs = str(source), args, kwargs
    _remember(out)
    return out


def _remember(text: Text) -> None:
    if text.strip():
        with _lock:
            _shown[text.strip()] = text
            _shown.move_to_end(text.strip())
            while len(_shown) > _REMEMBER:
                _shown.popitem(last=False)


# ------------------------------------------------------------------ mensagens prontas do núcleo
def _core_patterns(lang: str) -> List[Tuple[re.Pattern, str]]:
    if lang not in _patterns:
        out = []
        for source, target in _load(f"core_{lang}").items():
            regex, names, fixed = "", [], 0
            for literal, name, _spec, _conv in Formatter().parse(source):
                fixed += len(literal)
                regex += re.escape(literal)
                if name is not None:
                    regex += f"(?P=g{name})" if name in names else f"(?P<g{name}>.*?)"
                    names.append(name)
            out.append((fixed, re.compile(regex, re.S), re.sub(r"\{(\d+)[^}]*\}", r"{\1}", target)))
        out.sort(key=lambda p: -p[0])                                # o mais específico (com mais texto fixo) primeiro
        _patterns[lang] = [p[1:] for p in out]
    return _patterns[lang]


def _translate_piece(text: str) -> Optional[str]:
    body = text.strip()
    if not body:
        return text
    known = catalog(_language).get(body)
    if known is None:
        lines = "\n" in body                                        # um modelo de uma só linha não pode apanhar um texto de várias
        for pattern, target in _core_patterns(_language):
            m = pattern.fullmatch(body) if not lines or "\n" in target else None
            if m:
                values = [m.group(f"g{i}") for i in range(len(m.groupdict()))]
                known = target.format(*[_translate_piece(v) or v if len(v) >= _MIN_PIECE else v for v in values])
                break
    return None if known is None else text.replace(body, known, 1)


def translate_text(text: Any) -> str:
    """Mensagem do núcleo (em português) no idioma ativo: inteira se for conhecida, senão linha a linha."""
    if isinstance(text, Text):
        return text.again()
    text = str(text)
    known = _shown.get(text.strip())
    if known is not None and not (known.make is not None and known.source.strip() == text.strip()):   # já traduzido (passou por um sinal, que só leva texto simples)
        return _known_again(text)
    return _from_core(text)


def _from_core(text: str) -> Text:
    whole = _translate_piece(text)
    if whole is None:                                                # linha a linha; o que o núcleo não escreveu pode ter sido montado na interface com pedaços já traduzidos
        whole = "\n".join(_translate_pieces(line, (text,)) if (new := _translate_piece(line)) is None else new for line in text.split("\n"))
    return made(whole, text, lambda: _from_core(text))


def is_cancelled(message: str) -> bool:
    """A mensagem diz que o utilizador cancelou, em qualquer dos idiomas."""
    return any(word in str(message).lower() for word in ("cancelad", "annulé", "cancelled"))


_RULE = re.compile(r"^SE |, ENTÃO classe | E |(?<![^\s(])NÃO |^VERDADEIRO")


def rule_text(rule: Any) -> str:
    """Regra «SE … E …, ENTÃO classe …» com as palavras de ligação no idioma ativo."""
    text = str(rule)
    return made(_RULE.sub(lambda m: T(m.group()), text), text, lambda: rule_text(text))


# ------------------------------------------------------------------ mudar o que já está no ecrã
_SYMBOLS = re.compile(r"^[^\w\s\x00]+\s+")


def retranslate(text: str, protected: Iterable[str] = ()) -> str:
    """O texto que está no ecrã, no idioma agora ativo. O que não tiver sido produzido por ``T`` fica como está."""
    if not text or text in protected:
        return text
    whole = _known_again(text)
    return _translate_pieces(text, protected) if whole is None else whole


def _translate_pieces(text: str, leave: Iterable[str] = ()) -> str:
    """Troca, dentro de um texto maior, as frases produzidas por ``T`` ou ``translate_text``; ``leave`` são textos a não tocar."""
    leave = {t.strip() for t in leave}
    with _lock:
        shown = {k: v for k, v in _shown.items() if k not in leave}

    def body(line: str) -> str:                                      # sem espaços à volta nem símbolo antes («🔍 Auditoria»)
        plain = line.strip()
        return plain if plain in shown else _SYMBOLS.sub("", plain)

    if body(text) in shown:
        return text.replace(body(text), shown[body(text)].again().strip(), 1)
    marks: List[str] = []                                            # o que já foi trocado não volta a ser procurado
    for piece in sorted((s for s in shown if len(s) >= _MIN_PIECE and s in text), key=len, reverse=True):
        if piece in text:
            text = text.replace(piece, f"\x00{len(marks)}\x00")
            marks.append(shown[piece].again().strip())
    lines = [line.replace(body(line), shown[body(line)].again().strip(), 1) if body(line) in shown else line for line in text.split("\n")]
    return re.sub("\x00(\\d+)\x00", lambda m: marks[int(m.group(1))], "\n".join(lines))


__all__ = ["DEFAULT_LANGUAGE", "LANGUAGES", "SUPPORTED_LANGUAGES", "T", "Text", "Texts", "again", "catalog", "composed", "fields", "get_language", "is_cancelled", "retranslate", "rule_text", "set_language",
           "translate_text"]
