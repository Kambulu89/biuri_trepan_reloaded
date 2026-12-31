"""O texto escrito no código da interface é o português (as traduções estão em ``gui/locale``). As exceções são os textos do gráfico pedidos assim («Comparación de Modelos», «Fidelidad»)."""
import io
import re
import tokenize
from pathlib import Path

GUI = Path(__file__).resolve().parents[1] / "gui"
ALLOWED = ('"Español"', '"condición"', "Comparación de Modelos", "Fidelidad (%)", "Fidelidad", "Fidelidad\\")
CATALOGUES = {"strings.py"}                                                     # catálogos por idioma e listas de variantes proibidas
SPANISH = re.compile(
    r"[ñ¿¡]|\b\w+(ción|ciones|miento|mientos)\b|\b(árbol|árboles|hoja|hojas|nodo|nodos|regla|reglas|datos|archivos?|ningún|ninguna|según|también|muy|usted|el|los|las|del|"
    r"y|sin|cuando|donde|desde|hasta|puede|pueden|debe|deben|son|están|esté|estén|fue|fueron|cargar|cargue|cargad[oa]s?|cargando|entren\w+|muestras?|clases|ontología|"
    r"fidelidad|disponibles?|disponible|usando|advertencia|cancelad[oa] por el|confianza|resumen|camino|prueba|rendimiento|esperaban|recibieron|constantes|varianza|cero|"
    r"etiquetas mal|cerradas|especiales|propiedades|utilizable|falló|éxito|directorio|carpeta|originales|jerárquicas|jerarquías|estructura|comillas|varianza|promedio|bajo|siguiente|mejor|raíz|solo|ayuda de|vista general|seleccione|ingrese|haga|bueno|desconocido|tiempo|informe|pestaña|error al|error en)\b", re.I)
SAME_IN_PORTUGUESE = re.compile(r"\b(disponível|disponíveis|constantes|clases? de equivalencia)\b", re.I)


def visible_strings(path):
    src = path.read_text(encoding="utf-8")
    kinds = (tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", -1))
    previous = None
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        doc = t.type == tokenize.STRING and previous in (None, tokenize.INDENT, tokenize.NEWLINE, tokenize.NL)      # docstrings não são interface
        if t.type in kinds and not doc:
            yield t.start[0], t.string
        if t.type != tokenize.COMMENT:
            previous = t.type


def test_gui_has_no_spanish_left_over():
    found = []
    for path in sorted(GUI.rglob("*.py")):
        if path.name in CATALOGUES:
            continue
        for line, text in visible_strings(path):
            clean = re.sub(r"\{[^{}]*\}", " ", text)                              # Python 3.11: a f-string vem inteira, com o código lá dentro
            for ok in ALLOWED:
                clean = clean.replace(ok, "")
            m = SPANISH.search(SAME_IN_PORTUGUESE.sub("", clean))
            if m and not re.fullmatch(r"[\w%.\-/: ]*%[\w%.\-/: ]*|[a-z_.]+", text.strip("'\"")):          # chaves e identificadores
                found.append(f"{path.name}:{line}: «{m.group(0)}» em {text[:90]!r}")
    assert not found, "\n".join(found)


def test_question_routing_answers_every_suggested_question():
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from core.trepan_original import TrepanOriginalClassifier
    from gui.natural_explainer_pt import QUESTIONS, PortugueseExplainer
    X = np.random.default_rng(0).normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(int)
    tree = TrepanOriginalClassifier(min_sample=200, max_nodes=7, random_state=0).fit(X, oracle=LogisticRegression().fit(X, y))
    e = PortugueseExplainer(["a", "b", "c"], ["não", "sim"])
    e.set_tree_model(tree, X, y)
    answers = [e.answer_question(q, X[0]) for q in QUESTIONS]
    assert [a["question_type"] for a in answers] == ["how", "when", "what", "why", "which", "how_many", "confidence", "where"]
    assert not [a["answer"] for a in answers if SPANISH.search(SAME_IN_PORTUGUESE.sub("", a["answer"]))]
    assert e.answer_question("xyz")["question_type"] == "general" and "200 amostras" in answers[5]["answer"]
    assert [s["prediction"] for s in e.generate_rule_summaries()] and "ATENÇÃO" in e.generate_path_explanation(np.array([99.0, 0.0, 0.0]))["extrapolation"]["message"]
