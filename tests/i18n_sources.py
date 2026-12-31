"""Todos os textos da interface, lidos do código: os que passam por ``T`` e os das tabelas que passam por ele quando são mostrados."""
import ast
from pathlib import Path

GUI = Path(__file__).resolve().parents[1] / "gui"


def _literals(node):
    if isinstance(node, ast.Constant):
        return [node.value] if isinstance(node.value, str) else []
    if isinstance(node, ast.IfExp):
        return _literals(node.body) + _literals(node.orelse)
    return []


def sources():
    from gui import strings
    from gui.biuri_app_complete import ClarityTrail
    from gui.counterfactual_panel import CounterfactualPanel
    from gui.natural_explainer_pt import QUESTIONS
    from gui.natural_text import PHRASES
    from gui.tree_viz import strings as tree_strings
    out = {}
    for path in sorted(GUI.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "T" and node.args:
                found = _literals(node.args[0])
            elif isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Texts" and node.args:
                found = [v for x in ast.walk(node.args[0]) if isinstance(x, ast.Dict) for value in x.values for v in _literals(value)]
            else:
                continue
            for text in found:
                out.setdefault(text, path.name)
    tables = {"strings.py": strings.portuguese_texts(), "tree_viz/strings.py": tree_strings.portuguese_texts(),
              "counterfactual_panel.py": [t for t, _ in CounterfactualPanel.METHODS + CounterfactualPanel.TREE_METHODS],
              "biuri_app_complete.py": [t for _, t in ClarityTrail.STEPS], "natural_explainer_pt.py": QUESTIONS, "natural_text.py": PHRASES, "i18n.py": ("SE ", ", ENTÃO classe ", " E ", "NÃO ", "VERDADEIRO")}
    for name, texts in tables.items():
        for text in texts:
            out.setdefault(text, name)
    return out
