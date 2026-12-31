"""Idiomas da interface (português, espanhol, francês, inglês) e opção OWL marcada quando há ontologia."""
import ast
import json
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).parent))

from PyQt6.QtCore import QSettings  # noqa: E402
from PyQt6.QtWidgets import (QAbstractButton, QComboBox, QDialog, QGroupBox, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,  # noqa: E402
                             QTableWidget, QTabWidget, QTextEdit, QWidget)

import core.reloaded_v4 as R4  # noqa: E402
import gui.i18n as I  # noqa: E402
from gui import language_switch as LS  # noqa: E402
from gui.i18n import T, fields, rule_text, translate_text  # noqa: E402
from i18n_sources import GUI, sources  # noqa: E402
from test_agnosticism_contract import fast_cfg  # noqa: E402
from test_gui_as_trepan import _set_mode, qapp, window  # noqa: E402,F401
from test_gui_reloaded_v4 import _train, files  # noqa: E402,F401

OTHERS = ("es", "fr", "en")


@pytest.fixture(autouse=True)
def _portuguese():
    LS.use_language("pt")
    yield
    LS.use_language("pt")


@pytest.fixture()
def quiet(monkeypatch):
    seen = []
    for name in ("critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: seen.append(str(a[2]))))
    return seen


def screen(root):
    """Todos os textos visíveis de uma janela."""
    out = []
    for w in [root, *root.findChildren(QWidget)]:
        out += [w.windowTitle(), w.toolTip()]
        if isinstance(w, (QLabel, QAbstractButton)):
            out.append(w.text())
        elif isinstance(w, QGroupBox):
            out.append(w.title())
        elif isinstance(w, QLineEdit):
            out.append(w.placeholderText())
        elif isinstance(w, (QTextEdit, QPlainTextEdit)):
            out += [w.toPlainText(), w.placeholderText()]
        elif isinstance(w, QComboBox):
            out += [w.itemText(i) for i in range(w.count())]
        elif isinstance(w, QTabWidget):
            out += [w.tabText(i) for i in range(w.count())]
        elif isinstance(w, QTableWidget):
            out += [i.text() for r in range(w.rowCount()) for c in range(w.columnCount()) if (i := w.item(r, c))]
            out += [i.text() for c in range(w.columnCount()) if (i := w.horizontalHeaderItem(c))]
    return [t for t in out if t.strip()]


# ------------------------------------------------------------------ catálogos
@pytest.mark.parametrize("lang", OTHERS)
def test_every_interface_text_is_translated_with_the_same_fields(lang):
    found, table = sources(), I.catalog(lang)
    missing = sorted(s for s in found if s not in table)
    assert not missing, "\n".join(f"{found[s]}: {s!r}" for s in missing)
    assert not sorted(set(table) - set(found)), "traduções que já ninguém usa"
    for source, target in table.items():
        assert sorted(fields(source)) == sorted(fields(target)), (source, target)
        assert source.count("\n") == target.count("\n") and re.findall(r"</?\w+", source) == re.findall(r"</?\w+", target), source
        assert bool(target.strip()), source


def test_core_messages_have_the_same_entries_and_fields_in_every_language():
    tables = {lang: json.loads((GUI / "locale" / f"core_{lang}.json").read_text(encoding="utf-8")) for lang in OTHERS}
    assert set(tables["es"]) == set(tables["fr"]) == set(tables["en"]) and len(tables["es"]) > 150
    for lang, table in tables.items():
        for source, target in table.items():
            assert set(fields(source)) == set(fields(target)), (lang, source)


def test_only_known_tables_reach_the_translator_as_variables():
    """Um ``T(variável)`` novo tem de entrar em ``i18n_sources``; senão o texto ficava por traduzir sem ninguém dar por isso."""
    known = {("biuri_app_complete.py", "label"), ("counterfactual_panel.py", "label"), ("natural_explainer_pt.py", "q"), ("pyqt_explanation_widget.py", "q"),
             ("natural_text.py", "phrase"), ("strings.py", "text"), ("strings.py", "TERMS.get(key, key)"), ("strings.py", "_TEXT['pt'].get(key, key)")}
    for path in GUI.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "T" and node.args and path.name != "i18n.py":
                arg = node.args[0]
                if not isinstance(arg, (ast.Constant, ast.IfExp)):
                    assert (path.name, ast.unparse(arg)) in known, (path.name, node.lineno)
                assert not isinstance(arg, ast.JoinedStr), (path.name, node.lineno)


# ------------------------------------------------------------------ tradutor
def test_text_keeps_its_origin_and_is_plain_text_when_stored():
    text = T("Regras de {0}: {1} regras, {2} transições", "x", 3, 4)
    I.set_language("fr")
    assert text.again() == "Règles de x : 3 règles, 4 transitions"
    assert type(pickle.loads(pickle.dumps(text))) is str and json.loads(json.dumps(text)) == "Regras de x: 3 regras, 4 transições"
    I.set_language("xx")
    assert I.get_language() == "pt"


def test_a_broken_or_missing_translation_never_raises(monkeypatch):
    I.set_language("en")
    monkeypatch.setitem(I._catalogs, "en", {"a {0}": "b {1}", "c {0}": "d {"})
    assert T("a {0}", 1) == "a 1" and T("c {0}", 1) == "c 1" and T("sem tradução {0}", 1) == "sem tradução 1"


def test_core_messages_are_translated_and_keep_the_data():
    message = "Coluna-alvo 'não E sim' não existe no dataset."
    assert translate_text(message) == message
    for lang, start in (("es", "La columna objetivo 'não E sim'"), ("fr", "La colonne cible 'não E sim'"), ("en", "Target column 'não E sim'")):
        I.set_language(lang)
        assert translate_text(message).startswith(start)
        assert translate_text("mensagem interna desconhecida") == "mensagem interna desconhecida"
    many = translate_text("🎯 Coluna-alvo: y  (última coluna por omissão)\n🧱 Tipos das colunas:\n   • idade: numeric [inferido] — 3 ausentes")
    assert many == "🎯 Target column: y  (last column by default)\n🧱 Column types:\n   • idade: numeric [inferred] — 3 missing"


def test_real_core_error_reaches_the_user_in_the_chosen_language(tmp_path):
    from core.arff_io import read_arff
    path = tmp_path / "x.arff"
    path.write_text("@relation r\n@attribute a numeric\n@data\nabc\n", encoding="utf-8")
    with pytest.raises(ValueError) as error:
        read_arff(path)
    I.set_language("en")
    assert translate_text(error.value) == "ARFF, line 4: non-numeric value 'abc' in numeric attribute 'a'."


def test_rules_only_change_the_connecting_words():
    rule = "SE idade > 3 E NÃO peso <= 2, ENTÃO classe NÃO"
    I.set_language("en")
    english = rule_text(rule)
    assert english == "IF idade > 3 AND NOT peso <= 2, THEN class NÃO"
    I.set_language("fr")
    assert english.again() == "SI idade > 3 ET NON peso <= 2, ALORS classe NÃO"


@pytest.mark.parametrize("lang", OTHERS)
def test_suggested_questions_reach_the_right_answer(lang):
    from sklearn.linear_model import LogisticRegression
    from core.trepan_original import TrepanOriginalClassifier
    from gui.natural_explainer_pt import QUESTIONS, PortugueseExplainer
    X = np.random.default_rng(0).normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(int)
    e = PortugueseExplainer(["a", "b", "c"], ["c0", "c1"])
    e.set_tree_model(TrepanOriginalClassifier(min_sample=200, max_nodes=7, random_state=0).fit(X, oracle=LogisticRegression().fit(X, y)), X, y)
    in_portuguese = [e.answer_question(q, X[0]) for q in QUESTIONS]
    I.set_language(lang)
    answers = [e.answer_question(T(q), X[0]) for q in QUESTIONS]
    assert [a["question_type"] for a in answers] == [a["question_type"] for a in in_portuguese]
    assert all(a["answer"] != b["answer"] for a, b in zip(answers, in_portuguese))


# ------------------------------------------------------------------ janela
def test_window_changes_language_without_restart_and_returns_unchanged(window, quiet, tmp_path):  # noqa: F811
    window.language_settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    before, combo = screen(window), window.language_combo
    assert [combo.itemData(i) for i in range(combo.count())] == ["pt", "es", "fr", "en"]
    titles = set()
    for lang in OTHERS:
        combo.setCurrentIndex(combo.findData(lang))
        combo.activated.emit(combo.currentIndex())
        assert I.get_language() == lang and LS.saved_language(window.language_settings) == lang
        titles.add(window.btn_train_model.text())
    assert len(titles) == 3
    assert window.change_language("pt") and screen(window) == before
    assert LS.saved_language(QSettings(str(tmp_path / "vazio.ini"), QSettings.Format.IniFormat)) == "pt" and not quiet


def test_every_word_of_the_window_goes_through_the_translator(window, qapp, monkeypatch):  # noqa: F811
    """Idioma inventado que marca tudo o que traduz: o que aparecer sem marca foi escrito à margem do tradutor."""
    from gui.biuri_app_complete import BiuriApp

    class Marked(dict):
        def get(self, key, default=None):
            return f"⟦{key}⟧"
    monkeypatch.setitem(I._catalogs, "en", Marked())
    I.set_language("en")
    w = BiuriApp()
    try:
        _set_mode(w, "TREPAN_RELOADED_V4")
        names = re.compile(r"AS-TREPAN v3\.4\.2( \(experimental\))?|Trepan[- ](Reloaded|Original)( \(v4\))?|C4\.5-Nativo|MLP Original|INTERACTIVE / EXPLORATORY|SCIENTIFIC / BENCHMARK|"
                           r"🌐 .+|[\d.,%×→–\W]+|BIURI", re.S)
        loose = sorted({t for t in screen(w) if "⟦" not in t and not names.fullmatch(t.strip())})
        assert not loose, loose
    finally:
        w.close()


def test_names_from_the_data_are_never_translated(window, quiet):  # noqa: F811
    label = QLabel("Folha", window)                                       # uma classe chamada «Folha» não é a palavra da interface
    T("Folha")
    window.arff_meta = {"classes": ["Folha"], "target": "Nó"}
    window.change_language("en")
    assert label.text() == "Folha"


def test_language_cannot_change_during_a_computation(window, quiet, monkeypatch):  # noqa: F811
    monkeypatch.setattr(window, "_busy_workers_running", lambda: True)
    before = window.btn_train_model.text()
    assert window.change_language("en") is False
    assert I.get_language() == "pt" and window.language_combo.currentData() == "pt" and window.btn_train_model.text() == before and len(quiet) == 1


def test_real_result_is_shown_in_the_new_language(window, files, quiet, monkeypatch, tmp_path):  # noqa: F811
    from core.session_file import load_session, save_session
    real = R4.run_reloaded_v4
    monkeypatch.setattr(R4, "run_reloaded_v4", lambda ds, owl=None, **kw: real(ds, owl, config=fast_cfg(), **kw))
    window.load_data_from_file(files[0])
    _set_mode(window, "TREPAN_RELOADED_V4")
    combo = window.oracle_builder_combo
    combo.setCurrentIndex(combo.findData("factory"))
    outcome = _train(window)
    before, numbers = window.results_text.toPlainText(), outcome.metrics()
    assert "Modelo" in before and "Atribuição científica" in before
    window.change_language("en")
    english = window.results_text.toPlainText()
    assert "Scientific attribution" in english and "baixo, medio" in english and not re.search(r"[ãõç]", english)
    assert re.findall(r"[\d.]+%", english) == re.findall(r"[\d.]+%", before)       # só muda o texto
    path = save_session(str(tmp_path / "s.biuri"), outcome, window._session_state())
    assert load_session(path)[0].metrics() == numbers == window.as_trepan_outcome.metrics()
    window.change_language("pt")
    assert window.results_text.toPlainText() == before and not quiet


def test_real_comparison_report_is_translated_and_switches(window, quiet):  # noqa: F811
    from core.metrics_comparator import MetricsComparator
    additional = MetricsComparator()._format_additional_metrics({"cohens_kappa": 0.8, "mean_sensitivity": 0.9, "sensitivity": [0.9, 0.8], "confusion_matrix": [[3, 1], [0, 4]]}, "MLP Original")
    report = "📊 INFORME COMPARATIVO DE PRECISÃO MACRO E FIDELIDADE\n" + additional + "         1. Muestra #52: MLP=1 vs Árbol=2 (confianza MLP: 0.800)\n"
    window.results_text.setPlainText(T("Comparação automática concluída\n\n{0}\n\nUse o separador Métricas para o detalhe visual da fidelidade e da precisão.\n", translate_text(report)))
    portuguese = window.results_text.toPlainText()
    assert "RELATÓRIO COMPARATIVO" in portuguese and "Sensibilidade por classe: 0.900, 0.800" in portuguese and "muestra" not in portuguese.lower()
    window.change_language("en")
    english = window.results_text.toPlainText()
    for expected in ("COMPARATIVE REPORT", "Additional metrics (MLP Original):", "Sensitivity per class: 0.900, 0.800", "0.8000 (excellent agreement)", "1. Sample #52: MLP=1 vs tree=2 (MLP confidence: 0.800)"):
        assert expected in english
    assert not re.search(r"[ãõçñ¿]|clase|árvore", english)
    late = T("Regras de {0}: {1} regras, {2} transições", "x", 3, 4)
    window.change_language("pt")
    assert window.results_text.toPlainText() == portuguese
    window.show_results(late)                                            # preparado antes da troca, mostrado depois
    assert window.results_text.toPlainText() == "Regras de x: 3 regras, 4 transições"


# ------------------------------------------------------------------ enriquecimento semântico marcado por omissão
@pytest.fixture()
def choose(monkeypatch):
    """Responde às janelas de escolha de ficheiros como o utilizador: preenche os caminhos e carrega em OK."""
    import gui.biuri_app_complete as APP

    def answer(data=None, owl=None):
        def load_both(dialog):
            dialog.arff_path_edit.setText(data or "")
            dialog.owl_path_edit.setText(owl or "")
            return QDialog.DialogCode.Accepted

        def load_owl(dialog):
            dialog.file_path_edit.setText(owl or "")
            return QDialog.DialogCode.Accepted
        monkeypatch.setattr(APP.DataLoadDialog, "exec", load_both)
        monkeypatch.setattr(APP.OntologyLoadDialog, "exec", load_owl)
    return answer


@pytest.mark.parametrize("together", [True, False])
def test_data_and_ontology_tick_semantic_enrichment(window, files, quiet, choose, together):  # noqa: F811
    box = window.semantic_enrichment_checkbox
    choose(files[0], files[1] if together else None)
    window.load_data()
    assert window.original_data is not None and box.isChecked() is together
    if not together:                                                      # a ontologia também pode vir depois dos dados
        choose(owl=files[1])
        window.load_ontology()
    assert window.loaded_ontology is not None and box.isChecked()
    _set_mode(window, "SCIENTIFIC_BENCHMARK")
    assert box.isEnabled() and "semantic_enrichment" in window._semantic_enrichment_kwargs()
    _set_mode(window, "TREPAN_RELOADED_V4")
    assert box.isEnabled() and window._selected_v4_options().semantic_enrichment
    box.click()                                                           # a decisão do utilizador mantém-se ao mudar de modo
    _set_mode(window, "SCIENTIFIC_BENCHMARK")
    assert not box.isChecked() and window._semantic_enrichment_kwargs() == {}
    choose(files[0])                                                      # dados novos sem ontologia: a opção não fica marcada sem efeito
    box.setChecked(True)
    window.load_data()
    assert not box.isChecked() and window.loaded_ontology is None


def test_benchmark_mode_ticks_enrichment_only_with_an_ontology(window, files, quiet, choose):  # noqa: F811
    box = window.semantic_enrichment_checkbox
    # sem .owl: desmarcada ao carregar e ao entrar no modo, mesmo que tenha ficado marcada noutro modo
    _set_mode(window, "SCIENTIFIC_BENCHMARK")
    choose(files[0])
    window.load_data()
    assert window.loaded_ontology is None and not box.isChecked() and window._semantic_enrichment_kwargs() == {}
    _set_mode(window, "TREPAN_RELOADED_V4")
    box.click()
    _set_mode(window, "SCIENTIFIC_BENCHMARK")
    assert not box.isChecked() and window._semantic_enrichment_kwargs() == {}
    # com .owl, já dentro do modo: marcada, e o serviço científico recebe a opção
    choose(files[0], files[1])
    window.load_data()
    assert box.isChecked() and box.isEnabled() and "semantic_enrichment" in window._semantic_enrichment_kwargs()
    # com .owl já carregado, ao entrar no modo: marcada
    _set_mode(window, "INTERACTIVE_EXPLORATORY")
    box.setChecked(False)                                                 # não foi o utilizador
    _set_mode(window, "SCIENTIFIC_BENCHMARK")
    assert box.isChecked()
    # desmarcada à mão: respeita-se até haver ficheiros novos
    box.click()
    _set_mode(window, "TREPAN_RELOADED_V4")
    _set_mode(window, "SCIENTIFIC_BENCHMARK")
    assert not box.isChecked() and window._semantic_enrichment_kwargs() == {}
    window.load_data()
    assert box.isChecked()


def test_rejected_ontology_does_not_tick_it(window, files, quiet, choose, tmp_path):  # noqa: F811
    bad = tmp_path / "estragada.owl"
    bad.write_text("isto não é uma ontologia", encoding="utf-8")
    choose(files[0], str(bad))
    window.load_data()
    assert window.loaded_ontology is None and not window.semantic_enrichment_checkbox.isChecked() and quiet


# ------------------------------------------------------------------ relatório de comparação (escrito no núcleo)
def _report_lines():
    """As linhas de texto que o relatório de comparação pode ter, com «1» no lugar dos valores."""
    tree = ast.parse((GUI.parent / "core" / "metrics_comparator.py").read_text(encoding="utf-8"))
    wanted = {"generate_comparison_report", "_format_metric_with_ci"}
    for f in ast.walk(tree):
        if isinstance(f, ast.FunctionDef) and (f.name in wanted or re.fullmatch(r"_format_\w+_(report|analysis|metrics)", f.name)):
            for node in ast.walk(f):
                if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add):
                    parts = node.value.values if isinstance(node.value, ast.JoinedStr) else [node.value]
                    if all(isinstance(p, (ast.Constant, ast.FormattedValue)) for p in parts):
                        yield from "".join(p.value if isinstance(p, ast.Constant) else "1" for p in parts).split("\n")


def test_comparison_report_is_translated_whole():
    same = re.compile(r"[\W\d]*|.*\b(vs 1|outliers|vs C4\.5-Nativo vs .*|vs MLP( Original)?:|MLP: P=.*|T-\w+: P=.*|Recall: 1|F1-Score: 1|Macro-F1: 1|Features: 1|AUC-ROC: .*|Log-Loss: 1|"
                      r"Brier Score: 1|Diagonal \(VP\): 1|[Aa]ccuracy: 1|p-value = .*|Trepan-(Original|Reloaded)( vs .*)?:|C4\.5-Nativo:|1: 1|Trepan-Reloaded: accuracy=.*)")
    joined = ("1: 1 o baseline", "Kappa: 1 (1 ", "1: 1 (1 muestras)", " (confianza MLP: 1)")          # partes de frase, provadas abaixo já completas
    lines = [line for line in _report_lines() if not any(j in line for j in joined) and not same.fullmatch(line.strip())]
    lines += ["• TREPAN Original: NÃO ATINGIU o baseline | Δ Precision Macro vs C4.5 = +1.00 pp.", "• TREPAN Reloaded: ATINGIU o baseline | Δ Precision Macro vs C4.5 = n/a.",
              "• Cohen's Kappa: 0.8 (Excelente concordancia)", "• Cohen's Kappa: 0.5 (Boa concordancia)", "• Cohen's Kappa: 0.1 (Débil concordancia)",
              "• Región 1: 0.9 (12 muestras)", "1. Muestra #3: MLP=a vs Árbol=b (confianza MLP: 0.9)"]
    assert len(lines) > 90
    for lang in OTHERS:
        I.set_language(lang)
        assert not [line for line in lines if I._translate_piece(line) is None], lang
    I.set_language("pt")
    assert translate_text("🔬 VALIDACIÓN CIENTÍFICA PAREADA:\n   • Exactitud: 0.8 ± 0.1 (IC 95%: [0.7, 0.9])") == \
        "🔬 VALIDAÇÃO CIENTÍFICA EMPARELHADA:\n   • Accuracy: 0.8 ± 0.1 (IC 95%: [0.7, 0.9])"
    spanish = re.compile(r"\b(muestras|árbol|clases|los|las|pruebas?|validación|fidelidad|el)\b|ñ|ción", re.I)
    assert not [text for text in (translate_text(line) for line in lines) if spanish.search(text)]
