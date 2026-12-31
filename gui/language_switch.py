"""Seletor de idioma do cabeçalho: muda o que está no ecrã sem reiniciar nem perder o trabalho, e guarda a preferência."""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Tuple

from PyQt6.QtCore import QLibraryInfo, QSettings, Qt, QTranslator
from PyQt6.QtWidgets import (QAbstractButton, QApplication, QComboBox, QGroupBox, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QTableWidget, QTabWidget,
                             QTextEdit, QWidget)

from gui.i18n import DEFAULT_LANGUAGE, LANGUAGES, SUPPORTED_LANGUAGES, T, Text, get_language, retranslate, set_language

_QT_FILES = {"pt": "qtbase_pt_BR", "es": "qtbase_es", "fr": "qtbase_fr", "en": "qtbase_en"}
_translator: Optional[QTranslator] = None


def saved_language(settings: Optional[QSettings] = None) -> str:
    value = str((settings if settings is not None else QSettings("BIURI", "BIURI")).value("language", DEFAULT_LANGUAGE) or "")
    return value if value in SUPPORTED_LANGUAGES else DEFAULT_LANGUAGE


def save_language(lang: str, settings: Optional[QSettings] = None) -> None:
    (settings if settings is not None else QSettings("BIURI", "BIURI")).setValue("language", lang)


def use_language(lang: str) -> bool:
    """Ativa o idioma, incluindo os botões do próprio Qt («Cancelar», «Guardar»…). Devolve se as traduções do Qt foram encontradas."""
    global _translator
    set_language(lang)
    app = QApplication.instance()
    if app is None:
        return False
    if _translator is not None:
        app.removeTranslator(_translator)
    _translator = QTranslator(app)
    found = _translator.load(_QT_FILES[get_language()], QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath))
    if found:
        app.installTranslator(_translator)
    return found


class ScreenTranslator:
    """Troca os textos dos componentes já criados. Lembra a origem de cada um: duas frases portuguesas podem ter a mesma tradução."""

    def __init__(self) -> None:
        self._origin: Dict[Tuple[Any, ...], Text] = {}

    def _new(self, key: Tuple[Any, ...], text: str, protected: Iterable[str]) -> str:
        known = self._origin.get(key)
        new = known.again() if known is not None and str(known) == text else retranslate(text, protected)
        if isinstance(new, Text):
            self._origin[key] = new
        else:
            self._origin.pop(key, None)
        return new

    def apply(self, root: QWidget, protected: Iterable[str] = (), skip: Iterable[QWidget] = ()) -> None:
        skip = set(map(id, skip))
        for w in [root, *root.findChildren(QWidget)]:
            if id(w) not in skip:
                self._widget(w, protected)

    def _widget(self, w: QWidget, protected) -> None:
        def change(slot, text, setter):
            if text:
                new = self._new((id(w), slot), text, protected)
                if new != text:
                    setter(new)

        change("window", w.windowTitle(), w.setWindowTitle)
        change("tip", w.toolTip(), w.setToolTip)
        change("status", w.statusTip(), w.setStatusTip)
        change("name", w.accessibleName(), w.setAccessibleName)
        change("description", w.accessibleDescription(), w.setAccessibleDescription)
        if isinstance(w, (QLabel, QAbstractButton)):
            change("text", w.text(), w.setText)
        elif isinstance(w, QGroupBox):
            change("title", w.title(), w.setTitle)
        elif isinstance(w, QLineEdit):
            change("placeholder", w.placeholderText(), w.setPlaceholderText)
        elif isinstance(w, (QPlainTextEdit, QTextEdit)):
            change("placeholder", w.placeholderText(), w.setPlaceholderText)
            change("text", w.toPlainText(), w.setPlainText)
        elif isinstance(w, QComboBox):
            for i in range(w.count()):
                change(("item", i), w.itemText(i), lambda new, i=i: w.setItemText(i, new))
                change(("itemtip", i), w.itemData(i, Qt.ItemDataRole.ToolTipRole), lambda new, i=i: w.setItemData(i, new, Qt.ItemDataRole.ToolTipRole))
        elif isinstance(w, QTabWidget):
            for i in range(w.count()):
                change(("tab", i), w.tabText(i), lambda new, i=i: w.setTabText(i, new))
                change(("tabtip", i), w.tabToolTip(i), lambda new, i=i: w.setTabToolTip(i, new))
        elif isinstance(w, QTableWidget):
            heads = [("h", c, w.horizontalHeaderItem(c)) for c in range(w.columnCount())] + [("v", r, w.verticalHeaderItem(r)) for r in range(w.rowCount())]
            cells = [(r, c, w.item(r, c)) for r in range(w.rowCount()) for c in range(w.columnCount())]
            for a, b, item in heads + cells:
                if item is not None:
                    change((a, b), item.text(), item.setText)
                    change((a, b, "tip"), item.toolTip(), item.setToolTip)


class LanguageMixin:
    """Parte da janela principal que trata do idioma."""

    def create_language_selector(self) -> QComboBox:
        box = self.language_combo = QComboBox()
        for code, name in LANGUAGES:
            box.addItem(f"🌐 {name}", code)
        box.setCurrentIndex(box.findData(get_language()))
        self._name_language_selector()
        box.setCursor(Qt.CursorShape.PointingHandCursor)
        box.activated.connect(lambda _i: self._language_chosen(box.currentData()))
        self._screen_translator = ScreenTranslator()
        return box

    def _name_language_selector(self) -> None:                       # os nomes dos idiomas não se traduzem
        self.language_combo.setAccessibleName(T("Idioma"))
        self.language_combo.setToolTip(T("Idioma da interface"))

    def remember_screen_texts(self) -> None:
        """Regista a origem dos textos do arranque, para não depender de quantos se mostram depois."""
        self._screen_translator.apply(self, skip=[self.language_combo])

    def _language_chosen(self, lang: str) -> None:
        if self.change_language(lang):
            save_language(lang, getattr(self, "language_settings", None))

    def change_language(self, lang: str) -> bool:
        """Muda o idioma de tudo o que está na janela. Durante um cálculo não muda nada e avisa."""
        box = self.language_combo
        if lang == get_language():
            return True
        if self._busy_workers_running():
            box.setCurrentIndex(box.findData(get_language()))
            QMessageBox.information(self, T("Idioma"), T("Espere que o processo atual termine antes de mudar de idioma."))
            return False
        status = self.statusBar().currentMessage()
        use_language(lang)
        box.setCurrentIndex(box.findData(lang))
        # nomes que vêm dos dados não se traduzem, mesmo que coincidam com uma palavra da interface
        meta = getattr(self, "arff_meta", None) or {}
        protected = {str(v) for v in [*(meta.get("classes") or []), *(self.feature_names_original or []), meta.get("target"), meta.get("file_name")] if v}
        self._screen_translator.apply(self, protected, skip=[box])
        self._name_language_selector()
        if status:
            self._set_status(retranslate(status, protected))
        if self.counterfactual_tab is not None:
            self.counterfactual_tab.redraw_summary()
        if self.audit is not None:
            self.audit.redraw()
        return True


__all__ = ["LanguageMixin", "ScreenTranslator", "save_language", "saved_language", "use_language"]
