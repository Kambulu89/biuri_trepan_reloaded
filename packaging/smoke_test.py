"""Prova de que o executável funciona: treina a partir da janela, guarda e abre a sessão, exporta, faz o relatório e usa o HermiT."""
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

ARFF = """@relation prova
@attribute largura numeric
@attribute altura numeric
@attribute cor {azul,verde}
@attribute class {nao,sim}
@data
"""


def write_data(folder: Path) -> str:
    import numpy as np
    rng = np.random.default_rng(0)
    X = rng.normal(size=(160, 2))
    cor = rng.integers(0, 2, 160)
    y = (X[:, 0] + 0.7 * X[:, 1] + 0.5 * cor > 0.2).astype(int)
    path = folder / "prova.arff"
    path.write_text(ARFF + "\n".join(f"{a:.4f},{b:.4f},{('azul', 'verde')[c]},{('nao', 'sim')[t]}" for (a, b), c, t in zip(X, cor, y)),
                    encoding="utf-8")
    return str(path)


def steps(folder: Path):
    from PyQt6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication(sys.argv[:1])
    from gui import report, theme
    from gui.biuri_app_complete import BiuriApp
    app.setStyleSheet(theme.APP_QSS)
    messages = []                                      # um aviso à espera de um clique deixaria a prova parada
    for name in ("critical", "warning", "information"):
        setattr(QMessageBox, name, staticmethod(lambda *a, **k: messages.append(str(a[2]))))
    window = BiuriApp()
    window.show()
    app.processEvents()
    yield "janela", True
    yield "idiomas", languages(window)
    window.load_data_from_file(write_data(folder))
    window.execution_mode_combo.setCurrentIndex(window.execution_mode_combo.findData("TREPAN_RELOADED_V4"))
    window.train_model()
    limit = time.monotonic() + 900
    while window._training_worker is not None and time.monotonic() < limit:
        app.processEvents()
        time.sleep(0.02)
    outcome = window.as_trepan_outcome
    yield "treino", outcome is not None
    if outcome is None:
        raise RuntimeError("O treino não terminou: " + " | ".join(messages))
    from core.session_file import load_session, save_session
    path = save_session(str(folder / "prova.biuri"), outcome, window._session_state())
    yield "sessao", load_session(path)[0].metrics() == outcome.metrics()
    from core.exporters import export_model
    for fmt in ("py", "json", "sql"):
        export_model(outcome, "base_v4", str(folder / f"modelo.{fmt}"), name="modelo", fmt=fmt)
    yield "exportar", True
    pdf = folder / "relatorio.pdf"
    report.save_report(window._report_html(), str(pdf))
    yield "relatorio", pdf.read_bytes().startswith(b"%PDF")
    window.visualize_tree()
    app.processEvents()
    yield "arvore", True
    from gui.java_check import java_status
    status = java_status()
    yield "java", status.kind
    if status.kind in ("ok", "old"):
        yield "hermit", hermit(folder)
    window.close()


def languages(window) -> bool:
    """Os quatro idiomas mudam a janela aberta e o Qt traz as suas próprias traduções; no fim volta ao português."""
    from gui.i18n import SUPPORTED_LANGUAGES, catalog
    from gui.language_switch import use_language
    seen = {}
    for lang in (*(c for c in SUPPORTED_LANGUAGES if c != "pt"), "pt"):
        window.change_language(lang)
        seen[lang] = window.btn_train_model.text()
        if not use_language(lang) or (lang != "pt" and len(catalog(lang)) < 1000):
            return False
    return len(set(seen.values())) == len(SUPPORTED_LANGUAGES)


def hermit(folder: Path) -> bool:
    """Uma ontologia coerente e outra contraditória: o HermiT tem de as distinguir."""
    import owlready2 as owl
    from core.ontology_reasoner import run_owl_reasoner
    seen = []
    for contradiction in (False, True):
        world = owl.World()
        onto = world.get_ontology(f"http://example.org/prova{int(contradiction)}.owl")
        with onto:
            A = type("A", (owl.Thing,), {})
            B = type("B", (owl.Thing,), {})
            owl.AllDisjoint([A, B])
            x = A("x")
            if contradiction:
                x.is_a.append(B)
        seen.append(run_owl_reasoner(onto))
    return seen[0]["consistent"] is True and "Inconsistent" in str(seen[1]["error"])


def main(target: str) -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    results, error = {}, None
    try:
        with tempfile.TemporaryDirectory() as folder:
            for name, value in steps(Path(folder)):
                results[name] = value
    except BaseException:  # noqa: BLE001 - sem consola, a causa só aparece neste ficheiro
        error = traceback.format_exc()
    ok = error is None and all(v is not False for v in results.values())
    Path(target).write_text(json.dumps({"ok": ok, "steps": results, "error": error, "frozen": bool(getattr(sys, "frozen", False))},
                                       ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if ok else 1
