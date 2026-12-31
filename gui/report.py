"""Relatório de um resultado (modos v4 e AS-TREPAN) num só ficheiro HTML, ou em PDF. Só apresenta o que já foi calculado.

O HTML usa apenas o que o ``QTextDocument`` também entende (tabelas, imagens embutidas), para o PDF sair do mesmo texto.
"""
from __future__ import annotations

import base64
import os
import tempfile
from datetime import datetime
from html import escape
from typing import Any, Dict, List, Mapping, Optional, Sequence

from PyQt6.QtCore import QBuffer, QIODevice, QMarginsF, QSizeF, Qt
from PyQt6.QtGui import QImage, QPageLayout, QPageSize, QPdfWriter, QTextDocument

from gui.i18n import T, Texts, get_language, translate_text
from gui.natural_text import rules_shown

METRICS = (("accuracy", "Accuracy"), ("precision_macro", "Precision"), ("balanced_accuracy", "Balanced Accuracy"), ("macro_f1", "Macro-F1"),
           ("fidelity", "Fidelity"))
KINDS = Texts({"numeric": "numérica", "binary": "binária", "nominal": "nominal", "ordinal": "ordinal"})
MAX_IMAGE_WIDTH, MAX_COLUMNS = 2400, 300
PAGE_WIDTH, MAX_IMAGE_HEIGHT = 640, 620           # em píxeis a 96 dpi: uma imagem cabe sempre inteira numa página A4
CSS = """
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10pt; color: #1f2933; margin: 24px auto; max-width: 960px; }
h1 { font-size: 18pt; } h2 { font-size: 13pt; margin-top: 22px; } h3 { font-size: 11pt; }
table { border-collapse: collapse; } th { background-color: #e8eef4; text-align: left; } th, td { padding: 4px 8px; }
pre { font-family: Consolas, 'DejaVu Sans Mono', monospace; font-size: 8.5pt; white-space: pre-wrap; }
img { max-width: 100%; height: auto; }
"""


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    cells = lambda tag, row: "".join(f"<{tag}>{escape(str(c))}</{tag}>" for c in row)
    return (f'<table border="1" cellspacing="0" cellpadding="4"><tr>{cells("th", header)}</tr>'
            + "".join(f"<tr>{cells('td', r)}</tr>" for r in rows) + "</table>")


def _pct(v) -> str:
    return "—" if v is None else f"{100.0 * float(v):.1f}%"


def _image(png: bytes, alt: str) -> str:
    image = QImage.fromData(png, "PNG")
    if image.isNull():
        raise ValueError(T("imagem inválida: {0}", alt))
    if image.width() > MAX_IMAGE_WIDTH:
        image = image.scaledToWidth(MAX_IMAGE_WIDTH, Qt.TransformationMode.SmoothTransformation)
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        image.save(buffer, "PNG")
        png = bytes(buffer.data())
    width = int(min(PAGE_WIDTH, image.width(), MAX_IMAGE_HEIGHT * image.width() / image.height()))
    return f'<p><img alt="{escape(alt)}" width="{width}" src="data:image/png;base64,{base64.b64encode(png).decode("ascii")}"></p>'


def tree_png(tree, names, class_names, title: str) -> bytes:
    from gui.pyqt_tree_controls import export_tree_png
    with tempfile.TemporaryDirectory() as folder:
        with open(export_tree_png(tree, names, class_names, os.path.join(folder, "arvore"), title=title), "rb") as handle:
            return handle.read()


def _dataset(outcome, name: str) -> List[str]:
    result, encoding = outcome.result, outcome.encoding or {}
    split = (result.splits or [{}])[0]
    counts = dict(result.class_counts or {})
    label = lambda c: outcome.class_names[int(c)] if str(c).isdigit() and int(c) < len(outcome.class_names) else c
    rows = [(T("Ficheiro"), name), (T("Linhas"), result.n_samples), (T("Colunas usadas pelos modelos"), len(outcome.feature_names)),
            (T("Linhas de treino / teste"), f"{split.get('n_train', '—')} / {split.get('n_test', '—')}"),
            (T("Classes"), "; ".join(f"{label(c)}: {n}" for c, n in counts.items()) or ", ".join(map(str, outcome.class_names))),
            ("Oracle", outcome.oracle), ("Seed", outcome.seed)]
    out = [T("<h2>Dados</h2>"), _table(("Item", T("Valor")), rows), T("<h3>Colunas</h3>")]
    declared = (encoding.get("dictionary") or {}).get("features")
    if declared:
        missing = encoding.get("missing_per_attribute") or {}
        out.append(T("<p>Codificação EC11 por dicionário (origem: {0}), sem estatísticas aprendidas dos dados.</p>",
                     escape(str(encoding.get('dictionary_source')))))
        columns = [(f["name"], KINDS.get(f["kind"], f["kind"]), ", ".join(map(str, f.get("levels") or [])) or "—", missing.get(f["name"], 0)) for f in declared]
        header = (T("Coluna"), T("Tipo"), T("Valores"), T("Em falta"))
    else:
        out.append(T("<p>Todas as colunas são numéricas e completas: foram usadas sem codificação.</p>"))
        columns, header = [(n, T("numérica")) for n in outcome.feature_names], (T("Coluna"), T("Tipo"))
    out.append(_table(header, columns[:MAX_COLUMNS]))
    if len(columns) > MAX_COLUMNS:
        out.append(T("<p>Mais {0} colunas não listadas.</p>", len(columns) - MAX_COLUMNS))
    return out


def _metrics(outcome, labels: Mapping[str, str]) -> str:
    rows = []
    for arm, r in outcome.metrics().items():
        nodes = r.get("ll_node_count") if r.get("ll_node_count") is not None else r.get("node_count")
        rows.append([labels.get(arm, arm)] + ["—" if k == "fidelity" and arm == "mlp_original" else _pct(r.get(k)) for k, _ in METRICS]
                    + ["—" if nodes is None else int(nodes)])
    return _table([T("Modelo")] + [t for _, t in METRICS] + [T("Nós")], rows)


def _counterfactual(result: Optional[Mapping[str, Any]]) -> List[str]:
    if not result:
        return [T("<p>Não foram calculados contrafactuais nesta sessão.</p>")]
    out = [f"<p><b>{escape(str(result.get('target_model') or ''))}</b></p>",
           f"<pre>{escape(translate_text(result.get('narrative') or result.get('message') or ''))}</pre>"]
    rows = [(i, c.get("prediction"), "; ".join(f"{q['feature']}: {q['original']:.4g} → {q['counterfactual']:.4g}" for q in c.get("changes") or []))
            for i, c in enumerate(result.get("candidates") or [], 1)]
    return out + ([_table(("N.º", T("Nova classe"), T("Alterações")), rows)] if rows else [])


def build_report_html(outcome, *, dataset_name: str, labels: Mapping[str, str], trees: Mapping[str, Any], chart_png: Optional[bytes] = None,
                      notes: str = "", counterfactual: Optional[Mapping[str, Any]] = None, now: Optional[datetime] = None) -> str:
    """``labels``: braço → nome; ``trees``: nome → árvore TREPAN a desenhar e a explicar por regras."""
    names, classes = list(outcome.feature_names), [str(c) for c in outcome.class_names]
    body = [T("<h1>Relatório BIURI</h1>"),
            f"<p>{escape(dataset_name)} · {(now or datetime.now()).strftime('%Y-%m-%d %H:%M')}</p>",
            T("<p>Uma só partição e uma só seed (<i>observed_only</i>): estes valores descrevem esta execução e não são evidência estatística.</p>")]
    body += _dataset(outcome, dataset_name)
    body += [T("<h2>Métricas no conjunto de teste</h2>"), _metrics(outcome, labels),
             T("<p>Accuracy, Precision, Balanced Accuracy e Macro-F1 comparam com os rótulos reais; Precision é a média das classes. "
             "Fidelity é a concordância com o MLP Original.</p>")]
    if chart_png:
        body.append(_image(chart_png, T("Comparación de Modelos")))
    if notes:
        body.append(f"<pre>{escape(notes)}</pre>")
    page = ' style="page-break-before: always"'                  # cada árvore começa numa página, com o seu título
    for i, (label, tree) in enumerate(trees.items()):
        body += [T("<h2{0}>Árvores e regras</h2>", page)] if i == 0 else []
        body += [f"<h3{page if i else ''}>{escape(label)}</h3>", _image(tree_png(tree, names, classes, label), T("Árvore {0}", label)),
                 f"<pre>{escape(rules_shown(tree, names, classes))}</pre>"]
    body += [T("<h2>Contrafactuais</h2>")] + _counterfactual(counterfactual)
    return (f"<!DOCTYPE html>\n<html lang=\"{get_language()}\"><head><meta charset=\"utf-8\">" f"<title>{T('Relatório BIURI')}</title>"
            f"<style>{CSS}</style></head><body>\n" + "\n".join(body) + "\n</body></html>\n")


def save_report(html: str, path: str) -> str:
    """Grava em HTML ou, se ``path`` acabar em .pdf, em PDF A4. Só substitui um ficheiro existente depois de o novo estar completo."""
    tmp = f"{path}.tmp"
    try:
        if path.lower().endswith(".pdf"):
            writer = QPdfWriter(tmp)
            writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
            writer.setPageMargins(QMarginsF(14, 14, 14, 14), QPageLayout.Unit.Millimeter)
            writer.setTitle(T("Relatório BIURI"))
            doc = QTextDocument()
            doc.setHtml(html)
            doc.setPageSize(QSizeF(writer.pageLayout().paintRect(QPageLayout.Unit.Point).size()) * (96 / 72))
            doc.print(writer)
            del writer
            with open(tmp, "rb") as handle:
                if handle.read(5) != b"%PDF-":
                    raise OSError(T("não foi possível criar o PDF; guarde em HTML."))
        else:
            with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(html)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


__all__ = ["build_report_html", "save_report", "tree_png"]
