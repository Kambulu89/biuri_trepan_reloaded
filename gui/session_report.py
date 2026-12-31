"""«Gerar relatório (HTML/PDF)» de qualquer resultado da sessão (interativo, benchmark, AS-TREPAN, v4, sessão aberta).

Só apresenta o que já foi calculado: nada é treinado, amostrado nem recalculado. O HTML é um só ficheiro (imagens embutidas) e o PDF
sai do mesmo texto pelo ``QTextDocument``/``QPdfWriter`` do próprio Qt (sem dependências novas).
"""
from __future__ import annotations

import io
import os
from datetime import datetime
from html import escape
from types import SimpleNamespace
from typing import List, Optional, Sequence

from PyQt6.QtWidgets import QFileDialog, QMessageBox

from core.build_info import get_build_info
from core.execution_mode import ExecutionMode
from gui import report as R
from gui import result_presenter as rp
from gui.i18n import T, get_language, translate_text
from gui.session_results import AS_TREPAN, BENCHMARK, INTERACTIVE, results_kind
from gui.strings import tr

NONE = "—"


def _rows(rows) -> str:
    return R._table(("Item", T("Valor")), rows)


def _named(table) -> str:
    return R._table(table["headers"], table["rows"]) if table.get("rows") else T("<p>Sem dados nesta execução.</p>")


def _guard(parts: List[str], what: str, make) -> None:
    """Uma secção que falhe fica assinalada no relatório; as outras saem na mesma."""
    try:
        parts.append(make())
    except Exception as exc:  # noqa: BLE001
        parts.append(T("<p>{0}: indisponível ({1}: {2}).</p>", escape(what), escape(type(exc).__name__), escape(translate_text(exc))))


# ---------------------------------------------------------------- recolha do que existe
def _interactive_result(app):
    from gui.result_builder import build_experiment_result
    audit = getattr(app, "audit", None)
    return build_experiment_result(app, experiment_id=getattr(audit, "experiment_id", None))


def _owl_hash(app):
    from gui.result_builder import _file_hash
    return _file_hash(getattr(app, "loaded_ontology_path", None))


def _ontology_info(app):
    if getattr(app, "loaded_ontology", None) is None:
        return None
    from core.experiment_builders import ontology_from_quality
    return ontology_from_quality(getattr(app, "ontology_quality_report", None), getattr(app, "ontology_reasoner_report", None),
                                 path=getattr(app, "loaded_ontology_path", None), owl_hash=_owl_hash(app))


def _mode_of(app, kind) -> str:
    if kind == BENCHMARK:
        return ExecutionMode.SCIENTIFIC_BENCHMARK.value
    if kind == INTERACTIVE:
        return ExecutionMode.INTERACTIVE_EXPLORATORY.value
    v4 = getattr(app.as_trepan_outcome, "options", None) is not None
    return (ExecutionMode.TREPAN_RELOADED_V4 if v4 else ExecutionMode.AS_TREPAN_EXPERIMENTAL).value


def _config_hash(outcome) -> str:
    import dataclasses

    from core.model_cache import compute_semantic_config_hash
    options = getattr(outcome, "options", None)
    return compute_semantic_config_hash({"oracle": outcome.oracle, "seed": outcome.seed,
                                         "options": dataclasses.asdict(options) if dataclasses.is_dataclass(options) else None})


def _ontology_rows(app, result) -> List[tuple]:
    """Linhas da ontologia, com o nome do ficheiro carregado (sem o caminho da máquina)."""
    rows = rp.ontology_rows(result)
    path = getattr(app, "loaded_ontology_path", None)
    return [(tr("field.file"), os.path.basename(str(path)))] + rows[1:] if path else rows


# ---------------------------------------------------------------- secções
def _identification(app, kind, result, now) -> str:
    build = get_build_info()
    rows = [("Build", rp.build_label(build)), ("Commit", build.get("commit") or NONE),
            (T("Data e hora do relatório"), now.strftime("%Y-%m-%d %H:%M:%S")), (T("Modo de execução"), _mode_of(app, kind))]
    not_cached = T("não usada neste modo (treina sempre)")
    if kind == AS_TREPAN:
        o = app.as_trepan_outcome
        rows += [("Seed", o.seed), ("Oracle", o.oracle), (T("Hash de configuração"), _config_hash(o)),
                 (T("Hash do dataset"), getattr(app, "dataset_fingerprint", None) or NONE), (T("Cache de modelos"), not_cached)]
    else:
        p = result.provenance
        rows += [("Seed", rp.format_optional(p.seed)), (T("ID da experiência"), p.experiment_id),
                 (T("Hash de configuração"), rp.format_optional(p.config_hash)), (T("Hash do dataset"), rp.format_optional(p.dataset_hash)),
                 (T("Hash da ontologia"), rp.format_optional(p.owl_hash or _owl_hash(app))),
                 (T("Cache de modelos"), rp.cache_text(result) if kind == INTERACTIVE else not_cached)]
    return T("<h2>Identificação e metadados</h2>") + _rows(rows)


def _dataset_and_ontology(app, kind, result) -> List[str]:
    info = getattr(app, "dataset_info", None) or {}
    out = [T("<h2>Dataset e ontologia</h2>")]
    if kind == AS_TREPAN:
        outcome = app.as_trepan_outcome
        out += R._dataset(outcome, str(info.get("name") or (app.arff_meta or {}).get("file_name") or "dataset"))
        onto = SimpleNamespace(ontology=_ontology_info(app))
        semantics = getattr(getattr(outcome, "context", None), "semantics", None)
        if semantics is None:
            used = NONE
        elif semantics.source == "owl":
            used = T("sim")
        else:
            used = T("não ({0})", translate_text(semantics.reason or "sem ontologia"))
        out += [T("<h3>Ontologia</h3>"), _rows(_ontology_rows(app, onto)),
                T("<p>Restrições e grupos OWL lidos para este resultado: {0}.</p>", escape(used))]
    else:
        rows = [(T("Ficheiro"), info.get("name") or NONE)]
        # o nome é o do ficheiro carregado; o resto é o que o resultado mediu
        rows += [r for r in rp.dataset_rows(result) if r[0] != tr("field.dataset")] if result.dataset is not None else \
            [(tr("field.rows"), info.get("rows") or NONE), (tr("field.features"), info.get("features") or NONE),
             (tr("field.classes"), ", ".join(info.get("class_names") or []) or NONE)]
        out += [_rows(rows), T("<h3>Ontologia (validação estrutural, reasoner, cobertura, TBox/ABox, riqueza)</h3>"),
                _rows(_ontology_rows(app, result))]
    onto_names = [n for n in _reloaded_names(app, kind) if str(n).startswith("onto_")]
    out.append(T("<h3>Features onto_*</h3>"))
    out.append(R._table(("Feature",), [(n,) for n in onto_names]) if onto_names else
               T("<p>Nenhuma feature onto_* nas árvores desta execução.</p>"))
    if result is not None and result.semantic_features:
        out += [T("<h3>Auditoria das features semânticas</h3>"), _named(rp.semantic_features_table(result))]
    return out


def _reloaded_names(app, kind) -> Sequence[str]:
    if kind == BENCHMARK:
        return list((app.benchmark_view or {}).get("feature_names_reloaded") or [])
    if kind == INTERACTIVE:
        return list(getattr(app, "trepan_reloaded_feature_names", None) or getattr(app, "feature_names_augmented", None) or [])
    return list(app.as_trepan_outcome.feature_names)


def _enrichment(app, kind, result) -> str:
    title = T("<h2>Enriquecimento semântico do MLP / Oracle</h2>")
    if kind == AS_TREPAN:
        record = (getattr(app.as_trepan_outcome, "extras", None) or {}).get("semantic_enrichment")
        if not record:
            return title + T("<p>Não se aplica: neste modo o Oracle é o MLP escolhido no seletor e não é enriquecido com a ontologia "
                             "(a ontologia atua nas árvores).</p>")
        keys = (("decision", T("Decisão")), ("decision_reason", T("Motivo")), ("base_utility", T("Utilidade base")),
                ("owl_utility", T("Utilidade com OWL")), ("utility_gain", T("Δ utilidade")),
                ("selected_semantic_features", T("Features OWL escolhidas")), ("not_run", T("Não executado")))
        rows = [(label, ", ".join(map(str, record[k])) if isinstance(record[k], (list, tuple)) else translate_text(record[k]))
                for k, label in keys if record.get(k) is not None]
        return title + _rows(rows) + T("<p>Diagnóstico no treino; o Oracle não muda neste modo.</p>")
    enr = result.enrichment
    rows = list(rp.enrichment_rows(result))
    rows += [(T("Aceitação"), enr.decision or T("não avaliado")), (T("Utilidade base"), rp.format_measure(enr.base_utility)),
             (T("Utilidade com OWL"), rp.format_measure(enr.owl_utility)), (T("Δ utilidade"), rp.format_measure(enr.delta_utility, "{:+.3f}"))]
    return title + _rows(rows)


def _semantic_splits(tree) -> str:
    audit = getattr(tree, "semantic_split_audit_", None)
    return T("não registado neste modo") if audit is None else str(len(audit))


def _stop(tree) -> str:
    from core.tree_stop_summary import stop_summary_of
    summary = stop_summary_of(tree)
    code = summary.get("loop_end_reason")
    if not code:
        return NONE
    text = tr("stop." + code)
    return code if text == "stop." + code else text


def _outcome_pair(outcome):
    """(braço Original, braço Reloaded, nome do Reloaded) de um resultado v4/AS-TREPAN."""
    metrics = outcome.metrics()
    for arm, label in (("v4_owl", "Trepan-Reloaded (v4) + OWL"), ("base_v4", "Trepan-Reloaded (v4)"), ("as_trepan", "AS-TREPAN")):
        if metrics.get(arm):
            return "trepan_original", arm, label
    return "trepan_original", None, "TREPAN Reloaded"


def _measure_names() -> tuple:
    return (T("Nós"), T("Queries ao Oracle"), T("Accuracy (rótulos reais)"), T("Fidelity (ao Oracle)"), T("Splits semânticos"),
            T("Motivo de paragem"))


def _comparison(app, kind, result) -> str:
    title = T("<h2>TREPAN Original vs Reloaded</h2>")
    if kind == AS_TREPAN:
        outcome = app.as_trepan_outcome
        left, right, label = _outcome_pair(outcome)
        metrics, models = outcome.metrics(), dict(getattr(outcome, "models", {}) or {})
        columns = []
        for arm in (left, right):
            row, tree = metrics.get(arm) or {}, models.get(arm)
            nodes = row.get("ll_node_count") if row.get("ll_node_count") is not None else row.get("node_count")
            queries = getattr(tree, "membership_queries_", None)
            columns.append([NONE if nodes is None else int(nodes), NONE if queries is None else int(queries), R._pct(row.get("accuracy")),
                            R._pct(row.get("fidelity")), _semantic_splits(tree) if tree is not None else NONE,
                            _stop(tree) if tree is not None else NONE])
        body = R._table((T("Medida"), "TREPAN Original", label), [(n, a, b) for n, a, b in zip(_measure_names(), *columns)])
        if right == "base_v4":
            body += T("<p>A diferença entre a base v4 e o Original não é um ganho da ontologia: a base v4 não usa a OWL.</p>")
        return title + body
    cards = [result.models.get(k) for k in ("trepan_original", "trepan_reloaded")]
    diags = [result.trees.get(k) for k in ("trepan_original", "trepan_reloaded")]

    def measure(card, group, key, integer=False):
        if card is None:
            return NONE
        value = getattr(card, group).get(key) if group else card.fidelity
        return rp.format_measure(value, integer=integer)

    values = [tuple(measure(c, "complexity", "nodes", integer=True) for c in cards),
              tuple(measure(c, "complexity", "queries", integer=True) for c in cards),
              tuple(measure(c, "metrics", "accuracy") for c in cards),
              tuple(measure(c, None, None) for c in cards),
              (NONE, str(len(result.semantic_splits))),
              tuple(NONE if d is None or not d.available else rp._loop_end_text(d) for d in diags)]
    rows = [(n, *v) for n, v in zip(_measure_names(), values)] + [("Oracle", *(rp._oracle_text(c) for c in cards))]
    out = [title, R._table((T("Medida"), "TREPAN Original", "TREPAN Reloaded"), rows)]
    if result.semantic_splits:
        out += [T("<h3>Splits semânticos</h3>"), _named(rp.semantic_splits_table(result))]
    return "".join(out)


def _diagnostics(app, kind, result) -> str:
    title = T("<h2>Diagnóstico científico</h2>")
    if kind == AS_TREPAN:
        oracle = getattr(getattr(app.as_trepan_outcome, "context", None), "oracle", None)
        return title + _rows([("oracle_id", getattr(oracle, "oracle_id", None) or T("não disponível")),
                              (T("Estado"), T("observed_only: uma partição e uma seed; não é evidência estatística"))])
    if kind == BENCHMARK:
        return title + _rows([("oracle_id", app.benchmark_outcome.oracle_id)] + rp.scientific_rows(result))
    rows = rp.scientific_rows(result)
    return (title + T("<p>Modo exploratório: o Oracle não é congelado (sem oracle_id) e o resultado não é elegível como benchmark.</p>")
            + (_rows(rows) if rows else ""))


def _metrics(app, kind, result) -> List[str]:
    out = [T("<h2>Métricas no conjunto de teste</h2>")]
    if kind == AS_TREPAN:
        from gui.benchmark_metrics import AS_TREPAN_DISPLAY
        from gui.reloaded_v4_mode import V4_DISPLAY
        v4 = getattr(app.as_trepan_outcome, "options", None) is not None
        labels = {arm: label.replace("C4.5-Nativo", "C4.5") for _key, arm, label in (V4_DISPLAY if v4 else AS_TREPAN_DISPLAY)}
        out.append(R._metrics(app.as_trepan_outcome, labels))
    else:
        tables = rp.metrics_tables(result)
        out += [_named(tables["predictive"]), "<h3>Fidelity</h3>", _named(tables["fidelity"]), T("<h3>Complexidade</h3>"),
                _named(tables["complexity"])]
    out.append(T("<p>Accuracy, Precision, Balanced Accuracy e Macro-F1 comparam com os rótulos reais; Fidelity é a concordância com o Oracle.</p>"))
    return out


def _chart(app) -> str:
    visualizer = app.metrics_widget.metrics_visualizer
    if not visualizer.models_data:
        return ""
    buffer = io.BytesIO()
    visualizer._create_bar_chart().figure.savefig(buffer, format="png", dpi=150)
    return R._image(buffer.getvalue(), T("Comparación de Modelos"))


def _trees(app, kind) -> List[tuple]:
    """(nome, árvore, colunas, classes) das árvores disponíveis."""
    if kind == INTERACTIVE:
        encoder = getattr(getattr(app, "trepan", None), "label_encoder", None)
        classes = [str(c) for c in getattr(encoder, "classes_", [])] or list((app.dataset_info or {}).get("class_names") or [])
        original = [str(n) for n in app._get_original_feature_names()]
        reloaded = [str(n) for n in _reloaded_names(app, kind)] or original
        pairs = (("TREPAN Original", app.trepan_original_tree, original), ("TREPAN Reloaded", app.trepan_reloaded_tree, reloaded))
        return [(label, tree, names, classes) for label, tree, names in pairs if tree is not None]
    view = app._explanation_outcome()
    if view is None:
        return []
    from gui.reloaded_v4_mode import explainable_trees
    names, classes = [str(n) for n in view.feature_names], [str(c) for c in view.class_names]
    out = [(label, tree, names, classes) for label, tree in explainable_trees(view).items()]
    extra = getattr(view, "extra_views", None) or {}
    return out + [(label, v.tree, [str(n) for n in v.feature_names], classes) for label, v in extra.items()]


def _explanations(app, kind) -> List[str]:
    from gui.natural_text import rules_shown
    out = [T("<h2>Explicações em linguagem natural (regras das árvores)</h2>")]
    trees = _trees(app, kind)
    for label, tree, names, classes in trees:
        out.append(f"<h3>{escape(label)}</h3>")
        _guard(out, T("Regras"), lambda t=tree, n=names, c=classes: f"<pre>{escape(rules_shown(t, n, c))}</pre>")
    if not trees:
        out.append(T("<p>Não há árvores explicáveis neste resultado.</p>"))
    return out


def _tree_images(app, kind) -> List[str]:
    out: List[str] = []
    page = ' style="page-break-before: always"'                              # cada árvore começa numa página
    for i, (label, tree, names, classes) in enumerate(_trees(app, kind)):
        if i == 0:
            out.append(T("<h2{0}>Árvores</h2>", page))
        out.append(f"<h3{page if i else ''}>{escape(label)}</h3>")
        _guard(out, T("Imagem da árvore"),
               lambda t=tree, n=names, c=classes, lb=label: R._image(R.tree_png(t, n, c, lb), T("Árvore {0}", lb)))
    return out


def build_session_report(app, now: Optional[datetime] = None) -> str:
    kind = results_kind(app)
    if kind is None:
        raise ValueError(tr("msg.train_first"))
    now = now or datetime.now()
    result = app.benchmark_outcome.result if kind == BENCHMARK else (_interactive_result(app) if kind == INTERACTIVE else None)
    body = [T("<h1>Relatório BIURI</h1>"),
            T("<p>Uma só partição e uma só seed (<i>observed_only</i>): estes valores descrevem esta execução e não são evidência estatística.</p>")]
    _guard(body, T("Identificação"), lambda: _identification(app, kind, result, now))
    _guard(body, T("Dataset e ontologia"), lambda: "".join(_dataset_and_ontology(app, kind, result)))
    _guard(body, T("Enriquecimento semântico"), lambda: _enrichment(app, kind, result))
    _guard(body, T("Comparação TREPAN"), lambda: _comparison(app, kind, result))
    _guard(body, T("Diagnóstico científico"), lambda: _diagnostics(app, kind, result))
    _guard(body, T("Métricas"), lambda: "".join(_metrics(app, kind, result)))
    _guard(body, T("Gráfico"), lambda: _chart(app))
    _guard(body, T("Explicações"), lambda: "".join(_explanations(app, kind)))
    panel = app.counterfactual_tab
    _guard(body, T("Contrafactuais"),
           lambda: T("<h2>Contrafactuais</h2>") + "".join(R._counterfactual(panel._local_result or panel.current_result or None)))
    _guard(body, T("Árvores"), lambda: "".join(_tree_images(app, kind)))
    shown = app.results_text.toPlainText().strip()
    if shown:
        body += [T("<h2>Texto apresentado no separador Resultados</h2>"), f"<pre>{escape(shown)}</pre>"]
    return (f"<!DOCTYPE html>\n<html lang=\"{get_language()}\"><head><meta charset=\"utf-8\"><title>{T('Relatório BIURI')}</title>"
            f"<style>{R.CSS}</style></head><body>\n" + "\n".join(body) + "\n</body></html>\n")


class SessionReportMixin:
    """Botão «Gerar relatório (HTML/PDF)»."""

    def _report_html(self) -> str:
        return build_session_report(self)

    def report_action(self) -> None:
        if not self._require_current_models(T("gerar o relatório")):
            return
        if results_kind(self) is None:
            QMessageBox.warning(self, tr("report.title"), tr("msg.train_first"))
            return
        if self._warn_if_busy(T("gerar o relatório")):
            return
        path, selected = QFileDialog.getSaveFileName(self, tr("report.title"), "relatorio_biuri.html", tr("report.filter"))
        if not path:
            return
        stem, ext = os.path.splitext(path)
        both = "*.html *.pdf" in selected
        if ext.lower() not in (".html", ".htm", ".pdf"):
            stem, ext = path, ".pdf" if "*.pdf" in selected and not both else ".html"
        targets = [stem + ".html", stem + ".pdf"] if both else [stem + ext]
        try:
            page = self._report_html()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, tr("report.title"), translate_text(exc))
            return
        saved, failed = [], []
        for target in targets:
            try:
                saved.append(R.save_report(page, target))
            except Exception as exc:  # noqa: BLE001
                failed.append((target, translate_text(exc)))
        # O HTML não depende de nada opcional: se o PDF falhar, guarda-se o HTML ao lado e diz-se porquê.
        if failed and not saved:
            fallback = os.path.splitext(failed[0][0])[0] + ".html"
            if fallback != failed[0][0]:
                try:
                    saved.append(R.save_report(page, fallback))
                except Exception as exc:  # noqa: BLE001
                    failed.append((fallback, translate_text(exc)))
        if failed:
            text = "\n".join(f"{os.path.basename(p)}: {why}" for p, why in failed)
            if saved:
                text += "\n\n" + tr("report.done", path=", ".join(saved))
            QMessageBox.warning(self, tr("report.title"), text)
        if saved:
            self._set_status(tr("report.done", path=", ".join(saved)))


__all__ = ["SessionReportMixin", "build_session_report"]
