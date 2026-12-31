"""Modo «Trepan-Reloaded (v4)» e explicações dos modos AS-TREPAN (Fase 4.3). A interface só chama o núcleo e apresenta o que ele devolve.

O nome é visual. Os textos dizem sempre o que é ontológico (só a opção 3b, contra a base v4) e o que é experimento separado (5b e 6).
"""
from __future__ import annotations

import os
from html import escape
from typing import Any, Dict, List, Mapping

import numpy as np
from PyQt6.QtCore import QEventLoop, Qt, QThread
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QMessageBox, QPlainTextEdit,
                             QProgressDialog, QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from core.execution_mode import ExecutionMode
from gui.i18n import composed, T, rule_text, translate_text
from gui.natural_text import instance_shown, rules_shown
from gui.session_results import results_kind
from gui.strings import tr

V4_DISPLAY = (("mlp", "mlp_original", "MLP Original"), ("trepan_original", "trepan_original", "Trepan-Original"), ("c45_j48", "c45", "C4.5-Nativo"),
              ("reloaded_v4", "base_v4", "Trepan-Reloaded (v4)"), ("reloaded_v4_owl", "v4_owl", "Trepan-Reloaded (v4) + OWL"))
V4_FLAGS = ("owl_oblique", "hybrid_teacher", "anchored", "conformal")
TREE_NAMES = {"trepan_original": "Trepan-Original", "o_soft_ll": "O_soft+LL", "as_trepan": "AS-TREPAN", "base_v4": "Trepan-Reloaded (v4)",
              "v4_owl": "Trepan-Reloaded (v4) + OWL", "trepan_reloaded": "Trepan-Reloaded"}


def is_v4(outcome) -> bool:
    return outcome is not None and getattr(outcome, "options", None) is not None


def _pct(v) -> str:
    return "N/D" if v is None else f"{100.0 * float(v):.1f}%"


def _why(rec: Mapping[str, Any]) -> str:
    return str(rec.get("not_run") or rec.get("failed") or rec.get("reason") or "")


def v4_summary_text(outcome) -> str:
    """Só reformata o que ``core.reloaded_v4.run_reloaded_v4`` calculou."""
    from core.hierarchy_contract import evaluate_joint
    m, ex, opt = outcome.metrics(), outcome.extras, outcome.options
    lines = [T("🧪 Trepan-Reloaded (v4) — base decidida na Fase 4.2: consultas GMM + cortes oblíquos + folhas lineares v2"),
             T("Oracle: {0} · seed {1} · partição única holdout 75/25 · estado observed_only (não é evidência estatística).",
               outcome.oracle, outcome.seed),
             T("Classes: {0}", ', '.join(map(str, outcome.class_names))), "",
             composed(lambda: f"{T('Modelo'):<28}{'Accuracy':>10}{'Precision':>11}{'Bal.Acc':>9}{'Macro-F1':>10}{'Fidelity':>10}{T('Nós'):>6}")]
    for _key, arm, label in V4_DISPLAY:
        r = m.get(arm)
        if r:
            nodes = r.get("ll_node_count") if r.get("ll_node_count") is not None else r.get("node_count")
            lines.append(f"{label.replace('C4.5-Nativo', 'C4.5'):<28}{_pct(r['accuracy']):>10}{_pct(r['precision_macro']):>11}{_pct(r['balanced_accuracy']):>9}"
                         f"{_pct(r['macro_f1']):>10}{'—' if arm == 'mlp_original' else _pct(r['fidelity']):>10}{'' if nodes is None else int(nodes):>6}")
    o, b, c, mlp = (m.get(k) or {} for k in ("trepan_original", "base_v4", "c45", "mlp_original"))
    diff = lambda p, q, k: "N/D" if p.get(k) is None or q.get(k) is None else f"{100 * (p[k] - q[k]):+.1f} pp"
    lines += ["", T("Atribuição científica:"),
              T("  Base v4 − Trepan-Original: Δaccuracy {0}, Δfidelity {1}. NÃO é um ganho da ontologia: a base v4 não usa a OWL.",
                diff(b, o, 'accuracy'), diff(b, o, 'fidelity'))]
    w = m.get("v4_owl")
    if w:
        lines += [T("  Parte ontológica (v4 + OWL − base v4): Δaccuracy {0}, Δfidelity {1}.", diff(w, b, 'accuracy'), diff(w, b, 'fidelity')),
                  T("  Aviso: na Fase 4.2 esta opção (3b) perdeu fidelidade nos dados reais e não entrou na base.")]
        if all(r.get("accuracy") is not None and r.get("fidelity") is not None for r in (w, o, c)):
            v = evaluate_joint(w["accuracy"], o["accuracy"], c["accuracy"], w["fidelity"], o["fidelity"], c["fidelity"])
            lines.append(T("  Hierarquia conjunta desta unidade (v4 + OWL): {0}.", v['state']))
    elif opt.owl_oblique:
        lines.append(T("  Opção 3b não executada: {0}.", _why(ex.get('owl_oblique') or {}) or T('ver os braços não executados')))
    else:
        lines.append(T("  Sem a opção 3b não há parte ontológica a medir nesta execução."))
    if b.get("accuracy") is not None and mlp.get("accuracy") is not None:
        ok = mlp["accuracy"] >= b["accuracy"]
        lines.append(T("  Verificação descritiva MLP ≥ Trepan-Reloaded (v4) em accuracy: {0}.", T('sim') if ok else T('NÃO (reporta-se; não se corrige)')))
    if opt.conformal:
        r = ex.get("conformal") or {}
        lines += ["", T("Predição conformal por folha (não muda nenhuma previsão):")]
        if "test" in r:
            t = r["test"]
            lines += [T("  Cobertura pretendida do rótulo real: {0}; observada no teste: {1} em {2} casos (só descritivo).",
                        _pct(t['target']), _pct(t['coverage']), t['n']),
                      T("  Classes por conjunto: {0:.2f} em média; {1} dos casos com uma só classe.", t['mean_size'], _pct(t['singletons'])),
                      T("  Calibração: {0} linhas do treino que a unidade de calibração não viu.", r['calibration_rows'])]
            if t["mean_size"] >= len(outcome.class_names):
                lines.append(T("  Sem utilidade nesta execução: todos os conjuntos têm todas as classes (a calibração não permite excluir nenhuma a 90%)."))
            lines += [T("    folha {0}: {1} casos de treino, {2:.2f} classes em média", g['leaf'], g['rows'], g['mean_size']) for g in r["by_leaf"]]
        else:
            lines.append(T("  Não disponível: {0}.", _why(r)))
    separate = T("EXPERIMENTO SEPARADO, fora da hierarquia")
    if opt.anchored:
        r = ex.get("anchored") or {}
        lines += ["", T("AS-ancorado — {0} (usa rótulos reais no extrator):", separate)]
        lines.append(T("  β₀ = {0:g} (escolhido só no treino; 0 = desligado) · accuracy {1} · previsões alteradas: {2}",
                       r['beta0'], _pct(r['accuracy_real_labels']), r['changed_predictions']) if "beta0" in r else T("  Não disponível: {0}.", _why(r)))
    if opt.hybrid_teacher:
        r = ex.get("hybrid_teacher") or {}
        lines += ["", T("Professor híbrido (WeightedHybridOracle) — {0} (outro Oracle):", separate)]
        if "accuracy_real_labels" in r:
            lines.append(T("  accuracy {0} · Fidelity ao SEU Oracle {1} (não se compara com a da tabela) · híbrido aceite: {2}",
                           _pct(r['accuracy_real_labels']), _pct(r['fidelity_to_own_teacher']), T('sim') if r['accepted_hybrid'] else T('não (= MLP de referência)')))
        else:
            lines.append(T("  Não disponível: {0}.", _why(r)))
    if opt.semantic_enrichment:
        r = ex.get("semantic_enrichment") or {}
        lines += ["", T("Enriquecimento semântico (diagnóstico no treino; o Oracle não muda neste modo):"),
                  T("  {0}: {1}; features OWL escolhidas: {2}",
                    r['decision'], r.get('decision_reason'), ', '.join(r.get('selected_semantic_features') or []) or T('nenhuma'))
                  if "decision" in r else T("  Não disponível: {0}.", _why(r))]
    if outcome.encoding:
        lines += ["", T("Codificação EC11 por dicionário ({0}): {1} colunas.", outcome.encoding.get('dictionary_source'), len(outcome.feature_names))]
    if outcome.result.skipped:
        lines += ["", T("Braços não executados: ") + "; ".join(f"{s.get('arm')}: {s.get('reason')}" for s in outcome.result.skipped)]
    return "\n".join(lines)


def comparison_results_from_v4(outcome) -> Dict[str, Any]:
    precision, fidelity, n_test = {}, {}, None
    for key, arm, _label in V4_DISPLAY:
        r = outcome.metrics().get(arm)
        if not r:
            continue
        n_test = r.get("n_test") or n_test
        precision[key] = {"accuracy": r["accuracy"], "balanced_accuracy": r["balanced_accuracy"], "precision_macro": r["precision_macro"],
                          "recall_macro": r["recall_macro"], "f1_macro": r["macro_f1"]}
        if arm != "mlp_original" and r.get("fidelity") is not None:
            fidelity[key] = {"overall_fidelity": r["fidelity"], "fidelity_reference": T("MLP congelado ({0})", outcome.oracle), "feature_space": "original"}
    return {"precision": precision, "fidelity": fidelity,
            "model_info": {"n_test_samples": n_test, "source": "trepan_reloaded_v4", "oracle_builder": outcome.oracle}}


def explainable_trees(outcome) -> Dict[str, Any]:
    """rótulo visível → árvore TREPAN avaliada (o C4.5 tem outra estrutura e fica de fora)."""
    models = dict(getattr(outcome, "models", {}) or {})
    return {label: models[arm] for arm, label in TREE_NAMES.items() if models.get(arm) is not None}


def _requested(outcome, options: Mapping[str, Any]):
    """(árvores, árvore pedida, colunas que o utilizador fixou), validadas."""
    names = list(outcome.feature_names)
    trees = explainable_trees(outcome)
    target = options.get("target_model")
    if target not in trees:
        raise ValueError(T("Escolha uma das árvores TREPAN deste resultado."))
    asked = [t.strip() for t in str(options.get("immutable") or "").split(",") if t.strip()]
    source = {str(n): str(o.get("source_column")) for n, o in zip((outcome.encoding or {}).get("encoded_feature_names") or [],
                                                                 (outcome.encoding or {}).get("origins") or [])}
    unknown = [a for a in asked if a not in names and a not in source.values()]
    if unknown:
        raise ValueError(T("Variáveis imutáveis desconhecidas: {0}", ', '.join(unknown)))
    return trees, target, [j for j, n in enumerate(names) if n in asked or source.get(n) in asked]


def _path(factual, target, changes) -> Dict[str, Any]:
    return {"changes": changes, "factual_leaf": factual.leaf_id, "counterfactual_leaf": target.leaf_id, "factual_rule": factual.text(), "counterfactual_rule": target.text()}


def counterfactual_payload(outcome, options: Mapping[str, Any], tick=None) -> Dict[str, Any]:
    """7b: gera com o núcleo e devolve a estrutura que o painel já sabe mostrar."""
    from core.v4.natural_explanations import class_label
    from core.v4.owl_counterfactuals import METHOD, METHOD_LABEL, blocks_from_encoding, missing_indicators, owl_counterfactuals
    from counterfactuals import rule_paths as RP
    from counterfactuals.global_rules import extract_global_rules
    ctx, names, classes = outcome.context, list(outcome.feature_names), list(outcome.class_names)
    trees, target, extra = _requested(outcome, options)
    index, by_path = int(options.get("instance_index") or 0), options.get("method", RP.METHOD) == RP.METHOD
    method, label_ = (RP.METHOD, RP.METHOD_LABEL) if by_path else (METHOD, METHOD_LABEL)
    r = (RP.tree_path_counterfactuals if by_path else owl_counterfactuals)(
        trees[target], ctx.X_train, outcome.dataset_X[index], feature_names=names,
        semantics=ctx.semantics if options.get("validate_ontology", True) else None, extra_immutable=extra,
        desired=options.get("desired_class"), blocks=blocks_from_encoding(outcome.encoding, names),
        missing=missing_indicators(outcome.encoding, names), oracle=ctx.oracle, max_results=int(options.get("total_cfs") or 5),
        **({"tick": tick} if by_path else {}))
    rules = extract_global_rules(trees[target], names, dict(enumerate(classes)))
    factual_rule = RP.rule_of(rules, outcome.dataset_X[index])
    rule_after = [RP.rule_of(rules, c["x"]) for c in r["candidates"]]
    a, factual = r["audit"], class_label(r["prediction"], classes)
    used = bool(a["owl_axioms_applied"] or a["owl_immutable"])
    status = T("restrições OWL cumpridas") if used else T("sem restrições OWL aplicáveis")
    cands = []
    for c, rule in zip(r["candidates"], rule_after):
        label = class_label(c["prediction"], classes)
        cands.append({"method": label_, "factual_rule": factual_rule.text(), "rule": rule.text(), "prediction": label, "changes": c["changes"], "ontology_validation": {"status": status},
                      "oracle_prediction": class_label(c["oracle_prediction"], classes),
                      "metrics": {"validity": 1.0, "proximity": c["distance"], "sparsity": len(c["changed"]), "plausibility": c["plausibility"]}})
    mean = lambda k: float(np.mean([c["metrics"][k] for c in cands])) if cands else None
    agree = sum(c["oracle_prediction"] == c["prediction"] for c in cands)
    text = [T("Instância {0}: a árvore prevê {1}.", index, factual)]
    if cands:
        best = cands[0]
        text.append(T("Passaria a {0} com: ", best['prediction']) + "; ".join(T("{0} de {1:.4g} para {2:.4g}", q['feature'], q['original'], q['counterfactual']) for q in best["changes"]) + ".")
        text.append(T("O Oracle concorda com a nova classe em {0} de {1} candidatos.", agree, len(cands)))
    else:
        text.append(T("Não encontrei nenhuma alteração plausível que mude a classe e respeite as restrições."))
    text.append("OWL: " + (T("{0} restrições afirmadas aplicadas; ", a['owl_axioms_applied']) if ctx.semantics.source == "owl" else T("não usada ({0}); ", translate_text(ctx.semantics.reason or T('desligada'))))
                + T("imutáveis: {0}.", ', '.join(a['immutable']) or T('nenhum')))
    text.append(T("Descreve o comportamento da árvore; não é uma relação causal."))
    return {"model_explained": target, "target_model": target, "method": method, "method_label": label_, "status": "SUCCESS" if cands else "NO_COUNTERFACTUAL",
            "message": "" if cands else T("Nenhuma alteração plausível respeita as restrições."), "instance_index": index, "desired_class": options.get("desired_class"),
            "tree_paths": [_path(factual_rule, rule, c["changes"]) for rule, c in zip(rule_after, r["candidates"])], "_runtime_tree_model": trees[target], "feature_names": names, "class_names": classes,
            "narrative": "\n".join(text), "candidates": cands, "best_candidate": cands[0] if cands else None, "audit": a,
            "rejected": [{"changes": c["changes"], "reason": c["contract"]["reason"]} for c in r["rejected"]],
            "aggregate_metrics": {k: mean(k) for k in ("validity", "proximity", "sparsity", "plausibility")} if cands else {"validity": 0.0}}


def global_rules_payload(outcome, options: Mapping[str, Any], tick=None) -> Dict[str, Any]:
    """Regras da árvore avaliada (cortes oblíquos e folhas lineares incluídos) e transições possíveis com os imutáveis e a OWL."""
    from core.v4.owl_counterfactuals import blocks_from_encoding, missing_indicators
    from counterfactuals import rule_paths as RP
    from counterfactuals.global_rules import analyse_global_rules
    ctx, names, classes = outcome.context, list(outcome.feature_names), list(outcome.class_names)
    trees, target, extra = _requested(outcome, options)
    sem = ctx.semantics if options.get("validate_ontology", True) else None
    search = RP.PathSearch(ctx.X_train, immutable=sorted({*(sem.immutable if sem is not None else ()), *extra}), blocks=blocks_from_encoding(outcome.encoding, names),
                           state_columns=missing_indicators(outcome.encoding, names), constraints=sem.constraints if sem is not None else None, tick=tick)
    r = analyse_global_rules(trees[target], ctx.oracle, outcome.dataset_X, names, class_labels=dict(enumerate(classes)), model_name=target,
                             max_per_rule=int(options.get("global_max_per_rule") or 5), remove_fragile=bool(options.get("global_remove_fragile", True)),
                             fragile_n_changes_threshold=int(options.get("global_fragile_n_changes_threshold") or 10),
                             transition=RP.rule_transition(trees[target], search, names))
    leaf = {q["rule_id"]: q for q in r["factual_rules"]}
    r["tree_paths"] = [{"factual_leaf": leaf[c["factual_rule_id"]]["leaf_id"], "counterfactual_leaf": leaf[c["counterfactual_rule_id"]]["leaf_id"],
                        "factual_rule": c["factual_rule"], "counterfactual_rule": c["counterfactual_rule"],
                        "changes": c["example"]["changes"]} for c in r["counterfactual_rules"]]
    r.update(_runtime_tree_model=trees[target], class_names=classes, immutable=[names[j] for j in sorted(search.frozen)])
    r["narrative"] = translate_text(r["narrative"]) + (T(" Só se listam transições que pelo menos um caso de treino consegue fazer com as restrições; a coluna «Alterações» "
                         "mostra esse caso. Imutáveis: {0}. Regras da própria árvore, não uma relação causal.\n\n",
                         ', '.join(r['immutable']) or T('nenhum'))
                       + "\n".join(T("{0} (suporte {1}): {2}", q['rule_id'], _pct(q['support']), rule_text(q['text'])) for q in r["factual_rules"]))
    return r


def transfer_session(outcome, options: Mapping[str, Any]) -> Dict[str, Any]:
    """Transferência com o Oracle congelado e as árvores já avaliadas: Trepan-Original × árvore escolhida no painel. Não treina nada."""
    from core.v4.owl_counterfactuals import blocks_from_encoding, missing_indicators
    ctx, names, enc = outcome.context, list(outcome.feature_names), outcome.encoding or {}
    trees, target, extra = _requested(outcome, options)
    original = TREE_NAMES["trepan_original"]
    if target == original:
        target = next((TREE_NAMES[a] for a in ("base_v4", "as_trepan", "o_soft_ll", "trepan_reloaded") if TREE_NAMES[a] in trees), original)
    if original not in trees or target == original:
        raise ValueError(T("A transferência compara o Trepan-Original com outra árvore TREPAN, que não existe neste resultado."))
    sem = ctx.semantics if options.get("validate_ontology", True) else None
    column = {n: j for j, n in enumerate(names)}
    discrete = {column[str(n)] for n, o in zip(enc.get("encoded_feature_names") or [], enc.get("origins") or [])
                if str(n) in column and (o.get("kind") != "numeric" or o.get("role") == "missing_indicator")}
    blocks = blocks_from_encoding(enc, names)
    fixed = discrete | {j for b in blocks for j in b} | set(extra) | set(sem.immutable if sem is not None else ())
    return {"tree_a": trees[original], "tree_b": trees[target], "tree_b_label": target, "mlp_oracle": ctx.oracle, "X_train_enc": ctx.X_train,
            "transformed_feature_names": names, "semantics": sem, "ontology_active": sem is not None and sem.source == "owl", "extra_immutable": extra,
            "blocks": blocks, "missing": missing_indicators(enc, names), "perturb_fixed": sorted(fixed)}


class NaturalExplanationDialog(QDialog):
    """7c: regras Se–Então–Exceção de uma árvore e explicação de uma instância. Só apresenta texto do núcleo."""

    def __init__(self, outcome, parent=None):
        super().__init__(parent)
        self.outcome, self.trees = outcome, explainable_trees(outcome)
        self.extra_views = dict(getattr(outcome, "extra_views", None) or {})
        self.trees.update({label: view.tree for label, view in self.extra_views.items()})
        self.setWindowTitle(T("Explicações em linguagem natural"))
        self.resize(900, 640)
        layout, bar = QVBoxLayout(self), QHBoxLayout()
        self.tree_combo, self.instance_spin = QComboBox(), QSpinBox()
        self.tree_combo.addItems(list(self.trees))
        self.tree_combo.setCurrentIndex(max(0, self.tree_combo.count() - 1))
        self.instance_spin.setRange(0, len(outcome.dataset_X) - 1)
        for label, widget in ((T("Árvore"), self.tree_combo), (T("Instância"), self.instance_spin)):
            bar.addWidget(QLabel(label))
            bar.addWidget(widget)
        bar.addStretch(1)
        layout.addLayout(bar)
        self.instance_text, self.rules_text = QPlainTextEdit(), QPlainTextEdit()
        tabs = QTabWidget()
        for widget, title in ((self.instance_text, T("Esta instância")), (self.rules_text, T("Regras da árvore"))):
            widget.setReadOnly(True)
            tabs.addTab(widget, title)
        layout.addWidget(tabs)
        close = QPushButton(T("Fechar"))
        close.clicked.connect(self.accept)
        layout.addWidget(close)
        self.tree_combo.currentIndexChanged.connect(lambda _i: self.refresh())
        self.instance_spin.valueChanged.connect(lambda _i: self._refresh_instance())
        self.refresh()

    def _view(self, name: str):
        """(matriz, nomes das colunas, previsão do Oracle) da árvore escolhida."""
        view = self.extra_views.get(name)
        if view is not None:
            return view.X, view.feature_names, view.predict
        return self.outcome.dataset_X, self.outcome.feature_names, self.outcome.context.oracle.predict

    def refresh(self) -> None:
        name = self.tree_combo.currentText()
        self.rules_text.setPlainText(T("As regras dão sempre a mesma previsão que a árvore.\n\n")
                                     + rules_shown(self.trees[name], self._view(name)[1], self.outcome.class_names))
        self._refresh_instance()

    def _refresh_instance(self) -> None:
        from core.v4.natural_explanations import class_label
        o, name = self.outcome, self.tree_combo.currentText()
        X, names, predict = self._view(name)
        x, tree = np.asarray(X[self.instance_spin.value()], dtype=float), self.trees[name]
        text = instance_shown(tree, x, names, o.class_names)
        row = x.reshape(1, -1)
        oracle = np.asarray(predict(row))[0]
        text += T("\n\nO Oracle prevê a classe {0}.", class_label(oracle, o.class_names))
        conformal = getattr(o, "conformal", None)
        if conformal is not None and name == TREE_NAMES["base_v4"]:
            labels = [class_label(c, o.class_names) for c in conformal.predict_sets(row, tree.predict(row))[0]]
            text += T("\nConjunto conformal (cobertura pretendida {0:.0f}%): {{{1}}}.", 100 * (1 - conformal.alpha), ', '.join(labels))
        self.instance_text.setPlainText(text)


class PanelTask(QThread):
    """Um cálculo do painel fora do fio da janela. ``fn`` recebe ``tick``, que lança ``InterruptedError`` depois de um pedido de cancelamento."""

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn, self.result, self.error, self._cancelled = fn, None, None, False

    def request_cancel(self) -> None:
        self._cancelled = True

    def tick(self) -> None:
        if self._cancelled:
            raise InterruptedError("cancelado")

    def run(self) -> None:
        try:
            self.result = self.fn(self.tick)
            self.tick()
        except Exception as exc:  # noqa: BLE001 - mostra-se na janela, em vez de terminar a aplicação
            self.result, self.error = None, exc


# Dependem do MLP ou da cache do modo interativo: no modo v4 nunca funcionam, por isso não aparecem.
INTERACTIVE_ONLY = ("btn_generate_explanation", "btn_improve_surrogate", "training_mode_combo", "training_cache_checkbox", "v31_checkbox")


class ReloadedV4ModeMixin:
    """Parte da ``BiuriApp`` que serve o modo v4 e as explicações dos dois modos AS-TREPAN."""

    def _build_v4_options(self) -> QWidget:
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.v4_checkboxes = {}
        for flag in V4_FLAGS:
            c = QCheckBox(tr(f"v4.{flag}.label"))
            c.setChecked(False)
            c.setStyleSheet("font-size: 12px; font-weight: normal;")
            c.setToolTip(tr(f"v4.{flag}.tip"))
            c.setAccessibleName(tr(f"v4.{flag}.label"))
            layout.addWidget(c)
            self.v4_checkboxes[flag] = c
        self.v4_options_box = box
        box.setVisible(False)
        return box

    def _in_v4_mode(self) -> bool:
        return self._get_execution_mode() is ExecutionMode.TREPAN_RELOADED_V4

    def _refresh_v4_options(self) -> None:
        box = getattr(self, "v4_options_box", None)
        if box is not None:
            box.setVisible(self._in_v4_mode())
        for name in INTERACTIVE_ONLY:
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setVisible(not self._in_v4_mode())
        for name in ("btn_export_model", "btn_save_session"):                            # só servem os resultados destes dois modos
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setVisible(self._get_execution_mode() in (ExecutionMode.TREPAN_RELOADED_V4, ExecutionMode.AS_TREPAN_EXPERIMENTAL))

    def export_model_action(self) -> None:
        """Grava um dos modelos do resultado como programa Python, JSON ou SQL; o núcleo confirma as previsões antes de gravar."""
        from core.exporters import export_model, exportable_arms
        if not self._require_current_models(T("exportar o modelo")):
            return
        outcome = self.as_trepan_outcome
        if outcome is None and results_kind(self):                    # houve treino, mas noutro modo
            QMessageBox.information(self, tr("export.model_title"), tr("action.disabled.outcome_modes_only"))
            return
        labels = {} if outcome is None else {dict(TREE_NAMES, c45="C4.5").get(arm, arm): arm for arm in exportable_arms(outcome)}
        if not labels:
            QMessageBox.information(self, tr("export.model_title"), tr("export.no_tree"))
            return
        names = list(labels)
        main = next((i for i, n in enumerate(names) if labels[n] in ("base_v4", "as_trepan")), 0)
        label, ok = QInputDialog.getItem(self, tr("export.model_title"), tr("export.model_which"), names, main, False)
        if not ok:
            return
        path, selected = QFileDialog.getSaveFileName(self, tr("export.model_title"), f"modelo_{labels[label]}.py", tr("export.model_filter"))
        if not path:
            return
        fmt = next((f for f in ("json", "sql", "py") if f"*.{f}" in selected), "py")
        if os.path.splitext(path)[1].lower() in (".py", ".json", ".sql"):
            fmt = os.path.splitext(path)[1].lower().lstrip(".")
        else:
            path = f"{path}.{fmt}"
        try:
            info = export_model(outcome, labels[label], path, name=label, fmt=fmt)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, tr("export.model_title"), translate_text(exc))
            return
        self._set_status(tr("export.model_done", path=info["path"], rows=info["checked_rows"]))

    def _training_stages(self) -> List[tuple]:
        """[(etapa, texto)] pela ordem em que o executor as faz; só entram as que vão correr."""
        from core.run_progress import EXTRAS, ORACLE, TUNING
        stages = [(ORACLE, tr("progress.stage.oracle")), (TUNING, tr("progress.stage.tuning")), ("c45", "C4.5"), ("trepan_original", "Trepan-Original")]
        if not self._in_v4_mode():
            return stages + [("o_soft_ll", "O_soft+LL"), ("as_trepan", "AS-TREPAN")]
        o = self._selected_v4_options()
        stages.append(("base_v4", TREE_NAMES["base_v4"]))
        if o.owl_oblique:
            stages.append(("v4_owl", TREE_NAMES["v4_owl"]))
        if o.conformal or o.anchored or o.hybrid_teacher or o.semantic_enrichment:
            stages.append((EXTRAS, tr("progress.stage.extras")))
        return stages

    def _selected_v4_options(self):
        from core.reloaded_v4 import ReloadedV4Options
        on = {f: c.isChecked() for f, c in self.v4_checkboxes.items()}
        return ReloadedV4Options(semantic_enrichment=self.semantic_enrichment_checkbox.isChecked(), **on)

    def _v4_ontology_problem(self) -> str:
        """Motivo para não lançar o treino, ou texto vazio."""
        if self._selected_v4_options().needs_ontology and not getattr(self, "loaded_ontology_path", None):
            return T("As opções com OWL (3b, professor híbrido e enriquecimento semântico) exigem uma ontologia carregada.")
        return ""

    def _as_dataset(self):
        """(dataset, classes, auditoria EC11) a partir dos dados carregados — igual nos dois modos AS-TREPAN."""
        from core.as_trepan import dataset_from_table
        X, y = self._get_original_xy()
        meta, names = getattr(self, "arff_meta", None) or {}, self._get_original_feature_names()
        declared = {str(a.get("name")): a.get("type") for a in (meta.get("attributes") or []) if isinstance(a, dict) and str(a.get("name")) in names}
        return dataset_from_table(X, y, names, str(meta.get("file_name") or "dataset"), declared_types=declared or None)

    def _execute_reloaded_v4_pipeline(self, progress_fn=None):
        from core.reloaded_v4 import run_reloaded_v4
        problem = self._v4_ontology_problem()
        if problem:
            raise ValueError(problem)
        dataset, class_names, encoding = self._as_dataset()
        if progress_fn:
            progress_fn("init", 5, "Trepan-Reloaded (v4)")
        outcome = run_reloaded_v4(dataset, getattr(self, "loaded_ontology_path", None) or None, seed=int(getattr(self, "benchmark_seed", 42)),
                                  oracle=self._selected_oracle_builder(), options=self._selected_v4_options(), encoding=encoding)
        outcome.class_names, outcome.dataset_X = class_names, dataset.X
        if progress_fn:
            progress_fn("done", 100, T("Trepan-Reloaded (v4) concluído"))
        return outcome

    def _v4_title(self, outcome) -> str:
        return T("Trepan-Reloaded (v4) · Oracle {0} · seed {1} · observed_only", outcome.oracle, outcome.seed)

    # ---------------------------------------------------------------- explicações (modos v3.4.x e v4)
    def _explanation_outcome(self):
        """Resultado que as explicações leem: o dos modos AS-TREPAN ou a vista do resultado SCIENTIFIC / BENCHMARK."""
        if getattr(self, "as_trepan_outcome", None) is not None:
            return self.as_trepan_outcome
        outcome = getattr(self, "benchmark_outcome", None)
        return None if getattr(self, "benchmark_view", None) is None else getattr(outcome, "explanation", None)

    def _as_explanations_available(self) -> bool:
        o = self._explanation_outcome()
        return o is not None and getattr(o, "context", None) is not None and getattr(o, "dataset_X", None) is not None and bool(explainable_trees(o))

    def _configure_as_counterfactual_panel(self) -> None:
        o = self._explanation_outcome()
        ready = self._as_explanations_available()
        names: List[str] = list(explainable_trees(o)) if ready else []
        self.counterfactual_tab.configure(n_instances=len(o.dataset_X) if ready else 0, class_labels=dict(enumerate(o.class_names)) if ready else {},
                                          available_models=names, dataset_name=(self.arff_meta or {}).get("file_name", T("dataset carregado")), plausible_only=True)

    def _compute_for_panel(self, payload, options, label) -> dict:
        """Corre ``payload`` em segundo plano e espera sem bloquear a janela. Devolve {} se falhar, for cancelado ou o modelo mudar entretanto."""
        self.content_tabs.setCurrentWidget(self.counterfactual_tab)
        if self._warn_if_busy(T("calcular contrafactuais")):
            return {}
        outcome, loop = self._explanation_outcome(), QEventLoop()
        task = PanelTask(lambda tick: payload(outcome, options, tick), self)
        dlg = QProgressDialog(label, T("Cancelar"), 0, 0, self)
        dlg.setWindowTitle(T("Contrafactuais"))
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(500)                                    # cálculos rápidos não mostram diálogo
        dlg.canceled.connect(task.request_cancel)
        task.finished.connect(loop.quit)
        self._cf_worker = task                                         # as outras ações e o fecho da janela já respeitam este trabalho
        self.counterfactual_tab.set_busy(True)
        try:
            task.start()
            loop.exec()
            task.wait()
        finally:
            self._cf_worker = None
            dlg.canceled.disconnect()
            dlg.close()
            dlg.deleteLater()
            task.deleteLater()
            self.counterfactual_tab.set_busy(False)
        if isinstance(task.error, InterruptedError):
            self._set_status(T("Cálculo cancelado."))
        elif isinstance(task.error, ValueError):
            QMessageBox.warning(self, T("Contrafactuais"), translate_text(task.error))
        elif task.error is not None:
            QMessageBox.critical(self, T("Contrafactuais"), T("O cálculo falhou: {0!r}", task.error))
        return task.result if task.result is not None and self._explanation_outcome() is outcome else {}

    def _run_as_counterfactual(self, options=None) -> dict:
        result = self._compute_for_panel(counterfactual_payload, dict(options or self.counterfactual_tab.options()), T("A procurar contrafactuais…"))
        if not result:
            return {}
        self.counterfactual_tab.display_result(result)
        self._set_status(T("Contrafactuais de {0}: {1} candidatos", result['target_model'], len(result['candidates'])))
        return result

    def _run_as_global_rules(self, options) -> None:
        result = self._compute_for_panel(global_rules_payload, dict(options), T("A calcular as regras globais e as transições possíveis…"))
        if not result:
            return
        self.counterfactual_tab.display_result(result)
        self._set_status(T("Regras de {0}: {1} regras, {2} transições", result['target_model'], len(result['factual_rules']), len(result['counterfactual_rules'])))

    def _show_as_counterfactual_tree(self, options) -> None:
        """«Construir árvore CF» nestes modos: não se treina outra árvore; mostra-se a avaliada com os dois caminhos."""
        result = self._run_as_counterfactual(options)
        if result.get("tree_paths"):
            self._visualize_as_paths(result)

    def _as_transfer_session(self, options) -> dict:
        return dict(transfer_session(self._explanation_outcome(), options), dataset_name=(self.arff_meta or {}).get("file_name", T("dataset carregado")))

    def _visualize_as_paths(self, result) -> None:
        from gui.biuri_app_complete import TreeVisualizationWidget
        row = min(int(result.get("selected_row") or 0), len(result["tree_paths"]) - 1)
        path, name = result["tree_paths"][row], str(result["target_model"])
        viz = TreeVisualizationWidget(tree_model=result["_runtime_tree_model"], feature_names=result["feature_names"], class_names=result["class_names"],
                                      dataset_name=(self.arff_meta or {}).get("file_name", "dataset"), primary_tree_label=name)
        viz.tree_widget.compare_paths(path["factual_leaf"], path["counterfactual_leaf"])
        same = path["factual_leaf"] == path["counterfactual_leaf"]
        moved = "; ".join(f"{q['feature']}: {q['original']:.4g} → {q['counterfactual']:.4g}" for q in path["changes"])
        header = QLabel(T("<b>{0}: caminho contrafactual {1} de {2}</b><br><b>Alteração:</b> {3}<br><b>Antes:</b> {4}<br><b>Depois:</b> {5}",
                          escape(name), row + 1, len(result['tree_paths']), escape(moved), escape(path['factual_rule']), escape(path['counterfactual_rule']))
                        + (T("<br><i>Os dois caminhos acabam na mesma folha linear: muda o lado da equação dessa folha.</i>") if same else ""))
        header.setTextFormat(Qt.TextFormat.RichText)
        header.setWordWrap(True)
        header.setObjectName("cf_paths_header")
        header.setContentsMargins(10, 8, 10, 4)
        header.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout = self.visualization_tab.layout()
        for i in reversed(range(layout.count())):
            widget = layout.itemAt(i).widget()
            if widget is not None:
                widget.setParent(None)
        layout.addWidget(header)
        layout.addWidget(viz, 1)
        self.tree_widget = viz
        self.content_tabs.setCurrentWidget(self.visualization_tab)
        self._set_status(T("{0}: caminho contrafactual na aba Visualização.", name))

    def _show_benchmark_explanation(self) -> None:
        """«Gerar explicação» no SCIENTIFIC / BENCHMARK: regras das árvores avaliadas. Não treina outro MLP."""
        from gui.result_presenter import SCIENTIFIC, render_text
        view, result = self._explanation_outcome(), self.benchmark_outcome.result

        def write() -> str:                                          # volta a escrever-se se o idioma mudar
            parts = [render_text(result, SCIENTIFIC)]
            if view is not None:
                parts += ["", T("Explicação: regras das árvores avaliadas neste benchmark (nada foi treinado de novo).")]
                trees = [(label, tree, view.feature_names) for label, tree in explainable_trees(view).items()]
                trees += [(label, v.tree, v.feature_names) for label, v in (getattr(view, "extra_views", None) or {}).items()]
                for label, tree, names in trees:
                    parts += ["", f"{label}:", rules_shown(tree, names, view.class_names)]
            return "\n".join(parts)

        self.show_results(composed(write))
        self.explanation_generated = True

    def _show_as_natural_explanations(self) -> None:
        self.natural_dialog = NaturalExplanationDialog(self._explanation_outcome(), self)
        self.natural_dialog.exec()
