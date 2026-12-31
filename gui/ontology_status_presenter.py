"""Apresentação textual, sem dependência de Qt, do estado ontológico."""
from __future__ import annotations

from typing import Any, Dict, Optional

from core.ontology_stage_status import build_ontology_stage_status

from gui.i18n import T


def _pct(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value) * 100:.1f}%".replace(".", ",")
    except (TypeError, ValueError):
        return "N/A"


def _num(value: Any, ndigits: int = 4) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{ndigits}f}".replace(".", ",")
    except (TypeError, ValueError):
        return "N/A"


def build_semantic_diagnostics_text(
    quality_report: Optional[Dict[str, Any]],
    enrichment_report: Optional[Dict[str, Any]],
) -> str:
    """Painel completo: ontologia, features semânticas, validação do MLP e TREPAN.

    Nunca mostra apenas o veredicto: cada decisão vem com a causa e os números.
    """
    quality = dict(quality_report or {})
    rep = dict(enrichment_report or {})
    metrics = dict(quality.get("metrics") or {})
    stages = dict(rep.get("stages") or {})
    state = build_ontology_stage_status(quality_report, {}, rep)
    reasoner = dict(rep.get("reasoner") or quality.get("reasoner") or {})
    tbox = ((metrics.get("knowledge_split") or {}).get("tbox")) or {}
    richness = metrics.get("semantic_richness") or {}

    if reasoner.get("reasoner_used") or reasoner.get("executed"):
        verdict = "CONSISTENTE" if reasoner.get("consistent") else "INCONSISTENTE"
        reasoner_line = (
            T("{0} ({1} s, {2} axiomas inferidos)", verdict, _num(reasoner.get('duration_seconds'), 2), reasoner.get('inferred_axioms_count', 0))
        )
    else:
        reasoner_line = T("NÃO EXECUTADO — fallback: ") + str(reasoner.get("fallback") or T("axiomas explícitos"))

    lines = [
        "ONTOLOGIA",
        T("   Estado estrutural: {0}", state['ontology_structural_status']),
        T("   Reasoner: {0}", reasoner_line),
        T("   ARFF ↔ OWL: {0} / {1} ({2}) — estado do mapeamento: {3}",
          state['mapped_features'], state['total_features'], _pct(state['feature_coverage']), state['mapping_status']),
        T("   Ambíguos: {0} | colisões: {1} | razão genérica: {2}",
          metrics.get('ambiguous_matches', 'N/A'), metrics.get('entity_collisions', 'N/A'), _pct(metrics.get('generic_match_ratio'))),
        T("   TBox: {0} classes, {1} propriedades de dados, {2} de objeto",
          tbox.get('classes', 'N/A'), tbox.get('datatype_properties', 'N/A'), tbox.get('object_properties', 'N/A')),
        T("   ABox: {0}", state['abox_status']),
        T("   Riqueza semântica: {0}", richness.get('level', 'N/A'))
        + (f" ({', '.join(richness.get('knowledge_sources') or []) or T('só taxonomia')})" if richness else ""),
    ]
    novelty = stages.get("B_novelty") or {}
    screening = stages.get("C_screening") or {}
    if novelty:
        removed = {k[8:]: v for k, v in novelty.items() if k.startswith("removed_") and v}
        lines += [
            "",
            T("FEATURES SEMÂNTICAS"),
            T("   Geradas: {0}", novelty.get('generated', 'N/A')),
            T("   Removidas: ") + (", ".join(f"{k}={v}" for k, v in removed.items()) or T("nenhuma")),
            T("   Retidas (novidade): {0} (OWL: {1}, estatísticas: {2})",
              novelty.get('retained', 'N/A'), novelty.get('retained_ontology_knowledge', 'N/A'), novelty.get('retained_statistical', 'N/A')),
            T("   Estáveis: {0}", len(screening.get('stable_features') or [])),
            T("   Selecionadas: {0}", len(rep.get('selected_semantic_features') or [])),
        ]
    cmp = stages.get("D_mlp_comparison")
    if cmp:
        base, onto, delta = cmp["base"], cmp["with_owl"], cmp["delta"]
        ci = cmp.get("utility_gain_ci") or [None, None]
        lines += ["", T("VALIDAÇÃO SEMÂNTICA DO MLP"), f"   {'':24}{'Base':>10}{'+ OWL':>10}{'Δ':>10}"]
        for label, key in (("Accuracy", "accuracy"), ("Balanced Accuracy", "balanced_accuracy"),
                           ("Macro-F1", "macro_f1"), (T("Recall macro"), "recall_macro"),
                           (T("Recall minoritária"), "minority_recall"), (T("Precisão macro"), "precision_macro")):
            lines.append(f"   {label:24}{_num(base[key], 3):>10}{_num(onto[key], 3):>10}{_num(delta[key], 3):>10}")
        lines += [
            f"   {T('Utilidade'):24}{_num(base['utility'], 3):>10}{_num(onto['utility'], 3):>10}"
            f"{_num(cmp['utility_gain'], 3):>10}",
            T("   Ganho líquido: {0} (IC {1}: [{2}; {3}])", _num(cmp['utility_gain'], 4), _pct(cmp.get('confidence')), _num(ci[0], 4), _num(ci[1], 4)),
        ]
    if rep:
        lines += ["", T("   Decisão: {0}", rep.get('decision')), T("   Causa: {0}", rep.get('decision_reason'))]
    lines += [
        "",
        T("SEMÂNTICA PARA O TREPAN"),
        T("   Disponível: {0} ({1})", 'SIM' if state['semantic_trepan_available'] else T('NÃO'), state['semantic_trepan_reason']),
        T("   Relações inferidas pelo reasoner: {0}", reasoner.get('inferred_axioms_count', 'N/A')),
        T("   Conhecimento ontológico explorável: {0}", 'SIM' if rep.get('ontology_knowledge_available_for_trepan') else T('NÃO / N/A')),
        T("   MLP com OWL aceite: {0} (independente da disponibilidade para o TREPAN)", 'SIM' if state['semantic_mlp_accepted'] else T('NÃO')),
    ]
    return "\n".join(lines)


def build_ontology_status_text(
    quality_report: Optional[Dict[str, Any]],
    acceptance: Optional[Dict[str, Any]],
    *,
    selected_oracle_label: str = "MLP Original",
    enrichment_report: Optional[Dict[str, Any]] = None,
) -> str:
    acc = dict(acceptance or {})
    state = build_ontology_stage_status(quality_report, acc, enrichment_report)
    mapped = state["mapped_features"]
    total = state["total_features"]
    coverage = state["feature_coverage"]

    quality_label = T("VÁLIDA") if state["ontology_quality_accepted"] else "REJEITADA"
    feature_label = (
        "ACEITE" if state["ontology_feature_engineering_accepted"] else T("NÃO ACEITE")
    )
    trepan_label = T("DISPONÍVEL") if state["trepan_semantic_use_allowed"] else T("INDISPONÍVEL")
    oracle_label = "ACEITE" if state["oracle_gate_accepted"] else T("NÃO ACEITE")

    lines = [
        T("🔬 Validação ontológica e do professor (apenas desenvolvimento):"),
        T("   Ontologia estrutural: {0} [{1}]", quality_label, state['ontology_quality_status']),
        T("   Mapeamento OWL: {0}/{1} ({2})", mapped, total, _pct(coverage)),
        T("   Enriquecimento de features para o MLP: {0}", feature_label),
        T("   Gate de utilidade OOF: {0}", state['semantic_utility_status']),
        T("   Gate do professor ontológico: {0}", oracle_label),
        T("   Uso semântico no TREPAN Reloaded: {0}", trepan_label),
        T("   Accuracy MLP Original: {0}", _pct(acc.get('accuracy_original'))),
        T("   Accuracy professor selecionado: {0}", _pct(acc.get('accuracy_onto'))),
        T("   Balanced Accuracy MLP Original: {0}", _pct(acc.get('balanced_accuracy_original'))),
        T("   Balanced Accuracy professor selecionado: {0}", _pct(acc.get('balanced_accuracy_onto'))),
        T("   Macro-F1 MLP Original: {0}", _pct(acc.get('f1_original'))),
        T("   Macro-F1 professor selecionado: {0}", _pct(acc.get('f1_onto'))),
        T("   Ganho Balanced Accuracy: {0}", _pct(acc.get('balanced_accuracy_gain'))),
        T("   Professor contém sinal OWL: {0}", T('Sim') if state['teacher_has_ontology'] else T('Não')),
        T("   Oráculo selecionado: {0}", selected_oracle_label or 'MLP Original'),
    ]
    semantic = acc.get("feature_selection") or {}
    baseline = semantic.get("baseline") or {}
    candidate = semantic.get("selected_candidate") or {}
    if semantic:
        gate_estimator = semantic.get("gate_estimator") or {}
        fold_refit = semantic.get("fold_local_semantic_refit") or {}
        candidate_names = list(candidate.get("semantic_names") or [])
        preview = ", ".join(candidate_names[:6])
        if len(candidate_names) > 6:
            preview += f", ... (+{len(candidate_names) - 6})"
        lines.extend([
            T("   --- Diagnóstico do gate semântico ---"),
            T("   Modelo do gate: {0} [{1}]", gate_estimator.get('family', 'N/A'), gate_estimator.get('source', 'N/A')),
            T("   Refit das estatísticas OWL em cada fold: {0}", T('Sim') if fold_refit.get('enabled') else T('Não')),
            T("   Features OWL candidatas: {0}", len(semantic.get('candidate_semantic_names') or [])),
            T("   Melhor subconjunto OOF: {0}", len(candidate_names))
            + (f" [{preview}]" if preview else ""),
            T("   OOF MLP base — Acc: {0} | BA: {1} | Macro-F1: {2}",
              _pct(baseline.get('accuracy')), _pct(baseline.get('balanced_accuracy')), _pct(baseline.get('macro_f1'))),
            T("   OOF MLP + OWL — Acc: {0} | BA: {1} | Macro-F1: {2}",
              _pct(candidate.get('accuracy')), _pct(candidate.get('balanced_accuracy')), _pct(candidate.get('macro_f1'))),
            T("   Utilidade base: {0} | utilidade OWL: {1} | ganho líquido: {2}",
              _num(baseline.get('utility')), _num(candidate.get('utility')), _num(semantic.get('utility_gain'))),
        ])
    issues = state.get("quality_issues") or []
    if issues:
        lines.append(T("   Problemas da OWL: ") + " | ".join(map(str, issues)))
    if enrichment_report:
        lines.append("")
        lines.append(build_semantic_diagnostics_text(quality_report, enrichment_report))
    return "\n".join(lines)


__all__ = ["build_ontology_status_text", "build_semantic_diagnostics_text"]
