"""Métricas do modo SCIENTIFIC / BENCHMARK para o separador «Métricas»: só reformata números JÁ calculados pelo pipeline científico.

A interface nunca recalcula (sem sklearn, sem predict/fit): o oráculo, o split e o teste são os do pipeline que produziu o ``report``.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

from gui.i18n import composed, T, Texts


def _precision_block(m: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if not m:
        return None
    return {"accuracy": m.get("accuracy"), "balanced_accuracy": m.get("balanced_accuracy"), "precision_macro": m.get("precision_macro"),
            "recall_macro": m.get("recall_macro"), "f1_macro": m.get("macro_f1")}


def comparison_results_from_report(report: Mapping[str, Any], oracle_id: Optional[str] = None) -> Dict[str, Any]:
    """``report["evaluation"]["models"]`` -> estrutura ``comparison_results`` esperada pelo separador de métricas."""
    models = (report.get("evaluation") or {}).get("models") or {}
    reference = T("MLP congelado (oracle_id={0})", str(oracle_id)[:8]) if oracle_id else T("MLP congelado")
    keys = {"mlp": "mlp_original", "mlp_ontological": "mlp_semantic", "trepan_original": "original", "trepan_reloaded": "reloaded",
            "c45_j48": "c45_native"}
    precision = {gui_key: block for gui_key, src in keys.items() if (block := _precision_block(models.get(src)))}
    fidelity: Dict[str, Any] = {}
    for gui_key, src, space in (("trepan_original", "original", "original"), ("trepan_reloaded", "reloaded", "reloaded"), ("c45_j48", "c45_native", "original")):
        m = models.get(src) or {}
        if m.get("oracle_fidelity") is not None:
            fidelity[gui_key] = {"overall_fidelity": m["oracle_fidelity"], "fidelity_reference": reference, "feature_space": space}
    return {"precision": precision, "fidelity": fidelity,
            "model_info": {"n_test_samples": (report.get("manifest") or {}).get("test_rows"), "source": "scientific_benchmark_pipeline",
                           "oracle_id": oracle_id}}


# ---------------------------------------------------------------- modo AS-TREPAN v3.4.2 (experimental)
AS_TREPAN_DISPLAY = (("mlp", "mlp_original", "MLP Original"), ("trepan_original", "trepan_original", "Trepan-Original"),
                     ("c45_j48", "c45", "C4.5-Nativo"), ("o_soft_ll", "o_soft_ll", "O_soft+LL"), ("as_trepan", "as_trepan", "AS-TREPAN"))
_DECISIONS = Texts({"reloaded": "aceite pela porta D1 (saída = AS-TREPAN)",
              "fallback_gate": "rejeitado pela porta D1 (saída = O_soft+LL)",
              "fallback_ineligible": "ontologia não alinhada com os dados, z < 2 (saída = O_soft+LL, sem porta)"})


def comparison_results_from_as_trepan(metrics: Mapping[str, Mapping[str, Any]], oracle: str) -> Dict[str, Any]:
    """Métricas JÁ calculadas por ``core.as_trepan.run_as_trepan`` -> ``comparison_results`` do separador de métricas (sem recálculo)."""
    reference = T("MLP congelado ({0})", oracle)
    precision: Dict[str, Any] = {}
    fidelity: Dict[str, Any] = {}
    for gui_key, arm, _label in AS_TREPAN_DISPLAY:
        m = metrics.get(arm)
        if not m:
            continue
        precision[gui_key] = {"accuracy": m.get("accuracy"), "balanced_accuracy": m.get("balanced_accuracy"),
                              "precision_macro": m.get("precision_macro"), "recall_macro": m.get("recall_macro"), "f1_macro": m.get("macro_f1")}
        if arm != "mlp_original" and m.get("fidelity") is not None:
            fidelity[gui_key] = {"overall_fidelity": m["fidelity"], "fidelity_reference": reference, "feature_space": "original"}
    n_test = next((m.get("n_test") for m in metrics.values() if m and m.get("n_test") is not None), None)
    return {"precision": precision, "fidelity": fidelity,
            "model_info": {"n_test_samples": n_test, "source": "as_trepan_v342_experimental", "oracle_builder": oracle}}


def _pct(v) -> str:
    return "N/D" if v is None else f"{100.0 * float(v):.1f}%"


def as_trepan_summary_text(metrics: Mapping[str, Mapping[str, Any]], *, oracle: str, seed: int,
                           skipped: Sequence[Mapping[str, Any]] = (), class_names: Sequence[str] = (),
                           encoding: Optional[Mapping[str, Any]] = None, class_counts: Optional[Mapping[str, int]] = None) -> str:
    """Resumo textual (só reformata). A comparação ontológica justa é AS-TREPAN vs O_soft+LL (mesmas camadas não ontológicas)."""
    lines = [T("🧪 AS-TREPAN v3.4.2 (experimental) — core/as_trepan.py, o mesmo código da campanha DEV v3.4.2"),
             T("Oracle: {0} · seed {1} · partição única holdout 75/25 · estado observed_only (não é evidência estatística).", oracle, seed)]
    if class_names:
        lines.append(T("Classes: {0}", ', '.join(map(str, class_names))))
    counts = [int(v) for v in (class_counts or {}).values() if int(v) > 0]
    if len(counts) >= 2:
        ratio = max(counts) / min(counts)
        note = (T(" — desequilibrado (≥ 3:1): o Oracle factory_balanced sobre-amostra o treino do MLP; é o MESMO Oracle para todos os modelos "
                "(no confirmatório o Oracle é fixado antes dos resultados)")) if ratio >= 3.0 else ""
        lines.append(T("Desequilíbrio das classes: {0:.1f}:1 (maioritária/minoritária){1}.", ratio, note))
    if encoding:
        miss = encoding.get("missing_per_attribute") or {}
        lines.append(T("Codificação EC11 por dicionário ({0}): {1} colunas a partir de {2} atributos; faltas por atributo: {3} (valor "
                       "constante + indicador; sem estatísticas aprendidas).",
                       encoding.get('dictionary_source'), len(encoding.get('encoded_feature_names') or []), len({o['source_column'] for o in encoding.get('origins') or []}), dict(miss) if miss else T('nenhuma')))
    lines.append("")
    lines.append(composed(lambda: f"{T('Modelo'):<16}{'Accuracy':>10}{'Precision':>11}{'Bal.Acc':>9}{'Macro-F1':>10}{'Fidelity':>12}{T('Nós'):>6}"))
    for _gui, arm, label in AS_TREPAN_DISPLAY:
        m = metrics.get(arm)
        if not m:
            continue
        fid = "—" if arm == "mlp_original" else _pct(m.get("fidelity"))
        nodes = m.get("ll_node_count") if m.get("ll_node_count") is not None else m.get("node_count")
        lines.append(f"{label:<16}{_pct(m.get('accuracy')):>10}{_pct(m.get('precision_macro')):>11}{_pct(m.get('balanced_accuracy')):>9}"
                     f"{_pct(m.get('macro_f1')):>10}{fid:>12}{'' if nodes is None else int(nodes):>6}")
    a = metrics.get("as_trepan") or {}
    if a:
        dec = a.get("v34_decision")
        lines += ["", T("Decisão do AS-TREPAN: {0}", _DECISIONS.get(dec, dec))]
        if a.get("v34_z") is not None:
            lines.append(T("  z(O, D) = {0:.3f} (elegível se ≥ 2)", float(a['v34_z'])) +
                         (T(" · LCB da porta = {0:+.4f} (aceita se > 0)", float(a['v34_gate_lcb'])) if a.get("v34_gate_lcb") is not None else ""))
        if a.get("ll_linear_leaves") is not None:
            lines.append(T("  Folhas lineares: {0} ({1} parâmetros)", int(a['ll_linear_leaves']), int(a.get('ll_linear_params') or 0)))
        o = metrics.get("o_soft_ll") or {}
        if o.get("accuracy") is not None and a.get("accuracy") is not None:
            lines.append(T("  Parte ontológica (AS-TREPAN − O_soft+LL): Δaccuracy {0:+.1f} pp, Δfidelity {1:+.1f} pp",
                           100 * (a['accuracy'] - o['accuracy']), 100 * ((a.get('fidelity') or 0) - (o.get('fidelity') or 0))))
    if skipped:
        lines += ["", T("Braços não executados: ") + "; ".join(f"{s.get('arm')}: {s.get('reason')}" for s in skipped)]
    lines += ["", T("Nota: ganhos de AS-TREPAN sobre o Original canónico incluem camadas NÃO ontológicas (O_soft, folhas lineares) que também "
              "existem do lado O_soft+LL; só a diferença para O_soft+LL é atribuível à ontologia.")]
    return "\n".join(lines)
