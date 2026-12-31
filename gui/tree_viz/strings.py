"""Textos da visualização de árvores (português; traduções em ``gui/locale``, ver ``gui.i18n``). Nenhum texto novo deve ficar disperso pelo renderer."""
from __future__ import annotations

from gui.i18n import T, set_language  # noqa: F401

_TEXT = {
    "pt": {
        "leaf": "Folha", "internal": "Nó interno", "node": "Nó", "edge": "Ramo",
        "no_tree": "Nenhuma árvore disponível.", "reason": "Motivo",
        "reason_untrained": "modelo não treinado, construção falhou ou árvore não gerada",
        "legend_internal": "Nó interno", "legend_leaf": "Folha", "legend_semantic": "S = split semântico",
        "legend_mofn": "m/n = regra m-of-n", "legend_onto": "onto: = feature ontológica",
        "legend_factual": "Caminho da instância", "legend_counterfactual": "Caminho contrafactual",
        "node_details": "DETALHES DO NÓ", "edge_details": "DETALHES DO RAMO",
        "node_id": "ID do nó", "depth": "Profundidade", "type": "Tipo", "samples": "Amostras",
        "split": "SPLIT", "feature_full": "Feature completa", "threshold": "Limiar",
        "split_type": "Tipo de split", "simple": "simples", "m_of_n": "m-of-n", "categorical": "categórico",
        "prediction": "PREVISÃO", "dominant_class": "Classe dominante", "class_distribution": "Distribuição de classes",
        "uncertainty_def": "Incerteza = entropia normalizada da distribuição de classes do nó (0 = puro, 1 = máxima mistura)",
        "confidence": "Confiança (prob. da classe dominante)", "entropy": "Entropia normalizada",
        "trepan_info": "INFORMAÇÃO TREPAN", "real_samples": "Amostras reais", "effective_samples": "Amostras efetivas (reais + sintéticas)", "synthetic_samples": "Amostras sintéticas",
        "queries": "Queries ao oráculo", "stop_reason": "Motivo de paragem",
        "reloaded_info": "INFORMAÇÃO RELOADED", "base_score": "Score base (estatístico)",
        "semantic_score": "Bónus semântico", "final_score": "Score final", "ontology_entity": "Entidade ontológica",
        "semantic_reason": "Razão semântica", "semantic_features": "Features semânticas",
        "rule_path": "CAMINHO DA REGRA", "if": "SE", "and": "E", "then": "ENTÃO classe",
        "true_when": "VERDADEIRO quando pelo menos {m} das {n} condições forem satisfeitas",
        "mofn_details": "Regra m-of-n", "conditions": "Condições",
        "parent": "Pai", "child": "Filho", "condition": "Condição", "branch": "Ramo",
        "samples_child": "Amostras que chegam ao filho", "no": "não", "yes": "sim",
        "hidden_notice": "A mostrar {shown} / {total} nós ({hidden} ocultos por filtro/colapso)",
        "tree_info": "Tamanho total: {nodes} nós ({leaves} folhas, {internal} internos) · Profundidade máxima: {depth}",
        "collapsed_more": "+ {n} nós",
        "viz_error": "TREE_VISUALIZATION_ERROR",
        "selected_tree": "Árvore selecionada",
        "search": "Procurar feature/nó", "no_results": "Sem resultados",
        "provenance": "Proveniência", "family": "Família ontológica",
        "linear_leaf": "FOLHA LINEAR MDL (AS-TREPAN v3.4-b)", "linear_short": "LIN",
        "then_linear": "ENTÃO modelo linear (softmax)", "linear_reference": "Classe de referência (logit 0)",
        "linear_rule_note": "Unidades originais das features; previsão = classe de maior probabilidade.",
    },
}


def tr(key: str, **kw) -> str:
    return T(_TEXT["pt"].get(key, key), **kw)


def portuguese_texts():
    return list(_TEXT["pt"].values())
