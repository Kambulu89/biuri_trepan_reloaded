"""Textos em português do explicador em linguagem natural (modo interativo).

``core/natural_language_explainer.py`` faz parte dos ficheiros congelados da Fase 4.4 e escreve em espanhol. Esta subclasse muda só as frases e o
reconhecimento das perguntas; regras, caminhos, confianças e exemplos são os do núcleo.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List

import numpy as np

from core.natural_language_explainer import NaturalLanguageExplainer

from gui.i18n import T, get_language, rule_text

QUESTIONS = ("Como funciona o modelo?", "Quando classifica o modelo como positivo?", "O que analisa o modelo?", "Porque foi esta amostra classificada assim?",
             "Qual é a regra mais importante?", "Quantas amostras analisou o modelo?", "Qual é a confiança desta decisão?",
             "Quais são as principais características analisadas?")
# Do mais específico para o mais geral: «Qual é a confiança…» é uma pergunta sobre confiança, não sobre a melhor regra.
_ROUTES = {
    "pt": (("confidence", ("confiança", "certeza", "precisão")), ("why", ("porque", "porquê", "por que", "motivo", "razão", "causa")),
           ("how_many", ("quantos", "quantas", "número", "contagem")), ("where", ("onde", "características", "variáveis")), ("when", ("quando", "condição", "critério")),
           ("which", ("qual", "quais", "melhor", "pior")), ("what", ("o que", "analisa", "considera")), ("how", ("como", "funciona", "processo"))),
    "es": (("confidence", ("confianza", "certeza", "precisión")), ("why", ("por qué", "porqué", "por que", "motivo", "razón", "causa")),
           ("how_many", ("cuántos", "cuántas", "cuantos", "cuantas", "número", "recuento")), ("where", ("dónde", "características", "variables")),
           ("when", ("cuándo", "cuando", "condición", "criterio")), ("which", ("cuál", "cuáles", "cual", "mejor", "peor")),
           ("what", ("qué", "analiza", "considera")), ("how", ("cómo", "como", "funciona", "proceso"))),
    "fr": (("confidence", ("confiance", "certitude", "précision")), ("why", ("pourquoi", "motif", "raison", "cause")),
           ("how_many", ("combien", "nombre")), ("where", ("où", "caractéristiques", "variables")), ("when", ("quand", "condition", "critère")),
           ("which", ("quel", "quelle", "meilleur", "pire")), ("what", ("que ", "qu'", "qu’", "analyse", "considère")), ("how", ("comment", "fonctionne", "processus"))),
    "en": (("confidence", ("confidence", "confident", "certain", "precision")), ("why", ("why", "reason", "cause")),
           ("how_many", ("how many", "number", "count")), ("where", ("where", "features", "variables")), ("when", ("when", "condition", "criteri")),
           ("which", ("which", "best", "worst", "most important")), ("what", ("what", "analyse", "analyze", "consider")), ("how", ("how", "work", "process"))),
}


class PortugueseExplainer(NaturalLanguageExplainer):
    def __init__(self, feature_names: List[str], class_names: List[str]):
        super().__init__(feature_names, class_names)
        self.templates = {
            "rule_summary": [T("Se {conditions}, então a previsão é «{prediction}»."), T("Quando {conditions}, o modelo classifica como «{prediction}».")],
            "path_explanation": [T("Para chegar a esta classificação, o modelo seguiu este caminho:")],
            "example_intro": [T("Por exemplo:")],
            "confidence_explanation": [T("O modelo tem {confidence:.0%} de confiança nesta decisão.")],
        }
        self.operator_mapping = {"le": T("é menor ou igual a"), "gt": T("é maior que"), "lt": T("é menor que"), "ge": T("é maior ou igual a"), "eq": T("é igual a"), "ne": T("é diferente de")}

    def _format_rule_text(self, rule: Dict[str, Any]) -> str:
        c = [rule_text(x) for x in rule["conditions"]]
        text = T(" e ").join([", ".join(c[:-1]), c[-1]] if len(c) > 1 else c) or T("não há condições")
        return random.choice(self.templates["rule_summary"]).format(conditions=text, prediction=rule["prediction"])

    def _format_path_step(self, step: Dict[str, Any], step_number: int) -> str:
        if step.get("test_text"):
            return T("Passo {0}: {1} → {2}", step_number, step["test_text"], T("sim") if step["condition"] == "sim" else T("não"))
        lower = step["condition"] in ("<=", "≤")
        return (T("Passo {0}: {1} ({2:.2f}) é menor ou igual a {3:.2f}", step_number, step["feature"], step["value"], step["threshold"]) if lower
                else T("Passo {0}: {1} ({2:.2f}) é maior que {3:.2f}", step_number, step["feature"], step["value"], step["threshold"]))

    def _generate_path_summary(self, path, prediction) -> str:
        return super()._generate_path_summary(path, prediction) if path else T("A amostra foi classificada diretamente como «{0}».", prediction)

    def _detect_extrapolation(self, sample) -> Dict[str, Any]:
        out = super()._detect_extrapolation(sample)
        if self.training_data is None:
            out["message"] = T("Dados de treino não disponíveis")
            return out
        outside = out["extrapolation_features"]
        out["warnings"] = []
        for i, name in enumerate(self.feature_names):
            if name in outside and i < len(sample):
                low, high = float(np.min(self.training_data[:, i])), float(np.max(self.training_data[:, i]))
                out["warnings"].append(T("{0} ({1:.2f}) está fora do intervalo do treino [{2:.2f}; {3:.2f}]", name, sample[i], low, high))
        out["message"] = (T("ATENÇÃO: esta amostra está fora dos dados de treino em {0} características: {1}", len(outside), ', '.join(outside)) if outside
                          else T("Esta amostra está dentro do intervalo dos dados de treino"))
        return out

    def answer_question(self, question: str, sample=None) -> Dict[str, Any]:
        q = question.lower()
        routes = _ROUTES[get_language()] + _ROUTES["pt"]
        kind = next((k for k, words in routes if any(w in q for w in words)), "general")
        return getattr(self, f"_pt_{kind}")(sample)

    def _pt_why(self, sample) -> Dict[str, Any]:
        if sample is None:
            return {"answer": T("Introduza primeiro uma amostra para analisar."), "question_type": "why"}
        e = self.generate_path_explanation(sample)
        steps = "".join(f"• {s}\n" for s in e["path_steps"])
        return {"answer": T("O modelo classificou esta amostra como «{0}» porque:\n\n{1}\nConfiança: {2:.0%}", e['prediction'], steps, e['confidence']),
                "path_explanation": e, "question_type": "why"}

    def _pt_how(self, _sample) -> Dict[str, Any]:
        return {"answer": T("O modelo usa uma árvore de decisão: faz perguntas em sequência sobre as características dos dados e cada resposta leva à pergunta seguinte, "
                          "até à decisão final."), "question_type": "how"}

    def _pt_when(self, _sample) -> Dict[str, Any]:
        rules = sorted(self._extract_all_rules(), key=lambda r: r["samples"], reverse=True)[:5]
        return {"answer": T("O modelo decide assim:\n\n") + "".join(f"{i}. {self._format_rule_text(r)}\n" for i, r in enumerate(rules, 1)), "question_type": "when"}

    def _pt_where(self, _sample) -> Dict[str, Any]:
        return {"answer": T("O modelo recebe estas características: {0}.", ', '.join(self.feature_names)), "question_type": "where"}

    def _pt_what(self, _sample) -> Dict[str, Any]:
        return {"answer": T("O modelo é uma árvore de decisão que classifica os dados em {0} classes: {1}.",
                            len(self.class_names), ', '.join(map(str, self.class_names))), "question_type": "what"}

    def _pt_which(self, _sample) -> Dict[str, Any]:
        rules = self._extract_all_rules()
        if not rules:
            return {"answer": T("Não há regras para comparar."), "question_type": "which"}
        best = max(rules, key=lambda r: r.get("importance_score", 0.5))
        return {"answer": T("A regra mais importante classifica como «{0}», com {1:.0%} de confiança e {2} amostras.\n\n{3}",
                            best['prediction'], best['confidence'], best['samples'], self._format_rule_text(best)), "question_type": "which", "best_rule": best}

    def _pt_how_many(self, _sample) -> Dict[str, Any]:
        if self.training_data is None:
            return {"answer": T("Dados de treino não disponíveis."), "question_type": "how_many"}
        n, rules = len(self.training_data), self._extract_all_rules()
        text = T("O modelo foi treinado com {0} amostras e tem {1} regras de decisão.\n", n, len(rules))
        if self.training_labels is not None:
            text += T("\nDistribuição das classes:\n") + "".join(T("• {0}: {1} amostras ({2:.1f}%)\n", c, k, 100 * k / n) for c, k in zip(*np.unique(self.training_labels, return_counts=True)))
        return {"answer": text, "question_type": "how_many", "total_samples": n, "total_rules": len(rules)}

    def _pt_confidence(self, sample) -> Dict[str, Any]:
        if sample is None:
            return {"answer": T("Introduza primeiro uma amostra para ver a confiança."), "question_type": "confidence"}
        e = self.generate_path_explanation(sample)
        c = e["confidence"]
        level = T("muito alta") if c >= 0.9 else T("alta") if c >= 0.7 else T("moderada") if c >= 0.5 else T("baixa")
        return {"answer": T("A confiança desta classificação é {0:.0%} ({1}).\n\nO modelo chegou a esta decisão em {2} passos.", c, level, len(e['path_steps'])),
                "question_type": "confidence", "confidence_level": level, "confidence_value": c}

    def _pt_general(self, _sample) -> Dict[str, Any]:
        return {"answer": T("Não percebi a pergunta. Posso responder, por exemplo, a:\n\n") + "".join(f"{i}. {T(q)}\n" for i, q in enumerate(QUESTIONS, 1)),
                "question_type": "general", "suggestions": [T(q) for q in QUESTIONS]}
