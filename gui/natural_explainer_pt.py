"""Textos em português do explicador em linguagem natural (modo interativo).

``core/natural_language_explainer.py`` faz parte dos ficheiros congelados da Fase 4.4 e escreve em espanhol. Esta subclasse muda só as frases e o
reconhecimento das perguntas; regras, caminhos, confianças e exemplos são os do núcleo.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List

import numpy as np

from core.natural_language_explainer import NaturalLanguageExplainer

QUESTIONS = ("Como funciona o modelo?", "Quando classifica o modelo como positivo?", "O que analisa o modelo?", "Porque foi esta amostra classificada assim?",
             "Qual é a regra mais importante?", "Quantas amostras analisou o modelo?", "Qual é a confiança desta decisão?",
             "Quais são as principais características analisadas?")
# Do mais específico para o mais geral: «Qual é a confiança…» é uma pergunta sobre confiança, não sobre a melhor regra.
_ROUTES = (("confidence", ("confiança", "certeza", "precisão")), ("why", ("porque", "porquê", "por que", "motivo", "razão", "causa")),
           ("how_many", ("quantos", "quantas", "número", "contagem")), ("where", ("onde", "características", "variáveis")), ("when", ("quando", "condição", "critério")),
           ("which", ("qual", "quais", "melhor", "pior")), ("what", ("o que", "analisa", "considera")), ("how", ("como", "funciona", "processo")))


class PortugueseExplainer(NaturalLanguageExplainer):
    def __init__(self, feature_names: List[str], class_names: List[str]):
        super().__init__(feature_names, class_names)
        self.templates = {
            "rule_summary": ["Se {conditions}, então a previsão é «{prediction}».", "Quando {conditions}, o modelo classifica como «{prediction}»."],
            "path_explanation": ["Para chegar a esta classificação, o modelo seguiu este caminho:"],
            "example_intro": ["Por exemplo:"],
            "confidence_explanation": ["O modelo tem {confidence:.0%} de confiança nesta decisão."],
        }
        self.operator_mapping = {"le": "é menor ou igual a", "gt": "é maior que", "lt": "é menor que", "ge": "é maior ou igual a", "eq": "é igual a", "ne": "é diferente de"}

    def _format_rule_text(self, rule: Dict[str, Any]) -> str:
        c = list(rule["conditions"])
        text = " e ".join([", ".join(c[:-1]), c[-1]] if len(c) > 1 else c) or "não há condições"
        return random.choice(self.templates["rule_summary"]).format(conditions=text, prediction=rule["prediction"])

    def _generate_path_summary(self, path, prediction) -> str:
        return super()._generate_path_summary(path, prediction) if path else f"A amostra foi classificada diretamente como «{prediction}»."

    def _detect_extrapolation(self, sample) -> Dict[str, Any]:
        out = super()._detect_extrapolation(sample)
        if self.training_data is None:
            out["message"] = "Dados de treino não disponíveis"
            return out
        outside = out["extrapolation_features"]
        out["warnings"] = []
        for i, name in enumerate(self.feature_names):
            if name in outside and i < len(sample):
                low, high = float(np.min(self.training_data[:, i])), float(np.max(self.training_data[:, i]))
                out["warnings"].append(f"{name} ({sample[i]:.2f}) está fora do intervalo do treino [{low:.2f}; {high:.2f}]")
        out["message"] = (f"ATENÇÃO: esta amostra está fora dos dados de treino em {len(outside)} características: {', '.join(outside)}" if outside
                          else "Esta amostra está dentro do intervalo dos dados de treino")
        return out

    def answer_question(self, question: str, sample=None) -> Dict[str, Any]:
        q = question.lower()
        kind = next((k for k, words in _ROUTES if any(w in q for w in words)), "general")
        return getattr(self, f"_pt_{kind}")(sample)

    def _pt_why(self, sample) -> Dict[str, Any]:
        if sample is None:
            return {"answer": "Introduza primeiro uma amostra para analisar.", "question_type": "why"}
        e = self.generate_path_explanation(sample)
        steps = "".join(f"• {s}\n" for s in e["path_steps"])
        return {"answer": f"O modelo classificou esta amostra como «{e['prediction']}» porque:\n\n{steps}\nConfiança: {e['confidence']:.0%}",
                "path_explanation": e, "question_type": "why"}

    def _pt_how(self, _sample) -> Dict[str, Any]:
        return {"answer": "O modelo usa uma árvore de decisão: faz perguntas em sequência sobre as características dos dados e cada resposta leva à pergunta seguinte, "
                          "até à decisão final.", "question_type": "how"}

    def _pt_when(self, _sample) -> Dict[str, Any]:
        rules = sorted(self._extract_all_rules(), key=lambda r: r["samples"], reverse=True)[:5]
        return {"answer": "O modelo decide assim:\n\n" + "".join(f"{i}. {self._format_rule_text(r)}\n" for i, r in enumerate(rules, 1)), "question_type": "when"}

    def _pt_where(self, _sample) -> Dict[str, Any]:
        return {"answer": f"O modelo recebe estas características: {', '.join(self.feature_names)}.", "question_type": "where"}

    def _pt_what(self, _sample) -> Dict[str, Any]:
        return {"answer": f"O modelo é uma árvore de decisão que classifica os dados em {len(self.class_names)} classes: {', '.join(map(str, self.class_names))}.", "question_type": "what"}

    def _pt_which(self, _sample) -> Dict[str, Any]:
        rules = self._extract_all_rules()
        if not rules:
            return {"answer": "Não há regras para comparar.", "question_type": "which"}
        best = max(rules, key=lambda r: r.get("importance_score", 0.5))
        return {"answer": f"A regra mais importante classifica como «{best['prediction']}», com {best['confidence']:.0%} de confiança e {best['samples']} amostras.\n\n"
                          f"{self._format_rule_text(best)}", "question_type": "which", "best_rule": best}

    def _pt_how_many(self, _sample) -> Dict[str, Any]:
        if self.training_data is None:
            return {"answer": "Dados de treino não disponíveis.", "question_type": "how_many"}
        n, rules = len(self.training_data), self._extract_all_rules()
        text = f"O modelo foi treinado com {n} amostras e tem {len(rules)} regras de decisão.\n"
        if self.training_labels is not None:
            text += "\nDistribuição das classes:\n" + "".join(f"• {c}: {k} amostras ({100 * k / n:.1f}%)\n" for c, k in zip(*np.unique(self.training_labels, return_counts=True)))
        return {"answer": text, "question_type": "how_many", "total_samples": n, "total_rules": len(rules)}

    def _pt_confidence(self, sample) -> Dict[str, Any]:
        if sample is None:
            return {"answer": "Introduza primeiro uma amostra para ver a confiança.", "question_type": "confidence"}
        e = self.generate_path_explanation(sample)
        c = e["confidence"]
        level = "muito alta" if c >= 0.9 else "alta" if c >= 0.7 else "moderada" if c >= 0.5 else "baixa"
        return {"answer": f"A confiança desta classificação é {c:.0%} ({level}).\n\nO modelo chegou a esta decisão em {len(e['path_steps'])} passos.",
                "question_type": "confidence", "confidence_level": level, "confidence_value": c}

    def _pt_general(self, _sample) -> Dict[str, Any]:
        return {"answer": "Não percebi a pergunta. Posso responder, por exemplo, a:\n\n" + "".join(f"{i}. {q}\n" for i, q in enumerate(QUESTIONS, 1)),
                "question_type": "general", "suggestions": list(QUESTIONS)}
